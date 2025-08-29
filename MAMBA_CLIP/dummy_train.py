import os, csv, math, time, random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

import open_clip
import mambavision.models.mamba_vision  # đăng ký mamba_vision_* vào timm


# ===================== CẤU HÌNH ===================== #
# CSV có 2 cột: image_path, caption (không header), đường dẫn ảnh tương đối với IMAGE_ROOT
CSV_PATH     = "/path/to/train.csv"
IMAGE_ROOT   = "/path/to/images"   # thư mục chứa ảnh
OUTPUT_DIR   = "./checkpoints"
MODEL_NAME   = "mamba_vision_T_512"  # tên mình sẽ add bằng JSON custom
JSON_CONFIG  = "/abs/path/to/mamba_vision_T_512.json"

# Train-from-scratch hoàn toàn:
PRETRAINED_CLIP   = None            # không nạp checkpoint CLIP
PRETRAINED_IMAGE  = False           # không nạp pretrained cho MambaVision (đúng nghĩa "từ đầu")

BATCH_SIZE   = 128
ACCUM_STEPS  = 1                    # tăng nếu muốn tiết kiệm VRAM
EPOCHS       = 10
LR           = 5e-4
WD           = 0.2
WARMUP_EPOCH = 1
NUM_WORKERS  = 8
MIXED_PREC   = True
SEED         = 42
# ==================================================== #


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class ImageTextCSV(Dataset):
    def __init__(self, csv_path, image_root, preprocess, tokenizer):
        self.root = Path(image_root)
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.samples = []
        with open(csv_path, newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if not row: continue
                img_rel, caption = row[0], row[1]
                self.samples.append((img_rel, caption))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        img_rel, caption = self.samples[idx]
        path = self.root / img_rel
        img = Image.open(path).convert("RGB")
        img = self.preprocess(img)
        return img, caption

def collate_fn(batch, tokenizer):
    images, texts = zip(*batch)
    images = torch.stack(images, dim=0)
    # tokenizer(open_clip) nhận list[str] → trả tensor (B, context_length)
    tokens = tokenizer(list(texts))
    return images, tokens

def cosine_lr(optimizer, base_lr, warmup, steps):
    def _lr_sched(step):
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_sched)

def main():
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1) Đăng ký JSON config custom (ép 640→512 bằng head backbone, KHÔNG reset_classifier)
    # File JSON mẫu:
    # {
    #   "embed_dim": 512,
    #   "vision_cfg": {
    #     "timm_model_name": "mamba_vision_T",
    #     "timm_model_pretrained": false,    <-- từ đầu
    #     "timm_pool": "avg",
    #     "timm_proj": "",
    #     "image_size": 224
    #   },
    #   "text_cfg": { "context_length": 77, "vocab_size": 49408, "width": 512, "heads": 8, "layers": 12 }
    # }
    open_clip.add_model_config(JSON_CONFIG)

    # 2) Tạo model + transforms + tokenizer
    model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
        MODEL_NAME,
        device=device,
        precision="fp16" if MIXED_PREC and device == "cuda" else "fp32",
        pretrained=PRETRAINED_CLIP,
        pretrained_image=PRETRAINED_IMAGE
    )
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    model.to(device)
    model.train()

    # 3) Dataset / Loader
    train_ds = ImageTextCSV(CSV_PATH, IMAGE_ROOT, preprocess_train, tokenizer)
    train_dl = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=(device=="cuda"),
        collate_fn=lambda b: collate_fn(b, tokenizer)
    )

    # 4) Optimizer, Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, betas=(0.9, 0.98), eps=1e-8)
    total_steps = EPOCHS * math.ceil(len(train_dl) / ACCUM_STEPS)
    warmup_steps = WARMUP_EPOCH * math.ceil(len(train_dl) / ACCUM_STEPS)
    scheduler = cosine_lr(optimizer, LR, warmup_steps, total_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=MIXED_PREC and device == "cuda")

    # 5) Train loop (InfoNCE đối xứng, tự tính thay vì import open_clip.loss)
    global_step = 0
    for epoch in range(1, EPOCHS + 1):
        epoch_loss, n_batches = 0.0, 0
        t0 = time.time()

        for i, (images, tokens) in enumerate(train_dl):
            images = images.to(device, non_blocking=True)
            tokens = tokens.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=MIXED_PREC and device=="cuda"):
                # Forward chuẩn CLIP: trả logits đã nhân logit_scale
                logits_per_image, logits_per_text = model(images, tokens)
                B = images.size(0)
                targets = torch.arange(B, device=device)

                loss_i2t = F.cross_entropy(logits_per_image, targets)
                loss_t2i = F.cross_entropy(logits_per_text, targets)
                loss = 0.5 * (loss_i2t + loss_t2i)

            scaler.scale(loss / ACCUM_STEPS).backward()
            if (i + 1) % ACCUM_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            epoch_loss += loss.item()
            n_batches += 1

            if (i + 1) % 50 == 0:
                print(f"Epoch {epoch} [{i+1}/{len(train_dl)}] loss={loss.item():.4f} lr={scheduler.get_last_lr()[0]:.2e}")

        dt = time.time() - t0
        print(f"Epoch {epoch} done: loss={epoch_loss/max(1,n_batches):.4f} | time={dt:.1f}s")

        # 6) Lưu checkpoint
        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "config": {"model_name": MODEL_NAME, "json_config": JSON_CONFIG}
        }
        torch.save(ckpt, os.path.join(OUTPUT_DIR, f"clip_mambaT512_e{epoch:02d}.pt"))

    print("Done.")


if __name__ == "__main__":
    main()