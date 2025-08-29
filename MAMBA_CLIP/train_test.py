import torch, open_clip, mambavision

# tạo model
model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
    model_name="mamba_vision_T",
    pretrained=None,
)


# cfg = dict(
#     embed_dim=512,  # đích CLIP
#     vision_cfg=dict(
#         timm_model_name="mamba_vision_T",
#         timm_model_pretrained=False,
#         image_size=224,
#         timm_pool="",
#         timm_proj="linear",   # ép thêm Linear 640 -> 512
#     ),
#     text_cfg=dict(
#         context_length=77, vocab_size=49408,
#         width=512, heads=8, layers=12,   # khớp 512
#     ),
# )
#
# model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
#     model_name="custom",
#     pretrained=None,
#     model_cfg=cfg,
# )

device = torch.device("cuda")  # mamba_ssm cần CUDA
model = model.to(device).eval()

# ví dụ input giả lập
x = torch.randn(1, 3, 224, 224, device=device)

with torch.no_grad():
    z = model.encode_image(x)

print("emb:", z.shape)
print("model device:", next(model.parameters()).device)
print("any cuda? ", torch.cuda.is_available())
print("visual on: ", next(model.visual.parameters()).device)
print("trunk.num_features:", model.visual.trunk.num_features)
print("projection module:", getattr(model.visual, "proj", None))  # nn.Linear(640, 512)

print("visual.out_dim:", getattr(model.visual, "out_dim", None))
print("visual.output_dim:", getattr(model.visual, "output_dim", None))
print("has CLIP image_projection:", hasattr(model, "image_projection"))
print("image_projection module:", getattr(model, "image_projection", None))


print([n for n,_ in model.named_modules() if "proj" in n.lower() or "projection" in n.lower()])
print(model.visual.head)  # xem cấu trúc head
print(model.visual.trunk.num_features)              # 640
print(model.visual.head.proj.weight.shape)          # torch.Size([512, 640])
