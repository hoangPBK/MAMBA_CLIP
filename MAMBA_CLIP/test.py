import torch, timm, open_clip, mambavision  # phải import mambavision trước
print([m for m in timm.list_models() if 'mamba' in m.lower()])  # thấy mamba_vision_T rồi

model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
    model_name="mamba_vision_T",
    pretrained=None,          # hoặc tên ckpt/path nếu có
)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

# test forward
x = torch.randn(1, 3, 224, 224, device=device)
with torch.no_grad():
    z = model.encode_image(x)
print("image emb shape:", z.shape)