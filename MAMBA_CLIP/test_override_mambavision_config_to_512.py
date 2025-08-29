import torch, pathlib
import mamba_ssm
print("mamba_ssm from:", pathlib.Path(mamba_ssm.__file__).resolve())

import mambavision.models.mamba_vision  # đăng ký model vào timm
import timm
print("timm:", timm.__version__)
print("has mamba_vision_T?", "mamba_vision_T" in timm.list_models('*mamba*'))

from timm import create_model
m = create_model('mamba_vision_T', pretrained=False)
print("Mamba trunk ok ->", type(m).__name__)

# Test OpenCLIP với JSON ép 640->512 mà KHÔNG reset_classifier
import open_clip, json, os
cfg_path = "/home/hoang/PycharmProjects/DeepLearning_/MAMBA_CLIP/mamba_vision_T_512.json"
if not os.path.isfile(cfg_path):
    json.dump({
      "embed_dim": 512,
      "vision_cfg": {
        "timm_model_name": "mamba_vision_T",
        "timm_model_pretrained": True,
        "timm_pool": "avg",
        "timm_proj": "",
        "image_size": 224
      },
      "text_cfg": {"context_length":77,"vocab_size":49408,"width":512,"heads":8,"layers":12}
    }, open(cfg_path,"w"))
open_clip.add_model_config(cfg_path)
model, pt, pv = open_clip.create_model_and_transforms(
    "mamba_vision_T_512", device="cuda", precision="fp32",
    pretrained=None, pretrained_image=True
)
x = torch.randn(1,3,224,224, device="cuda")
with torch.no_grad():
    z = model.encode_image(x)
print("image embed:", z.shape)
