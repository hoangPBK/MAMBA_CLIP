# check_timm_registry.py
import timm
import mambavision.models.mamba_vision  # kích hoạt @register_model

print("timm from:", timm.__file__)
print("models with 'mamba':", timm.list_models('*mamba*'))

name = 'mamba_vision_T'  # đổi đúng tên bạn mong muốn nếu khác
from timm import create_model
try:
    m = create_model(name, pretrained=False)
    print("OK -> created:", type(m).__name__)
except Exception as e:
    print("create_model failed:", e)
