import timm, mambavision  # import để kích hoạt registry
print([m for m in timm.list_models('*mamba*')])           # thấy tên của bạn?
timm.create_model('mamba_vision_T', pretrained=False)
