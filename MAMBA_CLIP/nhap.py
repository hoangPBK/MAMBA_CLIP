import open_clip, timm, mambavision  # mambavision để kích hoạt @register_model trong timm
import torch


# xem tên timm model đã đăng ký
print([m for m in timm.list_models() if 'mamba' in m.lower()])

# # ví dụ tên là 'mamba_vision_T'
# model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
#     model_name="custom",
#     pretrained=None,
#     model_cfg=dict(
#         # nếu backbone trả ra feature dim F, bạn có 2 lựa chọn:
#         #  (a) đặt embed_dim = F và để open_clip thêm projection ('timm_proj="linear"')
#         #  (b) đặt embed_dim khác F; open_clip sẽ thêm projection map F -> embed_dim
#         embed_dim=640,  # ví dụ backbone ra 640-d trước projection
#         vision_cfg=dict(
#             timm_model_name="mamba_vision_T",
#             timm_model_pretrained=False,
#             image_size=224,
#             timm_pool="",           # để open_clip tự quản pooling/projection
#             timm_proj="linear",     # thêm linear projection -> embed_dim
#         ),
#         # text tower bạn tự cấu hình tương ứng embed_dim
#         text_cfg=dict(
#             context_length=77, vocab_size=49408,
#             width=640, heads=10, layers=12,  # ví dụ chiều khớp embed_dim
#         ),
#     ),
# )

cfg = dict(
    embed_dim=640,   # đích cuối cho cả image/text embeddings
    vision_cfg=dict(
        timm_model_name="mamba_vision_T",   # tên bạn thấy trong timm.list_models()
        timm_model_pretrained=False,
        image_size=224,
        timm_pool="",        # để open_clip tự xử lý pooling
        timm_proj="linear",  # thêm linear projection -> embed_dim
    ),
    text_cfg=dict(
        context_length=77, vocab_size=49408,
        width=640, heads=10, layers=12,     # khớp embed_dim
    ),
)

model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
    model_name="custom",
    pretrained=None,
    model_cfg=cfg,               # <- BẮT BUỘC khi dùng 'custom'
)

model.eval()
x = torch.randn(1,3,224,224)
with torch.no_grad():
    feats = model.encode_image(x)
    print(feats.shape)