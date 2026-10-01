import torch
from torchvision.transforms import v2


def letterbox(img: torch.Tensor, height: int, width: int):
    """Pad a (C, H, W) tensor with black to the height:width aspect ratio, then
    resize it to height x width."""
    h, w = img.shape[-2:]
    target_ar = height / width

    vert_pad = horz_pad = 0
    if h / w < target_ar:
        vert_pad = round(w * target_ar) - h
    elif h / w > target_ar:
        horz_pad = round(h / target_ar) - w

    left, top = horz_pad // 2, vert_pad // 2
    img = v2.functional.pad(img, [left, top, horz_pad - left, vert_pad - top], fill=0)
    return v2.functional.resize(img, [height, width], antialias=True)
