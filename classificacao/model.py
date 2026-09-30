"""MobileNetV3-Small with frozen backbone and a new classification head."""

import torch
import torch.nn as nn
from torchvision.transforms import v2
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

# Standard ImageNet normalization, applied to the resized [0, 1] tensor.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMG_H = 256
IMG_W = 128

def build_preprocess(img: torch.Tensor):
    """Letterbox to IMG_H x IMG_W, resize, and ImageNet-normalize a (C, H, W)
    float tensor in [0, 1]."""

    h, w = img.shape[-2:]
    target_ar = IMG_H / IMG_W

    vert_pad = horz_pad = 0
    if h / w < target_ar:
        vert_pad = round(w * target_ar) - h
    elif h / w > target_ar:
        horz_pad = round(h / target_ar) - w

    left, top = horz_pad // 2, vert_pad // 2
    img = v2.functional.pad(img, [left, top, horz_pad - left, vert_pad - top], fill=0)
    img = v2.functional.resize(img, [IMG_H, IMG_W], antialias=True)
    return img #v2.functional.normalize(img, mean=IMAGENET_MEAN, std=IMAGENET_STD)


def build_model(num_classes, device, activation_function = nn.ReLU):
    """Returns (model, preprocess). Backbone is frozen; only model.classifier is
    trainable."""
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)

    # Freeze the backbone before swapping in the head, so the new head stays
    # trainable.
    for param in model.parameters():
        param.requires_grad = False

    num_features = model.classifier[0].in_features
    print(f"Classifier receives {num_features} features")

    model.classifier = nn.Sequential(
        nn.Linear(num_features, 1280),
        activation_function(),
        nn.Dropout(0.2),
        nn.Linear(1280, num_classes),
    )

    return model.to(device), build_preprocess
