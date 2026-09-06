"""MobileNetV3-Small with frozen backbone and a new classification head."""

import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.transforms import v2
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

# Standard ImageNet normalization, applied to the resized [0, 1] tensor.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_preprocess():
    """Resize to 256x128 (H x W) and ImageNet-normalize. The image arrives as a
    float tensor already scaled to [0, 1], so we only resize and normalize here."""
    return v2.Compose(
        [
            v2.Resize((256, 128), antialias=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def set_frozen_bn_eval(model):
    """Keep normalization layers whose parameters are frozen in eval mode.

    model.train() would otherwise let them keep updating their running mean and
    variance, so a "frozen" backbone would still drift between epochs. Layers
    that are still trainable are left alone."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            frozen = m.weight is None or not m.weight.requires_grad
            if frozen:
                m.eval()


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

    return model.to(device), build_preprocess()
