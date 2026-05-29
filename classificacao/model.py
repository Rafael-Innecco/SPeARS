"""ResNet-50 with frozen backbone and a new classification head."""

import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


def build_model(num_classes, device):
    """Returns (model, preprocess). Backbone is frozen; only model.fc is trainable."""
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device), weights.transforms()
