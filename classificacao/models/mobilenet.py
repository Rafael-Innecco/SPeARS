"""MobileNetV3-Small with frozen backbone and a new classification head."""

import torch
import torch.nn as nn
from torchvision.transforms import v2
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from models.letterbox import letterbox

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMG_H = 256
IMG_W = 110

class MobileNet(nn.Module):
    def __init__(self, num_classes=2, activation=nn.ReLU):
        super().__init__()

        self.model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)

        # Freeze the backbone 
        for param in self.model.parameters():
            param.requires_grad = False

        num_features = self.model.classifier[0].in_features

        self.classifier = self.model.classifier = nn.Sequential(
            nn.Linear(num_features, 1280),
            activation(),
            nn.Dropout(0.2),
            nn.Linear(1280, num_classes)
        )

    def train(self, mode=True):
        super().train(mode)
        self.model.features.train(False)
        return self

    def forward(self, x):
        return self.model(x)

    @staticmethod
    def preprocess(img: torch.Tensor):
        """Letterbox to IMG_H x IMG_W, resize, and ImageNet-normalize a (C, H, W)
        float tensor in [0, 1]."""
        img = letterbox(img, IMG_H, IMG_W)
        return v2.functional.normalize(img, mean=IMAGENET_MEAN, std=IMAGENET_STD)
