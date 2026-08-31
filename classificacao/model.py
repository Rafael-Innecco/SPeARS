"""ResNet-50 with frozen backbone and a new classification head."""

import torch.nn as nn
from torch import stack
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

class SplitHeadModule(nn.Module):
    def __init__(self, num_features, hidden_dim, classes_per_head, activation_function = nn.ReLU):
        super().__init__()
        self.middle = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            activation_function(),
            nn.Dropout(0.2)
        )
        self.head_1 = nn.Linear(1280, classes_per_head)
        self.head_2 = nn.Linear(1280, classes_per_head)

    def forward(self, x):
        x = self.middle(x)
        h1 = self.head_1(x)
        h2 = self.head_2(x)
        return stack((h1, h2), 1)

def build_model(num_classes, device, activation_function = nn.ReLU, dual_head=False):
    """Returns (model, preprocess). Backbone is frozen; only model.fc is trainable."""
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)

    num_features = model.classifier[0].in_features
    print(f"Classifier receives {num_features} features")

    if dual_head:
        model.classifier = SplitHeadModule(num_features, 1280, num_classes, activation_function)
    else:
        model.classifier = nn.Sequential(
            nn.Linear(num_features, 1280),
            activation_function(),
            nn.Dropout(0.2),
            nn.Linear(1280, num_classes)
        )

    # for param in model.parameters():
    #     param.requires_grad = False
    return model.to(device), build_preprocess()
