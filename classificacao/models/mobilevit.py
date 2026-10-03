import torch
import torch.nn as nn
from transformers import MobileViTV2ForImageClassification

from models.letterbox import letterbox

PRETRAINED = "apple/mobilevitv2-1.0-imagenet1k-256"
IMAGE_SIZE = (256, 110)

class MobileVit(nn.Module):
    def __init__(self, num_classes=2, classifier_dropout_prob=0.1):
        super().__init__()

        self.model = MobileViTV2ForImageClassification.from_pretrained(
            PRETRAINED,
            num_labels=num_classes,
            classifier_dropout_prob=classifier_dropout_prob,
            ignore_mismatched_sizes=True,
        )
        self.classifier = self.model.classifier

        # Freeze everything...
        for param in self.model.parameters():
            param.requires_grad = False

        # ...but unfreeze the classifier head
        for param in self.classifier.parameters():
            param.requires_grad = True

    def train(self, mode=True):
        super().train(mode)
        self.model.mobilevitv2.train(False)
        return self

    def forward(self, x):
        result = self.model.forward(x)
        return result.logits

    @staticmethod
    def preprocess(img: torch.Tensor):
        """Letterbox an RGB (C, H, W) float tensor in [0, 1] and flip it to BGR,
        which is what the Apple MobileViT checkpoints were trained on."""
        return letterbox(img, *IMAGE_SIZE).flip(0)
