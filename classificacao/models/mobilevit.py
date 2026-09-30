import torch
import torch.nn as nn
from transformers import MobileViTV2Config, MobileViTV2ForImageClassification
from torchvision.transforms import v2

IMAGE_SIZE = (256, 128)

class MobileVit(nn.Module):
    def __init__(
            self,
            num_classes=2, 
            image_size=IMAGE_SIZE, 
            hidden_act="swish", 
            kernel_size=3, 
            classifier_dropout_prob=0.1, 
            layer_norm_eps=1e-5
        ):
        super().__init__()

        self.config = MobileViTV2Config(
            num_labels=num_classes, 
            image_size=image_size, 
            hidden_act=hidden_act, 
            kernel_size=kernel_size, 
            classifier_dropout_prob=classifier_dropout_prob, 
            layer_norm_eps=layer_norm_eps
        )
        self.model = MobileViTV2ForImageClassification(self.config)
        self.model.from_pretrained("apple/mobilevitv2-1.0-imagenet1k-256")
        self.classifier = self.model.classifier

        # Freeze everything...
        for param in self.model.parameters():
            param.requires_grad = False

        # ...but unfreeze the classifier head
        for param in self.classifier.parameters():
            param.requires_grad = True

    def forward(self, x):
        result = self.model.forward(x)
        return result.logits

    @staticmethod
    def preprocess(img: torch.Tensor):
        return v2.Resize(IMAGE_SIZE, antialias=True)(img)
