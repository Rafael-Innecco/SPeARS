"""MobileNetV3-Small with the last backbone blocks unfrozen and a new classification head."""

import torch.nn as nn

from models.mobilenet import MobileNet

UNFROZEN_BLOCKS = 4


class MobileNetUnfrozen(MobileNet):
    def __init__(self, num_classes=2, activation=nn.ReLU):
        super().__init__(num_classes, activation)

        for block in self.model.features[-UNFROZEN_BLOCKS:]:
            for param in block.parameters():
                param.requires_grad = True
