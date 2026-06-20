from transformers import MobileViTV2Model, MobileViTV2Config, MobileViTV2ForImageClassification
from torchvision.transforms import v2
import torch.nn as nn

IMAGE_SIZE = (256, 128)

def build_preprocess():
    return v2.Resize(IMAGE_SIZE, antialias=True)

def build_mobilevit(num_classes,  device, image_size=IMAGE_SIZE, hidden_act="swish", kernel_size=3, classifier_dropout_prob=0.1, layer_norm_eps=1e-5):
    # Probably worth looking into more configuration options
    config = MobileViTV2Config(image_size=image_size, num_labels=num_classes, hidden_act=hidden_act, conv_kernel_size=kernel_size, classifier_dropout_prob=classifier_dropout_prob, layer_norm_eps=layer_norm_eps)
    model = MobileViTV2ForImageClassification(config)

    return model.to(device), build_preprocess()

class MobileVitEncoder(nn.Module):
    def __init__(self,embed_dim, image_size=IMAGE_SIZE, hidden_act="swish", kernel_size=3, classifier_dropout_prob=0.1, layer_norm_eps=1e-5):
        super().__init__()
        config = MobileViTV2Config(image_size=image_size, hidden_act=hidden_act, conv_kernel_size=kernel_size, classifier_dropout_prob=classifier_dropout_prob, layer_norm_eps=layer_norm_eps)
        self.mobilevit = MobileViTV2Model(config)
        middle_dim = 2*embed_dim
        self.linear = nn.Sequential(
            nn.Linear(512*8*4,middle_dim),
            nn.ReLU(),
            nn.Linear(middle_dim, embed_dim)
        )

    def forward(self,x):
        x = self.mobilevit(x)["last_hidden_state"].view(-1, 512*8*4)
        x = self.linear(x)
        return x

def build_mobilevit_encoder(device, image_size=IMAGE_SIZE, hidden_act="swish", kernel_size=3, classifier_dropout_prob=0.1, layer_norm_eps=1e-5):
    # Probably worth looking into more configuration options
    model = MobileVitEncoder(embed_dim=128, image_size=image_size, hidden_act=hidden_act, kernel_size=kernel_size, classifier_dropout_prob=classifier_dropout_prob, layer_norm_eps=layer_norm_eps)

    return model.to(device), build_preprocess()

    