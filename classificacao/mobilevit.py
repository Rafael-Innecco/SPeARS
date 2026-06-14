from transformers import MobileViTV2Model, MobileViTV2Config, MobileViTV2ForImageClassification
from torchvision.transforms import v2

def build_preprocess():
    return v2.Resize((256, 128), antialias=True)

def build_mobilevit(num_classes,  device, image_size=(256,128)):
    # Probably worth looking into more configuration options
    config = MobileViTV2Config(image_size=image_size, num_labels=num_classes)
    model = MobileViTV2ForImageClassification(config)

    return model.to(device), build_preprocess()


    