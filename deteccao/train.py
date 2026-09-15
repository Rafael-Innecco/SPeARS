import os

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

from ultralytics import YOLO


def main():
    model = YOLO("yolo26n.pt")
    model.train(data="dataset.yaml", epochs=8, batch=16, imgsz=960, workers=4)


if __name__ == "__main__":
    main()
