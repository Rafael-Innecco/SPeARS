import os

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

from ultralytics import YOLO


def main():
    model = YOLO("yolo26n.pt")
    model.train(data="dataset.yaml", epochs=16, batch=8, imgsz=1280, workers=4)


if __name__ == "__main__":
    main()
