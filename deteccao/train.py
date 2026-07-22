import os

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

from ultralytics import YOLO


def main():
    model = YOLO("yolo11n.pt")
    model.train(data="dataset.yaml", epochs=10, imgsz=640)


if __name__ == "__main__":
    main()
