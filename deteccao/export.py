from ultralytics import YOLO
import argparse


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-w", "--weights", required=True)
    args = ap.parse_args()

    weight_path = args.weights
    model = YOLO(weight_path)

    # https://docs.ultralytics.com/integrations/onnx for options
    path = model.export(format="onnx", imgsz=1280, quantize='int8', device=0, nms=True, data='dataset.yaml', fraction=0.1)
    print(f"model written to {path}")
