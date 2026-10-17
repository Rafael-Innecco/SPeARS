from ultralytics import YOLO
import argparse


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-w", "--weights", required=True)
    ap.add_argument("-s", "--size", required=True, default=960)
    args = ap.parse_args()

    weight_path, imgsz = args.weights, args.size
    model = YOLO(weight_path)

    # https://docs.ultralytics.com/integrations/onnx for options
    path = model.export(format="onnx", imgsz=imgsz, quantize='int8', device=0, nms=True, data='dataset.yaml', fraction=0.3)
    print(f"model written to {path}")
