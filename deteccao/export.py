from functools import partial

import onnxruntime.quantization
from ultralytics import YOLO
import argparse


def flush_calibration_outputs_every(n_batches):
    onnxruntime.quantization.quantize_static = partial(
        onnxruntime.quantization.quantize_static,
        extra_options={"CalibMaxIntermediateOutputs": n_batches},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-w", "--weights", required=True)
    ap.add_argument("-s", "--size", required=True, type=int)
    ap.add_argument("-f", "--fraction", type=float, default=0.06)
    ap.add_argument("-d", "--dataset", type=str, required=True);
    ap.add_argument("-q", "--quant", type=str, default=None);
    args = ap.parse_args()

    flush_calibration_outputs_every(4)
    model = YOLO(args.weights)

    # https://docs.ultralytics.com/integrations/onnx for options
    path = model.export(format="onnx", imgsz=args.size, quantize=args.quantize, device=0, nms=True, data=args.dataset, fraction=args.fraction)
    print(f"model written to {path}")
