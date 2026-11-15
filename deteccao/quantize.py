import argparse
import random
import re
from pathlib import Path

import cv2
import numpy as np
import onnx
import yaml
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.calibrate import MinMaxCalibrater

PADDING_COLOR = 114
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
DETECT_BRANCHES = ("/cv2.", "/cv3.")
FLOAT_OPS = {"Softmax"}


def letterbox(img, size):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    new_w, new_h = round(w * r), round(h * r)
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PADDING_COLOR,) * 3)


def to_tensor(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None])


def val_images(dataset_yaml):
    cfg = yaml.safe_load(Path(dataset_yaml).read_text())
    root = Path(cfg.get("path", Path(dataset_yaml).parent))
    dirs = cfg["val"] if isinstance(cfg["val"], list) else [cfg["val"]]
    return sorted(p for d in dirs for p in (root / d).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


class ChunkedImageReader(CalibrationDataReader):
    def __init__(self, paths, input_name, size, chunk):
        self.paths = paths
        self.input_name = input_name
        self.size = size
        self.chunk = chunk
        self.rewind()

    @property
    def exhausted(self):
        return self.position >= len(self.paths)

    def get_next(self):
        if self.exhausted or self.served_in_chunk == self.chunk:
            self.served_in_chunk = 0
            return None
        path = self.paths[self.position]
        self.position += 1
        self.served_in_chunk += 1
        return {self.input_name: to_tensor(letterbox(cv2.imread(str(path)), self.size))}

    def rewind(self):
        self.position = 0
        self.served_in_chunk = 0


def collect_in_chunks(collect_data):
    def collect_all(calibrator, reader):
        while not reader.exhausted:
            collect_data(calibrator, reader)
    return collect_all


def module_index(node_name):
    match = re.match(r"/model/model\.(\d+)/", node_name)
    return int(match.group(1)) if match else None


def nodes_to_keep_float(graph):
    head = max(i for n in graph.node if (i := module_index(n.name)) is not None)

    def quantizable(node):
        i = module_index(node.name)
        if i is None or node.op_type in FLOAT_OPS:
            return False
        return i < head or any(b in node.name for b in DETECT_BRANCHES)

    return [n.name for n in graph.node if not quantizable(n)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Static int8 QDQ quantization of a YOLO ONNX model, SiLU included")
    ap.add_argument("model", help="fp32 ONNX exported with nms=True, e.g. runs/V7/weights/best.onnx")
    ap.add_argument("-d", "--dataset", required=True, help="dataset yaml whose val images are used for calibration")
    ap.add_argument("-n", "--n-images", type=int, default=300)
    ap.add_argument("-o", "--output", help="defaults to <model>_int8_silu.onnx")
    ap.add_argument("--activation-type", choices=("int8", "uint8"), default="int8",
                    help="int8 for ARM; uint8 is faster on x86 CPUs without VNNI")
    ap.add_argument("--per-channel", action="store_true")
    ap.add_argument("--chunk", type=int, default=4, help="images whose activations are held in RAM at once")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model = onnx.load(args.model)
    model_input = model.graph.input[0]
    size = model_input.type.tensor_type.shape.dim[2].dim_value

    paths = val_images(args.dataset)
    random.Random(args.seed).shuffle(paths)
    paths = paths[:args.n_images]

    output = args.output or str(Path(args.model).with_name(Path(args.model).stem + "_int8_silu.onnx"))
    exclude = nodes_to_keep_float(model.graph)
    MinMaxCalibrater.collect_data = collect_in_chunks(MinMaxCalibrater.collect_data)
    print(f"calibrating on {len(paths)} images at {size}px, keeping {len(exclude)} of {len(model.graph.node)} nodes in float")

    quantize_static(
        args.model,
        output,
        ChunkedImageReader(paths, model_input.name, size, args.chunk),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8 if args.activation_type == "int8" else QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=args.per_channel,
        nodes_to_exclude=exclude,
    )
    print(f"model written to {output}")
