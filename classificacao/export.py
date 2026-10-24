import argparse
import os

import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
)
from train import set_seed, load_class


EXAMPLE_SHAPE = (1, 3, 256, 110)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("-w", "--weights", required=True)
    ap.add_argument("--num-classes", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="models.mobilevit_unfrozen.MobileVitUnfrozen")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    model_name = os.path.splitext(args.weights)[0]

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)

    model = load_class(args.model)()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"loaded {args.weights} (arch={ckpt.get('arch')})")

    # export unquantized onnx model
    example_inputs = (torch.randn(*EXAMPLE_SHAPE),)
    onnx_model = torch.onnx.export(model, example_inputs, dynamo=True)

    if onnx_model is None:
        print("wtf")
        exit(1)

    onnx_filename = model_name + '.onnx'
    onnx_model.save(onnx_filename)
    print(f"raw model saved to {onnx_filename}")


if __name__ == "__main__":
    main()
