"""Export a saved checkpoint to ONNX and to a statically quantized int8 ONNX.

Activation ranges are calibrated on samples drawn from the validation split, so
the calibration data goes through exactly the same preprocessing as eval.py.

Run from the classificacao/ directory:
    python export.py -w checkpoints/model.pt
    python export.py -w checkpoints/model.pt --calib-samples 512 --per-channel
"""

import argparse
import os

import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.data import DataLoader

from data import PA100KDataset, make_balanced_splits
from model import build_model
from train import set_seed

# (N, C, H, W); H x W matches build_preprocess()'s Resize.
EXAMPLE_SHAPE = (1, 3, 256, 128)


class ValSplitCalibrationReader(CalibrationDataReader):
    """Feeds preprocessed validation images to the static quantizer, one batch per
    call, in the same (N, C, H, W) float32 layout the model was exported with."""

    def __init__(self, loader, input_name, limit):
        self.loader = loader
        self.input_name = input_name
        self.limit = limit
        self.iter = None

    def get_next(self):
        if self.iter is None:
            self.iter = self._batches()
        return next(self.iter, None)

    def _batches(self):
        seen = 0
        for images, _ in self.loader:
            if seen >= self.limit:
                return
            yield {self.input_name: images.numpy().astype("float32")}
            seen += len(images)

    def rewind(self):
        self.iter = None


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-w", "--weights", required=True)
    ap.add_argument("--data-root", default="pa100k/")
    ap.add_argument("--num-classes", type=int, default=2)
    ap.add_argument("--calib-samples", type=int, default=256,
                    help="Number of validation images used to calibrate activation ranges.")
    ap.add_argument("--calib-method", default="minmax",
                    choices=["minmax", "entropy", "percentile", "distribution"])
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-channel", action="store_true",
                    help="Quantize conv/matmul weights with one scale per output channel.")
    ap.add_argument("--keep-preprocessed", action="store_true",
                    help="Keep the shape-inferred model that quantization runs on.")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    model_name = os.path.splitext(args.weights)[0]

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    saved_hp = ckpt.get("hyperparams") or {}
    num_classes = saved_hp.get("num_classes", args.num_classes)

    model, preprocess = build_model(num_classes, torch.device("cpu"))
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

    # quantize export and export model
    return # doesn't work yet

    # Static quantization needs a shape-inferred, optimization-friendly graph;
    # quant_pre_process folds constants and runs symbolic shape inference so the
    # quantizer sees Conv/MatMul it can actually rewrite.
    prep_filename = model_name + '_prep.onnx'
    quant_pre_process(onnx_filename, prep_filename, auto_merge=True)

    # Calibration set: validation split only, so neither train (seen in fitting)
    # nor test (used for the final numbers) leaks into the quantization ranges.
    _, val_df, _ = make_balanced_splits(args.data_root, args.seed)
    dataset = PA100KDataset(val_df, augment=False, transform=preprocess, seed=args.seed)
    loader = DataLoader(
        dataset, batch_size=EXAMPLE_SHAPE[0], shuffle=False, num_workers=args.num_workers,
    )
    n_calib = min(args.calib_samples, len(dataset))
    print(f"calibrating on {n_calib}/{len(dataset)} val images ({args.calib_method})")

    reader = ValSplitCalibrationReader(loader, onnx_model.model_proto.graph.input[0].name, n_calib)
    calibrate_method = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
        "distribution": CalibrationMethod.Distribution,
    }[args.calib_method]

    # QDQ format keeps the graph portable: quantize/dequantize pairs around each
    # op, which runtimes fuse into int8 kernels where they have them.
    int8_filename = model_name + '_int8.onnx'
    quantize_static(
        prep_filename,
        int8_filename,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=calibrate_method,
        per_channel=args.per_channel,
        reduce_range=False,
    )

    if not args.keep_preprocessed:
        os.remove(prep_filename)

    raw_mb = os.path.getsize(onnx_filename) / 1e6
    int8_mb = os.path.getsize(int8_filename) / 1e6
    print(f"int8 model saved to {int8_filename}")
    print(f"size: {raw_mb:.2f} MB -> {int8_mb:.2f} MB ({raw_mb / int8_mb:.2f}x smaller)")


if __name__ == "__main__":
    main()
