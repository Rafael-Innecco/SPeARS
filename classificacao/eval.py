"""Evaluate a saved checkpoint on the val or test split.

Run from the classificacao/ directory:
    python eval.py --checkpoint checkpoints/model.pt
    python eval.py --checkpoint checkpoints/model.pt --split val
    python eval.py --checkpoint checkpoints/model.pt --device mps
"""

import argparse
import os

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import PA100KDataset, make_balanced_splits
from model import build_model
from train import collect_scores, fmt_metrics, metrics_from_scores, pick_device, set_seed


def decode_full_image(row):
    """Decode the full (uncropped) pedestrian image from a dataframe row as RGB uint8."""
    arr = np.frombuffer(row["image"]["bytes"], dtype=np.uint8)
    image = cv.imdecode(arr, cv.IMREAD_COLOR)
    return cv.cvtColor(image, cv.COLOR_BGR2RGB)


def save_error_examples(df, probs, preds, labels, crop_probs, path, n=10):
    """Save a grid: top row(s) false negatives, bottom row(s) false positives.
    FN = AgeOver60 but predicted under; FP = under but predicted AgeOver60.
    Samples a fresh random subset of the error pool on each run."""
    # Unseeded RNG so the choice of examples differs every run.
    rng = np.random.default_rng()

    def sample(pool):
        return rng.choice(pool, size=min(n, len(pool)), replace=False)

    fn_idx = sample(np.where((labels == 1) & (preds == 0))[0])
    fp_idx = sample(np.where((labels == 0) & (preds == 1))[0])

    fig, axes = plt.subplots(2, n, figsize=(2 * n, 6))
    for row_axes, indices, title in (
        (axes[0], fn_idx, "false negatives (true: 60+)"),
        (axes[1], fp_idx, "false positives (true: <60)"),
    ):
        for col, ax in enumerate(row_axes):
            ax.axis("off")
            if col < len(indices):
                i = indices[col]
                ax.imshow(decode_full_image(df.iloc[i]))
                t, m, b = crop_probs[i]
                ax.set_title(
                    f"avg={probs[i]:.2f}\nt={t:.2f} m={m:.2f} b={b:.2f}", fontsize=8,
                )
        row_axes[0].set_ylabel(title, fontsize=10)
        # set_ylabel needs the axis visible; re-show just the label, keep ticks off.
        row_axes[0].axis("on")
        row_axes[0].set_xticks([])
        row_axes[0].set_yticks([])

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved error examples ({len(fn_idx)} FN, {len(fp_idx)} FP) -> {path}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default="pa100k/")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Class-1 (AgeOver60) probability cutoff for a positive prediction.")
    p.add_argument("--crop-weights", type=float, nargs=3, default=[1.0, 1.0, 1.0],
                   metavar=("TOP", "MIDDLE", "BOTTOM"),
                   help="Relative weight of each crop in the averaged score, e.g. 2 1 1.")
    p.add_argument("--errors-output", default=None,
                   help="PNG path for a grid of 10 false negatives + 10 false positives. "
                        "Default: <checkpoint>_errors_<split>.png.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, choices=[None, "cuda", "mps", "cpu"])
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"device={device}")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_hp = ckpt.get("hyperparams") or {}
    num_classes = saved_hp.get("num_classes", args.num_classes)

    model, preprocess = build_model(num_classes, device)
    model.load_state_dict(ckpt["state_dict"])
    print(f"loaded {args.checkpoint} (arch={ckpt.get('arch')})")

    train_df, val_df, test_df = make_balanced_splits(args.data_root, args.seed)
    df = {"val": val_df, "test": test_df}[args.split]
    dataset = PA100KDataset(df, augment=False, transform=preprocess, seed=args.seed)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
    )

    _, labels, loss, crop_probs = collect_scores(loader, model, nn.CrossEntropyLoss(), device)

    # Combine the per-crop scores with the requested weights (default: equal).
    weights = np.array(args.crop_weights, dtype=np.float64)
    probs = (crop_probs * weights).sum(axis=1) / weights.sum()

    m = metrics_from_scores(probs, labels, loss, threshold=args.threshold)
    print(f"threshold={args.threshold} crop_weights={args.crop_weights}")
    print(fmt_metrics(m, args.split))
    cm = m["confusion"]
    print(f"  n={m['n']} tp={cm['tp']} fp={cm['fp']} fn={cm['fn']} tn={cm['tn']}")

    preds = (probs >= args.threshold).astype(int)
    errors_output = args.errors_output or (
        os.path.splitext(args.checkpoint)[0] + f"_errors_{args.split}.png"
    )
    # collect_scores keeps dataloader order (shuffle=False), so index i maps to df.iloc[i].
    save_error_examples(df, probs, preds, labels, crop_probs, errors_output)


if __name__ == "__main__":
    main()
