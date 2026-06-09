"""Plot the precision-recall curve for a saved checkpoint on the validation split.

Run from the classificacao/ directory:
    python pr_curve.py --checkpoint checkpoints/model.pt
    python pr_curve.py --checkpoint checkpoints/model.pt --output pr.png
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.utils.data import DataLoader

from data import PA100KDataset, make_balanced_splits
from model import build_model
from train import collect_scores, pick_device, set_seed


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default="pa100k/")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, choices=[None, "cuda", "mps", "cpu"])
    p.add_argument("--output", default=None,
                   help="PNG path. Default: <checkpoint>_pr.png next to the weights.")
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

    _, val_df, _ = make_balanced_splits(args.data_root, args.seed)
    dataset = PA100KDataset(val_df, augment=False, transform=preprocess, seed=args.seed)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
    )

    probs, labels, _, _ = collect_scores(loader, model, nn.CrossEntropyLoss(), device)
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    ap = average_precision_score(labels, probs)
    print(f"average precision (val) = {ap:.4f}")

    # precision_recall_curve returns one fewer threshold than precision/recall
    # (the last point is recall=0/precision=1 with no threshold). Align and pick best F1.
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    best = f1.argmax()
    best_threshold = thresholds[best]
    print(
        f"best F1 (val) = {f1[best]:.4f} at threshold {best_threshold:.4f} "
        f"(precision {precision[best]:.4f}, recall {recall[best]:.4f})"
    )

    out = args.output or os.path.splitext(args.checkpoint)[0] + "_pr.png"
    fig, ax = plt.subplots()
    ax.plot(recall, precision, label=f"AP = {ap:.4f}")
    ax.scatter(
        recall[best], precision[best], color="red", zorder=3,
        label=f"best F1 = {f1[best]:.4f} @ thr {best_threshold:.4f}",
    )
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Precision-Recall (validation)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved PR curve -> {out}")


if __name__ == "__main__":
    main()
