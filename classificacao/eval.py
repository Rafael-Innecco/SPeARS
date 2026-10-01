"""Evaluate a saved checkpoint on the val or test split.

Run from the classificacao/ directory:
    python eval.py --checkpoint checkpoints/model.pt
    python eval.py --checkpoint checkpoints/model.pt --split val
    python eval.py --checkpoint checkpoints/model.pt --device mps
"""

import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import PA100KDataset, make_splits
from train import MAX_FPR, collect_scores, fmt_metrics, metrics_from_scores, pick_device, set_seed, load_class

from sklearn.metrics import precision_recall_curve, roc_curve
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=None,
                   help="Model class path. Default: the one stored in the checkpoint.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default="pa100k/")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--threshold", type=float, default=None,
                   help="Class-1 (AgeOver60) probability cutoff for a positive prediction. "
                        "Default: the val-tuned threshold stored in the checkpoint.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, choices=[None, "cuda", "mps", "cpu"])
    p.add_argument("--plot_dir", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"device={device}")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_hp = ckpt.get("hyperparams") or {}
    num_classes = saved_hp.get("num_classes", args.num_classes)

    model_path = args.model or saved_hp.get("model", "models.mobilenet.MobileNet")

    model = load_class(model_path)(num_classes=num_classes)
    model.to(device)

    model.load_state_dict(ckpt["state_dict"])
    print(f"loaded {args.checkpoint} (model={model_path})")

    _, val_df, test_df = make_splits(args.data_root)
    df = {"val": val_df, "test": test_df}[args.split]
    dataset = PA100KDataset(df, augment=False, transform=model.preprocess)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
    )

    threshold = args.threshold
    if threshold is None:
        threshold = ckpt["val_metrics"]["threshold"]

    probs, labels, loss = collect_scores(loader, model, nn.CrossEntropyLoss(), device)
    m = metrics_from_scores(probs, labels, loss, threshold=threshold)
    print(fmt_metrics(m, args.split))
    cm = m["confusion"]
    print(f"  n={m['n']} tp={cm['tp']} fp={cm['fp']} fn={cm['fn']} tn={cm['tn']}")

    plot_dir = args.plot_dir

    precision, recall, _ = precision_recall_curve(labels, probs)
    fpr, tpr, _ = roc_curve(labels, probs)

    if plot_dir is not None:
        plt.plot(recall, precision)
        plt.savefig(plot_dir + "/pr.png")
        plt.close()

        plt.plot(fpr, tpr)
        plt.axvline(MAX_FPR, linestyle="--", color="gray")
        plt.savefig(plot_dir + "/roc.png")
        plt.close()


if __name__ == "__main__":
    main()
