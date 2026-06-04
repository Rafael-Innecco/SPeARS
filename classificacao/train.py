"""Train the PA-100K AgeOver60 classifier.

Run from the classificacao/ directory:
    python train.py
    python train.py --sanity                  # overfit on 1% to verify the pipeline
    python train.py --epochs 20 --lr 5e-4 --output checkpoints/run42.pt
    python train.py --device mps              # force Apple Silicon
"""

import argparse
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from data import class_weights, make_loaders, make_splits
from model import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(explicit=None):
    """CUDA > Apple Silicon MPS > CPU, unless an explicit device is requested."""
    if explicit:
        return torch.device(explicit)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(loader, model, optimizer, criterion, device):
    model.train(True)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for images, labels in tqdm(loader):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_samples += labels.size(0)
    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(loader, model, criterion, device, positive_class=1):
    """Multi-crop validation. Returns a dict with loss, acc, and precision/recall/f1
    for `positive_class` (default AgeOver60 == 1)."""
    model.train(False)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    tp = fp = fn = tn = 0
    for crops, labels in tqdm(loader):
        crops, labels = crops.to(device), labels.to(device)
        batch_size = crops.shape[0]
        # (B, 3, C, H, W) -> (B*3, C, H, W) -> (B, 3, NUM_CLASSES) -> mean over crops
        flat = crops.reshape(batch_size * 3, *crops.shape[2:])
        outputs = model(flat).reshape(batch_size, 3, -1).mean(dim=1)
        loss = criterion(outputs, labels)
        preds = outputs.argmax(dim=1)

        total_loss += loss.item() * labels.size(0)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

        pos = (labels == positive_class)
        pred_pos = (preds == positive_class)
        tp += (pred_pos & pos).sum().item()
        fp += (pred_pos & ~pos).sum().item()
        fn += (~pred_pos & pos).sum().item()
        tn += (~pred_pos & ~pos).sum().item()

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "loss": total_loss / total_samples,
        "acc": total_correct / total_samples,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n": total_samples,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def fmt_metrics(m, label):
    return (
        f"{label} loss {m['loss']:.4f} acc {m['acc']:.4f} "
        f"prec {m['precision']:.4f} rec {m['recall']:.4f} f1 {m['f1']:.4f}"
    )


@torch.no_grad()
def collect_scores(loader, model, device, positive_class=1):
    """Multi-crop inference returning (scores, labels): per-sample softmax
    probability of `positive_class` and the true labels — inputs to a PR curve."""
    model.train(False)
    all_scores = []
    all_labels = []
    for crops, labels in tqdm(loader):
        crops = crops.to(device)
        batch_size = crops.shape[0]
        flat = crops.reshape(batch_size * 3, *crops.shape[2:])
        outputs = model(flat).reshape(batch_size, 3, -1).mean(dim=1)
        probs = outputs.softmax(dim=1)[:, positive_class]
        all_scores.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_scores), np.concatenate(all_labels)


def save_pr_curve(scores, labels, path, positive_class=1):
    """Plot the precision-recall curve from positive-class scores and return the
    average precision (area under the curve, step rule)."""
    labels = (labels == positive_class).astype(int)
    order = np.argsort(-scores)
    labels = labels[order]
    tp = np.cumsum(labels)
    fp = np.cumsum(1 - labels)
    total_pos = int(labels.sum())
    precision = tp / (tp + fp)
    recall = tp / total_pos if total_pos else np.zeros_like(tp, dtype=float)
    # Anchor the curve at (recall=0, precision=1) so it starts on the axis.
    recall = np.concatenate([[0.0], recall])
    precision = np.concatenate([[1.0], precision])
    ap = float(np.sum(np.diff(recall) * precision[1:]))

    fig, ax = plt.subplots()
    ax.plot(recall, precision, marker=".")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Validation PR curve (AP={ap:.4f})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return ap


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", default="pa100k/")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None,
                   choices=[None, "cuda", "mps", "cpu"],
                   help="Force a device. Default: cuda > mps > cpu, auto-detected.")
    p.add_argument("--output", default="checkpoints/model.pt")
    p.add_argument("--sanity", action="store_true",
                   help="Overfit on 1%% of the train set to verify the pipeline.")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"device={device}")

    train_df, val_df, test_df = make_splits(args.data_root, args.seed)
    print(f"splits: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    model, preprocess = build_model(args.num_classes, device)

    if args.sanity:
        train_df = train_df.sample(frac=0.01, random_state=args.seed).reset_index(drop=True)
        print(f"sanity mode: overfitting on {len(train_df)} samples")

    train_loader, val_loader, test_loader = make_loaders(
        train_df, val_df, test_df, preprocess,
        args.batch_size, args.num_workers, args.seed,
    )

    optimizer = torch.optim.Adam(
        model.fc.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    # Weighted loss to counter AgeOver60 class imbalance (no dataset rebalancing).
    weights = class_weights(train_df, args.num_classes).to(device)
    print(f"class weights: {weights.tolist()}")
    criterion = nn.CrossEntropyLoss(weight=weights)

    # Only checkpoint after this many epochs, then overwrite whenever val loss improves.
    SAVE_AFTER_EPOCH = 10
    best_val_loss = float("inf")
    best_val_metrics = None
    best_epoch = None
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(train_loader, model, optimizer, criterion, device)
        if args.sanity:
            print(f"epoch {epoch:02d} | train loss {train_loss:.4f} acc {train_acc:.4f}")
            continue
        val_m = evaluate(val_loader, model, criterion, device)
        print(
            f"epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            + fmt_metrics(val_m, "val")
        )
        if epoch >= SAVE_AFTER_EPOCH and val_m["loss"] < best_val_loss:
            best_val_loss = val_m["loss"]
            best_val_metrics = val_m
            best_epoch = epoch
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            torch.save({
                "state_dict": model.state_dict(),
                "arch": "resnet50_fc2",
                "hyperparams": vars(args),
                "epoch": epoch,
                "metrics": {"best_val": best_val_metrics},
            }, args.output)
            print(f"  new best val loss {best_val_loss:.4f} -> saved {args.output}")

    if args.sanity:
        return

    # Evaluate and plot the PR curve for the best checkpoint (fall back to the
    # final in-memory model if training never reached SAVE_AFTER_EPOCH).
    if best_epoch is not None:
        ckpt = torch.load(args.output, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"loaded best checkpoint (epoch {best_epoch}, val loss {best_val_loss:.4f})")
    else:
        print(f"no checkpoint saved (training ran < {SAVE_AFTER_EPOCH} epochs); using final model")

    test_m = evaluate(test_loader, model, criterion, device)
    print(fmt_metrics(test_m, "test"))

    pr_path = os.path.splitext(args.output)[0] + "_pr_curve.png"
    scores, labels = collect_scores(val_loader, model, device)
    ap = save_pr_curve(scores, labels, pr_path)
    print(f"saved validation PR curve (AP={ap:.4f}) -> {pr_path}")


if __name__ == "__main__":
    main()
