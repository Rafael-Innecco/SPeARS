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

from data import make_balanced_splits, make_loaders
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


def save_loss_plot(train_losses, val_losses, path):
    epochs_range = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots()
    ax.plot(epochs_range, train_losses, marker="o", label="train")
    ax.plot(epochs_range, val_losses, marker="o", label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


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

    train_df, val_df, test_df = make_balanced_splits(args.data_root, args.seed)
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
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_val_metrics = None
    train_losses = []
    val_losses = []
    plot_path = os.path.splitext(args.output)[0] + "_losses.png"
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(train_loader, model, optimizer, criterion, device)
        if args.sanity:
            print(f"epoch {epoch:02d} | train loss {train_loss:.4f} acc {train_acc:.4f}")
            continue
        val_m = evaluate(val_loader, model, criterion, device)
        train_losses.append(train_loss)
        val_losses.append(val_m["loss"])
        print(
            f"epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            + fmt_metrics(val_m, "val")
        )
        if val_m["acc"] > best_val_acc:
            best_val_acc = val_m["acc"]
            best_val_metrics = val_m
        if epoch % 10 == 0:
            os.makedirs(os.path.dirname(plot_path) or ".", exist_ok=True)
            save_loss_plot(train_losses, val_losses, plot_path)
            print(f"saved loss plot -> {plot_path}")

    if args.sanity:
        return

    test_m = evaluate(test_loader, model, criterion, device)
    print(fmt_metrics(test_m, "test"))

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "arch": "resnet50_fc2",
        "hyperparams": vars(args),
        "metrics": {"best_val": best_val_metrics, "test": test_m},
    }, args.output)
    print(f"saved checkpoint -> {args.output}")

    if args.epochs % 10 != 0:
        save_loss_plot(train_losses, val_losses, plot_path)
        print(f"saved loss plot -> {plot_path}")


if __name__ == "__main__":
    main()
