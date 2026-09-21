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
import subprocess
import copy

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
def collect_scores(loader, model, criterion, device):
    """Run the model over a loader without thresholding. Returns (probs, labels,
    loss) where probs[i] is the softmax probability of class 1 (AgeOver60)."""
    model.train(False)
    all_probs = []
    all_labels = []
    total_loss = 0.0
    total_samples = 0
    for images, labels in tqdm(loader):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        total_loss += criterion(outputs, labels).item() * labels.size(0)
        total_samples += labels.size(0)
        all_probs.append(torch.softmax(outputs, dim=1)[:, 1].cpu())
        all_labels.append(labels.cpu())
    return (
        torch.cat(all_probs).numpy(),
        torch.cat(all_labels).numpy(),
        total_loss / total_samples,
    )


def metrics_from_scores(probs, labels, loss, threshold=0.5, positive_class=1):
    """Threshold class-1 probabilities into the same metric dict evaluate() returns."""
    preds = (probs >= threshold).astype(int)
    pos = labels == positive_class
    pred_pos = preds == positive_class
    tp = int((pred_pos & pos).sum())
    fp = int((pred_pos & ~pos).sum())
    fn = int((~pred_pos & pos).sum())
    tn = int((~pred_pos & ~pos).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "loss": loss,
        "acc": (preds == labels).mean().item(),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n": len(labels),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


@torch.no_grad()
def evaluate(loader, model, criterion, device, positive_class=1):
    """Validation. Returns a dict with loss, acc, and precision/recall/f1
    for `positive_class` (default AgeOver60 == 1)."""
    model.train(False)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    tp = fp = fn = tn = 0
    for images, labels in tqdm(loader):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        preds = outputs.argmax(dim=1)

        total_loss += loss.item() * labels.size(0)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

        pos = labels == positive_class
        pred_pos = preds == positive_class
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


def get_git_commit():
    """try to find current git commit hash"""
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
        return commit
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", default="pa100k/")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument(
        "--beta1", type=float, default=0.9, help="Adam beta1 (first-moment decay)."
    )
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device",
        default=None,
        choices=[None, "cuda", "mps", "cpu"],
        help="Force a device. Default: cuda > mps > cpu, auto-detected.",
    )
    p.add_argument("--output", default="checkpoints/model.pt")
    p.add_argument(
        "--resume",
        default=None,
        help="Path to a saved checkpoint to use as starting weights.",
    )
    p.add_argument(
        "--sanity",
        action="store_true",
        help="Overfit on 1%% of the train set to verify the pipeline.",
    )
    p.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Number of epochs without improvement before stopping training",
    )
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"device={device}")

    train_df, val_df, test_df = make_balanced_splits(args.data_root, args.seed)
    print(f"splits: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    model, preprocess = build_model(args.num_classes, device)

    resume_ckpt = None
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["state_dict"])
        print(f"resuming from {args.resume} (arch={resume_ckpt.get('arch')})")

    if args.sanity:
        train_df = train_df.sample(frac=0.01, random_state=args.seed).reset_index(
            drop=True
        )
        print(f"sanity mode: overfitting on {len(train_df)} samples")

    train_loader, val_loader, test_loader = make_loaders(
        train_df,
        val_df,
        test_df,
        preprocess,
        args.batch_size,
        args.num_workers,
        args.seed,
    )

    optimizer = torch.optim.Adam(
        model.classifier.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(args.beta1, 0.999),
    )
    if resume_ckpt is not None and resume_ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(resume_ckpt["optimizer"])
        print("restored optimizer state")
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_loss = float("inf")
    best_val_metrics = None
    best_state_dict = model.state_dict()
    patience = args.patience
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            train_loader, model, optimizer, criterion, device
        )
        if args.sanity:
            print(
                f"epoch {epoch:02d} | train loss {train_loss:.4f} acc {train_acc:.4f}"
            )
            continue
        val_m = evaluate(val_loader, model, criterion, device)
        print(
            f"epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | patience {patience} "
            + fmt_metrics(val_m, "val")
        )
        if val_m["acc"] > best_val_acc:
            best_val_acc = val_m["acc"]
            best_val_metrics = val_m

        if val_m["loss"] < best_loss:
            patience = args.patience
            best_loss = val_m["loss"]
            best_state_dict = copy.deepcopy(model.state_dict())
        else:
            patience -= 1

        if patience <= 0:
            print(f"Ran out of patience on epoch {epoch}")
            break

    if args.sanity:
        return

    test_m = evaluate(test_loader, model, criterion, device)
    print(fmt_metrics(test_m, "overfit test"))

    model.load_state_dict(best_state_dict)

    test_m = evaluate(test_loader, model, criterion, device)
    print(fmt_metrics(test_m, "test"))

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "arch": "mobilenetv3",
            "hyperparams": vars(args),
            "metrics": {"best_val": best_val_metrics, "test": test_m},
            "git_commit": get_git_commit(),
        },
        args.output,
    )
    print(f"saved checkpoint -> {args.output}")


if __name__ == "__main__":
    main()
