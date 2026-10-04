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

from matplotlib.figure import Figure
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm

from data import make_loaders, make_splits, stratified_sample

import importlib

MAX_FPR = 0.10
SANITY_FRAC = 0.01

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
    total_samples = 0
    for images, labels in tqdm(loader, 'train'):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)
    return total_loss / total_samples


def class_balanced_loss(logits, labels):
    counts = torch.bincount(labels, minlength=logits.size(1)).clamp(min=1)
    return nn.functional.cross_entropy(logits, labels, weight=1.0 / counts.float()).item()


@torch.no_grad()
def collect_scores(loader, model, device):
    """Run the model over a loader without thresholding. Returns (probs, labels,
    loss) where probs[i] is the softmax probability of class 1 (AgeOver60) and
    loss is the mean of the per-class mean cross-entropies."""
    model.train(False)
    all_logits = []
    all_labels = []
    for images, labels in tqdm(loader, 'eval'):
        all_logits.append(model(images.to(device)).cpu())
        all_labels.append(labels)
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    return (
        torch.softmax(logits, dim=1)[:, 1].numpy(),
        labels.numpy(),
        class_balanced_loss(logits, labels),
    )


def partial_auc(probs, labels, max_fpr=MAX_FPR):
    """McClish-normalized AUC restricted to FPR in [0, max_fpr]: 0.5 is chance,
    1.0 is perfect over that region."""
    return roc_auc_score(labels, probs, max_fpr=max_fpr)


def best_threshold(probs, labels, max_fpr=MAX_FPR):
    """The highest-recall threshold whose FPR still fits within max_fpr."""
    fpr, tpr, thr = roc_curve(labels, probs)
    feasible = fpr <= max_fpr
    return thr[feasible][np.argmax(tpr[feasible])]


def metrics_from_scores(probs, labels, loss, threshold=0.5, positive_class=1):
    """Threshold class-1 probabilities into the same metric dict evaluate() returns."""
    preds = (probs >= threshold).astype(int)
    pos = labels == positive_class
    pred_pos = preds == positive_class
    tp = int((pred_pos & pos).sum())
    fp = int((pred_pos & ~pos).sum())
    fn = int((~pred_pos & pos).sum())
    tn = int((~pred_pos & ~pos).sum())

    return {
        "loss": loss,
        "threshold": threshold,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "pauc": partial_auc(probs, pos),
        "n": len(labels),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def evaluate(loader, model, device, threshold=None, positive_class=1):
    """Validation. Returns a dict with loss, recall, FPR and partial AUC for
    `positive_class` (default AgeOver60 == 1). A threshold of None scores at the
    best threshold for these scores rather than a fixed cutoff."""
    probs, labels, loss = collect_scores(loader, model, device)
    if threshold is None:
        threshold = best_threshold(probs, labels == positive_class)
    return metrics_from_scores(probs, labels, loss, threshold, positive_class)


def fmt_metrics(m, label):
    return (
        f"{label} loss {m['loss']:.4f} thr {m['threshold']:.4f} rec {m['recall']:.4f} "
        f"fpr {m['fpr']:.4f} pauc{int(MAX_FPR * 100)} {m['pauc']:.4f}"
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


def save_checkpoint(path: str, hyperparams, model, optimizer, val_metrics):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "hyperparams": vars(hyperparams),
        "val_metrics": val_metrics,
        "git_commit": get_git_commit(),
    }, path)


def save_loss_plot(path, train_losses, val_losses):
    epochs = range(1, len(train_losses) + 1)
    fig = Figure()
    ax = fig.subplots()
    ax.plot(epochs, train_losses, marker="o", label="train")
    ax.plot(epochs, val_losses, marker="o", label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(path, bbox_inches="tight")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="models.mobilenet.MobileNet")
    p.add_argument("--data-root", default="pa100k/")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument(
        "--beta1", type=float, default=0.9, help="Adam beta1 (first-moment decay)."
    )
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant",
                   help="cosine anneals the lr to zero over --epochs.")
    p.add_argument("--label-smoothing", type=float, default=0.0,
                   help="Label smoothing for the training loss, in [0, 1).")
    p.add_argument("--ra-num-ops", type=int, default=2,
                   help="RandAugment: number of ops applied per image.")
    p.add_argument("--ra-magnitude", type=int, default=9,
                   help="RandAugment: op magnitude, in [0, 30].")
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


# for loading the model path
def load_class(path: str):
    module_path, _, attr_name = path.rpartition(".")
    module = importlib.import_module(module_path)
    return getattr(module, attr_name)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"device={device}")

    train_df, val_df, test_df = make_splits(args.data_root)
    print(f"splits: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    model = load_class(args.model)()
    model.to(device)

    resume_ckpt = None
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["state_dict"])
        print(f"resuming from {args.resume} (arch={resume_ckpt.get('arch')})")

    if args.sanity:
        # sanity check: run everything on only 1% of the dataset
        train_df = stratified_sample(train_df, SANITY_FRAC, args.seed)
        val_df = stratified_sample(val_df, SANITY_FRAC, args.seed)
        test_df = stratified_sample(test_df, SANITY_FRAC, args.seed)
        print(f"sanity mode: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test")

    train_loader, val_loader, test_loader = make_loaders(
        train_df, val_df, test_df, model.preprocess,
        args.batch_size, args.num_workers, args.seed,
        args.ra_num_ops, args.ra_magnitude,
    )

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
        betas=(args.beta1, 0.999),
    )
    if resume_ckpt is not None and resume_ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(resume_ckpt["optimizer"])
        print("restored optimizer state")
    scheduler = None
    if args.lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best_loss = float("+inf")
    best_val_metrics = None
    best_state_dict = model.state_dict()
    patience = args.patience
    loss_plot_path = os.path.splitext(args.output)[0] + "_loss.png"
    train_losses = []
    val_losses = []
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(train_loader, model, optimizer, criterion, device)
        if scheduler is not None:
            scheduler.step()

        val_m = evaluate(val_loader, model, device)

        print(
            f"epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} | patience {patience} "
            + fmt_metrics(val_m, "val")
        )

        # save loss plot
        train_losses.append(train_loss)
        val_losses.append(val_m["loss"])
        os.makedirs(os.path.dirname(loss_plot_path) or ".", exist_ok=True)
        save_loss_plot(loss_plot_path, train_losses, val_losses)

        # early stop
        if val_m["loss"] < best_loss:
            patience = args.patience
            best_loss = val_m["loss"]
            best_val_metrics = val_m
            best_state_dict = copy.deepcopy(model.state_dict())
            save_checkpoint(args.output, args, model, optimizer, best_val_metrics)
        else:
            patience -= 1

        if patience <= 0:
            print(f"Ran out of patience on epoch {epoch}")
            break

    model.load_state_dict(best_state_dict)

    test_m = evaluate(test_loader, model, device, threshold=best_val_metrics["threshold"])
    print(fmt_metrics(test_m, "test using epoch with best val loss"))

    save_checkpoint(args.output, args, model, optimizer, best_val_metrics)
    print(f"saved checkpoint -> {args.output}")


if __name__ == "__main__":
    main()
