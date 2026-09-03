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

from sklearn.utils.class_weight import compute_class_weight

from data import make_splits, make_loaders, sanity_subset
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


def f1_from_counts(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def train_one_epoch(loader, model, optimizer, criterion_1, criterion_2, device, positive_class=1):
    model.train(True)
    total_loss = 0.0
    total_samples = 0
    age_tp = age_fp = age_fn = 0
    gender_tp = gender_fp = gender_fn = 0
    for images, labels in tqdm(loader):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = 0.7*criterion_1(outputs[:,0,:], labels[:,0]) + 0.3*criterion_2(outputs[:,1,:], labels[:,1])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)

        age_pos = labels[:,0] == positive_class
        age_pred_pos = outputs[:,0,:].argmax(dim=1) == positive_class
        age_tp += (age_pred_pos & age_pos).sum().item()
        age_fp += (age_pred_pos & ~age_pos).sum().item()
        age_fn += (~age_pred_pos & age_pos).sum().item()

        gender_pos = labels[:,1] == positive_class
        gender_pred_pos = outputs[:,1,:].argmax(dim=1) == positive_class
        gender_tp += (gender_pred_pos & gender_pos).sum().item()
        gender_fp += (gender_pred_pos & ~gender_pos).sum().item()
        gender_fn += (~gender_pred_pos & gender_pos).sum().item()

    f1 = val_score({
        "age_f1": f1_from_counts(age_tp, age_fp, age_fn),
        "gender_f1": f1_from_counts(gender_tp, gender_fp, gender_fn),
    })
    return total_loss / total_samples, f1


@torch.no_grad()
def collect_scores(loader, model, criterion_1, criterion_2, device):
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
        total_loss += (0.7*criterion_1(outputs[:,0,:], labels[:,0]).item() + 0.3*criterion_2(outputs[:,1,:], labels[:,1]).item()) * labels.size(0)
        total_samples += labels.size(0)
        # dim=2 is the class axis; outputs is (batch, head, class).
        all_probs.append(torch.softmax(outputs, dim=2)[:,:,1].cpu())
        all_labels.append(labels.cpu())
    probs_tensor = torch.cat(all_probs)
    labels_tensor = torch.cat(all_labels)
    return (
        probs_tensor.numpy(),
        labels_tensor.numpy(),
        total_loss / total_samples,
    )


def metrics_from_scores(probs, labels, loss, threshold=0.5, positive_class=1):
    """Threshold class-1 probabilities into the same metric dict evaluate() returns."""

    age_probs = probs[:,0]
    age_labels = labels[:,0]
    gender_probs = probs[:,1]
    gender_labels = labels[:,1]

    age_preds = (age_probs >= threshold).astype(int)
    age_pos = age_labels == positive_class
    age_pred_pos = age_preds == positive_class
    age_tp = int((age_pred_pos & age_pos).sum())
    age_fp = int((age_pred_pos & ~age_pos).sum())
    age_fn = int((~age_pred_pos & age_pos).sum())
    age_tn = int((~age_pred_pos & ~age_pos).sum())

    age_precision = age_tp / (age_tp + age_fp) if (age_tp + age_fp) else 0.0
    age_recall = age_tp / (age_tp + age_fn) if (age_tp + age_fn) else 0.0
    age_f1 = 2 * age_precision * age_recall / (age_precision + age_recall) if (age_precision + age_recall) else 0.0

    gender_preds = (gender_probs >= threshold).astype(int)
    gender_pos = gender_labels == positive_class
    gender_pred_pos = gender_preds == positive_class
    gender_tp = int((gender_pred_pos & gender_pos).sum())
    gender_fp = int((gender_pred_pos & ~gender_pos).sum())
    gender_fn = int((~gender_pred_pos & gender_pos).sum())
    gender_tn = int((~gender_pred_pos & ~gender_pos).sum())

    gender_precision = gender_tp / (gender_tp + gender_fp) if (gender_tp + gender_fp) else 0.0
    gender_recall = gender_tp / (gender_tp + gender_fn) if (gender_tp + gender_fn) else 0.0
    gender_f1 = 2 * gender_precision * gender_recall / (gender_precision + gender_recall) if (gender_precision + gender_recall) else 0.0

    total_samples = len(labels)
    age_total_correct = (age_preds == age_labels).sum().item()
    gender_total_correct = (gender_preds == gender_labels).sum().item()

    return {
            "loss": loss,
            "acc": (age_total_correct + gender_total_correct) / (2*total_samples),
            "age_acc": age_total_correct / total_samples,
            "gender_acc": gender_total_correct / total_samples,
            "age_precision": age_precision,
            "age_recall": age_recall,
            "age_f1": age_f1,
            "gender_precision": gender_precision,
            "gender_recall": gender_recall,
            "gender_f1": gender_f1,
            "n": total_samples,
            "age_confusion": {"tp": age_tp, "fp": age_fp, "fn": age_fn, "tn": age_tn},
            "gender_confusion": {"tp": gender_tp, "fp": gender_fp, "fn": gender_fn, "tn": gender_tn},
        }


@torch.no_grad()
def evaluate(loader, model, criterion_1, criterion_2, device, positive_class=1):
    """Validation. Returns a dict with loss, acc, and precision/recall/f1
    for `positive_class` (default AgeOver60 == 1)."""
    model.train(False)
    total_loss = 0.0
    age_total_correct = 0
    gender_total_correct = 0
    total_samples = 0
    age_tp = age_fp = age_fn = age_tn = 0
    gender_tp = gender_fp = gender_fn = gender_tn = 0
    for images, full_labels in tqdm(loader):
        images, full_labels = images.to(device), full_labels.to(device)
        combined_outputs = model(images)
        age_outputs = combined_outputs[:,0,:]
        age_labels = full_labels[:,0]
        gender_outputs = combined_outputs[:,1,:]
        gender_labels = full_labels[:,1]
        
        loss = 0.7*criterion_1(age_outputs, age_labels) + 0.3*criterion_2(gender_outputs, gender_labels)
        age_preds = age_outputs.argmax(dim=1)
        gender_preds = gender_outputs.argmax(dim=1)

        total_loss += loss.item() * age_labels.size(0)
        total_samples += age_labels.size(0)

        age_total_correct += (age_preds == age_labels).sum().item()
        age_pos = (age_labels == positive_class)
        age_pred_pos = (age_preds == positive_class)
        age_tp += (age_pred_pos & age_pos).sum().item()
        age_fp += (age_pred_pos & ~age_pos).sum().item()
        age_fn += (~age_pred_pos & age_pos).sum().item()
        age_tn += (~age_pred_pos & ~age_pos).sum().item()

        gender_total_correct += (gender_preds == gender_labels).sum().item()
        gender_pos = (gender_labels == positive_class)
        gender_pred_pos = (gender_preds == positive_class)
        gender_tp += (gender_pred_pos & gender_pos).sum().item()
        gender_fp += (gender_pred_pos & ~gender_pos).sum().item()
        gender_fn += (~gender_pred_pos & gender_pos).sum().item()
        gender_tn += (~gender_pred_pos & ~gender_pos).sum().item()

    age_precision = age_tp / (age_tp + age_fp) if (age_tp + age_fp) else 0.0
    age_recall = age_tp / (age_tp + age_fn) if (age_tp + age_fn) else 0.0
    age_f1 = 2 * age_precision * age_recall / (age_precision + age_recall) if (age_precision + age_recall) else 0.0

    gender_precision = gender_tp / (gender_tp + gender_fp) if (gender_tp + gender_fp) else 0.0
    gender_recall = gender_tp / (gender_tp + gender_fn) if (gender_tp + gender_fn) else 0.0
    gender_f1 = 2 * gender_precision * gender_recall / (gender_precision + gender_recall) if (gender_precision + gender_recall) else 0.0

    return {
        "loss": total_loss / total_samples,
        "acc": (age_total_correct + gender_total_correct) / (2*total_samples),
        "age_acc": age_total_correct / total_samples,
        "gender_acc": gender_total_correct / total_samples,
        "age_precision": age_precision,
        "age_recall": age_recall,
        "age_f1": age_f1,
        "gender_precision": gender_precision,
        "gender_recall": gender_recall,
        "gender_f1": gender_f1,
        "n": total_samples,
        "age_confusion": {"tp": age_tp, "fp": age_fp, "fn": age_fn, "tn": age_tn},
        "gender_confusion": {"tp": gender_tp, "fp": gender_fp, "fn": gender_fn, "tn": gender_tn},
    }


def run_sanity(train_df, preprocess, model, optimizer, criterion_1, criterion_2, device, args):
    train_df = sanity_subset(train_df, args.seed)
    n_pos = int(train_df["AgeOver60"].sum())
    print(f"sanity mode: overfitting on {len(train_df)} samples ({n_pos} AgeOver60 positive)")
    train_loader, _, _ = make_loaders(
        train_df, train_df, train_df, preprocess,
        args.batch_size, args.num_workers, args.seed, balance_age=False,
    )
    for epoch in range(1, args.epochs + 1):
        train_loss, train_f1 = train_one_epoch(
            train_loader, model, optimizer, criterion_1, criterion_2, device
        )
        print(f"epoch {epoch:02d} | train loss {train_loss:.4f} f1 {train_f1:.4f}")


def val_score(m):
    return 0.7 * m["age_f1"] + 0.3 * m["gender_f1"]


def fmt_metrics(m, label):
    return (
        f"{label} loss {m['loss']:.4f} acc {m['acc']:.4f} "
        f"| age prec {m['age_precision']:.4f} rec {m['age_recall']:.4f} f1 {m['age_f1']:.4f}"
        f"| gender prec {m['gender_precision']:.4f} rec {m['gender_recall']:.4f} f1 {m['gender_f1']:.4f}"
    )


def get_git_commit():
    """ try to find current git commit hash """
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return commit
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", default="pa100k/")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--beta1", type=float, default=0.9,
                   help="Adam beta1 (first-moment decay).")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None,
                   choices=[None, "cuda", "mps", "cpu"],
                   help="Force a device. Default: cuda > mps > cpu, auto-detected.")
    p.add_argument("--output", default="checkpoints/model.pt")
    p.add_argument("--resume", default=None,
                   help="Path to a saved checkpoint to use as starting weights.")
    p.add_argument("--sanity", action="store_true",
                   help="Overfit on 1%% of the train set to verify the pipeline.")
    p.add_argument("--patience", type=int, default=10, help="Number of epochs without improvement before stopping training")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"device={device}")

    train_df, val_df, test_df = make_splits(args.data_root, args.seed)
    print(f"splits: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    model, preprocess = build_model(args.num_classes, device, dual_head=True)

    resume_ckpt = None
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["state_dict"])
        print(f"resuming from {args.resume} (arch={resume_ckpt.get('arch')})")

    optimizer = torch.optim.Adam(
        model.classifier.parameters(), lr=args.lr, weight_decay=args.weight_decay,
        betas=(args.beta1, 0.999),
    )
    if resume_ckpt is not None and resume_ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(resume_ckpt["optimizer"])
        print("restored optimizer state")

    gender_labels = train_df["Female"].values
    gender_class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(gender_labels), y=gender_labels)
    gender_weights_tensor = torch.tensor(gender_class_weights).to(torch.float32).to(device)

    # age imbalance is dealth with by using the WeightedRandomSampler
    criterion_1 = nn.CrossEntropyLoss()
    criterion_2 = nn.CrossEntropyLoss(weight=gender_weights_tensor)

    if args.sanity:
        run_sanity(train_df, preprocess, model, optimizer, criterion_1, criterion_2, device, args)
        return

    train_loader, val_loader, test_loader = make_loaders(
        train_df, val_df, test_df, preprocess,
        args.batch_size, args.num_workers, args.seed,
    )

    best_score = float("-inf")
    best_val_metrics = None
    best_state_dict = copy.deepcopy(model.state_dict())
    patience = args.patience
    for epoch in range(1, args.epochs + 1):
        train_loss, train_f1 = train_one_epoch(train_loader, model, optimizer, criterion_1, criterion_2, device)
        val_m = evaluate(val_loader, model, criterion_1, criterion_2, device)
        score = val_score(val_m)
        print(
            f"epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} f1 {train_f1:.4f} | "
            f"score {score:.4f} | patience {patience} "
            + fmt_metrics(val_m, "val")
        )
        if score > best_score:
            patience = args.patience
            best_score = score
            best_val_metrics = val_m
            best_state_dict = copy.deepcopy(model.state_dict())
        else:
            patience -= 1

        if patience <= 0:
            print(f"Ran out of patience on epoch {epoch}")
            break

    test_m = evaluate(test_loader, model, criterion_1, criterion_2, device)
    print(fmt_metrics(test_m, "overfit test"))

    model.load_state_dict(best_state_dict)

    test_m = evaluate(test_loader, model, criterion_1, criterion_2, device)
    print(fmt_metrics(test_m, "test"))

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "arch": "mobilenetv3-dual",
        "hyperparams": vars(args),
        "metrics": {"best_val": best_val_metrics, "test": test_m},
        "git_commit": get_git_commit(),
    }, args.output)
    print(f"saved checkpoint -> {args.output}")


if __name__ == "__main__":
    main()
