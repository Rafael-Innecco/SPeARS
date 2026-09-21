"""Hyperopt search over (lr, beta1, weight_decay) for the FC head.

Run from the classificacao/ directory:
    python hpo.py --max-evals 10
    python hpo.py --device mps          # force Apple Silicon
"""

import argparse
import os
import pickle as pkl
import time

import numpy as np
import torch
import torch.nn as nn
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe

from data import make_balanced_splits, make_loaders
from model import build_model
from train import evaluate, pick_device, set_seed, train_one_epoch


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", default="pa100k/")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device",
        default=None,
        choices=[None, "cuda", "mps", "cpu"],
        help="Force a device. Default: cuda > mps > cpu, auto-detected.",
    )
    p.add_argument("--max-evals", type=int, default=2)
    p.add_argument("--trials-path", default="hyperopt_trials.p")
    return p.parse_args()


def build_objective(train_loader, val_loader, criterion, device, args):
    def objective(params):
        lr, beta_1, weight_decay = params["lr"], params["b1"], params["wd"]
        print(f"trial: lr={lr:.5g} beta1={beta_1:.5g} wd={weight_decay:.5g}")

        # Fresh model + optimizer per trial so trials don't share FC weights.
        model, _ = build_model(args.num_classes, device)
        optimizer = torch.optim.Adam(
            model.classifier.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(beta_1, 0.999),
        )

        start = time.time()
        train_loss = train_acc = 0.0
        # Track the best epoch by val F1, since the last epoch is often noisier.
        best_f1 = float("-inf")
        best_m = {
            "loss": float("nan"),
            "acc": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
        }
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_one_epoch(
                train_loader, model, optimizer, criterion, device
            )
            val_m = evaluate(val_loader, model, criterion, device)
            print(
                f"  epoch {epoch:02d}/{args.epochs} | "
                f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
                f"val loss {val_m['loss']:.4f} acc {val_m['acc']:.4f} "
                f"prec {val_m['precision']:.4f} rec {val_m['recall']:.4f} f1 {val_m['f1']:.4f}"
            )
            if val_m["f1"] > best_f1:
                best_f1 = val_m["f1"]
                best_m = val_m

        # fmin minimizes, so we minimize the negative F1 to maximize F1.
        return {
            "loss": -best_f1,
            "status": STATUS_OK,
            "eval_time": time.time() - start,
            "info": {
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": best_m["loss"],
                "val_acc": best_m["acc"],
                "val_precision": best_m["precision"],
                "val_recall": best_m["recall"],
                "val_f1": best_m["f1"],
            },
        }

    return objective


def best_summary(trials):
    """One-line summary of the lowest-loss trial seen so far."""
    if not trials.trials:
        return "best so far: no completed trials yet"
    bt = trials.best_trial
    info = bt["result"].get("info", {})
    vals = {k: v[0] for k, v in bt["misc"]["vals"].items() if v}
    return (
        f"best so far (trial {trials.trials.index(bt) + 1}/{len(trials.trials)}): "
        f"lr={vals.get('lr', float('nan')):.5g} "
        f"b1={vals.get('b1', float('nan')):.5g} "
        f"wd={vals.get('wd', float('nan')):.5g} | "
        f"val loss {info.get('val_loss', float('nan')):.4f} "
        f"acc {info.get('val_acc', float('nan')):.4f} "
        f"prec {info.get('val_precision', float('nan')):.4f} "
        f"rec {info.get('val_recall', float('nan')):.4f} "
        f"f1 {info.get('val_f1', float('nan')):.4f}"
    )


def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"device={device}")

    train_df, val_df, test_df = make_balanced_splits(args.data_root, args.seed)
    _, preprocess = build_model(args.num_classes, device)
    train_loader, val_loader, _ = make_loaders(
        train_df,
        val_df,
        test_df,
        preprocess,
        args.batch_size,
        args.num_workers,
        args.seed,
    )
    criterion = nn.CrossEntropyLoss()

    # lr and wd span orders of magnitude, so sample them on a log scale.
    # b1 stays strictly below 1.0 (1.0 is invalid for Adam).
    space = {
        "lr": hp.loguniform("lr", np.log(1e-4), np.log(1e-2)),
        "b1": hp.uniform("b1", 0.5, 0.999),
        "wd": hp.loguniform("wd", np.log(1e-6), np.log(1e-3)),
    }

    if os.path.isfile(args.trials_path):
        with open(args.trials_path, "rb") as f:
            trials = pkl.load(f)
        print(f"resuming from {len(trials.trials)} prior trials")
    else:
        trials = Trials()

    # max_evals is the total count fmin targets, so add it to any prior trials
    # to run --max-evals *new* evaluations when resuming.
    total_evals = len(trials.trials) + args.max_evals

    objective = build_objective(train_loader, val_loader, criterion, device, args)
    # Run one eval at a time so we can checkpoint trials and report progress
    # after every trial, rather than only when the whole run finishes.
    best = None
    while len(trials.trials) < total_evals:
        best = fmin(
            objective,
            space=space,
            algo=tpe.suggest,
            trials=trials,
            max_evals=len(trials.trials) + 1,
        )
        with open(args.trials_path, "wb") as f:
            pkl.dump(trials, f)
        print(
            f"saved {len(trials.trials)} trials -> {args.trials_path} | {best_summary(trials)}"
        )

    print(f"done. best params: {best}")
    print(best_summary(trials))


if __name__ == "__main__":
    main()
