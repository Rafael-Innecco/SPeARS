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

from data import make_loaders, make_splits
from model import build_model
from train import evaluate, fmt_metrics, pick_device, set_seed, train_one_epoch


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", default="pa100k/")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None,
                   choices=[None, "cuda", "mps", "cpu"],
                   help="Force a device. Default: cuda > mps > cpu, auto-detected.")
    p.add_argument("--max-evals", type=int, default=100)
    p.add_argument("--trials-path", default="hyperopt_trials.p")
    return p.parse_args()


def reset_loader_rngs(loader, seed):
    """Rewind the sampler and augmentation generators of a loader.

    They live on the sampler/dataset and keep advancing across trials, so
    without this each trial would see a different batch order and different
    augmentations."""
    sampler_gen = getattr(loader.sampler, "generator", None)
    if sampler_gen is not None:
        sampler_gen.manual_seed(seed)
    dataset_rng = getattr(loader.dataset, "rng", None)
    if dataset_rng is not None:
        dataset_rng.manual_seed(seed)


def build_objective(train_loader, val_loader, criterion, device, args):
    def objective(params):
        lr, beta_1, weight_decay = params["lr"], params["b1"], params["wd"]
        print(f"trial: lr={lr:.5g} beta1={beta_1:.5g} wd={weight_decay:.5g}")

        # Re-seed everything per trial so trials differ only by hyperparameters:
        # otherwise head init, batch order and augmentations drift from trial to
        # trial and the search fits that noise.
        set_seed(args.seed)
        reset_loader_rngs(train_loader, args.seed)

        # Fresh model + optimizer per trial so trials don't share FC weights.
        model, _ = build_model(args.num_classes, device)
        optimizer = torch.optim.Adam(
            model.classifier.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(beta_1, 0.999),
        )

        start = time.time()
        train_loss = 0.0
        # Track the best epoch by val partial AUC, since the last epoch is often noisier.
        best_pauc = float("-inf")
        best_m = {"loss": float("nan"), "recall": float("nan"),
                  "fpr": float("nan"), "pauc": float("nan")}
        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(train_loader, model, optimizer, criterion, device)
            val_m = evaluate(val_loader, model, criterion, device)
            print(
                f"  epoch {epoch:02d}/{args.epochs} | "
                f"train loss {train_loss:.4f} | " + fmt_metrics(val_m, "val")
            )
            if val_m["pauc"] > best_pauc:
                best_pauc = val_m["pauc"]
                best_m = val_m

        # fmin minimizes, so we minimize the negative partial AUC to maximize it.
        return {
            "loss": -best_pauc,
            "status": STATUS_OK,
            "eval_time": time.time() - start,
            "info": {
                "train_loss": train_loss,
                "val_loss": best_m["loss"],
                "val_recall": best_m["recall"],
                "val_fpr": best_m["fpr"],
                "val_pauc": best_m["pauc"],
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
        f"rec {info.get('val_recall', float('nan')):.4f} "
        f"fpr {info.get('val_fpr', float('nan')):.4f} "
        f"pauc {info.get('val_pauc', float('nan')):.4f}"
    )


def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"device={device}")

    train_df, val_df, test_df = make_splits(args.data_root)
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
        # fmin ignores the global numpy seed and builds a fresh default_rng() per
        # call, so pass one explicitly to make the search reproducible. It has to
        # vary per call: with a constant seed, every one-eval call would redraw
        # the same point while TPE is still in its random startup phase.
        best = fmin(
            objective, space=space, algo=tpe.suggest,
            trials=trials, max_evals=len(trials.trials) + 1,
            rstate=np.random.default_rng(args.seed + len(trials.trials)),
            show_progressbar=False,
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
