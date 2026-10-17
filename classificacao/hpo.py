"""Hyperopt search over the FC head optimizer and RandAugment hyperparameters.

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
from train import evaluate, fmt_metrics, pick_device, set_seed, train_one_epoch, load_class


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="models.mobilenet.MobileNet")
    p.add_argument("--data-root", default="pa100k/")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--label-smoothing", type=float, default=0.0,
                   help="Label smoothing for the training loss, in [0, 1).")
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None,
                   choices=[None, "cuda", "mps", "cpu"],
                   help="Force a device. Default: cuda > mps > cpu, auto-detected.")
    p.add_argument("--max-evals", type=int, default=100)
    p.add_argument("--trials-path", default="hyperopt_trials.p")
    return p.parse_args()


def build_objective(train_df, val_df, test_df, preprocess, criterion, device, args):
    def objective(params):
        lr, beta_1, weight_decay = params["lr"], params["b1"], params["wd"]
        num_ops, magnitude = int(params["num_ops"]), int(params["magnitude"])
        print(
            f"trial: lr={lr:.5g} beta1={beta_1:.5g} wd={weight_decay:.5g} "
            f"ra_num_ops={num_ops} ra_magnitude={magnitude}"
        )

        # Re-seed everything per trial so trials differ only by hyperparameters:
        # otherwise head init, batch order and augmentations drift from trial to
        # trial and the search fits that noise. Fresh loaders also rebuild the
        # sampler from the same seed.
        set_seed(args.seed)
        train_loader, val_loader, _ = make_loaders(
            train_df, val_df, test_df, preprocess,
            args.batch_size, args.num_workers, args.seed,
            num_ops, magnitude,
        )

        # Fresh model + optimizer per trial so trials don't share FC weights.
        model = load_class(args.model)(args.num_classes)
        model.to(device)

        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr, weight_decay=weight_decay, betas=(beta_1, 0.999),
        )

        start = time.time()
        train_loss = 0.0

        # Track the best epoch by val loss, since the last epoch is often noisier.
        best_loss = float("inf")
        best_m = {"loss": float("nan"), "recall": float("nan"),
                  "fpr": float("nan"), "pauc": float("nan")}
        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(train_loader, model, optimizer, criterion, device)
            val_m = evaluate(val_loader, model, device)
            print(
                f"  epoch {epoch:02d}/{args.epochs} | "
                f"train loss {train_loss:.4f} | " + fmt_metrics(val_m, "val")
            )
            if val_m["loss"] < best_loss:
                best_loss = val_m["loss"]
                best_m = val_m

        return {
            "loss": best_loss,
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
        f"wd={vals.get('wd', float('nan')):.5g} "
        f"ra_num_ops={int(vals.get('num_ops', -1))} "
        f"ra_magnitude={int(vals.get('magnitude', -1))} | "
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

    model_cls = load_class(args.model)
    preprocess = model_cls.preprocess

    train_df, val_df, test_df = make_splits(args.data_root)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    # lr and wd span orders of magnitude, so sample them on a log scale.
    # b1 stays strictly below 1.0 (1.0 is invalid for Adam).
    space = {
        "lr": hp.loguniform("lr", np.log(1e-4), np.log(1e-2)),
        "b1": hp.uniform("b1", 0.5, 0.999),
        "wd": hp.loguniform("wd", np.log(1e-6), np.log(1e-3)),
        "num_ops": hp.quniform("num_ops", 1, 4, 1),
        "magnitude": hp.quniform("magnitude", 0, 15, 1),
    }

    if os.path.isfile(args.trials_path):
        with open(args.trials_path, "rb") as f:
            trials = pkl.load(f)
        print(f"resuming from {len(trials.trials)} prior trials")
        print(f"previous best: {best_summary(trials)}")
    else:
        trials = Trials()

    # max_evals is the total count fmin targets, so add it to any prior trials
    # to run --max-evals *new* evaluations when resuming.
    total_evals = len(trials.trials) + args.max_evals

    objective = build_objective(train_df, val_df, test_df, preprocess, criterion, device, args)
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
