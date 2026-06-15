"""Hyperopt search over (lr, beta1, weight_decay) for the FC head.

Run from the classificacao/ directory:
    python hpo.py --max-evals 10
    python hpo.py --device mps          # force Apple Silicon
"""

import argparse
import os
import pickle as pkl
import time

import torch
import torch.nn as nn
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe

from data import make_balanced_splits, make_loaders
from model import build_model
from mobilevit import build_mobilevit
from train import evaluate, pick_device, set_seed, train_one_epoch


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", default="pa100k/")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None,
                   choices=[None, "cuda", "mps", "cpu"],
                   help="Force a device. Default: cuda > mps > cpu, auto-detected.")
    p.add_argument("--max-evals", type=int, default=2)
    p.add_argument("--trials-path", default="hyperopt_trials.p")
    return p.parse_args()


def build_objective(train_loader, val_loader, criterion, device, args):
    def objective(params):
        lr, beta_1, weight_decay, hidden_act, kernel_size, classifier_dropout, layer_norm_eps = params
        print(f"trial: lr={lr:.5g} beta1={beta_1:.5g} wd={weight_decay:.5g}")

        # Fresh model + optimizer per trial so trials don't share FC weights.
        model, _ = build_mobilevit(args.num_classes, device, hidden_act=hidden_act, kernel_size=kernel_size, classifier_dropout_prob=classifier_dropout, layer_norm_eps=layer_norm_eps)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay, betas=(beta_1, 0.999),
        )

        start = time.time()
        train_loss = train_acc = 0.0
        val_m = {"loss": float("nan"), "acc": float("nan"),
                 "precision": float("nan"), "recall": float("nan"), "f1": float("nan")}
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_one_epoch(train_loader, model, optimizer, criterion, device)
            val_m = evaluate(val_loader, model, criterion, device)
            print(
                f"  epoch {epoch:02d}/{args.epochs} | "
                f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
                f"val loss {val_m['loss']:.4f} acc {val_m['acc']:.4f} "
                f"prec {val_m['precision']:.4f} rec {val_m['recall']:.4f}"
            )

        return {
            "loss": val_m["loss"],
            "status": STATUS_OK,
            "eval_time": time.time() - start,
            "info": {
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_m["loss"],
                "val_acc": val_m["acc"],
                "val_precision": val_m["precision"],
                "val_recall": val_m["recall"],
                "val_f1": val_m["f1"],
            },
        }

    return objective


def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"device={device}")

    train_df, val_df, test_df = make_balanced_splits(args.data_root, args.seed)
    _, preprocess = build_model(args.num_classes, device)
    train_loader, val_loader, _ = make_loaders(
        train_df, val_df, test_df, preprocess,
        args.batch_size, args.num_workers, args.seed,
    )
    criterion = nn.CrossEntropyLoss()

    space = (
        hp.uniform("lr", 1e-4, 1e-2),
        hp.uniform("b1", 0.5, 1.0),
        hp.uniform("wd", 0.0, 1e-3),
        hp.choice("hidden_act", options=["swish", "gelu", "relu", "silu"]),
        hp.choice("kernel_size", options=[3, 5, 7]),
        hp.uniform("cls_dropout", 0.0, 0.5),
        hp.uniform("ln_eps", 1e-7, 1e-3)
    )

    if os.path.isfile(args.trials_path):
        with open(args.trials_path, "rb") as f:
            trials = pkl.load(f)
        print(f"resuming from {len(trials.trials)} prior trials")
    else:
        trials = Trials()

    objective = build_objective(train_loader, val_loader, criterion, device, args)
    best = fmin(
        objective, space=space, algo=tpe.suggest,
        trials=trials, max_evals=args.max_evals,
    )

    with open(args.trials_path, "wb") as f:
        pkl.dump(trials, f)
    print(f"best: {best}")


if __name__ == "__main__":
    main()
