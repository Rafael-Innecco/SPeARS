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

from data import PA100KDataset, make_balanced_splits
from model import build_model
from train import collect_scores, fmt_metrics, metrics_from_scores, pick_device, set_seed

from sklearn.metrics import precision_recall_curve, f1_score
import matplotlib.pyplot as plt
import numpy as np
from sklearn.utils.class_weight import compute_class_weight


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default="pa100k/")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Class-1 (AgeOver60) probability cutoff for a positive prediction.")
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

    model, preprocess = build_model(num_classes, device, dual_head=True)
    model.load_state_dict(ckpt["state_dict"])
    print(f"loaded {args.checkpoint} (arch={ckpt.get('arch')})")

    train_df, val_df, test_df = make_balanced_splits(args.data_root, args.seed)
    df = {"val": val_df, "test": test_df}[args.split]
    dataset = PA100KDataset(df, augment=False, transform=preprocess, seed=args.seed)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
    )

    age_labels = df["AgeOver60"].values
    age_class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(age_labels), y=age_labels)
    gender_labels = df["Female"].values
    gender_class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(gender_labels), y=gender_labels)

    age_weights_tensor = torch.tensor(age_class_weights).to(torch.float32).to(device)
    gender_weights_tensor = torch.tensor(gender_class_weights).to(torch.float32).to(device)
    
    criterion_1 = nn.CrossEntropyLoss(weight=age_weights_tensor)
    criterion_2 = nn.CrossEntropyLoss(weight=gender_weights_tensor)

    probs, labels, loss = collect_scores(loader, model, criterion_1, criterion_2, device)
    m = metrics_from_scores(probs, labels, loss, threshold=args.threshold)
    print(f"threshold={args.threshold}")
    print(fmt_metrics(m, args.split))
    cm = m["age_confusion"]
    print(f"  n={m['n']} tp={cm['tp']} fp={cm['fp']} fn={cm['fn']} tn={cm['tn']}")

    plot_dir = args.plot_dir

    precision, recall, thr = precision_recall_curve(labels[:,0], probs[:,0])
    # f1 = 2*recall*precision / (recall + precision)
    f1 = []
    for t in thr:
        pred = probs >= t
        f1.append(f1_score(labels[:,0], pred[:,0]))

    best_idx = np.argmax(f1)
    thr_opt = thr[best_idx]
    bm = metrics_from_scores(probs, labels, loss, threshold=thr_opt)
    print(f"age chosen threshold={thr_opt}")
    print(fmt_metrics(bm, args.split))
    cm = bm["age_confusion"]
    print(f"  n={bm['n']} tp={cm['tp']} fp={cm['fp']} fn={cm['fn']} tn={cm['tn']}")

    gender_precision, gender_recall, gender_thr = precision_recall_curve(labels[:,0], probs[:,0])
    # f1 = 2*recall*precision / (recall + precision)
    gender_f1 = []
    for t in gender_thr:
        pred = probs >= t
        gender_f1.append(f1_score(labels[:,1], pred[:,1]))

    gender_best_idx = np.argmax(gender_f1)
    gender_thr_opt = gender_thr[gender_best_idx]
    bm = metrics_from_scores(probs, labels, loss, threshold=gender_thr_opt)
    print(f"gender chosen threshold={gender_thr_opt}")
    print(fmt_metrics(bm, args.split))
    cm = bm["age_confusion"]
    print(f"  n={bm['n']} tp={cm['tp']} fp={cm['fp']} fn={cm['fn']} tn={cm['tn']}")
    

    if plot_dir is not None:
        pr_file = plot_dir + "/pr.png"
        f1_file = plot_dir + "/f1.png"
        gender_pr_file = plot_dir + "/gender_pr.png"
        gender_f1_file = plot_dir + "/gender_f1.png"

        plt.plot(recall, precision)
        plt.title("Age PR Curve")
        plt.savefig(pr_file)
        plt.close()

        plt.plot(thr, f1)
        plt.title("Age F1 Curve")
        plt.savefig(f1_file)
        plt.close()

        plt.plot(gender_recall, gender_precision)
        plt.title("Gender PR Curve")
        plt.savefig(gender_pr_file)
        plt.close()

        plt.plot(gender_thr, gender_f1)
        plt.title("Age F1 Curve")
        plt.savefig(gender_f1_file)
        plt.close()


if __name__ == "__main__":
    main()
