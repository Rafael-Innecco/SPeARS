"""Per-class ROC (recall vs FPR) for a trained detector, using SAHI by default.

Predictions are matched to ground truth one-to-one and class-agnostically, greedily
by descending score, at --iou. For an interest class C (a set of classes, so the
"any mobility aid" curve is the same code):

    TP  ground-truth box in C matched by a prediction in C
    FN  ground-truth box in C matched by a prediction outside C, or unmatched
    FP  ground-truth box outside C matched by a prediction in C, plus every
        prediction in C that matches no ground-truth box (background)
    TN  ground-truth box outside C not claimed by a prediction in C

    recall = TP / (TP + FN)        FPR = FP / (FP + TN)

An unmatched box outside C counts as TN: nothing claimed it as C. Matching by
descending score makes the assignment stable under thresholding, so one inference
pass produces the whole curve.

Examples:
    python plot_roc.py
    python plot_roc.py --iou 0.75 --source pmma
    python plot_roc.py --cache roc.npz --limit 500
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from sahi import AutoDetectionModel
from sahi.predict import get_prediction
from tabulate import tabulate
from ultralytics.utils.metrics import box_iou

from eval_sahi import (
    find_latest_weights,
    label_path,
    list_images,
    load_labels,
    load_split_dirs,
    predict,
)

MOBILITY_AIDS = ("wheelchair", "rollator", "crutch", "cane")


def infer(image, model, args):
    if not args.no_sahi:
        return predict(image, model, args)
    result = get_prediction(str(image), model)
    preds = result.object_prediction_list
    return (
        result.image.size,
        np.array([p.bbox.to_xyxy() for p in preds], np.float32).reshape(-1, 4),
        np.array([p.category.id for p in preds], int),
        np.array([p.score.value for p in preds], np.float32),
    )


def gather(images, model, args):
    rows = []
    for i, image in enumerate(images, 1):
        (w, h), boxes, classes, scores = infer(image, model, args)
        gt_cls, gt_boxes = load_labels(label_path(image), w, h)
        rows.append((gt_cls, gt_boxes, classes, boxes, scores))
        if i % 100 == 0 or i == len(images):
            print(f"  {i}/{len(images)} images", flush=True)
    return rows


def save_cache(path, rows):
    index = lambda k: np.concatenate([np.full(len(r[k]), i) for i, r in enumerate(rows)])
    stack = lambda k: np.concatenate([r[k] for r in rows])
    np.savez_compressed(path, n=len(rows), gi=index(0), gc=stack(0), gb=stack(1),
                        pi=index(4), pc=stack(2), pb=stack(3), ps=stack(4))


def load_cache(path):
    z = np.load(path)
    n = int(z["n"])
    def split(idx, *arrays):
        order = np.argsort(idx, kind="stable")
        bounds = np.cumsum(np.bincount(idx, minlength=n))[:-1]
        return [np.split(a[order], bounds) for a in arrays]
    gc, gb = split(z["gi"], z["gc"], z["gb"])
    pc, pb, ps = split(z["pi"], z["pc"], z["pb"], z["ps"])
    return list(zip(gc, gb, pc, pb, ps))


def match(gt_boxes, pred_boxes, scores, iou_threshold):
    gt_of_pred = np.full(len(scores), -1)
    if not len(gt_boxes) or not len(pred_boxes):
        return gt_of_pred
    iou = box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(pred_boxes)).numpy()
    taken = np.zeros(len(gt_boxes), bool)
    for p in np.argsort(-scores):
        free = np.flatnonzero(~taken & (iou[:, p] >= iou_threshold))
        if len(free):
            g = free[iou[free, p].argmax()]
            taken[g] = True
            gt_of_pred[p] = g
    return gt_of_pred


def assign(rows, iou_threshold):
    gt_cls, gt_hit_cls, gt_hit_score, pred_cls, pred_bg, pred_score = [], [], [], [], [], []
    for gc, gb, pc, pb, ps in rows:
        gt_of_pred = match(gb, pb, ps, iou_threshold)
        matched = gt_of_pred >= 0
        hit_cls = np.full(len(gc), -1)
        hit_score = np.full(len(gc), -np.inf, np.float32)
        hit_cls[gt_of_pred[matched]] = pc[matched]
        hit_score[gt_of_pred[matched]] = ps[matched]
        gt_cls.append(gc)
        gt_hit_cls.append(hit_cls)
        gt_hit_score.append(hit_score)
        pred_cls.append(pc)
        pred_bg.append(~matched)
        pred_score.append(ps)
    return [np.concatenate(a) for a in
            (gt_cls, gt_hit_cls, gt_hit_score, pred_cls, pred_bg, pred_score)]


def roc(assigned, group):
    gt_cls, gt_hit_cls, gt_hit_score, pred_cls, pred_bg, pred_score = assigned
    positive = np.isin(gt_cls, group)
    claimed = np.isin(gt_hit_cls, group)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())

    tp_s = np.sort(gt_hit_score[positive & claimed])
    fp_gt_s = np.sort(gt_hit_score[~positive & claimed])
    fp_bg_s = np.sort(pred_score[pred_bg & np.isin(pred_cls, group)])

    thresholds = np.unique(np.concatenate([tp_s, fp_gt_s, fp_bg_s, [0.0, 1.0]]))
    if len(thresholds) > 2000:
        thresholds = thresholds[np.linspace(0, len(thresholds) - 1, 2000).astype(int)]
    above = lambda s: len(s) - np.searchsorted(s, thresholds, "left")

    tp, fp_gt, fp_bg = above(tp_s), above(fp_gt_s), above(fp_bg_s)
    recall = tp / max(n_pos, 1)
    fpr = (fp_gt + fp_bg) / np.maximum(n_neg + fp_bg, 1)
    order = np.argsort(fpr, kind="stable")
    return fpr[order], recall[order], n_pos, n_neg


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    here = Path(__file__).resolve().parent
    ap.add_argument("--weights", default=None, help="default: newest best.pt under --runs-dir")
    ap.add_argument("--runs-dir", default=str(here.parent / "runs" / "detect"))
    ap.add_argument("--data", default=str(here / "dataset.yaml"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--source", default="all", help="restrict to one dataset (pmma, graz) or 'all'")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU for matching a prediction to a box")
    ap.add_argument("--slice", type=int, default=1280)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--device", default=None)
    ap.add_argument("--postprocess-type", default="NMS")
    ap.add_argument("--match-metric", default="IOU")
    ap.add_argument("--match-threshold", type=float, default=0.5)
    ap.add_argument("--no-standard-pred", action="store_true")
    ap.add_argument("--no-sahi", action="store_true", help="whole-frame inference instead")
    ap.add_argument("--limit", type=int, default=None, help="evaluate an evenly spaced subset")
    ap.add_argument("--cache", default=None, help="npz of raw detections; reused if it exists")
    ap.add_argument("--out", default="roc.png")
    args = ap.parse_args()

    dirs, names = load_split_dirs(args.data, args.split, args.source)
    print(dirs)

    if args.cache and Path(args.cache).exists():
        print(f"cache:   {args.cache}")
        rows = load_cache(args.cache)
    else:
        weights = Path(args.weights) if args.weights else find_latest_weights(args.runs_dir)
        images = list_images(dirs)
        if args.limit and args.limit < len(images):
            images = images[:: len(images) // args.limit][: args.limit]
        print(f"weights: {weights}")
        print(f"data:    {args.data}  split={args.split}  source={args.source}")
        print(f"         {len(images)} images  sahi={not args.no_sahi}  conf={args.conf}")
        model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=str(weights),
            confidence_threshold=args.conf,
            image_size=args.slice,
            device=args.device,
        )
        rows = gather(images, model, args)
        if args.cache:
            save_cache(args.cache, rows)
            print(f"wrote {args.cache}")

    assigned = assign(rows, args.iou)
    aid_ids = [i for i, n in names.items() if n in MOBILITY_AIDS]
    groups = [(names[i], [i]) for i in sorted(names)] + [("any mobility aid", aid_ids)]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=True)
    table = []
    for ax, (label, group) in zip(axes.ravel(), groups):
        fpr, recall, n_pos, n_neg = roc(assigned, group)
        auc = float(np.trapezoid(recall, fpr))
        reach = float(fpr.max())
        table.append([label, n_pos, n_neg, float(recall.max()), reach, auc,
                      auc / reach if reach else 0.0])
        ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="gray")
        if n_pos:
            ax.plot(fpr, recall, lw=2, color="#0a84ff")
        else:
            ax.text(0.5, 0.5, "no labels in split", ha="center", va="center", color="gray")
        ax.set_title(f"{label}   n={n_pos}\nmean recall {auc / reach:.3f} over FPR≤{reach:.2f}"
                     if n_pos else f"{label}\n", fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("FPR")
    for ax in axes[:, 0]:
        ax.set_ylabel("Recall")
    fig.suptitle(f"ROC @ IoU {args.iou}  ({args.split}, source={args.source}, "
                 f"sahi={not args.no_sahi})")
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)

    print()
    print(tabulate(table, headers=["Class", "Positives", "Negatives", "Max recall",
                                   "Max FPR", "AUC", "Mean recall"],
                   floatfmt=".3f", colalign=("left",) + ("right",) * 6))
    print(f"\nCurves stop at Max FPR: background false positives are capped by "
          f"--conf {args.conf}. AUC is over that range only, so compare classes by "
          f"Mean recall (AUC / Max FPR) instead.")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
