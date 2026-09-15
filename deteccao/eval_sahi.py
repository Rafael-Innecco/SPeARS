"""Per-class mAP for a trained detector, using SAHI sliced inference.

Slices each full-resolution image, runs the detector on every slice, merges the
detections back into full-frame coordinates, and scores them against the YOLO
labels with the same metric code Ultralytics uses, so the numbers line up with
`model.val()` on whole frames.

Examples:
    python eval_sahi.py
    python eval_sahi.py --source pmma --split test
    python eval_sahi.py --weights ../runs/detect/train-25/weights/best.pt --limit 200
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

import numpy as np
import torch
import yaml
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from tabulate import SEPARATING_LINE, tabulate
from ultralytics.utils.metrics import ap_per_class, box_iou

IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

HEADERS = ["Class", "Images", "Instances", "Box-P", "Box-R", "Box-F1",
           "AP50", "AP75", "mAP50-95"]


def find_latest_weights(runs_dir):
    weights = sorted(Path(runs_dir).glob("*/weights/best.pt"), key=os.path.getmtime)
    if not weights:
        raise SystemExit(f"no */weights/best.pt under {runs_dir}")
    return weights[-1]


def load_split_dirs(data_yaml, split, source):
    doc = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(data_yaml).resolve().parent
    entries = doc[split]
    if isinstance(entries, str):
        entries = [entries]
    dirs = [
        root / e
        for e in entries
        if source == "all" or Path(e).parts[0].lower() == source.lower()
    ]
    if not dirs:
        sources = sorted({Path(e).parts[0].lower() for e in entries})
        raise SystemExit(f"unknown source {source!r}; available: {', '.join(sources)}, or 'all'")
    return dirs, {i: doc["names"][i] for i in sorted(doc["names"])}


def list_images(dirs):
    return [
        p for d in dirs
        for p in sorted(Path(d).iterdir())
        if p.suffix.lower() in IMG_EXTS
    ]


def label_path(image):
    parts = list(image.parts)
    parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def load_labels(path, width, height):
    rows = []
    if path.exists():
        rows = [ln.split()[:5] for ln in path.read_text().splitlines() if ln.strip()]
    if not rows:
        return np.zeros(0, int), np.zeros((0, 4), np.float32)
    a = np.array(rows, np.float32)
    xc, yc, w, h = a[:, 1] * width, a[:, 2] * height, a[:, 3] * width, a[:, 4] * height
    return a[:, 0].astype(int), np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], 1)


def predict(image, model, args):
    result = get_sliced_prediction(
        str(image),
        model,
        slice_height=args.slice,
        slice_width=args.slice,
        overlap_height_ratio=args.overlap,
        overlap_width_ratio=args.overlap,
        perform_standard_pred=not args.no_standard_pred,
        postprocess_type=args.postprocess_type,
        postprocess_match_metric=args.match_metric,
        postprocess_match_threshold=args.match_threshold,
        verbose=0,
    )
    preds = result.object_prediction_list
    boxes = np.array([p.bbox.to_xyxy() for p in preds], np.float32).reshape(-1, 4)
    classes = np.array([p.category.id for p in preds], int)
    scores = np.array([p.score.value for p in preds], np.float32)
    return result.image.size, boxes, classes, scores


def match_predictions(pred_cls, gt_cls, iou, iouv):
    correct = np.zeros((len(pred_cls), len(iouv)), bool)
    iou = iou * (gt_cls[:, None] == pred_cls)
    for i, threshold in enumerate(iouv):
        matches = np.argwhere(iou >= threshold)
        if len(matches) > 1:
            matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
            matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
            matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        correct[matches[:, 1], i] = True
    return correct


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
    ap.add_argument("--slice", type=int, default=1280)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--device", default=None)
    ap.add_argument("--postprocess-type", default="NMS")
    ap.add_argument("--match-metric", default="IOU")
    ap.add_argument("--match-threshold", type=float, default=0.5)
    ap.add_argument("--no-standard-pred", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="evaluate an evenly spaced subset")
    args = ap.parse_args()

    weights = Path(args.weights) if args.weights else find_latest_weights(args.runs_dir)
    dirs, names = load_split_dirs(args.data, args.split, args.source)
    images = list_images(dirs)
    if args.limit and args.limit < len(images):
        images = images[:: len(images) // args.limit][: args.limit]

    print(f"weights: {weights}")
    print(f"data:    {args.data}  split={args.split}  source={args.source}")
    print(f"         {len(images)} images in {', '.join(str(d) for d in dirs)}")
    print(f"         slice={args.slice}  overlap={args.overlap}  conf={args.conf}"
          f"  {args.postprocess_type}/{args.match_metric}@{args.match_threshold}"
          f"  standard_pred={not args.no_standard_pred}")

    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(weights),
        confidence_threshold=args.conf,
        image_size=args.slice,
        device=args.device,
    )

    iouv = np.linspace(0.5, 0.95, 10)
    tp, conf, pred_cls, target_cls, target_img = [], [], [], [], []

    for i, image in enumerate(images, 1):
        (w, h), boxes, classes, scores = predict(image, model, args)
        gt_cls, gt_boxes = load_labels(label_path(image), w, h)
        iou = box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(boxes)).numpy()
        tp.append(match_predictions(classes, gt_cls, iou, iouv))
        conf.append(scores)
        pred_cls.append(classes)
        target_cls.append(gt_cls)
        target_img.append(np.unique(gt_cls))
        if i % 100 == 0 or i == len(images):
            print(f"  {i}/{len(images)} images", flush=True)

    tp = np.concatenate(tp).reshape(-1, len(iouv))
    conf = np.concatenate(conf)
    pred_cls = np.concatenate(pred_cls)
    target_cls = np.concatenate(target_cls)
    target_img = np.concatenate(target_img)
    if not len(target_cls):
        raise SystemExit("no labels found for this split/source")

    _, _, p, r, f1, ap_, unique_classes, *_ = ap_per_class(tp, conf, pred_cls, target_cls, names=names)
    nc = max(names) + 1
    nt_per_class = np.bincount(target_cls, minlength=nc)
    nt_per_image = np.bincount(target_img, minlength=nc)

    index = {int(c): k for k, c in enumerate(unique_classes)}
    rows = []
    for cid in sorted(names):
        k = index.get(cid)
        if k is None:
            rows.append([names[cid], 0, 0] + [None] * 6)
        else:
            rows.append([names[cid], nt_per_image[cid], nt_per_class[cid],
                         p[k], r[k], f1[k], ap_[k, 0], ap_[k, 5], ap_[k].mean()])
    rows.append(SEPARATING_LINE)
    rows.append(["all (mAP)", nt_per_image.sum(), nt_per_class.sum(),
                 p.mean(), r.mean(), f1.mean(),
                 ap_[:, 0].mean(), ap_[:, 5].mean(), ap_.mean()])

    print()
    print(tabulate(rows, headers=HEADERS, floatfmt=".3f", missingval="-",
                   colalign=("left",) + ("right",) * 8))
    print(f"\nmAP50-95: {ap_.mean():.4f}    mAP50: {ap_[:, 0].mean():.4f}"
          f"    mAP75: {ap_[:, 5].mean():.4f}")


if __name__ == "__main__":
    main()
