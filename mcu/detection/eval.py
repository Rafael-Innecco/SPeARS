import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from model import Model


MODEL_PATH = "weights/best_int8.onnx"
SEED = 42
CONF_THRESHOLD = 0.001
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def load_split(data_yaml, split):
    doc = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(data_yaml).resolve().parent
    if "path" in doc:
        root = root / doc["path"]
    entries = doc[split]
    if isinstance(entries, str):
        entries = [entries]
    images = [
        p for e in entries
        for p in sorted((root / e).iterdir())
        if p.suffix.lower() in IMG_EXTS
    ]
    names = doc["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    return images, names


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


def box_iou(a, b):
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-7)


def match_predictions(pred_cls, gt_cls, iou):
    correct = np.zeros((len(pred_cls), len(IOU_THRESHOLDS)), bool)
    iou = iou * (gt_cls[:, None] == pred_cls)
    for i, threshold in enumerate(IOU_THRESHOLDS):
        matches = np.argwhere(iou >= threshold)
        if len(matches) > 1:
            matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
            matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
            matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        correct[matches[:, 1], i] = True
    return correct


def compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return np.trapezoid(np.interp(x, mrec, mpre), x)


def ap_per_class(tp, conf, pred_cls, target_cls, nc):
    order = np.argsort(-conf)
    tp, conf, pred_cls = tp[order], conf[order], pred_cls[order]

    ap = np.zeros((nc, tp.shape[1]))
    p, r = np.zeros(nc), np.zeros(nc)
    for c in range(nc):
        is_c = pred_cls == c
        n_gt = (target_cls == c).sum()
        if not is_c.any() or n_gt == 0:
            continue
        tpc = tp[is_c].cumsum(0)
        fpc = (1 - tp[is_c]).cumsum(0)
        recall = tpc / (n_gt + 1e-16)
        precision = tpc / (tpc + fpc)
        for j in range(tp.shape[1]):
            ap[c, j] = compute_ap(recall[:, j], precision[:, j])

        f1 = 2 * precision[:, 0] * recall[:, 0] / (precision[:, 0] + recall[:, 0] + 1e-16)
        best = f1.argmax()
        p[c], r[c] = precision[best, 0], recall[best, 0]
    return p, r, ap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="ultralytics dataset yaml")
    ap.add_argument("split", choices=["train", "val", "test"])
    ap.add_argument("fraction", type=float, help="fraction of the split to evaluate, in (0, 1]")
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    if not 0 < args.fraction <= 1:
        raise SystemExit("fraction must be in (0, 1]")

    images, names = load_split(args.data, args.split)
    n = max(1, round(len(images) * args.fraction))
    rng = np.random.default_rng(args.seed)
    images = [images[i] for i in sorted(rng.choice(len(images), n, replace=False))]
    print(f"eval {args.split} with {n} images")

    model = Model(args.model)
    nc = max(names) + 1
    tp, conf, pred_cls, target_cls, target_img = [], [], [], [], []

    for image in tqdm(images):
        img = cv2.imread(str(image))
        assert img is not None, f"could not read {image}"
        h, w = img.shape[:2]
        out = model(img, CONF_THRESHOLD)

        gt_cls, gt_boxes = load_labels(label_path(image), w, h)
        classes = out[:, 5].astype(int)
        iou = box_iou(gt_boxes, out[:, :4])
        tp.append(match_predictions(classes, gt_cls, iou))
        conf.append(out[:, 4])
        pred_cls.append(classes)
        target_cls.append(gt_cls)
        target_img.append(np.unique(gt_cls))

    target_cls = np.concatenate(target_cls)
    p, r, ap_ = ap_per_class(
        np.concatenate(tp), np.concatenate(conf), np.concatenate(pred_cls), target_cls, nc)
    instances = np.bincount(target_cls, minlength=nc)
    image_counts = np.bincount(np.concatenate(target_img), minlength=nc)
    present = instances > 0

    print(f"\n{'class':<12}{'images':>8}{'inst':>8}{'P':>8}{'R':>8}{'AP50':>8}{'AP75':>8}{'AP50-95':>9}")
    for c in sorted(names):
        print(f"{names[c]:<12}{image_counts[c]:>8}{instances[c]:>8}"
              f"{p[c]:>8.3f}{r[c]:>8.3f}{ap_[c, 0]:>8.3f}{ap_[c, 5]:>8.3f}{ap_[c].mean():>9.3f}")
    print(f"{'all':<12}{len(images):>8}{instances.sum():>8}"
          f"{p[present].mean():>8.3f}{r[present].mean():>8.3f}{ap_[present, 0].mean():>8.3f}"
          f"{ap_[present, 5].mean():>8.3f}{ap_[present].mean():>9.3f}")

    for key, s in model.get_time_stats().items():
        print(f"[{key}]: median {s['median']:.3f}s p95 {s['p95']:.3f}s")


if __name__ == "__main__":
    main()
