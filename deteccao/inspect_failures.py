"""Run a trained detector over random dataset samples and show the failures.

Examples:
    python inspect_failures.py                      # latest run, train split
    python inspect_failures.py --split val --samples 20
    python inspect_failures.py --weights ../runs/detect/train-15/weights/best.pt
    python inspect_failures.py --save-dir /tmp/failures   # no window, write PNGs

In the viewer: n / right = next, p / left = previous, q = quit.
"""

import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

import numpy as np
import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# colours by outcome, not by class: failures should jump out of the image
C_TP = "#39d353"       # matched detection
C_MISS = "#ff3b30"     # ground truth with no matching prediction
C_FP = "#ff9500"       # prediction with no matching ground truth
C_WRONG = "#c77dff"    # box is right, class is wrong


def find_latest_weights(runs_dir):
    candidates = sorted(
        Path(runs_dir).glob("*/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        raise SystemExit(f"no */weights/best.pt found under {runs_dir}")
    return candidates[-1]


def run_arg(weights, key, default):
    """Look a setting up in the args.yaml the training run left next to its weights."""
    args_file = Path(weights).parent.parent / "args.yaml"
    if not args_file.exists():
        return default
    value = yaml.safe_load(args_file.read_text()).get(key)
    return default if value is None else value


def source_of(entry):
    """Which source dataset a split entry belongs to, e.g. 'PMMA/yolo/images/val' -> 'pmma'."""
    return Path(entry).parts[0].lower()


def dataset_sources(data_yaml):
    """Source datasets combined in this yaml, e.g. ['graz', 'pmma']."""
    data = yaml.safe_load(Path(data_yaml).read_text())
    found = set()
    for split in ("train", "val", "test"):
        entry = data.get(split) or []
        found.update(source_of(e) for e in ([entry] if isinstance(entry, str) else entry))
    return sorted(found)


def load_split_dirs(data_yaml, split, source=None):
    data = yaml.safe_load(Path(data_yaml).read_text())
    entry = data.get(split)
    if entry is None:
        raise SystemExit(f"split {split!r} not in {data_yaml}")
    if isinstance(entry, str):
        entry = [entry]
    if source and source != "all":
        entry = [e for e in entry if source_of(e) == source.lower()]
        if not entry:
            raise SystemExit(
                f"no {split!r} entries for source {source!r} in {data_yaml}; "
                f"available: {', '.join(dataset_sources(data_yaml))}"
            )
    root = Path(data.get("path", Path(data_yaml).parent))
    if not root.is_absolute():
        root = Path(data_yaml).parent / root
    names = data["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    return [(root / e).resolve() for e in entry], names


def label_path(img_path):
    """Ultralytics convention: .../images/... -> .../labels/....txt"""
    parts = list(Path(img_path).parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def load_gt(img_path, width, height):
    """Returns (xyxy array Nx4, class ids array N)."""
    lp = label_path(img_path)
    if not lp.exists():
        return np.zeros((0, 4)), np.zeros(0, dtype=int)
    boxes, classes = [], []
    for line in lp.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        cx, cy, w, h = (float(v) for v in parts[1:5])
        boxes.append(
            [
                (cx - w / 2) * width,
                (cy - h / 2) * height,
                (cx + w / 2) * width,
                (cy + h / 2) * height,
            ]
        )
        classes.append(cid)
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0, dtype=int)
    return np.array(boxes, dtype=float), np.array(classes, dtype=int)


def iou_matrix(a, b):
    """IoU between every box in a (Nx4) and b (Mx4), both xyxy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def match(pred_boxes, pred_cls, pred_conf, gt_boxes, gt_cls, iou_thr):
    """Greedy confidence-ordered matching.

    Returns a list of drawable items: (kind, box, text), plus a failure count.
    """
    ious = iou_matrix(pred_boxes, gt_boxes)
    gt_taken = np.zeros(len(gt_boxes), dtype=bool)
    pred_match = np.full(len(pred_boxes), -1, dtype=int)

    # pass 1: correct class + enough overlap = true positive
    for pi in np.argsort(-pred_conf):
        best, best_iou = -1, iou_thr
        for gi in range(len(gt_boxes)):
            if gt_taken[gi] or gt_cls[gi] != pred_cls[pi]:
                continue
            if ious[pi, gi] >= best_iou:
                best, best_iou = gi, ious[pi, gi]
        if best >= 0:
            gt_taken[best] = True
            pred_match[pi] = best

    # pass 2: leftovers that overlap well are class confusions, not FP+FN
    wrong = {}
    for pi in np.argsort(-pred_conf):
        if pred_match[pi] >= 0:
            continue
        best, best_iou = -1, iou_thr
        for gi in range(len(gt_boxes)):
            if gt_taken[gi]:
                continue
            if ious[pi, gi] >= best_iou:
                best, best_iou = gi, ious[pi, gi]
        if best >= 0:
            gt_taken[best] = True
            wrong[pi] = best

    return pred_match, gt_taken, wrong


def analyse(img_path, model, names, conf_thr, iou_thr, imgsz):
    import cv2

    img = cv2.imread(str(img_path))
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    res = model.predict(str(img_path), conf=conf_thr, imgsz=imgsz, verbose=False)[0]
    pb = res.boxes.xyxy.cpu().numpy()
    pc = res.boxes.cls.cpu().numpy().astype(int)
    pf = res.boxes.conf.cpu().numpy()

    gb, gc = load_gt(img_path, w, h)
    pred_match, gt_taken, wrong = match(pb, pc, pf, gb, gc, iou_thr)

    counts = {"miss": 0, "fp": 0, "wrong": 0, "tp": 0}
    ok, bad = [], []
    for pi in range(len(pb)):
        if pred_match[pi] >= 0:
            ok.append((C_TP, pb[pi], f"{names[pc[pi]]} {pf[pi]:.2f}"))
            counts["tp"] += 1
        elif pi in wrong:
            gi = wrong[pi]
            bad.append(
                (
                    C_WRONG,
                    pb[pi],
                    f"WRONG: {names[pc[pi]]} {pf[pi]:.2f} (gt {names[gc[gi]]})",
                )
            )
            counts["wrong"] += 1
        else:
            bad.append((C_FP, pb[pi], f"FP: {names[pc[pi]]} {pf[pi]:.2f}"))
            counts["fp"] += 1
    for gi in range(len(gb)):
        if not gt_taken[gi]:
            bad.append((C_MISS, gb[gi], f"MISSED: {names[gc[gi]]}"))
            counts["miss"] += 1

    counts["errors"] = len(bad)
    return {
        "path": img_path,
        "img": img,
        "gt": gb,
        "items": ok + bad,  # failures last, so they draw on top
        "failures": bad,
        "counts": counts,
    }


def render_boxes(ax, sample, labels=True, fontsize=7):
    import matplotlib.patches as patches

    # ground truth underneath, thin and dashed, for context
    for box in sample["gt"]:
        ax.add_patch(
            patches.Rectangle(
                (box[0], box[1]),
                box[2] - box[0],
                box[3] - box[1],
                fill=False,
                edgecolor="white",
                linewidth=0.8,
                linestyle="--",
                alpha=0.6,
            )
        )

    for color, box, text in sample["items"]:
        failed = color != C_TP
        ax.add_patch(
            patches.Rectangle(
                (box[0], box[1]),
                box[2] - box[0],
                box[3] - box[1],
                fill=False,
                edgecolor=color,
                linewidth=2.2 if failed else 1.2,
                alpha=1.0 if failed else 0.7,
            )
        )
        if labels and (failed or fontsize > 0):
            ax.text(
                box[0],
                box[1] - 3,
                text,
                color="black",
                fontsize=fontsize,
                va="bottom",
                zorder=5 if failed else 3,
                bbox={"facecolor": color, "edgecolor": "none", "pad": 1, "alpha": 0.85},
            )


def crop_window(box, shape, min_size=220, pad=1.6):
    """Square-ish view around a box, padded and clipped to the image."""
    h, w = shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    size = max((box[2] - box[0]) * pad, (box[3] - box[1]) * pad, min_size)
    size = min(size, min(w, h))
    x0 = min(max(cx - size / 2, 0), w - size)
    y0 = min(max(cy - size / 2, 0), h - size)
    return x0, y0, x0 + size, y0 + size


def pick_crops(failures, shape, max_crops=4):
    """One crop per cluster of failures, so a busy corner is not shown 4 times."""
    chosen = []  # (window, color, text, extra_count)
    for color, box, text in failures:
        win = crop_window(box, shape)
        for c in chosen:
            if iou_matrix(np.array([win]), np.array([c[0]]))[0, 0] > 0.6:
                c[3] += 1
                break
        else:
            chosen.append([win, color, text, 0])
    out = []
    for win, color, text, extra in chosen[:max_crops]:
        out.append((win, color, text + (f"  (+{extra} nearby)" if extra else "")))
    return out


def draw(fig, sample, index, total, max_crops=4):
    fig.clear()
    crops = pick_crops(sample["failures"], sample["img"].shape, max_crops)

    gs = fig.add_gridspec(
        2 if crops else 1,
        max(len(crops), 1),
        height_ratios=[3, 1.4] if crops else [1],
        hspace=0.12,
        wspace=0.05,
    )
    ax = fig.add_subplot(gs[0, :])

    ax.imshow(sample["img"])
    ax.set_axis_off()
    render_boxes(ax, sample)

    for i, ((x0, y0, x1, y1), color, text) in enumerate(crops):
        cax = fig.add_subplot(gs[1, i])
        cax.imshow(sample["img"])
        render_boxes(cax, sample, labels=False)
        cax.set_xlim(x0, x1)
        cax.set_ylim(y1, y0)
        cax.set_xticks([])
        cax.set_yticks([])
        for spine in cax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2)
        cax.set_title(text, fontsize=8, color=color, pad=3)

    c = sample["counts"]
    extra = f"  ({len(crops)} of {c['errors']} shown below)" if c["errors"] > len(crops) else ""
    fig.suptitle(
        f"[{index + 1}/{total}] {Path(sample['path']).name}\n"
        f"missed={c['miss']}  false-pos={c['fp']}  wrong-class={c['wrong']}  ok={c['tp']}{extra}"
        "   |  white dashed = ground truth",
        fontsize=9,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    ap.add_argument("--weights", default=None, help="default: newest best.pt under --runs-dir")
    ap.add_argument("--runs-dir", default=str(here.parent / "runs" / "detect"))
    ap.add_argument("--data", default=str(here / "dataset.yaml"))
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--samples", type=int, default=12, help="failing images to collect")
    ap.add_argument("--pool", type=int, default=400, help="max random images to scan")
    ap.add_argument("--conf", type=float, default=0.25, help="prediction confidence threshold")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU for matching pred to gt")
    ap.add_argument("--imgsz", type=int, default=None, help="default: imgsz from the run's args.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--sort-worst", action="store_true", help="show most-errors-first")
    ap.add_argument("--save-dir", default=None, help="write PNGs here instead of opening a window")
    args = ap.parse_args()

    weights = Path(args.weights) if args.weights else find_latest_weights(args.runs_dir)
    imgsz = args.imgsz if args.imgsz is not None else run_arg(weights, "imgsz", 640)

    dirs, names = load_split_dirs(args.data, args.split)
    files = [p for d in dirs for p in sorted(d.iterdir()) if p.suffix.lower() in IMG_EXTS]
    if not files:
        raise SystemExit(f"no images found in {dirs}")

    rng = random.Random(args.seed)
    rng.shuffle(files)
    files = files[: args.pool]

    print(f"weights: {weights}")
    print(f"split:   {args.split}  ({len(files)} images sampled, imgsz={imgsz}, conf={args.conf})")

    from ultralytics import YOLO

    model = YOLO(str(weights))

    failures, scanned, clean = [], 0, 0
    for path in files:
        sample = analyse(path, model, names, args.conf, args.iou, imgsz)
        if sample is None:
            continue
        scanned += 1
        if sample["counts"]["errors"]:
            failures.append(sample)
            c = sample["counts"]
            print(
                f"  {path.name}: missed={c['miss']} fp={c['fp']} wrong={c['wrong']} ok={c['tp']}"
            )
        else:
            clean += 1
        if not args.sort_worst and len(failures) >= args.samples:
            break
        if args.sort_worst and scanned >= args.pool:
            break

    print(f"\nscanned {scanned} images: {len(failures)} with failures, {clean} clean")
    if not failures:
        print("no failures found — try a lower --conf, a higher --iou, or a bigger --pool")
        return

    if args.sort_worst:
        failures.sort(key=lambda s: -s["counts"]["errors"])
    failures = failures[: args.samples]

    import matplotlib

    if args.save_dir:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13, 9))

    if args.save_dir:
        out = Path(args.save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for i, sample in enumerate(failures):
            draw(fig, sample, i, len(failures))
            dest = out / f"{i:02d}_{Path(sample['path']).stem}.png"
            fig.savefig(dest, dpi=140, bbox_inches="tight")
            print(f"wrote {dest}")
        return

    state = {"i": 0}

    def show():
        draw(fig, failures[state["i"]], state["i"], len(failures))
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key in ("n", "right", " "):
            state["i"] = (state["i"] + 1) % len(failures)
            show()
        elif event.key in ("p", "left"):
            state["i"] = (state["i"] - 1) % len(failures)
            show()
        elif event.key in ("q", "escape"):
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    show()
    print("keys: n/right = next, p/left = previous, q = quit")
    plt.show()


if __name__ == "__main__":
    main()
