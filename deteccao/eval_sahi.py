"""Per-class mAP for a trained detector, with SAHI sliced inference or plain validation.

By default each full-resolution image is sliced, the detector runs on every slice,
the detections are merged back into full-frame coordinates and scored with the same
metric code Ultralytics uses. With --no-sahi the work is handed to Ultralytics'
own validator instead, so the numbers match `yolo val` exactly.

Examples:
    python eval_sahi.py
    python eval_sahi.py --source pmma --split test
    python eval_sahi.py --no-sahi --weights ../runs/detect/train-30/weights/best.pt
    python eval_sahi.py --confusion-matrix figs
    python eval_sahi.py --confusion-matrix figs --merge-aids
    python eval_sahi.py --weights runs/V5/weights/best_int8.onnx
"""

import argparse
import ast
import os
import shutil
import tempfile
from pathlib import Path

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

import numpy as np
import torch
import yaml
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from tabulate import SEPARATING_LINE, tabulate
from tqdm import tqdm
from ultralytics.utils.metrics import ConfusionMatrix, ap_per_class, box_iou

IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

HEADERS = ["Class", "Images", "Instances", "Box-P", "Box-R", "Box-F1",
           "AP50", "AP75", "mAP50-95"]

PERSON = "person"
MOBILITY_AID = "mobility aid"


def find_latest_weights(runs_dir):
    weights = sorted(Path(runs_dir).glob("*/weights/best.pt"), key=os.path.getmtime)
    if not weights:
        raise SystemExit(f"no */weights/best.pt under {runs_dir}")
    return weights[-1]


def onnx_imgsz(weights):
    import onnxruntime

    meta = onnxruntime.InferenceSession(str(weights)).get_modelmeta().custom_metadata_map
    return max(ast.literal_eval(meta["imgsz"]))


def run_arg(weights, key, default):
    path = Path(weights).resolve().parent.parent / "args.yaml"
    if not path.exists():
        return default
    return yaml.safe_load(path.read_text()).get(key, default)


def split_entries(doc, split):
    entries = doc.get(split)
    if entries is None:
        return []
    return [entries] if isinstance(entries, str) else entries


def keep_source(entries, source):
    return [e for e in entries
            if source == "all" or Path(e).parts[0].lower() == source.lower()]


def load_split_dirs(data_yaml, split, source):
    doc = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(data_yaml).resolve().parent
    entries = split_entries(doc, split)
    dirs = [root / e for e in keep_source(entries, source)]
    if not dirs:
        sources = sorted({Path(e).parts[0].lower() for e in entries})
        raise SystemExit(f"unknown source {source!r}; available: {', '.join(sources)}, or 'all'")
    return dirs, {i: doc["names"][i] for i in sorted(doc["names"])}


def subset_yaml(data_yaml, source, dest):
    doc = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(data_yaml).resolve().parent
    out = {"names": doc["names"]}
    for split in ("train", "val", "test"):
        kept = [str(root / e) for e in keep_source(split_entries(doc, split), source)]
        if kept:
            out[split] = kept
    Path(dest).write_text(yaml.safe_dump(out, sort_keys=False))
    return dest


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


def evaluate_sahi(weights, images, names, args):
    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(weights),
        confidence_threshold=args.conf,
        image_size=args.slice,
        device=args.device,
    )
    model.model.overrides["iou"] = args.nms_iou
    iouv = np.linspace(0.5, 0.95, 10)
    tp, conf, pred_cls, target_cls, target_img = [], [], [], [], []
    confusion = ConfusionMatrix(names=names) if args.confusion_matrix else None

    for image in tqdm(images, desc="SAHI eval", unit="img"):
        (w, h), boxes, classes, scores = predict(image, model, args)
        gt_cls, gt_boxes = load_labels(label_path(image), w, h)
        iou = box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(boxes)).numpy()
        tp.append(match_predictions(classes, gt_cls, iou, iouv))
        conf.append(scores)
        pred_cls.append(classes)
        target_cls.append(gt_cls)
        target_img.append(np.unique(gt_cls))
        if confusion:
            confusion.process_batch(
                {"cls": torch.from_numpy(classes), "conf": torch.from_numpy(scores),
                 "bboxes": torch.from_numpy(boxes)},
                {"cls": torch.from_numpy(gt_cls), "bboxes": torch.from_numpy(gt_boxes)},
                conf=args.cm_conf,
                iou_thres=args.cm_iou,
            )

    tp = np.concatenate(tp).reshape(-1, len(iouv))
    target_cls = np.concatenate(target_cls)
    if not len(target_cls):
        raise SystemExit("no labels found for this split/source")

    _, _, p, r, f1, ap_, unique_classes, *_ = ap_per_class(
        tp, np.concatenate(conf), np.concatenate(pred_cls), target_cls, names=names)
    nc = max(names) + 1
    stats = (p, r, f1, ap_, unique_classes,
             np.bincount(target_cls, minlength=nc),
             np.bincount(np.concatenate(target_img), minlength=nc))
    return stats, confusion


def evaluate_ultralytics(weights, args):
    from ultralytics import YOLO

    data, tmp = args.data, None
    if args.source != "all":
        tmp = tempfile.TemporaryDirectory()
        data = subset_yaml(args.data, args.source, Path(tmp.name) / "subset.yaml")
    metrics = YOLO(str(weights)).val(
        data=str(data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.nms_iou,
        device=args.device,
        workers=args.workers,
        plots=bool(args.confusion_matrix),
        verbose=False,
    )
    if tmp:
        tmp.cleanup()
    box = metrics.box
    stats = (box.p, box.r, box.f1, box.all_ap, metrics.ap_class_index,
             metrics.nt_per_class, metrics.nt_per_image)
    return stats, metrics.confusion_matrix if args.confusion_matrix else None


def merge_mobility_aids(confusion):
    person = [i for i, name in confusion.names.items() if name == PERSON]
    aids = [i for i, name in confusion.names.items() if name != PERSON]
    groups = [person, aids, [confusion.nc]]
    merged = ConfusionMatrix(names={0: PERSON, 1: MOBILITY_AID})
    merged.matrix = np.array([[confusion.matrix[np.ix_(rows, cols)].sum() for cols in groups]
                              for rows in groups])
    return merged


def save_confusion_matrix(confusion, save_dir, suffix=""):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    with tempfile.TemporaryDirectory() as tmp:
        for normalize in (True, False):
            confusion.plot(normalize=normalize, save_dir=tmp)
        for plot in sorted(Path(tmp).glob("*.png")):
            dest = save_dir / f"{plot.stem}{suffix}.png"
            shutil.move(plot, dest)
            saved.append(dest)
    return saved


def build_rows(stats, names):
    p, r, f1, ap_, unique_classes, nt_per_class, nt_per_image = stats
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
    return rows


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    here = Path(__file__).resolve().parent
    ap.add_argument("--weights", default=None, help="default: newest best.pt under --runs-dir")
    ap.add_argument("--runs-dir", default=str(here.parent / "runs" / "detect"))
    ap.add_argument("--data", default=str(here / "dataset-untiled.yaml"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--source", default="all", help="restrict to one dataset (pmma, graz) or 'all'")
    ap.add_argument("--no-sahi", action="store_true", help="plain Ultralytics validation")
    ap.add_argument("--imgsz", type=int, default=None,
                    help="--no-sahi only; default: imgsz from the run's args.yaml")
    ap.add_argument("--batch", type=int, default=16, help="--no-sahi only")
    ap.add_argument("--workers", type=int, default=4, help="--no-sahi only")
    ap.add_argument("--slice", type=int, default=None,
                    help="default: ONNX export size, else 1280")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--nms-iou", type=float, default=0.7,
                    help="IoU threshold of the detector's own NMS (per slice with SAHI); "
                         "merging across slices is set by --match-threshold")
    ap.add_argument("--device", default=None)
    ap.add_argument("--postprocess-type", default="NMS")
    ap.add_argument("--match-metric", default="IOU")
    ap.add_argument("--match-threshold", type=float, default=0.5)
    ap.add_argument("--no-standard-pred", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="evaluate an evenly spaced subset")
    ap.add_argument("--confusion-matrix", nargs="?", const=".", default=None, metavar="DIR",
                    help="save class-vs-background confusion matrix plots (raw and "
                         "normalized) to DIR; default: current directory")
    ap.add_argument("--cm-conf", type=float, default=0.25,
                    help="confidence threshold for the confusion matrix; with --no-sahi "
                         "Ultralytics uses --conf instead (0.25 when --conf is 0.001)")
    ap.add_argument("--cm-iou", type=float, default=0.45,
                    help="IoU threshold for the confusion matrix; fixed at 0.45 with --no-sahi")
    ap.add_argument("--merge-aids", action="store_true",
                    help="with --confusion-matrix: collapse every non-person class into one "
                         "'mobility aid' class (person / mobility aid / background)")
    args = ap.parse_args()

    if args.no_sahi and args.limit:
        raise SystemExit("--limit is not supported with --no-sahi")
    if args.merge_aids and not args.confusion_matrix:
        raise SystemExit("--merge-aids requires --confusion-matrix")

    weights = Path(args.weights) if args.weights else find_latest_weights(args.runs_dir)
    if weights.suffix == ".onnx":
        export_size = onnx_imgsz(weights)
        for opt in ("slice", "imgsz"):
            if getattr(args, opt) not in (None, export_size):
                raise SystemExit(f"--{opt} must equal the ONNX export size {export_size}")
        args.slice = args.imgsz = export_size
        args.device = args.device or "cpu"
    args.slice = args.slice or 1280
    dirs, names = load_split_dirs(args.data, args.split, args.source)

    print(f"weights: {weights}")
    print(f"data:    {args.data}  split={args.split}  source={args.source}")

    if args.no_sahi:
        if args.imgsz is None:
            args.imgsz = run_arg(weights, "imgsz", 640)
        print(f"         ultralytics val  imgsz={args.imgsz}  batch={args.batch}"
              f"  conf={args.conf}  nms_iou={args.nms_iou}")
        stats, confusion = evaluate_ultralytics(weights, args)
    else:
        images = list_images(dirs)
        if args.limit and args.limit < len(images):
            images = images[:: len(images) // args.limit][: args.limit]
        print(f"         {len(images)} images in {', '.join(str(d) for d in dirs)}")
        print(f"         slice={args.slice}  overlap={args.overlap}  conf={args.conf}"
              f"  nms_iou={args.nms_iou}"
              f"  {args.postprocess_type}/{args.match_metric}@{args.match_threshold}"
              f"  standard_pred={not args.no_standard_pred}")
        stats, confusion = evaluate_sahi(weights, images, names, args)

    ap_ = stats[3]
    print()
    print(tabulate(build_rows(stats, names), headers=HEADERS, floatfmt=".3f",
                   missingval="-", colalign=("left",) + ("right",) * 8))
    print(f"\nmAP50-95: {ap_.mean():.4f}    mAP50: {ap_[:, 0].mean():.4f}"
          f"    mAP75: {ap_[:, 5].mean():.4f}")

    if confusion:
        suffix = ""
        if args.merge_aids:
            confusion, suffix = merge_mobility_aids(confusion), "_merged"
        for path in save_confusion_matrix(confusion, args.confusion_matrix, suffix):
            print(f"saved {path}")


if __name__ == "__main__":
    main()
