"""Per-class mAP for a trained detector.

Runs Ultralytics validation and prints a per-class table (precision, recall,
AP50, AP75, AP50-95) plus the dataset-level means, which are the mAPs.

The dataset combines several sources (graz, PMMA); --source restricts the
evaluation to one of them.

Examples:
    python eval_map.py                          # latest run, val split, both datasets
    python eval_map.py --source graz            # graz only
    python eval_map.py --source pmma --split test
    python eval_map.py --weights ../runs/detect/train-15/weights/best.pt --csv map.csv
"""

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

import yaml

from inspect_failures import dataset_sources, find_latest_weights, load_split_dirs, run_arg

COLUMNS = [
    ("Class", 12, "{:<12}"),
    ("Images", 8, "{:>8}"),
    ("Instances", 10, "{:>10}"),
    ("Box-P", 8, "{:>8.3f}"),
    ("Box-R", 8, "{:>8.3f}"),
    ("Box-F1", 8, "{:>8.3f}"),
    ("AP50", 8, "{:>8.3f}"),
    ("AP75", 8, "{:>8.3f}"),
    ("mAP50-95", 9, "{:>9.3f}"),
]


def subset_yaml(data_yaml, source, dest):
    """Write a dataset yaml restricted to one source dataset.

    ultralytics reads the yaml itself, so filtering means handing it a different
    file. Paths are written absolute, and every split is kept because
    check_det_dataset requires both 'train' and 'val' to be present.
    """
    doc = {}
    class_names = None
    for split in ("train", "val", "test"):
        try:
            dirs, class_names = load_split_dirs(data_yaml, split, source)
        except SystemExit:
            continue
        doc[split] = [str(d) for d in dirs]
    if not doc or class_names is None:
        raise SystemExit(f"source {source!r} matched no splits in {data_yaml}")
    doc["names"] = dict(enumerate(class_names))
    Path(dest).write_text(yaml.safe_dump(doc, sort_keys=False))
    return dest


def print_table(rows, names, overall):
    header = "  ".join(f"{title:<{w}}" if i == 0 else f"{title:>{w}}"
                       for i, (title, w, _) in enumerate(COLUMNS))
    print("\n" + header)
    print("-" * len(header))

    by_name = {r["Class"]: r for r in rows}
    for cid in sorted(names):
        name = names[cid]
        row = by_name.get(name)
        if row is None:
            # class never appears in this split's labels: mAP is undefined, and
            # ultralytics would otherwise report the dataset mean in its place
            print(f"{name:<12}  {'0':>8}  {'0':>10}      " + "no labels in split")
            continue
        print("  ".join(fmt.format(row[title]) for title, _, fmt in COLUMNS))

    print("-" * len(header))
    print(
        "  ".join(
            [
                # the mean over classes: these three are the mAPs
                f"{'all (mAP)':<12}",
                f"{overall['images']:>8}",
                f"{overall['instances']:>10}",
                f"{overall['p']:>8.3f}",
                f"{overall['r']:>8.3f}",
                f"{overall['f1']:>8.3f}",
                f"{overall['map50']:>8.3f}",
                f"{overall['map75']:>8.3f}",
                f"{overall['map']:>9.3f}",
            ]
        )
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    here = Path(__file__).resolve().parent
    ap.add_argument("--weights", default=None, help="default: newest best.pt under --runs-dir")
    ap.add_argument("--runs-dir", default=str(here.parent / "runs" / "detect"))
    ap.add_argument("--data", default=str(here / "dataset.yaml"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--source", default="all",
                    help="evaluate only one of the combined datasets (e.g. graz, pmma), or 'all'")
    ap.add_argument("--imgsz", type=int, default=None, help="default: imgsz from the run's args.yaml")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--conf", type=float, default=0.001,
                    help="keep low: mAP integrates the whole PR curve (default 0.001)")
    ap.add_argument("--iou", type=float, default=None, help="NMS IoU; default: from the run's args.yaml")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-plots", action="store_true", help="skip PR curves / confusion matrix")
    ap.add_argument("--csv", default=None, help="also write the per-class table here")
    args = ap.parse_args()

    weights = Path(args.weights) if args.weights else find_latest_weights(args.runs_dir)
    imgsz = args.imgsz if args.imgsz is not None else run_arg(weights, "imgsz", 640)
    nms_iou = args.iou if args.iou is not None else run_arg(weights, "iou", 0.7)

    available = dataset_sources(args.data)
    if args.source != "all" and args.source.lower() not in available:
        raise SystemExit(f"unknown source {args.source!r}; available: {', '.join(available)}, or 'all'")

    dirs, class_names = load_split_dirs(args.data, args.split, args.source)
    names = dict(enumerate(class_names))

    data_yaml = args.data
    tmpdir = None
    if args.source != "all":
        tmpdir = tempfile.TemporaryDirectory()
        data_yaml = subset_yaml(args.data, args.source, Path(tmpdir.name) / "subset.yaml")

    print(f"weights: {weights}")
    print(f"data:    {args.data}  split={args.split}  source={args.source}")
    print(f"         {len(dirs)} dir(s): {', '.join(str(d) for d in dirs)}")
    print(f"         imgsz={imgsz}  conf={args.conf}  iou={nms_iou}")

    from ultralytics import YOLO

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        imgsz=imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=nms_iou,
        device=args.device,
        plots=not args.no_plots,
        verbose=False,
    )

    rows = metrics.summary()
    box = metrics.box
    # summary() stops at mAP50 / mAP50-95; AP at IoU 0.75 is column 5 of all_ap,
    # whose rows follow the same class order as the summary rows. Per-class values
    # are AP, not mAP -- the mean over classes only happens in the 'all' row -- so
    # rename ultralytics' keys on the way through.
    for i, row in enumerate(rows):
        row["AP50"] = row.pop("mAP50")
        row["AP75"] = round(float(box.all_ap[i, 5]), 5)
    overall = {
        "images": int(metrics.nt_per_image.sum()) if metrics.nt_per_image is not None else 0,
        "instances": int(metrics.nt_per_class.sum()) if metrics.nt_per_class is not None else 0,
        "p": box.mp,
        "r": box.mr,
        "f1": float(box.f1.mean()) if len(box.f1) else 0.0,
        "map50": box.map50,
        "map75": box.map75,
        "map": box.map,
    }
    print_table(rows, names, overall)

    print(f"\nmAP50-95: {box.map:.4f}    mAP50: {box.map50:.4f}    mAP75: {box.map75:.4f}")
    speed = "  ".join(f"{k} {v:.1f}ms" for k, v in metrics.speed.items())
    print(f"speed/image: {speed}")
    if not args.no_plots:
        print(f"plots: {metrics.save_dir}")

    if args.csv:
        import csv

        dest = Path(args.csv)
        with dest.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=[c[0] for c in COLUMNS])
            writer.writeheader()
            for cid in sorted(names):
                row = next((r for r in rows if r["Class"] == names[cid]), None)
                writer.writerow(row if row else {"Class": names[cid], "Images": 0, "Instances": 0})
            writer.writerow(
                {
                    "Class": "all",
                    "Images": overall["images"],
                    "Instances": overall["instances"],
                    "Box-P": round(overall["p"], 5),
                    "Box-R": round(overall["r"], 5),
                    "Box-F1": round(overall["f1"], 5),
                    "AP50": round(overall["map50"], 5),
                    "AP75": round(overall["map75"], 5),
                    "mAP50-95": round(overall["map"], 5),
                }
            )
        print(f"wrote {dest}")

    if tmpdir is not None:
        tmpdir.cleanup()


if __name__ == "__main__":
    main()
