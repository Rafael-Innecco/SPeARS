"""Summarise the PMMA mobility-aids dataset.

Reads the COCO splits (train/val/test) and prints a LaTeX table with the number
of bounding boxes per class in each split. Optionally writes one sample image
per class under SAMPLES_DIR, showing random annotated crops of that class.

Classes are matched by name across the splits, so the splits do not have to
agree on category ids. Images that are annotated but missing from IMAGES_DIR
are ignored, together with all of their annotations.

Run from anywhere:  python data_processing/dataset_summary.py
"""
import argparse
import json
import math
import os
import random
import sys

import cv2

import config

SPLITS = ("train", "val", "test")

# Crop drawing.
BOX_COLOR = (0, 0, 255)  # BGR
BOX_THICKNESS = 2
PAD_RATIO = 0.35  # context kept around the box, as a fraction of its size


def warn(message):
    print(f"warning: {message}", file=sys.stderr)


def load_split(annotations_dir, split):
    """Return the parsed COCO dict for `split`, or None if it is missing."""
    path = os.path.join(annotations_dir, f"{split}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def drop_missing_images(data, images_dir):
    """Remove images absent from `images_dir`, and their annotations.

    Frames were deleted from the extracted image set by hand, so the annotation
    files still describe images that are not on disk; counting their boxes
    would overstate the dataset.
    """
    kept_images = [
        img for img in data["images"]
        if os.path.exists(os.path.join(images_dir, config.frame_name(img["file_name"])))
    ]
    kept_ids = {img["id"] for img in kept_images}
    kept_annotations = [
        ann for ann in data["annotations"] if ann["image_id"] in kept_ids
    ]
    dropped = {
        "images": len(data["images"]) - len(kept_images),
        "annotations": len(data["annotations"]) - len(kept_annotations),
    }
    filtered = dict(data)
    filtered["images"] = kept_images
    filtered["annotations"] = kept_annotations
    return filtered, dropped


def count_boxes(data):
    """Return {class name: number of boxes} for one COCO split."""
    id_to_name = {c["id"]: c["name"] for c in data["categories"]}
    counts = {name: 0 for name in id_to_name.values()}
    for ann in data["annotations"]:
        counts[id_to_name[ann["category_id"]]] += 1
    return counts


def class_order(splits):
    """Class names ordered by category id, following the first split seen."""
    names = []
    for data in splits.values():
        for cat in sorted(data["categories"], key=lambda c: c["id"]):
            if cat["name"] not in names:
                names.append(cat["name"])
    return names


def latex_table(names, counts):
    """Build the LaTeX tabular for the per-split box counts."""
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Number of bounding boxes per class in each split.}",
        r"\label{tab:dataset-summary}",
        r"\begin{tabular}{lrrr}",
        r"\hline",
        r"Class & Train & Val & Test \\",
        r"\hline",
    ]
    for name in names:
        cells = " & ".join(f"{counts[split].get(name, 0):,}" for split in SPLITS)
        lines.append(f"{escape_latex(name)} & {cells} \\\\")
    lines.append(r"\hline")
    totals = " & ".join(f"{sum(counts[split].values()):,}" for split in SPLITS)
    lines.append(f"Total & {totals} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def escape_latex(text):
    for char in ("\\", "&", "%", "$", "#", "_", "{", "}"):
        text = text.replace(char, "\\" + char)
    return text


def crop_box(image, bbox):
    """Crop `image` around the COCO bbox, keeping some context, and draw it."""
    img_h, img_w = image.shape[:2]
    x, y, w, h = bbox
    pad_x, pad_y = w * PAD_RATIO, h * PAD_RATIO
    x0 = max(0, int(round(x - pad_x)))
    y0 = max(0, int(round(y - pad_y)))
    x1 = min(img_w, int(round(x + w + pad_x)))
    y1 = min(img_h, int(round(y + h + pad_y)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None

    crop = image[y0:y1, x0:x1].copy()
    cv2.rectangle(
        crop,
        (int(round(x)) - x0, int(round(y)) - y0),
        (int(round(x + w)) - x0, int(round(y + h)) - y0),
        BOX_COLOR,
        BOX_THICKNESS,
    )
    return crop


def fit_to_cell(crop, cell_size):
    """Letterbox `crop` into a square `cell_size` tile, keeping aspect ratio."""
    h, w = crop.shape[:2]
    scale = min(cell_size / w, cell_size / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

    return cv2.copyMakeBorder(
        resized,
        (cell_size - new_h) // 2,
        cell_size - new_h - (cell_size - new_h) // 2,
        (cell_size - new_w) // 2,
        cell_size - new_w - (cell_size - new_w) // 2,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )


def make_grid(crops, cell_size):
    """Arrange the crops into a roughly square grid of `cell_size` tiles."""
    cols = math.ceil(math.sqrt(len(crops)))
    rows = math.ceil(len(crops) / cols)
    tiles = [fit_to_cell(c, cell_size) for c in crops]
    blank = tiles[0].copy()
    blank[:] = 255
    tiles += [blank] * (rows * cols - len(tiles))
    return cv2.vconcat([cv2.hconcat(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])


def write_samples(splits, names, images_dir, samples_dir, n_samples, cell_size, rng):
    """Write samples_dir/<class>.png with random annotated crops per class."""
    # Gather every annotation of every split, keyed by class name.
    by_class = {name: [] for name in names}
    for data in splits.values():
        id_to_name = {c["id"]: c["name"] for c in data["categories"]}
        images = {img["id"]: img["file_name"] for img in data["images"]}
        for ann in data["annotations"]:
            name = id_to_name[ann["category_id"]]
            by_class[name].append((images[ann["image_id"]], ann["bbox"]))

    os.makedirs(samples_dir, exist_ok=True)
    for name in names:
        anns = by_class[name]
        if not anns:
            warn(f"  {name}: no annotations, skipped")
            continue

        # Sample extra candidates so unreadable frames don't shrink the grid.
        candidates = rng.sample(anns, min(len(anns), n_samples * 4))
        crops = []
        for file_name, bbox in candidates:
            image = cv2.imread(os.path.join(images_dir, config.frame_name(file_name)))
            if image is None:
                continue
            crop = crop_box(image, bbox)
            if crop is not None:
                crops.append(crop)
            if len(crops) == n_samples:
                break

        if not crops:
            warn(f"  {name}: no readable frames, skipped")
            continue
        out_path = os.path.join(samples_dir, f"{name}.png")
        cv2.imwrite(out_path, make_grid(crops, cell_size))
        print(f"  {name}: {len(crops)} crop(s) -> {out_path}", file=sys.stderr)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--annotations-dir", default=config.ANNOTATIONS_DIR,
        help="directory holding train.json/val.json/test.json (default: %(default)s)",
    )
    parser.add_argument(
        "--images-dir", default=config.IMAGES_DIR,
        help="directory holding the image frames (default: %(default)s)",
    )
    parser.add_argument(
        "--samples-dir", default=os.path.join(config.REPO_ROOT, "samples"),
        help="where to write the per-class sample crops (default: %(default)s)",
    )
    parser.add_argument(
        "--num-samples", type=int, default=4,
        help="number of random crops per class (default: %(default)s)",
    )
    parser.add_argument(
        "--cell-size", type=int, default=256,
        help="side, in pixels, of each crop tile in the grid (default: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--no-samples", action="store_true", help="only print the table",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    splits = {}
    for split in SPLITS:
        data = load_split(args.annotations_dir, split)
        if data is None:
            warn(f"{split}.json not found in {args.annotations_dir}")
            continue
        data, dropped = drop_missing_images(data, args.images_dir)
        if dropped["images"]:
            warn(
                f"{split}: ignoring {dropped['images']:,} image(s) "
                f"missing from {args.images_dir} "
                f"({dropped['annotations']:,} box(es) dropped)"
            )
        splits[split] = data
    if not splits:
        raise SystemExit(f"no annotation splits found in {args.annotations_dir}")

    names = class_order(splits)
    counts = {
        split: count_boxes(splits[split]) if split in splits else {}
        for split in SPLITS
    }
    print(latex_table(names, counts))

    if not args.no_samples:
        print(f"\nwriting sample crops to {args.samples_dir}", file=sys.stderr)
        write_samples(
            splits, names, args.images_dir, args.samples_dir,
            args.num_samples, args.cell_size, random.Random(args.seed),
        )


if __name__ == "__main__":
    main()
