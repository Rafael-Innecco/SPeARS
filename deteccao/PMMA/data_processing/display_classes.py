#!/usr/bin/env python3
"""Show one random example object per class -- a quick "what does each label mean?".

For every category in the COCO annotations, pick a random annotation whose image
exists in images/, crop out just its bounding-box region, and lay all the classes
out in a grid. Each crop is also saved to crops/<label>.png so the examples stick
around after the window closes.

Usage:
    python display_classes.py [--images-dir DIR] [--seed N] [--out FILE]

    --images-dir  folder holding the frames (default: images/)
    --seed        RNG seed for reproducible picks (default: random each run)
    --out         save the grid figure to FILE instead of opening a window
"""
import argparse
import glob
import json
import math
import os
import random

import matplotlib

import config

CROPS_DIR = os.path.join(config.REPO_ROOT, "crops")


def load_annotations():
    """Merge train/val/test COCO files into id -> name and cat_id -> [anns]."""
    categories, anns_by_cat = {}, {}
    for path in sorted(glob.glob(os.path.join(config.ANNOTATIONS_DIR, "*.json"))):
        with open(path) as f:
            coco = json.load(f)
        for c in coco.get("categories", []):
            categories[c["id"]] = c["name"]
        for a in coco.get("annotations", []):
            anns_by_cat.setdefault(a["category_id"], []).append(a)
    return categories, anns_by_cat


def pick_example(anns, images_dir, rng):
    """Random annotation whose image exists and whose bbox has real area, or None."""
    candidates = list(anns)
    rng.shuffle(candidates)
    for a in candidates:
        x, y, w, h = a["bbox"]
        if w < 1 or h < 1:
            continue
        path = os.path.join(images_dir, f"{a['image_id']:06d}.png")
        if os.path.exists(path):
            return a, path
    return None


def crop_bbox(img, bbox):
    """Crop the (clamped, integer) bbox region out of a PIL image."""
    from PIL import Image  # noqa: F401  (kept local, mirrors display_frames.py)
    x, y, w, h = bbox
    left = max(0, int(round(x)))
    top = max(0, int(round(y)))
    right = min(img.width, int(round(x + w)))
    bottom = min(img.height, int(round(y + h)))
    return img.crop((left, top, right, bottom))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images-dir", default=config.IMAGES_DIR,
                        help="folder holding the frames (default: images/)")
    parser.add_argument("--seed", type=int, default=None,
                        help="RNG seed for reproducible picks")
    parser.add_argument("--out", default=None,
                        help="save the grid here instead of showing a window")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    categories, anns_by_cat = load_annotations()
    os.makedirs(CROPS_DIR, exist_ok=True)

    if args.out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    cat_ids = sorted(categories)
    cols = math.ceil(math.sqrt(len(cat_ids)))
    rows = math.ceil(len(cat_ids) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]

    for ax in axes[len(cat_ids):]:
        ax.axis("off")

    for ax, cid in zip(axes, cat_ids):
        name = categories[cid]
        picked = pick_example(anns_by_cat.get(cid, []), args.images_dir, rng)
        if picked is None:
            ax.text(0.5, 0.5, f"no example\nfor {name}", ha="center", va="center",
                    color="red", fontsize=10)
            ax.axis("off")
            print(f"{name:>16}: no usable example")
            continue

        ann, path = picked
        crop = crop_bbox(Image.open(path), ann["bbox"])
        out_path = os.path.join(CROPS_DIR, f"{name}.png")
        crop.save(out_path)

        ax.imshow(crop)
        ax.set_title(f"{name}\n{os.path.basename(path)}", fontsize=10)
        ax.axis("off")
        print(f"{name:>16}: {os.path.basename(path)}  bbox={ann['bbox']}  -> {out_path}")

    fig.suptitle("one random example per class", fontsize=13)
    plt.tight_layout(rect=(0, 0, 1, 0.96))

    if args.out:
        plt.savefig(args.out, dpi=110, bbox_inches="tight")
        print(f"\nsaved grid -> {args.out}")
    else:
        plt.show()
    print(f"crops -> {CROPS_DIR}")


if __name__ == "__main__":
    main()
