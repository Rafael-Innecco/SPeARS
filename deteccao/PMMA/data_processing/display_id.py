#!/usr/bin/env python3
"""Show a single frame with its bounding boxes.

Loads images/<id>.png and the COCO annotations, then draws every box for that
image id with its class label -- a quick look at one specific frame.

Usage:
    python display_id.py <id> [--images-dir DIR] [--out FILE]

    <id>          image id, e.g. 30000 or 030000
    --images-dir  folder holding the frames (default: images/)
    --out         save the figure to FILE instead of opening a window
"""
import argparse
import glob
import json
import os

import matplotlib

import config

# Distinct color per category id (mirrors display_frames.py).
COLORS = [
    "lime", "red", "deepskyblue", "yellow", "magenta",
    "orange", "cyan", "springgreen", "violet", "gold",
]


def load_annotations():
    """Merge train/val/test COCO files into image_id -> [anns] and id -> name."""
    anns_by_image, categories = {}, {}
    for path in sorted(glob.glob(os.path.join(config.ANNOTATIONS_DIR, "*.json"))):
        with open(path) as f:
            coco = json.load(f)
        for c in coco.get("categories", []):
            categories[c["id"]] = c["name"]
        for a in coco.get("annotations", []):
            anns_by_image.setdefault(a["image_id"], []).append(a)
    return anns_by_image, categories


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("id", type=int, help="image id, e.g. 30000")
    parser.add_argument("--images-dir", default=config.IMAGES_DIR,
                        help="folder holding the frames (default: images/)")
    parser.add_argument("--out", default=None,
                        help="save the figure here instead of showing a window")
    args = parser.parse_args()

    path = os.path.join(args.images_dir, f"{args.id:06d}.png")
    if not os.path.exists(path):
        raise SystemExit(f"no such frame: {path}")

    anns_by_image, categories = load_annotations()
    boxes = anns_by_image.get(args.id, [])

    if args.out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from PIL import Image

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(Image.open(path))
    for a in boxes:
        x, y, w, h = a["bbox"]
        color = COLORS[(a["category_id"] - 1) % len(COLORS)]
        ax.add_patch(patches.Rectangle((x, y), w, h, linewidth=1.2,
                                       edgecolor=color, facecolor="none"))
        ax.text(x, y - 3, categories.get(a["category_id"], str(a["category_id"])),
                color="black", fontsize=6, fontweight="bold",
                bbox=dict(facecolor=color, edgecolor="none", pad=0.5))
    ax.set_title(f"{args.id:06d}.png  ({len(boxes)} boxes)", fontsize=11)
    ax.axis("off")
    plt.tight_layout()

    print(f"{args.id:06d}.png: {len(boxes)} boxes")
    if args.out:
        plt.savefig(args.out, dpi=110, bbox_inches="tight")
        print(f"saved {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
