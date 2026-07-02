#!/usr/bin/env python3
"""Display a frame with its bounding boxes and class labels for checking annotations.

The images are not shipped with the dataset (only the videos and the JSON
annotations are). Regenerate them with the data_processing pipeline, then point
this script at the resulting image folder.

Usage:
    python show_frame.py <split> [frame_id] [options]

    <split>     one of: train, val, test
    [frame_id]  image id from the annotation file; omit to pick one at random

Options:
    --images-dir DIR   folder holding the frames
    --out FILE         save the annotated frame to FILE instead of opening a window

Examples:
    python show_frame.py val                 # random val frame in a window
    python show_frame.py train 42            # specific frame
    python show_frame.py test --out check.png
"""
import argparse
import json
import os
import random

import matplotlib
import matplotlib.patches as patches
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ANN_DIR = os.path.join(HERE, "dataset", "annotations")
DEFAULT_IMG_DIR = os.path.join(HERE, "images")

# Distinct color per category id so overlapping classes stay readable.
COLORS = [
    "lime", "red", "deepskyblue", "yellow", "magenta",
    "orange", "cyan", "springgreen", "violet", "gold",
]

# Global image-id ranges produced by the merge step, mapped back to the source
# video and its original frame number: (id_lo, id_hi, video, original_lo).
ID_RANGES = [
    (0,     8999,  "video_1", 0),
    (10000, 11699, "video_2", 7301),
    (20000, 24356, "video_2", 1800),
    # video 3 is split across two non-contiguous parts with a ~29-frame gap;
    # the reported frame is the physical frame within that part.
    (30000, 36026, "video_3 part1", 1505),
    (36056, 44637, "video_3 part2", 0),
]


def source_of(image_id):
    """Return ('video_N', original_frame) for a global image id, or (None, None)."""
    for lo, hi, video, orig_lo in ID_RANGES:
        if lo <= image_id <= hi:
            return video, orig_lo + (image_id - lo)
    return None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("split", choices=["train", "val", "test"])
    parser.add_argument("frame_id", type=int, nargs="?", default=None,
                        help="image id from the annotation file (default: random)")
    parser.add_argument("--images-dir", default=DEFAULT_IMG_DIR,
                        help="folder holding the frames (default: ./images/all)")
    parser.add_argument("--out", default=None,
                        help="save the annotated frame here instead of showing it")
    args = parser.parse_args()

    with open(os.path.join(ANN_DIR, f"{args.split}.json")) as f:
        coco = json.load(f)

    if args.frame_id is None:
        # Prefer a frame that actually has boxes, so the check is meaningful.
        with_boxes = {a["image_id"] for a in coco["annotations"]}
        candidates = [im for im in coco["images"] if im["id"] in with_boxes] or coco["images"]
        image = random.choice(candidates)
    else:
        image = next((im for im in coco["images"] if im["id"] == args.frame_id), None)
        if image is None:
            raise SystemExit(f"frame id {args.frame_id} not found in {args.split} split")

    categories = {c["id"]: c["name"] for c in coco["categories"]}
    anns = [a for a in coco["annotations"] if a["image_id"] == image["id"]]

    video, orig_frame = source_of(image["id"])
    source = f"{video} frame {orig_frame}" if video else "unknown video"
    print(f"{args.split} | {image['file_name']} (id {image['id']}) | "
          f"from {source} | {len(anns)} boxes")

    img_path = os.path.join(args.images_dir, image["file_name"])
    if not os.path.exists(img_path):
        raise SystemExit(
            f"image not found: {img_path}\n"
            "The frames are not shipped with the dataset — regenerate them with the "
            "data_processing pipeline, or pass --images-dir."
        )
    img = Image.open(img_path)

    # Pick a backend only now: a window if available, else a headless save.
    if args.out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, ax = plt.subplots(figsize=(14, 8))
    ax.imshow(img)

    for a in anns:
        x, y, w, h = a["bbox"]
        color = COLORS[(a["category_id"] - 1) % len(COLORS)]
        ax.add_patch(patches.Rectangle((x, y), w, h, linewidth=1.5,
                                       edgecolor=color, facecolor="none"))
        ax.text(x, y - 3, categories.get(a["category_id"], str(a["category_id"])),
                color="black", fontsize=8, fontweight="bold",
                bbox=dict(facecolor=color, edgecolor="none", pad=1))

    ax.set_title(f"{args.split} | {image['file_name']} (id {image['id']}) | "
                 f"from {source} | {len(anns)} boxes")
    ax.axis("off")
    plt.tight_layout()

    if args.out:
        plt.savefig(args.out, dpi=120, bbox_inches="tight")
        print(f"saved {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
