#!/usr/bin/env python3
"""Quick visual check: show the 1st, middle and last frame of a clip with boxes.

Reads the regenerated frames from images/ and the COCO annotations, then draws
the first, middle and last frame of the chosen clip's global-id range side by
side with their bounding boxes -- a fast sanity check that the frames line up
with the annotations before wrapping up.

Usage:
    python display_frames.py <key> [--out FILE]

    <key>   one of: 1, 2a, 2b, 3a, 3b
    --out   save the figure to FILE instead of opening a window
"""
import argparse
import glob
import json
import os

import matplotlib

import config

# key -> (label, global_lo, global_hi): the id range each clip occupies in images/.
CLIPS = {
    "1":  ("video_1",        0,     8999),
    "2a": ("video_2 part1",  20000, 24356),
    "2b": ("video_2 part2",  10000, 11698),
    "3a": ("video_3 part1",  30000, 36026),
    "3b": ("video_3 part2",  36052, 44637),
}

# Distinct color per category id (mirrors show_frame.py / verify_frame_indices.py).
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


def nearest_existing(target, lo, hi, images_dir):
    """Nearest id to `target` within [lo, hi] whose image exists, or None.

    Keeps the check robust if a clip lost a few frames at the edges (e.g. the
    video_3_part1 tail), so 'first'/'last' still land on a real frame.
    """
    for d in range(hi - lo + 1):
        for cand in (target + d, target - d):
            if lo <= cand <= hi and os.path.exists(
                    os.path.join(images_dir, f"{cand:06d}{config.IMAGE_EXT}")):
                return cand
    return None


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("key", choices=sorted(CLIPS), help="clip: 1, 2a, 2b, 3a, 3b")
    parser.add_argument("--images-dir", default=config.IMAGES_DIR,
                        help="folder holding the frames (default: images/)")
    parser.add_argument("--out", default=None,
                        help="save the figure here instead of showing a window")
    args = parser.parse_args()

    label, g_lo, g_hi = CLIPS[args.key]
    anns_by_image, categories = load_annotations()

    # first / middle / last, nudged to the nearest frame that actually exists
    targets = [("first", g_lo), ("middle", (g_lo + g_hi) // 2), ("last", g_hi)]
    picks = [(name, nearest_existing(t, g_lo, g_hi, args.images_dir))
             for name, t in targets]

    if args.out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (name, gid) in zip(axes, picks):
        if gid is None:
            ax.text(0.5, 0.5, f"no {name} frame\nin range", ha="center",
                    va="center", color="red", fontsize=11)
            ax.axis("off")
            continue

        from PIL import Image
        img = Image.open(os.path.join(args.images_dir, f"{gid:06d}{config.IMAGE_EXT}"))
        boxes = anns_by_image.get(gid, [])
        ax.imshow(img)
        for a in boxes:
            x, y, w, h = a["bbox"]
            color = COLORS[(a["category_id"] - 1) % len(COLORS)]
            ax.add_patch(patches.Rectangle((x, y), w, h, linewidth=1.2,
                                           edgecolor=color, facecolor="none"))
            ax.text(x, y - 3, categories.get(a["category_id"], str(a["category_id"])),
                    color="black", fontsize=6, fontweight="bold",
                    bbox=dict(facecolor=color, edgecolor="none", pad=0.5))
        ax.set_title(f"{name} | {gid:06d}{config.IMAGE_EXT} | {len(boxes)} boxes",
                     fontsize=10)
        ax.axis("off")
        print(f"{name:>6}: {gid:06d}{config.IMAGE_EXT}  ({len(boxes)} boxes)")

    fig.suptitle(f"video {args.key}  ({label})  ids {g_lo:06d}-{g_hi:06d}", fontsize=13)
    plt.tight_layout(rect=(0, 0, 1, 0.95))

    if args.out:
        plt.savefig(args.out, dpi=110, bbox_inches="tight")
        print(f"saved {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
