#!/usr/bin/env python3
"""Sanity-check that ffmpeg frame indexing matches step_1's OpenCV output.

Before switching step_1 to a single fused ffmpeg pass (seek + select + left
crop), we need to confirm that ffmpeg's frame counter (`select='eq(n,P)'`) lands
on the exact same frame that step_1's OpenCV pipeline wrote to `images/`.
Variable-frame-rate / odd seam timestamps (video 3 especially) can offset the
counts, which would silently shift every annotation.

For a given clip this extracts the FIRST, MIDDLE and LAST frame of the range
with ffmpeg and shows them side by side with the corresponding frames already
in `images/` (produced by the current step_1 + step_2 pipeline):

    row 0: ffmpeg-extracted frame            (annotation boxes for its global id)
    row 1: images/ frame, shifted by --offset (its own annotation boxes)
    cols : first | middle | last

If ffmpeg agrees with OpenCV, the two rows are identical at --offset 0 and every
box hugs the same object. If they disagree, sweep --offset until the bottom
(images/) row lines up with the top (ffmpeg) row: the offset that makes the
scenes match — and drives the printed mean|diff| to ~0 — is the index shift.

Usage:
    python verify_frame_indices.py <key> [--offset N] [--out FILE]

    <key>      one of: 1, 2a, 2b, 3a, 3b
    --offset   add N to the images/ global id in the bottom row (default 0)
    --out      save the grid to FILE instead of opening a window
"""
import argparse
import glob
import json
import os
import subprocess
import tempfile

import matplotlib

import config

# key -> (source_video, global_lo, global_hi, phys_at_lo, crop_left)
#
# physical source frame = phys_at_lo + (global_id - global_lo)
#
# Ranges/offsets are taken from what step_1 + step_2 actually produce:
#   * video 1  : step_1 cuts from physical frame 900 (process_video(..., 900, 9000)).
#                NOTE: show_frame.py's ID_RANGES lists original_lo=0 for video 1,
#                which ignores this 900 offset -- exactly the kind of mismatch
#                this script exists to catch. The 900 here matches the real cut.
#   * video 2  : two parts, already single-eye (no crop), decoded straight to PNGs
#                and re-indexed into two disjoint global ranges.
#   * video 3  : two stereo parts, left half kept; part 1 starts at physical
#                frame VIDEO_3_PART1_START, part 2 resumes after the ~29-frame seam gap.
VIDEOS = {
    "1":  (config.VIDEO_1,       0,     8999,  900,                        True),
    "2a": (config.VIDEO_2_PART1, 20000, 24356, 0,                          False),
    "2b": (config.VIDEO_2_PART2, 10000, 11698, 0,                          False),
    "3a": (config.VIDEO_3_PART1, 30000, 36026, config.VIDEO_3_PART1_START, True),
    "3b": (config.VIDEO_3_PART2, 36052, 44637, 0,                          True),
}

# Distinct color per category id (mirrors show_frame.py).
COLORS = [
    "lime", "red", "deepskyblue", "yellow", "magenta",
    "orange", "cyan", "springgreen", "violet", "gold",
]


def load_annotations():
    """Merge train/val/test COCO files into image_id -> [anns] and id -> name."""
    anns_by_image = {}
    categories = {}
    for path in sorted(glob.glob(os.path.join(config.ANNOTATIONS_DIR, "*.json"))):
        with open(path) as f:
            coco = json.load(f)
        for c in coco.get("categories", []):
            categories[c["id"]] = c["name"]
        for a in coco.get("annotations", []):
            anns_by_image.setdefault(a["image_id"], []).append(a)
    return anns_by_image, categories


def ffmpeg_extract_frame(src, phys_frame, crop_left, out_path):
    """Extract a single frame by its 0-based decode index, optionally cropping
    the left stereo half -- the fused operation step_1 will move to."""
    vf = f"select='eq(n,{phys_frame})'"
    if crop_left:
        vf += ",crop=iw/2:ih:0:0"
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", src,
        "-vf", vf,
        "-frames:v", "1",
        "-vsync", "0",
        out_path,
    ]
    subprocess.run(cmd, check=True)
    if not os.path.exists(out_path):
        raise RuntimeError(f"ffmpeg produced no frame for index {phys_frame} of {src}")


def load(path):
    """Load an image, or None if it is missing (so a cell can show a placeholder)."""
    if not os.path.exists(path):
        return None
    from PIL import Image
    return Image.open(path).convert("RGB")


def draw(ax, img, anns, categories, title, placeholder=None):
    """Show an image with its bounding boxes, or a red placeholder if missing."""
    import matplotlib.patches as patches
    if img is None:
        ax.text(0.5, 0.5, placeholder or "missing", ha="center", va="center",
                color="red", fontsize=9, wrap=True)
    else:
        ax.imshow(img)
        for a in anns:
            x, y, w, h = a["bbox"]
            color = COLORS[(a["category_id"] - 1) % len(COLORS)]
            ax.add_patch(patches.Rectangle((x, y), w, h, linewidth=1.2,
                                           edgecolor=color, facecolor="none"))
            ax.text(x, y - 3, categories.get(a["category_id"], str(a["category_id"])),
                    color="black", fontsize=6, fontweight="bold",
                    bbox=dict(facecolor=color, edgecolor="none", pad=0.5))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def mean_abs_diff(a_img, b_img):
    """Mean absolute pixel difference, or None if either is missing / mismatched."""
    if a_img is None or b_img is None:
        return None
    import numpy as np
    a = np.asarray(a_img, dtype=np.int16)
    b = np.asarray(b_img, dtype=np.int16)
    if a.shape != b.shape:
        return None
    return float(np.abs(a - b).mean())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("key", choices=sorted(VIDEOS),
                        help="clip to check: 1, 2a, 2b, 3a, 3b")
    parser.add_argument("--offset", type=int, default=0,
                        help="add N to the images/ global id in the bottom row")
    parser.add_argument("--out", default=None,
                        help="save the grid here instead of showing a window")
    args = parser.parse_args()

    src, g_lo, g_hi, phys_at_lo, crop_left = VIDEOS[args.key]
    if not os.path.exists(src):
        raise SystemExit(f"source video not found: {src}")

    anns_by_image, categories = load_annotations()

    # Sample the 10th, middle and 10th-from-last frames (not the exact ends), so
    # a nonzero --offset still lands inside the clip's range on both edges.
    margin = 10
    global_ids = [g_lo + margin, (g_lo + g_hi) // 2, g_hi - margin]
    labels = ["10th", "middle", "10th-last"]

    if args.out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))

    with tempfile.TemporaryDirectory() as tmp:
        for col, (gid, label) in enumerate(zip(global_ids, labels)):
            phys = phys_at_lo + (gid - g_lo)
            bottom_gid = gid + args.offset

            # top row: ffmpeg extraction of the physical frame, boxes for gid
            ff_path = os.path.join(tmp, f"ffmpeg_{gid:06d}.png")
            try:
                ffmpeg_extract_frame(src, phys, crop_left, ff_path)
                ff_img, ff_err = load(ff_path), None
            except Exception as e:  # noqa: BLE001 - surface the reason on the plot
                ff_img, ff_err = None, str(e)

            # bottom row: images/ frame shifted by --offset, its own boxes
            gt_img = load(os.path.join(config.IMAGES_DIR, f"{bottom_gid:06d}.png"))

            diff = mean_abs_diff(ff_img, gt_img)
            diff_txt = f"mean|diff|={diff:.2f}" if diff is not None else "diff=n/a"
            print(f"{label:>6}: ffmpeg {os.path.basename(src)} phys {phys} (id {gid:06d})"
                  f"  vs  images/{bottom_gid:06d}.png  ->  {diff_txt}")

            # Draw the SAME annotations (the bottom/offset id) on both rows, so
            # sliding --offset shows whether the boxes start hugging objects in
            # the ffmpeg frame -- i.e. whether that offset improves alignment.
            boxes = anns_by_image.get(bottom_gid, [])
            draw(axes[0][col], ff_img, boxes, categories,
                 f"ffmpeg | {label} | phys {phys} (id {gid:06d})\n{diff_txt}",
                 placeholder=f"ffmpeg failed\n{ff_err}")
            draw(axes[1][col], gt_img, boxes, categories,
                 f"images/ | {label} | id {bottom_gid:06d}"
                 + (f"  (gid{args.offset:+d})" if args.offset else ""),
                 placeholder=f"missing\n{bottom_gid:06d}.png")

        crop_txt = "left-crop" if crop_left else "no crop"
        fig.suptitle(f"video {args.key}  ({os.path.basename(src)}, {crop_txt})  "
                     f"offset={args.offset:+d}  — top: ffmpeg, bottom: images/",
                     fontsize=13)
        plt.tight_layout(rect=(0, 0, 1, 0.96))

        if args.out:
            plt.savefig(args.out, dpi=110, bbox_inches="tight")
            print(f"saved {args.out}")
        else:
            plt.show()


if __name__ == "__main__":
    main()
