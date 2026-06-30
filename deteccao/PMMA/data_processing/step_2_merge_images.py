"""Step 2 — merge the per-video frames into one flat, re-indexed folder.

Frames from videos 1, 2, and 3 (all extracted to temp by step 1) are copied
into a single folder and renamed to the global image IDs used by the COCO
annotations:

    video 1   frames 0-8999     -> 000000-008999
    video 2   frames 7301-8999  -> 010000-011698
    video 2   frames 1800-6156  -> 020000-024356
    video 3   frames 0-14637    -> 030000-044637

Source frames are 5-digit `frame_XXXXX.png`; outputs are 6-digit `NNNNNN.png`.

Note: video 3 has a ~29-frame gap near the part1/part2 seam (footage lost when
the clip was cut in two — see config.VIDEO_3_PART2_ANN_START). Those annotation
frames have no source image, so a handful of "missing file" lines for video 3
around id 036027-036055 are expected, not an error.
"""
import os
import shutil

import config

# Each entry: copy frames [start, end] from src_dir, shifting indices so that
# `start` maps to `new_start` (and renaming to the 6-digit global ID).
copy_plan = [
    {"src_dir": config.FRAMES_VIDEO_1_LEFT, "start": 0,    "end": 8999,  "new_start": 0},
    {"src_dir": config.FRAMES_VIDEO_2,      "start": 7301, "end": 8999,  "new_start": 10000},
    {"src_dir": config.FRAMES_VIDEO_2,      "start": 1800, "end": 6156,  "new_start": 20000},
    {"src_dir": config.FRAMES_VIDEO_3_LEFT, "start": 0,    "end": 14637, "new_start": 30000},
]

output_dir = config.IMAGES_DIR
os.makedirs(output_dir, exist_ok=True)

copied = 0
missing = 0
for task in copy_plan:
    src = task["src_dir"]
    offset = task["new_start"] - task["start"]
    for i in range(task["start"], task["end"] + 1):
        src_path = os.path.join(src, f"frame_{i:05d}.png")
        dst_path = os.path.join(output_dir, f"{i + offset:06d}.png")

        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)
            copied += 1
        else:
            missing += 1
            print(f"⚠️ Missing file: {src_path}")

print(f"✅ Frames merged into {output_dir}")
print(f"   copied: {copied}, missing: {missing}")
