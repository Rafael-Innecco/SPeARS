#!/usr/bin/env python3
"""One-pass frame extraction: source videos -> final images/ frames.

Replaces step_1 (OpenCV cut -> stereo split -> PNG dump) and step_2 (merge +
re-index) with a single ffmpeg pass per clip. ffmpeg decodes each clip once,
keeps only the frames in the wanted range, crops the left stereo half when
needed, and writes straight to images/<id>.png with the global COCO ids -- no
intermediate mp4s, no lossy re-encodes, no second copy.

Frame ranges are the physical source frames ADJUSTED by the per-clip offset
measured with verify_frame_indices.py, so the regenerated images stay aligned
with the existing annotations:

    clip   ffmpeg n-range   -> image ids       offset  crop
    v1     901  .. 9900        000000..008999    -1     left half
    v2a    0    .. 4356        020000..024356     0     none
    v2b    0    .. 1698        010000..011698     0     none
    v3a    1505 .. 7531        030000..036026    -3     left half
    v3b    0    .. 8585        036052..044637     0     left half

(ffmpeg n-range = original physical range - offset). ffmpeg's frame counter `n`
matches OpenCV's here -- that is exactly what verify_frame_indices.py checked.

Output names are 6-digit `<id>.png` (e.g. 030000.png) to match the COCO
file_names, so the frames drop straight into the annotated dataset.
"""
import os
import subprocess
import time

import config


def _as_ranges(ids):
    """Collapse a sorted id list into (lo, hi) runs for a compact report."""
    ranges = []
    for i in ids:
        if ranges and i == ranges[-1][1] + 1:
            ranges[-1][1] = i
        else:
            ranges.append([i, i])
    return [(lo, hi) for lo, hi in ranges]


def process_frames(video_path, start_frame, end_frame, start_id, end_id, stereo=False):
    """Extract source frames [start_frame, end_frame] to images/<id>.png.

    The frame range maps 1:1 onto the id range: start_frame -> start_id and
    end_frame -> end_id, so (end_frame - start_frame) must equal
    (end_id - start_id). With `stereo=True` only the left half of each frame is
    kept (the stereo left eye). Frames land in config.IMAGES_DIR as <id>.png.
    """
    n_frames = end_frame - start_frame + 1
    n_ids = end_id - start_id + 1
    if n_frames != n_ids:
        raise ValueError(
            f"{os.path.basename(video_path)}: frame span {n_frames} "
            f"({start_frame}..{end_frame}) != id span {n_ids} ({start_id}..{end_id})")

    os.makedirs(config.IMAGES_DIR, exist_ok=True)

    # select keeps only n in [start_frame, end_frame]; crop keeps the left eye.
    vf = f"select='between(n,{start_frame},{end_frame})'"
    if stereo:
        vf += ",crop=iw/2:ih:0:0"

    out_pattern = os.path.join(config.IMAGES_DIR, "%06d.png")
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-stats",
        "-i", video_path,
        "-vf", vf,
        "-vsync", "0",                 # write each selected frame exactly once
        "-frames:v", str(n_frames),    # stop decoding once the range is written
        "-start_number", str(start_id),
        out_pattern,
    ]

    crop = "left-crop" if stereo else "full frame"
    print(f"\n{os.path.basename(video_path)}: frames n={start_frame}..{end_frame} "
          f"({crop})\n  -> images/{start_id:06d}.png .. images/{end_id:06d}.png "
          f"({n_ids} frames)")

    started = time.time()
    subprocess.run(cmd, check=True)

    # Report ids that this run did not write (mtime guards against stale files
    # left by an earlier run masking a frame ffmpeg skipped). Missing frames are
    # normally a contiguous tail -- ffmpeg stops at EOF if the clip is shorter
    # than the requested range (e.g. video_3_part1's last few ids).
    fresh = started - 1.0
    missing = [i for i in range(start_id, end_id + 1)
               if not _is_fresh(os.path.join(config.IMAGES_DIR, f"{i:06d}.png"), fresh)]
    if missing:
        runs = ", ".join(f"{lo:06d}-{hi:06d}" if lo != hi else f"{lo:06d}"
                         for lo, hi in _as_ranges(missing))
        print(f"  ⚠️  {len(missing)}/{n_ids} missing: {runs}")
    else:
        print(f"  ✅ all {n_ids} frames written")
    return missing


def _is_fresh(path, since):
    """True if `path` exists and was written at/after `since` (this run)."""
    try:
        return os.path.getmtime(path) >= since
    except OSError:
        return False


# Each clip's ffmpeg frame range is already offset-adjusted (see module docstring):
#   ffmpeg n-range = original physical range - offset_from_verify_frame_indices
CLIPS = [
    # (source video,        start_frame, end_frame, start_id, end_id, stereo)  offset
    (config.VIDEO_1,        901,  9900, 0,     8999,  True),   # -1
    (config.VIDEO_2_PART1,  0,    4356, 20000, 24356, False),  #  0
    (config.VIDEO_2_PART2,  0,    1698, 10000, 11698, False),  #  0
    (config.VIDEO_3_PART1,  1505, 7531, 30000, 36026, True),   # -3
    (config.VIDEO_3_PART2,  0,    8585, 36052, 44637, True),   #  0
]


if __name__ == "__main__":
    total_missing = 0
    for clip in CLIPS:
        total_missing += len(process_frames(*clip))

    print(f"\nDone -> {config.IMAGES_DIR}")
    if total_missing:
        print(f"⚠️  {total_missing} frame id(s) missing across all clips "
              f"(annotations for those ids will have no image).")
    else:
        print("✅ every id in every range has an image.")
