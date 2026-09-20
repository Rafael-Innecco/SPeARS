#!/usr/bin/env python3
"""One-pass frame extraction: source videos -> final images/ frames.

    clip   ffmpeg n-range   -> image ids       offset  crop
    v1     901  .. 9900        000000..008999    -1     left half
    v2a    0    .. 4356        020000..024356     0     none
    v2b    0    .. 1698        010000..011698     0     none
    v3a    1505 .. 7531        030000..036026    -3     left half
    v3b    0    .. 8585        036052..044637     0     left half

Output names are 6-digit `<id><config.IMAGE_EXT>` (e.g. 030000.jpg); the stem
matches the COCO file_names, so the frames drop straight into the annotated
dataset once the extension is swapped (config.frame_name).

`--fps N` keeps roughly N frames per second instead of every frame. The clips
run at different rates (v1 15.1, v2 25, v3a 12.6, v3b 13.1), so the keep-every-
Nth step is derived per clip from its measured rate. Kept frames keep their own
id, so the id sequence becomes sparse and still matches the annotations.

The test split is exempt from that thinning unless --downsample-test is given,
so test scores stay comparable across runs. Its ids come from test.json rather
than from a per-clip rule: test is all of v2a plus the tail of v3b.
"""
import argparse
import json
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


def process_frames(video_path, start_frame, end_frame, start_id, end_id,
                   stereo=False, step=1, always_keep=frozenset()):
    """Extract source frames [start_frame, end_frame] to images/<id>.jpg.

    The frame range maps 1:1 onto the id range: start_frame -> start_id and
    end_frame -> end_id, so (end_frame - start_frame) must equal
    (end_id - start_id). With `stereo=True` only the left half of each frame is
    kept (the stereo left eye). With `step` > 1 only every `step`-th frame of
    the range is written, each under its own id, except for the ids in
    `always_keep`, which are written whatever the step. Frames land in
    config.IMAGES_DIR as JPEG at config.JPEG_QUALITY.
    """
    n_frames = end_frame - start_frame + 1
    n_ids = end_id - start_id + 1
    if n_frames != n_ids:
        raise ValueError(
            f"{os.path.basename(video_path)}: frame span {n_frames} "
            f"({start_frame}..{end_frame}) != id span {n_ids} ({start_id}..{end_id})")

    os.makedirs(config.IMAGES_DIR, exist_ok=True)

    exempt = _as_ranges(sorted(i for i in always_keep if start_id <= i <= end_id))
    ids = [i for i in range(start_id, end_id + 1)
           if (i - start_id) % step == 0 or i in always_keep]

    # select keeps only n in [start_frame, end_frame]; crop keeps the left eye.
    vf = f"select='between(n,{start_frame},{end_frame})"
    if step > 1:
        keep = f"not(mod(n-{start_frame},{step}))"
        keep += "".join(
            f"+between(n,{start_frame + lo - start_id},{start_frame + hi - start_id})"
            for lo, hi in exempt)
        vf += f"*({keep})"
    vf += "'"
    if stereo:
        vf += ",crop=iw/2:ih:0:0"

    out_pattern = os.path.join(config.IMAGES_DIR, f"%06d{config.IMAGE_EXT}")
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-stats",
        "-i", video_path,
        "-vf", vf,
        "-vsync", "0",                 # write each selected frame exactly once
        "-frames:v", str(len(ids)),    # stop decoding once the range is written
        "-q:v", str(config.JPEG_QUALITY),
        "-start_number", str(start_id),
        out_pattern,
    ]

    crop = "left-crop" if stereo else "full frame"
    thin = f", 1 in {step}" if step > 1 else ""
    if step > 1 and exempt:
        thin += f" + {sum(hi - lo + 1 for lo, hi in exempt)} test"
    print(f"\n{os.path.basename(video_path)}: frames n={start_frame}..{end_frame} "
          f"({crop}{thin})\n  -> images/{ids[0]:06d}{config.IMAGE_EXT} .. "
          f"images/{ids[-1]:06d}{config.IMAGE_EXT} ({len(ids)} frames)")

    started = time.time()
    subprocess.run(cmd, check=True)

    # ffmpeg numbers output consecutively, so thinned runs need renumbering.
    fresh = started - 1.0
    if step > 1:
        for k in reversed(range(len(ids))):
            src, dst = _path(start_id + k), _path(ids[k])
            if src != dst and _is_fresh(src, fresh):
                os.replace(src, dst)

    # Report ids that this run did not write (mtime guards against stale files
    # left by an earlier run masking a frame ffmpeg skipped). Missing frames are
    # normally a contiguous tail -- ffmpeg stops at EOF if the clip is shorter
    # than the requested range (e.g. video_3_part1's last few ids).
    missing = [i for i in ids if not _is_fresh(_path(i), fresh)]
    if missing:
        runs = ", ".join(f"{lo:06d}-{hi:06d}" if lo != hi else f"{lo:06d}"
                         for lo, hi in _as_ranges(missing))
        print(f"  ⚠️  {len(missing)}/{len(ids)} missing: {runs}")
    else:
        print(f"  ✅ all {len(ids)} frames written")
    return missing


def _path(image_id):
    return os.path.join(config.IMAGES_DIR, f"{image_id:06d}{config.IMAGE_EXT}")


def _is_fresh(path, since):
    """True if `path` exists and was written at/after `since` (this run)."""
    try:
        return os.path.getmtime(path) >= since
    except OSError:
        return False


def source_fps(video_path):
    """Measured frame rate of `video_path` (frames / duration).

    r_frame_rate is the container timebase and reads 25 for every PMMA clip;
    only avg_frame_rate reflects the rate the frames were actually captured at.
    """
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0", video_path],
        check=True, capture_output=True, text=True).stdout.strip()
    num, _, den = out.partition("/")
    return float(num) / float(den or 1)


def split_ids(split):
    """Image ids belonging to `split`, read from its COCO annotations."""
    path = os.path.join(config.ANNOTATIONS_DIR, f"{split}.json")
    with open(path) as fh:
        return frozenset(int(os.path.splitext(img["file_name"])[0])
                         for img in json.load(fh)["images"])


CLIPS = [
    # (source video,        start_frame, end_frame, start_id, end_id, stereo)  offset
    (config.VIDEO_1,        901,         9900,      0,        8999,  True),   # -1
    (config.VIDEO_2_PART1,  0,           4356,      20000,    24356, False),  #  0
    (config.VIDEO_2_PART2,  0,           1698,      10000,    11698, False),  #  0
    (config.VIDEO_3_PART1,  1505,        7531,      30000,    36026, True),   # -3
    (config.VIDEO_3_PART2,  0,           8585,      36052,    44637, True),   #  0
]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fps", type=float, default=None,
                    help="keep about this many frames per second (default: all)")
    ap.add_argument("--downsample-test", action="store_true",
                    help="apply --fps to the test split too (default: keep it whole)")
    args = ap.parse_args()

    always_keep = frozenset()
    if args.fps and not args.downsample_test:
        always_keep = split_ids("test")

    total_missing = 0
    for video, start_frame, end_frame, start_id, end_id, stereo in CLIPS:
        step = 1
        if args.fps:
            fps = source_fps(video)
            step = max(1, round(fps / args.fps))
            print(f"\n{os.path.basename(video)}: {fps:.2f} fps / {args.fps} "
                  f"-> 1 in {step} ({fps / step:.2f} fps)")
        total_missing += len(process_frames(video, start_frame, end_frame,
                                            start_id, end_id, stereo, step,
                                            always_keep))

    print(f"\nDone -> {config.IMAGES_DIR}")
    if total_missing:
        print(f"⚠️  {total_missing} frame id(s) missing across all clips "
              f"(annotations for those ids will have no image).")
    else:
        print("✅ every id in every range has an image.")
