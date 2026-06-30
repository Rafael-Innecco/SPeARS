"""Shared paths for the PMMA data-processing pipeline.

Every step imports from here so the dataset location and the temporary
work area are defined in exactly one place. Intermediate artifacts
(cut/split clips, per-video frame dumps, the merged COCO file) are
written to a `tmp/` folder inside data_processing/.
"""
import os

# --- Dataset layout (repo-root/dataset) ------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)

DATASET_DIR = os.path.join(REPO_ROOT, "dataset")
VIDEOS_DIR = os.path.join(DATASET_DIR, "videos")
IMAGES_DIR = os.path.join(REPO_ROOT, "images")
ANNOTATIONS_DIR = os.path.join(DATASET_DIR, "annotations")

# Source videos shipped with the dataset.
VIDEO_1 = os.path.join(VIDEOS_DIR, "video_1.mp4")

# video 3 ships as two stereo clips. Step 1 extracts frames directly from each
# part (no join — joining corrupted the seam timestamps). The continuous
# annotation timeline (frames 0 .. VIDEO_3_NUM_FRAMES-1) maps onto the parts as:
#   * annotation frame 0 is part 1 physical frame VIDEO_3_PART1_START; part 1
#     supplies frames up to its last decoded frame.
#   * the two clips are NOT contiguous — ~29 frames of footage were lost where
#     the original was cut in two — so part 2's first decoded frame resumes the
#     timeline at annotation frame VIDEO_3_PART2_ANN_START. The annotation
#     frames that fall in that gap have no corresponding image.
VIDEO_3_PART1 = os.path.join(VIDEOS_DIR, "video_3_part1.mp4")
VIDEO_3_PART2 = os.path.join(VIDEOS_DIR, "video_3_part2.mp4")
VIDEO_3_PART1_START = 1505
VIDEO_3_PART2_ANN_START = 6056
VIDEO_3_NUM_FRAMES = 14638  # annotation frames 0-14637 (inclusive)

# video 2 ships as two clips covering non-contiguous original frame ranges.
# Unlike videos 1 and 3 these are already single-eye (left-half) frames, so
# step 1 decodes them straight to PNGs without a stereo split. The start
# constants restore the original frame_XXXXX.png numbering that the merge and
# annotation steps reference.
VIDEO_2_PART1 = os.path.join(VIDEOS_DIR, "video_2_part1.mp4")
VIDEO_2_PART2 = os.path.join(VIDEOS_DIR, "video_2_part2.mp4")
VIDEO_2_PART1_START = 1800  # part 1 covers original frames 1800-6156
VIDEO_2_PART2_START = 7301  # part 2 covers original frames 7301-8999

# --- Temporary work area (data_processing/tmp) ------------------------------
TMP_DIR = os.path.join(_HERE, "tmp")

# Per-video frame dumps written by step 1. Videos 1 and 3 keep the left
# stereo half; video 2 is already single-eye and is decoded as-is.
FRAMES_VIDEO_1_LEFT = os.path.join(TMP_DIR, "frames_video_1_left")
FRAMES_VIDEO_2 = os.path.join(TMP_DIR, "frames_video_2")
FRAMES_VIDEO_3_LEFT = os.path.join(TMP_DIR, "frames_video_3_left")

# Merged full-dataset COCO file (step 3 -> step 4).
MERGED_COCO_JSON = os.path.join(TMP_DIR, "merged_videos_coco.json")


def ensure_tmp_dir():
    """Create the temp work area if needed and return its path."""
    os.makedirs(TMP_DIR, exist_ok=True)
    return TMP_DIR
