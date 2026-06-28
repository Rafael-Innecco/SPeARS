"""Shared paths for the PMMA data-processing pipeline.

Every step imports from here so the dataset location and the temporary
work area are defined in exactly one place. Intermediate artifacts
(joined video, cut/split clips, per-video frame dumps, the merged COCO
file) are written to a `tmp/` folder inside data_processing/.
"""
import os

# --- Dataset layout (repo-root/dataset) ------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)

DATASET_DIR = os.path.join(REPO_ROOT, "dataset")
VIDEOS_DIR = os.path.join(DATASET_DIR, "videos")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
RAW_ANNOTATIONS_DIR = os.path.join(DATASET_DIR, "raw_annotations")
ANNOTATIONS_DIR = os.path.join(DATASET_DIR, "annotations")

# Source videos shipped with the dataset.
VIDEO_1 = os.path.join(VIDEOS_DIR, "video_1.mp4")
VIDEO_3_PART1 = os.path.join(VIDEOS_DIR, "video_3_part1.mp4")
VIDEO_3_PART2 = os.path.join(VIDEOS_DIR, "video_3_part2.mp4")

# Pre-extracted video-2 frames shipped with the dataset (frame_XXXXX.png,
# 5-digit, original frame numbering). video 2's source video is not released.
VIDEO_2_FRAMES_DIR = os.path.join(IMAGES_DIR, "video_2")

# Raw CVAT annotation exports.
RAW_XML = {
    1: os.path.join(RAW_ANNOTATIONS_DIR, "video_1_annotations.xml"),
    2: os.path.join(RAW_ANNOTATIONS_DIR, "video_2_annotations.xml"),
    3: os.path.join(RAW_ANNOTATIONS_DIR, "video_3_annotations.xml"),
}

# Final, flat image folder that the COCO JSONs reference (000000.png ...).
# This is what training should point its img_folder at.
FRAMES_TOTAL_DIR = os.path.join(IMAGES_DIR, "all")

# --- Temporary work area (data_processing/tmp) ------------------------------
TMP_DIR = os.path.join(_HERE, "tmp")

# video_3 reassembled from its two shipped parts (step 0).
VIDEO_3_JOINED = os.path.join(TMP_DIR, "video_3.mp4")

# Per-video left-half frame dumps (step 1).
FRAMES_VIDEO_1_LEFT = os.path.join(TMP_DIR, "frames_video_1_left")
FRAMES_VIDEO_3_LEFT = os.path.join(TMP_DIR, "frames_video_3_left")

# Merged full-dataset COCO file (step 3 -> step 4).
MERGED_COCO_JSON = os.path.join(TMP_DIR, "merged_videos_coco.json")


def ensure_tmp_dir():
    """Create the temp work area if needed and return its path."""
    os.makedirs(TMP_DIR, exist_ok=True)
    return TMP_DIR
