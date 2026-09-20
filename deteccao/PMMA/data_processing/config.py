"""Shared paths for the PMMA data-processing pipeline.

extract_frames.py and display_frames.py import from here so the dataset
location is defined in exactly one place. 
"""
import os

# --- Dataset layout (repo-root/dataset) ------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)

DATASET_DIR = os.path.join(REPO_ROOT, "dataset")
VIDEOS_DIR = os.path.join(DATASET_DIR, "videos")
ANNOTATIONS_DIR = os.path.join(DATASET_DIR, "annotations")

# Source videos. Videos 1 and 3 are stereo (extract_frames keeps the left half);
# video 2 is already single-eye. Videos 2 and 3 ship as two parts covering
# different frame ranges.
VIDEO_1 = os.path.join(VIDEOS_DIR, "video_1.mp4")
VIDEO_2_PART1 = os.path.join(VIDEOS_DIR, "video_2_part1.mp4")
VIDEO_2_PART2 = os.path.join(VIDEOS_DIR, "video_2_part2.mp4")
VIDEO_3_PART1 = os.path.join(VIDEOS_DIR, "video_3_part1.mp4")
VIDEO_3_PART2 = os.path.join(VIDEOS_DIR, "video_3_part2.mp4")

# --- Frame Extraction (extract_frames.py) ----------------------------------
IMAGES_DIR = os.path.join(REPO_ROOT, "images")
IMAGE_EXT = ".jpg"

# ffmpeg -q:v scale for the extracted frames: 2 is visually lossless, 31 worst.
JPEG_QUALITY = 2


def frame_name(file_name):
    """COCO file_name -> the name the extracted frame actually has on disk.

    The annotations were authored against PNG frames; extract_frames.py writes
    JPEG, so every consumer of a COCO file_name goes through here.
    """
    return os.path.splitext(file_name)[0] + IMAGE_EXT

# --- Label remapping (remap_labels.py) -------------------------------------
# Destination for the remapped COCO annotations.
FINAL_ANNOTATIONS_DIR = os.path.join(REPO_ROOT, "annotations")

# Original category name -> new category name. A value of None deletes the
# annotation (its bounding box is dropped) without touching the frame.
LABEL_REMAP = {
    "PushWheelEmpty": None,
    "Wheelchair": "wheelchair",
    "PushWheel1": None,
    "Cane": "cane",
    "Ped": "person",
    "Walker_Walking": "rollator",
    "Walker_Rest": "rollator",
    "PushWheel3": "wheelchair",
    "PushWheel2": "person",
}

# Any frame containing one of these original labels is dropped entirely: the
# image and all of its annotations are excluded from the output.
DROP_FRAME_LABELS = {"PushWheelEmpty"}

# Ordered list of output category names; index defines the new category id.
NEW_CATEGORIES = ["person", "wheelchair", "rollator", "crutch", "cane"]

# --- YOLO conversion (convert_to_yolo.py) ----------------------------------
YOLO_DIR = os.path.join(REPO_ROOT, "yolo")
YOLO_IMAGES_DIR = os.path.join(YOLO_DIR, "images")
YOLO_LABELS_DIR = os.path.join(YOLO_DIR, "labels")
YOLO_DATA_YAML = os.path.join(YOLO_DIR, "dataset.yaml")

# --- Tiling / recompression (slice_dataset.py) -----------------------------
YOLO_TILED_DIR = os.path.join(REPO_ROOT, "yolo_tiled")
YOLO_TILED_IMAGES_DIR = os.path.join(YOLO_TILED_DIR, "images")
YOLO_TILED_LABELS_DIR = os.path.join(YOLO_TILED_DIR, "labels")
