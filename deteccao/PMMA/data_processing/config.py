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
IMAGES_DIR = os.path.join(REPO_ROOT, "raw_images")
ANNOTATIONS_DIR = os.path.join(DATASET_DIR, "annotations")

# Source videos. Videos 1 and 3 are stereo (extract_frames keeps the left half);
# video 2 is already single-eye. Videos 2 and 3 ship as two parts covering
# different frame ranges.
VIDEO_1 = os.path.join(VIDEOS_DIR, "video_1.mp4")
VIDEO_2_PART1 = os.path.join(VIDEOS_DIR, "video_2_part1.mp4")
VIDEO_2_PART2 = os.path.join(VIDEOS_DIR, "video_2_part2.mp4")
VIDEO_3_PART1 = os.path.join(VIDEOS_DIR, "video_3_part1.mp4")
VIDEO_3_PART2 = os.path.join(VIDEOS_DIR, "video_3_part2.mp4")

# --- Label remapping (repo-root/processed) ---------------------------------
# Output of remap_labels.py: remapped annotations + inpainted/symlinked images.
PROCESSED_DIR = os.path.join(REPO_ROOT, "processed")
PROCESSED_IMAGES_DIR = os.path.join(PROCESSED_DIR, "images")
PROCESSED_ANNOTATIONS_DIR = os.path.join(PROCESSED_DIR, "annotations")

# The three COCO splits under ANNOTATIONS_DIR.
SPLITS = ("train", "val", "test")

# Sentinel: annotations of a class mapped to DELETE are dropped entirely.
DELETE = None

# Original category name -> new label (or DELETE). Several originals collapse
# onto the same new label; DELETE drops the annotation (and, for
# PushWheelEmpty, inpaints the object out of the image).
LABEL_MAP = {
    "PushWheelEmpty": DELETE,
    "Wheelchair":     "wheelchair",
    "PushWheel1":     DELETE,
    "Cane":           "cane",
    "Ped":            "pedestrian",
    "Walker_Walking": "walker",
    "Walker_Rest":    "walker",
    "PushWheel3":     "wheelchair",
    "PushWheel2":     "pedestrian",
}

# Class whose occurrences are erased from the image with cv2.inpaint.
INPAINT_CLASS = "PushWheelEmpty"

# If inpainting an INPAINT_CLASS occurrence would cover more than this fraction
# of any other (non-INPAINT_CLASS) original bounding box, the whole frame and
# its annotations are dropped instead of inpainted. Guards against erasing part
# of a genuine object that overlaps the removed one.
INPAINT_MAX_BOX_COVERAGE = 0.20
