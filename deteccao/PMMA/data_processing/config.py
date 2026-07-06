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
