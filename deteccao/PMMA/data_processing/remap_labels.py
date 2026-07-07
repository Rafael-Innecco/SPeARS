"""Remap the PMMA dataset labels and clean the images.

For each COCO split (train/val/test) under ANNOTATIONS_DIR this script:

  * renames categories per config.LABEL_MAP, collapsing several originals onto
    the same new label and dropping any annotation whose class maps to DELETE;
  * writes the remapped COCO json to PROCESSED_ANNOTATIONS_DIR;
  * for every referenced frame, materialises an image in PROCESSED_IMAGES_DIR:
      - frames containing the INPAINT_CLASS ("PushWheelEmpty") are inpainted
        with cv2.inpaint so the object is erased from the scene, UNLESS the
        inpaint would cover more than INPAINT_MAX_BOX_COVERAGE of another
        original box, in which case the frame and its annotations are dropped;
      - all other frames are symlinked to the original in raw_images/.

Run from anywhere:  python data_processing/remap_labels.py
"""
import json
import os

import cv2
import numpy as np

import config

# Radius passed to cv2.inpaint, and how many pixels to grow each box so the
# object's soft edges are covered by the mask.
INPAINT_RADIUS = 3
MASK_DILATE = 4


def build_category_maps(categories):
    """Return (old_id -> new_name_or_DELETE, new_categories list, name->id).

    New category ids are assigned in first-appearance order of LABEL_MAP.
    """
    old_id_to_new_name = {}
    for cat in categories:
        if cat["name"] not in config.LABEL_MAP:
            raise KeyError(f"category {cat['name']!r} missing from LABEL_MAP")
        old_id_to_new_name[cat["id"]] = config.LABEL_MAP[cat["name"]]

    new_name_to_id = {}
    new_categories = []
    for new_name in config.LABEL_MAP.values():
        if new_name is config.DELETE or new_name in new_name_to_id:
            continue
        new_id = len(new_name_to_id) + 1
        new_name_to_id[new_name] = new_id
        new_categories.append({"id": new_id, "name": new_name})

    return old_id_to_new_name, new_categories, new_name_to_id


def inpaint_mask(height, width, boxes):
    """Build the uint8 inpaint mask for `boxes` (COCO [x, y, w, h]).

    Each box is grown by MASK_DILATE px so the object's soft edges are covered.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    for x, y, bw, bh in boxes:
        x0 = max(0, int(np.floor(x)) - MASK_DILATE)
        y0 = max(0, int(np.floor(y)) - MASK_DILATE)
        x1 = min(width, int(np.ceil(x + bw)) + MASK_DILATE)
        y1 = min(height, int(np.ceil(y + bh)) + MASK_DILATE)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 255
    return mask


def max_box_coverage(mask, boxes):
    """Largest fraction of any box in `boxes` covered by the inpaint `mask`.

    Coverage is masked pixels inside the box over the box's original area, so
    the denominator is the untouched original annotation.
    """
    h, w = mask.shape
    worst = 0.0
    for x, y, bw, bh in boxes:
        area = bw * bh
        if area <= 0:
            continue
        x0 = max(0, int(np.floor(x)))
        y0 = max(0, int(np.floor(y)))
        x1 = min(w, int(np.ceil(x + bw)))
        y1 = min(h, int(np.ceil(y + bh)))
        if x1 <= x0 or y1 <= y0:
            continue
        covered = int(np.count_nonzero(mask[y0:y1, x0:x1]))
        worst = max(worst, covered / area)
    return worst


def symlink(src, dst):
    """Create/replace `dst` as a symlink to absolute `src`."""
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def process_split(split, inpaint_cat_id, old_id_to_new_name, new_name_to_id):
    with open(os.path.join(config.ANNOTATIONS_DIR, f"{split}.json")) as fh:
        data = json.load(fh)

    # Group original annotations by image id.
    anns_by_image = {}
    for ann in data["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    # Materialise images, deciding per frame whether to inpaint, symlink, or
    # drop it (when inpainting would eat too much of another box).
    inpainted = symlinked = dropped = 0
    dropped_ids = set()
    kept_images = []
    for img in data["images"]:
        dst = os.path.join(config.PROCESSED_IMAGES_DIR, img["file_name"])
        src = os.path.join(config.IMAGES_DIR, img["file_name"])
        anns = anns_by_image.get(img["id"], [])
        inpaint_bxs = [a["bbox"] for a in anns if a["category_id"] == inpaint_cat_id]

        if not inpaint_bxs:
            symlink(src, dst)
            symlinked += 1
            kept_images.append(img)
            continue

        mask = inpaint_mask(img["height"], img["width"], inpaint_bxs)
        other_bxs = [a["bbox"] for a in anns if a["category_id"] != inpaint_cat_id]
        if max_box_coverage(mask, other_bxs) > config.INPAINT_MAX_BOX_COVERAGE:
            # Drop the frame entirely; clear any stale output from prior runs.
            if os.path.lexists(dst):
                os.remove(dst)
            dropped_ids.add(img["id"])
            dropped += 1
            continue

        image = cv2.imread(src)
        if image is None:
            raise FileNotFoundError(f"could not read image {src}")
        cv2.imwrite(dst, cv2.inpaint(image, mask, INPAINT_RADIUS, cv2.INPAINT_TELEA))
        inpainted += 1
        kept_images.append(img)

    # Remap / drop annotations (dropping those of dropped frames and DELETE
    # classes).
    new_annotations = []
    for ann in data["annotations"]:
        if ann["image_id"] in dropped_ids:
            continue
        new_name = old_id_to_new_name[ann["category_id"]]
        if new_name is config.DELETE:
            continue
        ann = dict(ann)
        ann["category_id"] = new_name_to_id[new_name]
        new_annotations.append(ann)

    data["images"] = kept_images
    data["annotations"] = new_annotations
    data["categories"] = [
        {"id": i, "name": n} for n, i in new_name_to_id.items()
    ]

    out = os.path.join(config.PROCESSED_ANNOTATIONS_DIR, f"{split}.json")
    with open(out, "w") as fh:
        json.dump(data, fh)

    print(
        f"[{split}] images: {inpainted} inpainted, {symlinked} symlinked, "
        f"{dropped} dropped | annotations: {len(new_annotations)} kept"
    )


def main():
    os.makedirs(config.PROCESSED_IMAGES_DIR, exist_ok=True)
    os.makedirs(config.PROCESSED_ANNOTATIONS_DIR, exist_ok=True)

    # Category maps are identical across splits; derive them once from train.
    with open(os.path.join(config.ANNOTATIONS_DIR, "train.json")) as fh:
        categories = json.load(fh)["categories"]
    old_id_to_new_name, new_categories, new_name_to_id = build_category_maps(categories)

    inpaint_cat_id = next(
        c["id"] for c in categories if c["name"] == config.INPAINT_CLASS
    )

    print("New categories:", {c["name"]: c["id"] for c in new_categories})
    for split in config.SPLITS:
        process_split(split, inpaint_cat_id, old_id_to_new_name, new_name_to_id)


if __name__ == "__main__":
    main()
