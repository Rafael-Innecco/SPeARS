"""Remap the COCO category labels for the PMMA mobility-aids dataset.

Reads the source annotation splits from ANNOTATIONS_DIR and writes remapped
copies to OUTPUT_ANNOTATIONS_DIR, applying config.LABEL_REMAP:

  * categories are renamed/merged according to LABEL_REMAP;
  * annotations mapped to None are dropped (bbox removed);
  * any frame containing a DROP_FRAME_LABELS category is removed entirely,
    together with all of its annotations.

Category ids are reassigned from config.NEW_CATEGORIES. Image and annotation
ids are left untouched.
"""
import json
import os

import config


def build_new_categories():
    """Return the output category list and a name -> new id lookup."""
    categories = []
    name_to_id = {}
    for idx, name in enumerate(config.NEW_CATEGORIES, start=1):
        categories.append({"id": idx, "name": name})
        name_to_id[name] = idx
    return categories, name_to_id


def remap_split(src_path, dst_path, new_categories, name_to_id):
    with open(src_path) as f:
        data = json.load(f)

    # Original category id -> original name.
    old_id_to_name = {c["id"]: c["name"] for c in data["categories"]}
    drop_frame_ids = {
        cid for cid, name in old_id_to_name.items()
        if name in config.DROP_FRAME_LABELS
    }

    # First pass: find frames to drop entirely.
    dropped_images = {
        ann["image_id"] for ann in data["annotations"]
        if ann["category_id"] in drop_frame_ids
    }

    # Second pass: rebuild annotations.
    new_annotations = []
    for ann in data["annotations"]:
        if ann["image_id"] in dropped_images:
            continue
        old_name = old_id_to_name[ann["category_id"]]
        new_name = config.LABEL_REMAP.get(old_name)
        if new_name is None:
            continue  # deleted label
        ann = dict(ann)
        ann["category_id"] = name_to_id[new_name]
        new_annotations.append(ann)

    new_images = [
        img for img in data["images"] if img["id"] not in dropped_images
    ]

    out = {
        "images": new_images,
        "annotations": new_annotations,
        "categories": new_categories,
    }
    with open(dst_path, "w") as f:
        json.dump(out, f)

    print(
        f"{os.path.basename(src_path)}: "
        f"{len(data['images'])} -> {len(new_images)} images "
        f"({len(dropped_images)} frames dropped), "
        f"{len(data['annotations'])} -> {len(new_annotations)} annotations"
    )


def main():
    os.makedirs(config.FINAL_ANNOTATIONS_DIR, exist_ok=True)
    new_categories, name_to_id = build_new_categories()

    for fname in sorted(os.listdir(config.ANNOTATIONS_DIR)):
        if not fname.endswith(".json"):
            continue
        src = os.path.join(config.ANNOTATIONS_DIR, fname)
        dst = os.path.join(config.FINAL_ANNOTATIONS_DIR, fname)
        remap_split(src, dst, new_categories, name_to_id)


if __name__ == "__main__":
    main()
