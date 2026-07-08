"""Convert the processed PMMA dataset (COCO) to an Ultralytics YOLO dataset.

Reads the remapped COCO splits produced by remap_labels.py under
PROCESSED_ANNOTATIONS_DIR and writes a YOLO-style tree under YOLO_DIR:

    yolo/
      images/{train,val,test}/<frame>.png   -> symlinks to the real frames
      labels/{train,val,test}/<frame>.txt    -> one box per line, normalised
      data.yaml                              -> Ultralytics dataset config

Each label line is  "<class> <xc> <yc> <w> <h>"  with a 0-based class index and
box coordinates normalised to [0, 1]. Images are symlinked (not copied) to keep
the tree tiny; because some processed/images/*.png are themselves symlinks into
raw_images/, we resolve each source to its real path so the YOLO symlink points
straight at the actual file instead of chaining through another link.

Run from anywhere:  python data_processing/convert_to_yolo.py
"""
import json
import os

import config


def symlink(src, dst):
    """Create/replace `dst` as a symlink to the real path of `src`."""
    if os.path.lexists(dst):
        os.remove(dst)
    # realpath resolves through processed/images symlinks to the actual frame.
    os.symlink(os.path.realpath(src), dst)


def coco_to_yolo_line(class_idx, bbox, img_w, img_h):
    """Turn a COCO [x, y, w, h] box into a normalised YOLO label line."""
    x, y, w, h = bbox
    xc = (x + w / 2) / img_w
    yc = (y + h / 2) / img_h
    return f"{class_idx} {xc:.6f} {yc:.6f} {w / img_w:.6f} {h / img_h:.6f}"


def build_class_index(categories):
    """Map COCO category id -> 0-based YOLO class index, ordered by id.

    Returns (id_to_index, names) where `names` is the class list in index order.
    """
    ordered = sorted(categories, key=lambda c: c["id"])
    id_to_index = {c["id"]: i for i, c in enumerate(ordered)}
    names = [c["name"] for c in ordered]
    return id_to_index, names


def convert_split(split, id_to_index):
    with open(os.path.join(config.FINAL_ANNOTATIONS_DIR, f"{split}.json")) as fh:
        data = json.load(fh)

    images_out = os.path.join(config.YOLO_IMAGES_DIR, split)
    labels_out = os.path.join(config.YOLO_LABELS_DIR, split)
    os.makedirs(images_out, exist_ok=True)
    os.makedirs(labels_out, exist_ok=True)

    # Group annotations by image so we can write one label file per frame.
    anns_by_image = {}
    for ann in data["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    linked = missing = boxes = 0
    for img in data["images"]:
        src = os.path.join(config.IMAGES_DIR, img["file_name"])
        if not os.path.exists(src):
            print(f"[{split}] WARNING: missing source image {src}, skipping")
            missing += 1
            continue

        symlink(src, os.path.join(images_out, img["file_name"]))
        linked += 1

        lines = [
            coco_to_yolo_line(
                id_to_index[a["category_id"]], a["bbox"], img["width"], img["height"]
            )
            for a in anns_by_image.get(img["id"], [])
        ]
        boxes += len(lines)

        # Write a label file for every frame; an empty one marks a background
        # (negative) image, which Ultralytics trains on happily.
        stem = os.path.splitext(img["file_name"])[0]
        with open(os.path.join(labels_out, f"{stem}.txt"), "w") as fh:
            fh.write("\n".join(lines))
            if lines:
                fh.write("\n")

    print(f"[{split}] {linked} images linked, {boxes} boxes, {missing} missing")


def write_data_yaml(names):
    """Write the Ultralytics data.yaml describing the dataset."""
    lines = [
        f"path: {config.YOLO_DIR}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
        *[f"  {i}: {name}" for i, name in enumerate(names)],
        "",
    ]
    with open(config.YOLO_DATA_YAML, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {config.YOLO_DATA_YAML}")


def main():
    os.makedirs(config.YOLO_DIR, exist_ok=True)

    # Categories are identical across splits; derive the class index from train.
    with open(os.path.join(config.FINAL_ANNOTATIONS_DIR, "train.json")) as fh:
        categories = json.load(fh)["categories"]
    id_to_index, names = build_class_index(categories)
    print("Classes:", {name: i for i, name in enumerate(names)})

    for split in ("train", "val", "test"):
        convert_split(split, id_to_index)
    write_data_yaml(names)


if __name__ == "__main__":
    main()
