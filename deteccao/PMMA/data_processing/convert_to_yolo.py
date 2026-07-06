import os
from ultralytics.data.converter import convert_coco

import config

YOLO_DIR = os.path.join(config.REPO_ROOT, "yolo")

convert_coco(
    labels_dir=config.ANNOTATIONS_DIR,
    save_dir=YOLO_DIR,
    use_segments=True,
    use_keypoints=True,
)
