import os

import cv2 as cv
import numpy as np
import pandas as pd
import torch


SPLITS_FILES = {
    "train": "train.csv",
    "test": "test.csv",
    "val": "val.csv",
}


def _resolve_root(data_folder):
    candidates = [
        data_folder,
        os.path.join(data_folder, "PA-100K"),
        os.path.join(data_folder, "data", "PA-100K"),
    ]

    for root in candidates:
        if os.path.exists(os.path.join(root, "train.csv")):
            return root

    raise FileNotFoundError(
        f"Could not find PA-100K CSV files under: {data_folder}"
    )


def load_pa100k(data_folder):
    root = _resolve_root(data_folder)
    image_dir = os.path.join(root, "data")

    res = {}
    for split, filename in SPLITS_FILES.items():
        df = pd.read_csv(os.path.join(root, filename))
        df = df.rename(columns={"Image": "image_name"})
        df["image_path"] = df["image_name"].apply(lambda name: os.path.join(image_dir, name))
        res[split] = df

    return res


def load_image(image_path):
    image = cv.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    return torch.from_numpy(image).permute(2, 0, 1).float() / 255.0


if __name__ == "__main__":
    load_pa100k("./")
