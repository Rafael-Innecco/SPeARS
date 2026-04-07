import pandas as pd
import cv2 as cv
import numpy as np

SPLITS_FILES = {
    "train": "data/train-00000-of-00001.parquet",
    "test": "data/test-00000-of-00001.parquet",
    "val": "data/val-00000-of-00001.parquet",
}

DATA_FOLDER = "./PA-100K/"


def load_pa100k(data_folder):
    splits = ["train", "test", "val"]

    res = {}
    for split in splits:
        df = pd.read_parquet(data_folder + SPLITS_FILES[split])
        df = df[["image_name", "split", "image", "AgeOver60"]]
        res[split] = df

    return res


if __name__ == "__main__":
    load_pa100k("./")
