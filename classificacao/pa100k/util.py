import pandas as pd
import cv2 as cv
import numpy as np

SPLITS_FILES = {
    "train": "data/train-00000-of-00001.parquet",
    "test": "data/test-00000-of-00001.parquet",
    "val": "data/val-00000-of-00001.parquet",
}


def load_pa100k(data_folder):
    splits = ["train", "test", "val"]

    res = {}
    for split in splits:
        df = pd.read_parquet(data_folder + SPLITS_FILES[split])
        df = df[["image_name", "split", "image", "AgeOver60"]]
        res[split] = df

    return res


if __name__ == "__main__":
    res = load_pa100k("./")
    print("train:")
    print(res["train"].shape)
    print(res["train"][res["train"]["AgeOver60"] == 1].shape)
    print("val")
    print(res["val"].shape)
    print(res["val"][res["val"]["AgeOver60"] == 1].shape)
    print("test")
    print(res["test"].shape)
    print(res["test"][res["test"]["AgeOver60"] == 1].shape)
