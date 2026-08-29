from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from model import Model, preprocess, IMG_SHAPE


MODEL = 'mobilenetv3_model_v2.onnx'
DATA = 'val-00000-of-00001.parquet'
LABEL = 'AgeOver60'
SPLITS_FILES = {
    "train": "data/train-00000-of-00001.parquet",
    "test": "data/test-00000-of-00001.parquet",
    "val": "data/val-00000-of-00001.parquet",
}


def warmup(model: Model, runs=5):
    for _ in range(runs):
        model(np.random.rand(1, 3, IMG_SHAPE[1], IMG_SHAPE[0]).astype(np.float32))


def load_pa100k(data_folder):
    splits = ["train", "test", "val"]

    res = {}
    for split in splits:
        df = pd.read_parquet(data_folder + SPLITS_FILES[split])
        df = df[["image_name", "split", "image", "AgeOver60"]]
        res[split] = df

    return res


def make_balanced_splits(data_root, seed):
    """Re-split PA-100K with equal AgeOver60 0/1 counts, preserving the original split ratios."""
    splits = load_pa100k(data_root)
    train_set, val_set, test_set = splits["train"], splits["val"], splits["test"]

    all_splits = pd.concat([train_set, val_set, test_set], ignore_index=True)
    over60 = all_splits[all_splits["AgeOver60"] == 1]
    under60 = all_splits[all_splits["AgeOver60"] == 0].sample(
        n=len(over60), random_state=seed
    )

    balanced = pd.concat([over60, under60], ignore_index=True)
    balanced = balanced.sample(frac=1, random_state=seed).reset_index(drop=True)

    train_frac = len(train_set) / len(all_splits)
    val_frac = len(val_set) / len(all_splits)
    n = len(balanced)
    n_train = int(round(n * train_frac))
    n_val = int(round(n * val_frac))

    return (
        balanced.iloc[:n_train].reset_index(drop=True),
        balanced.iloc[n_train:n_train + n_val].reset_index(drop=True),
        balanced.iloc[n_train + n_val:].reset_index(drop=True),
    )


if __name__ == '__main__':
    model = Model(MODEL)

    df = make_balanced_splits("./", 42)[1]
    images = df['image'].values
    labels = df[LABEL].values

    warmup(model)

    t_pre, t_inf, t_tot = [], [], []
    tp = fp = fn = 0

    for image, label in zip(images, labels):
        img = cv2.imdecode(np.frombuffer(image['bytes'], np.uint8), cv2.IMREAD_COLOR)

        t0 = perf_counter()
        x = preprocess(img)
        t1 = perf_counter()
        pred = model(x)
        t2 = perf_counter()

        t_pre.append(t1 - t0)
        t_inf.append(t2 - t1)
        t_tot.append(t2 - t0)

        tp += pred == 1 and label == 1
        fp += pred == 1 and label == 0
        fn += pred == 0 and label == 1

    f1 = 2 * tp / (2 * tp + fp + fn)

    print(f"n {len(labels)} f1 {f1:.4f}")
    print(f"median pre {np.median(t_pre) * 1e3:.2f}ms "
          f"inf {np.median(t_inf) * 1e3:.2f}ms "
          f"total {np.median(t_tot) * 1e3:.2f}ms")
