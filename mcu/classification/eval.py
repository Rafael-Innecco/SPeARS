import cv2
import numpy as np
import pandas as pd

from model import Model, preprocess, warmup


MODEL = 'mobilenetv3_model_v2.onnx'
DATA_ROOT = './'
LABEL = 'AgeOver60'
SEED = 42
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

    df = make_balanced_splits(DATA_ROOT, SEED)[1]
    images = df['image'].values
    labels = df[LABEL].values

    warmup(model)

    tp = fp = fn = 0

    for image, label in zip(images, labels):
        img = cv2.imdecode(np.frombuffer(image['bytes'], np.uint8), cv2.IMREAD_COLOR)
        pred = model(preprocess(img))

        tp += pred == 1 and label == 1
        fp += pred == 1 and label == 0
        fn += pred == 0 and label == 1

    f1 = 2 * tp / (2 * tp + fp + fn)

    print(f"n {len(labels)} f1 {f1:.4f}")
