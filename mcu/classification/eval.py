import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from model import Model, preprocess, warmup


MODEL = 'mobilevit_unfrozen.onnx'
THRESHOLD = 0.4745004177093506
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


if __name__ == '__main__':
    model = Model(MODEL, threshold=THRESHOLD)

    df = load_pa100k(DATA_ROOT)["test"]
    print(f"eval with {len(df)} images")

    images = df['image'].values
    labels = df[LABEL].values

    warmup(model)

    tp = tn = fp = fn = 0

    for image, label in tqdm(zip(images, labels)):
        img = cv2.imdecode(np.frombuffer(image['bytes'], np.uint8), cv2.IMREAD_COLOR)
        pred = model(preprocess(img))

        tp += pred == 1 and label == 1
        fp += pred == 1 and label == 0
        tn += pred == 0 and label == 0
        fn += pred == 0 and label == 1

    recall = tp / (tp + fn)
    fpr = fp / (fp + tn)

    print(f"n {len(labels)} recall = {recall:.4f} fpr = {fpr:.4f}")
