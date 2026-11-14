import argparse

import numpy as np

from model import Model

from tqdm import tqdm


WARMUP=True
PROFILE=False
N_IMAGES=100
IMG_SHAPE=(1080, 1920, 3)
SEED=0


def warmup(model, n, rng):
    for _ in range(n):
        img = rng.integers(0, 256, IMG_SHAPE, dtype=np.uint8)
        _ = model(img)


def profile(model_path):
    model = Model(model_path, onnx_profile=True)

    warmup(model, 5, np.random.default_rng(SEED))

    file = model.end_onnx_profiling()
    print(f"profile saved at {file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="path to ONNX model, e.g. weights/v2.onnx")
    args = parser.parse_args()

    if PROFILE:
        print("runnning in PROFILE mode")
        profile(args.model)
        exit(0)

    model = Model(args.model)
    print(f"model {args.model}, input size {model.img_shape}")

    rng = np.random.default_rng(SEED)
    if WARMUP:
        warmup(model, 5, rng)
        model.reset_time_stats()

    for n in tqdm(range(1, N_IMAGES + 1)):
        img = rng.integers(0, 256, IMG_SHAPE, dtype=np.uint8)
        out = model(img)

    stats = model.get_time_stats()
    for key, stats in stats.items():
        print(f"[{key}]: median {stats['median']:.3f}s p95 {stats['p95']:.3f}s")
