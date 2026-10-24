from time import perf_counter

import numpy as np
from sys import stderr

from model import IMG_SZ, Model, preprocess, postprocess


MODEL_PATH="weights/best_int8.onnx"
WARMUP=True
PROFILE=False
N_IMAGES=100
IMG_SHAPE=(1080, 1920, 3)
SEED=0


def warmup(model: Model, runs):
    for _ in range(runs):
        img = np.random.rand(1, 3, IMG_SZ, IMG_SZ).astype(np.float32)
        _ = model(img)


def profile():
    model = Model(MODEL_PATH, profile=True)

    warmup(model, 5)

    file = model.end_profiling()
    print(f"profile saved at {file}")


def print_table(n_images, intervals):
    print(f"{'Interval':>10}{'N':>7}{'Median(s)':>13}{'P95(s)':>11}")

    for key, values in intervals.items():
        v = np.array(values)
        print(f"{key:>10}{len(v):>7}{np.median(v):>13.2f}"
              f"{np.percentile(v, 95):>11.2f}")

    print(f"\nimages: {n_images}")


if __name__ == '__main__':
    if PROFILE:
        print("runnning in PROFILE mode")
        profile()
        exit(0)

    model = Model(MODEL_PATH)

    if WARMUP:
        warmup(model, 5)

    rng = np.random.default_rng(SEED)
    intervals = {'t_pre': [], 't_inf': [], 't_post': [], 'total': []}

    for n in range(1, N_IMAGES + 1):
        img = rng.integers(0, 256, IMG_SHAPE, dtype=np.uint8)
        h, w = img.shape[:2]

        t_pre = perf_counter()
        img = preprocess(img)
        t_pre = perf_counter() - t_pre

        t_inf = perf_counter()
        out = model(img)
        t_inf = perf_counter() - t_inf

        t_post = perf_counter()
        out = postprocess(out, (h, w))
        t_post = perf_counter() - t_post

        total = t_pre + t_inf + t_post
        for key, value in zip(intervals, (t_pre, t_inf, t_post, total)):
            intervals[key].append(value)

        print(f"{n:4} [pre {t_pre:.2f}s inf {t_inf:.2f}s post {t_post:.2f}s total {total:.2f}s]", file=stderr)

    print_table(N_IMAGES, intervals)
