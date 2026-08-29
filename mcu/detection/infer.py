from pathlib import Path
from time import perf_counter

import numpy as np
import cv2
import onnxruntime as rt
from sys import stderr

from model import IMG_SZ, Model, preprocess, postprocess


IMGDIR=Path('val_imgs/images')
RESULTSDIR=Path('results')
MODEL_PATH="weights/best_int8.onnx"
WARMUP=True
TIMEFILE=Path('times.yaml')
PROFILE=False


def warmup(model: Model, runs):
    for _ in range(runs):
        img = np.random.rand(1, 3, IMG_SZ, IMG_SZ).astype(np.float32)
        _ = model(img)


def profile():
    model = Model(MODEL_PATH, profile=True)

    warmup(model, 5)

    file = model.end_profiling()
    print(f"profile saved at {file}")


if __name__ == '__main__':
    if PROFILE:
        print("runnning in PROFILE mode")
        profile()
        exit(0)

    RESULTSDIR.mkdir(parents=True, exist_ok=True)

    sess_options = rt.SessionOptions()
    sess_options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_EXTENDED

    model = Model(MODEL_PATH)

    if WARMUP:
        warmup(model, 5)

    n = 0

    with open(TIMEFILE, 'w') as timefile:
        for imgfile in IMGDIR.iterdir():
            img = cv2.imread(str(imgfile))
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

            np.save(RESULTSDIR / f"{imgfile.stem}.npy", out)

            timefile.write(f"{imgfile.name}:\n")
            timefile.write(f"    t_pre: {t_pre}\n")
            timefile.write(f"    t_inf: {t_inf}\n")
            timefile.write(f"    t_post: {t_post}\n")

            total = t_pre + t_inf + t_post
            n += 1
            print(f"{n:4} [pre {t_pre:.2f}s inf {t_inf:.2f}s post {t_post:.2f}s total {total:.2f}s] {imgfile.name}", file=stderr)
