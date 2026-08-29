from time import perf_counter

import numpy as np

from model import Model, preprocess, warmup


MODEL = 'mobilenetv3_model_v2.onnx'
SRC_SHAPE = (74, 197)  # (w, h), median PA-100K crop
RUNS = 100


def random_img():
    return np.random.randint(0, 256, (SRC_SHAPE[1], SRC_SHAPE[0], 3), dtype=np.uint8)


if __name__ == '__main__':
    model = Model(MODEL)
    warmup(model)

    t_pre, t_inf, t_tot = [], [], []

    for _ in range(RUNS):
        img = random_img()

        t0 = perf_counter()
        x = preprocess(img)
        t1 = perf_counter()
        model(x)
        t2 = perf_counter()

        t_pre.append(t1 - t0)
        t_inf.append(t2 - t1)
        t_tot.append(t2 - t0)

    print(f"runs {RUNS}")
    print(f"median pre {np.median(t_pre) * 1e3:.2f}ms "
          f"inf {np.median(t_inf) * 1e3:.2f}ms "
          f"total {np.median(t_tot) * 1e3:.2f}ms")
    print(f"p95    pre {np.percentile(t_pre, 95) * 1e3:.2f}ms "
          f"inf {np.percentile(t_inf, 95) * 1e3:.2f}ms "
          f"total {np.percentile(t_tot, 95) * 1e3:.2f}ms")
