import numpy as np

from model import Model

from tqdm import tqdm


MODEL_PATH="weights/best_int8.onnx"
WARMUP=True
PROFILE=False
N_IMAGES=100
IMG_SHAPE=(1080, 1920, 3)
SEED=0

def profile():
    model = Model(MODEL_PATH, onnx_profile=True)

    warmup(model, 5)

    file = model.end_onnx_profiling()
    print(f"profile saved at {file}")


if __name__ == '__main__':
    if PROFILE:
        print("runnning in PROFILE mode")
        profile()
        exit(0)

    model = Model(MODEL_PATH)

    rng = np.random.default_rng(SEED)
    if WARMUP:
        for _ in range(5):
            img = rng.integers(0, 256, IMG_SHAPE, dtype=np.uint8)
            _ = model(img)

    intervals = {'t_pre': [], 't_inf': [], 't_post': [], 'total': []}

    for n in tqdm(range(1, N_IMAGES + 1)):
        img = rng.integers(0, 256, IMG_SHAPE, dtype=np.uint8)
        h, w = img.shape[:2]

        out = model(img)

    stats = model.get_time_stats()
    for key, stats in stats.items():
        print(f"[{key}]: median {stats['median']:.3f}s p95 {stats['p95']:.3f}s")
