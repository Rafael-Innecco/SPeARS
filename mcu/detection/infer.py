from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import cv2
import onnxruntime as rt
from sys import stderr


IMGDIR=Path('val_imgs/images')
RESULTSDIR=Path('results')
TARGET=1280 
PADDING_COLOR=114
MODEL="weights/best_int8.onnx"
WARMUP=True
TIMEFILE=Path('times.yaml')
PROFILE=False


def get_letterboxing_params(shape, new_shape=(TARGET,TARGET)):
    # letterboxing: resize to new_shape, and pad to keep aspect ratio
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))  # (w, h)
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]

    dw /= 2
    dh /= 2

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

    return {
        'top': top, 'bottom': bottom, 'left': left, 'right': right, 'r': r,
        'new_unpad': new_unpad,
    }


def preprocess(img):
    # letterboxing: resize to new_shape, and pad to keep aspect ratio
    shape = img.shape[:2]  # (h, w)

    p = get_letterboxing_params(shape)

    if shape[::-1] != p['new_unpad']:
        img = cv2.resize(img, p['new_unpad'], interpolation=cv2.INTER_LINEAR)

    img = cv2.copyMakeBorder(img, p['top'], p['bottom'], p['left'], p['right'],
                              cv2.BORDER_CONSTANT, value=(PADDING_COLOR,) * 3)

    # color conversion, normalize
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, axes=(2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img


def postprocess(out, orig_shape):
    p = get_letterboxing_params(orig_shape)
    x0, y0, r = p['left'], p['top'], p['r']
    new_rows = []

    for (x1, y1, x2, y2, score, class_id) in out:
        x1 = (x1 - x0) / r
        y1 = (y1 - y0) / r
        x2 = (x2 - x0) / r
        y2 = (y2 - y0) / r
        new_rows.append(np.array([x1, y1, x2, y2, score, class_id]))

    return np.vstack(new_rows)


def infer(sess, input_name, img):
    pred = sess.run(None, {input_name: img})[0]
    # out is a matrix with rows [x1, y1, x2, y2, score, class_id]
    out = pred.reshape(-1, 6)
    return out


def warmup(sess, input_name, runs):
    for _ in range(runs):
        img = np.random.rand(1, 3, TARGET, TARGET).astype(np.float32)
        _ = infer(sess, input_name, img)


def profile():
    sess_options = rt.SessionOptions()
    sess_options.enable_profiling = True
    sess = rt.InferenceSession(MODEL, sess_options, providers=rt.get_available_providers())
    input_name = sess.get_inputs()[0].name

    warmup(sess, input_name, 5)

    file = sess.end_profiling()
    print(f"profile saved at {file}")


if __name__ == '__main__':
    if PROFILE:
        print("runnning in PROFILE mode")
        profile()
        exit(0)

    RESULTSDIR.mkdir(parents=True, exist_ok=True)

    sess_options = rt.SessionOptions()
    sess_options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    sess = rt.InferenceSession(MODEL, providers=rt.get_available_providers())
    input_name = sess.get_inputs()[0].name

    if WARMUP:
        warmup(sess, input_name, 5)

    n = 0

    with open(TIMEFILE, 'w') as timefile:
        for imgfile in IMGDIR.iterdir():
            img = cv2.imread(str(imgfile))
            h, w = img.shape[:2]

            t_pre = perf_counter()
            img = preprocess(img)
            t_pre = perf_counter() - t_pre

            t_inf = perf_counter()
            out = infer(sess, input_name, img)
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
