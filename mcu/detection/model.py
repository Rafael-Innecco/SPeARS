import cv2
import numpy as np
import onnxruntime as rt
from time import perf_counter

PADDING_COLOR=114


def _get_letterboxing_params(shape, new_shape):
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


def _preprocess(img, new_shape):
    # letterboxing: resize to new_shape, and pad to keep aspect ratio
    shape = img.shape[:2]  # (h, w)

    p = _get_letterboxing_params(shape, new_shape)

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


def _postprocess(out, orig_shape, new_shape, conf):
    """filter boxes by min confidence and change coordinates from letterboxed
       image back to original image"""
    p = _get_letterboxing_params(orig_shape, new_shape)
    out = out[out[:, 4] > conf].copy()
    out[:, [0, 2]] = (out[:, [0, 2]] - p['left']) / p['r']
    out[:, [1, 3]] = (out[:, [1, 3]] - p['top']) / p['r']
    return out


class Model:
    def __init__(self, model_path: str, onnx_profile=False):
        if not onnx_profile:
            self.sess = rt.InferenceSession(model_path, providers=rt.get_available_providers())
        else:
            # onnx profiling
            sess_options = rt.SessionOptions()
            sess_options.enable_profiling = True
            self.sess = rt.InferenceSession(model_path, sess_options, providers=rt.get_available_providers())

        self.onnx_profile = onnx_profile
        model_input = self.sess.get_inputs()[0]
        self.input_name = model_input.name
        # input is NCHW, e.g. [1, 3, 960, 960]
        self.img_shape = tuple(model_input.shape[2:])  # (h, w)

        self.reset_time_stats()

    def __call__(self, img: np.ndarray, conf: float = 0.25) -> np.ndarray:
        # original h, w
        original_shape = img.shape[:2]

        t_pre = perf_counter()
        img = _preprocess(img, self.img_shape)
        t_pre = perf_counter() - t_pre

        t_inf = perf_counter()
        pred = self.sess.run(None, {self.input_name: img})[0]
        t_inf = perf_counter() - t_inf

        t_post = perf_counter()
        out = _postprocess(pred.reshape(-1, 6), original_shape, self.img_shape, conf)
        t_post = perf_counter() - t_post

        self.times['pre'].append(t_pre)
        self.times['infer'].append(t_inf)
        self.times['post'].append(t_post)
        self.times['total'].append(t_pre + t_inf + t_post)

        # out is a matrix with rows [x1, y1, x2, y2, score, class_id]
        return out

    def get_time_stats(self):
        stats = {}
        for key, values in self.times.items():
            v = np.array(values)
            stats[key] = {
                'median': np.median(v),
                'p95': np.percentile(v, 95),
            }
        
        return stats

    def reset_time_stats(self):
        self.times = { 'pre': [], 'infer': [], 'post': [], 'total': [] }

    def end_onnx_profiling(self) -> str:
        return self.sess.end_profiling()
