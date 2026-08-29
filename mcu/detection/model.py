import cv2
import numpy as np
import onnxruntime as rt


IMG_SZ=1280 
PADDING_COLOR=114


def _get_letterboxing_params(shape, new_shape=(IMG_SZ,IMG_SZ)):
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

    p = _get_letterboxing_params(shape)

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
    p = _get_letterboxing_params(orig_shape)
    x0, y0, r = p['left'], p['top'], p['r']
    new_rows = []

    for (x1, y1, x2, y2, score, class_id) in out:
        x1 = (x1 - x0) / r
        y1 = (y1 - y0) / r
        x2 = (x2 - x0) / r
        y2 = (y2 - y0) / r
        new_rows.append(np.array([x1, y1, x2, y2, score, class_id]))

    return np.vstack(new_rows)


class Model:
    def __init__(self, model_path: str, profile=False):
        if not profile:
            self.sess = rt.InferenceSession(model_path, providers=rt.get_available_providers())
        else:
            sess_options = rt.SessionOptions()
            sess_options.enable_profiling = True
            self.sess = rt.InferenceSession(model_path, sess_options, providers=rt.get_available_providers())

        self.profile = profile
        self.input_name = self.sess.get_inputs()[0].name

    def __call__(self, img: np.ndarray):
        pred = self.sess.run(None, {self.input_name: img})[0]
        # out is a matrix with rows [x1, y1, x2, y2, score, class_id]
        out = pred.reshape(-1, 6)
        return out

    def end_profiling(self) -> str:
        return self.sess.end_profiling()
