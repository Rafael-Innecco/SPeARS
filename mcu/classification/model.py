import cv2
import numpy as np
import onnxruntime as rt


IMG_H = 256
IMG_W = 110

def _letterbox(img: np.ndarray):
    """Pad an (H, W, C) image with black to the height:width aspect ratio, then
    resize it to height x width."""
    h, w = img.shape[:2]
    target_ar = IMG_H / IMG_W

    vert_pad = horz_pad = 0
    if h / w < target_ar:
        vert_pad = round(w * target_ar) - h
    elif h / w > target_ar:
        horz_pad = round(h / target_ar) - w

    left, top = horz_pad // 2, vert_pad // 2
    img = cv2.copyMakeBorder(
        img, top, vert_pad - top, left, horz_pad - left, cv2.BORDER_CONSTANT, value=0
    )
    return cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)


def _preprocess(img: np.ndarray):
    """Letterbox a BGR (H, W, C) uint8 image into a (1, C, H, W) float tensor in
    [0, 1], kept in BGR order like the Apple MobileViT checkpoints expect."""
    img = _letterbox(img).astype(np.float32) / 255.0
    return np.transpose(img, (2, 0, 1))[None]


class Model:
    def __init__(self, weights_path: str):
        self.sess = rt.InferenceSession(weights_path, providers=rt.get_available_providers())
        self.input_name = self.sess.get_inputs()[0].name

    def __call__(self, img: np.ndarray, threshold: float = 0.5) -> int:
        img = _preprocess(img)
        return self.infer(img, threshold)

    def infer(self, img: np.ndarray, threshold: float = 0.5) -> int:
        """ perform inferences on already preprocessed image"""
        logits = self.sess.run(None, {self.input_name: img})[0][0]
        prob = np.exp(logits[1]) / (np.exp(logits[1]) + np.exp(logits[0]))
        return prob > threshold
