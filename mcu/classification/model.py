import cv2
import numpy as np
import onnxruntime as rt


IMG_SHAPE = (128, 256)  # (w, h)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class Model:
    def __init__(self, weights_path: str):
        self.sess = rt.InferenceSession(weights_path, providers=rt.get_available_providers())
        self.input_name = self.sess.get_inputs()[0].name

    def __call__(self, img: np.ndarray) -> int:
        logits = self.sess.run(None, {self.input_name: img})[0]
        return int(logits.argmax())


def preprocess(img: np.ndarray):
    img = cv2.resize(img, IMG_SHAPE, interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return np.transpose(img, (2, 0, 1))[None]


def warmup(model: Model, runs=5):
    for _ in range(runs):
        model(np.random.rand(1, 3, IMG_SHAPE[1], IMG_SHAPE[0]).astype(np.float32))
