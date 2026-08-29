import numpy as np
import onnxruntime as rt


class Model:
    def __init__(self, model_path: str):
        self.sess = rt.InferenceSession(model_path, providers=rt.get_available_providers())
        self.input_name = self.sess.get_inputs()[0].name

    def __call__(self, img: np.ndarray):
        pred = self.sess.run(None, {self.input_name: img})[0]
        # out is a matrix with rows [x1, y1, x2, y2, score, class_id]
        out = pred.reshape(-1, 6)
        return out
