import argparse

import numpy as np

from camera import NetworkCamera
from classification.model import Model as ClassificationModel
from detection.model import Model as DetectionModel

DETECTION_WEIGHTS = "detection/weights/best_int8.onnx"
CLASSIFICATION_WEIGHTS = "classification/mobilevit_unfrozen.onnx"
DETECTION_THRESHOLD = 0.25
CLASSIFICATION_THRESHOLD = 0.4745004177093506

MOBILITY_AID_CLASSES = [
  "person",
  "wheelchair",
  "rollator",
  "crutch",
  "cane",
]


class Detector:
    def __init__(self, img_size, region=None):
        width, height = img_size
        self.region = region or (0, 0, width, height)
        self.detector = DetectionModel(DETECTION_WEIGHTS)
        self.classifier = ClassificationModel(CLASSIFICATION_WEIGHTS)

    def __call__(self, img, dthresh, cthresh):
        x1, y1, x2, y2 = self.region
        img = img[y1:y2, x1:x2]
        height, width = img.shape[:2]

        detections = []
        for *box, _, class_id in self.detector(img, dthresh):
            box = np.clip(box, 0, [width, height, width, height]).astype(int).tolist()
            detections.append([*box, self._label(img, box, int(class_id), cthresh)])
        return detections

    def _label(self, img, box, class_id, cthresh):
        if MOBILITY_AID_CLASSES[class_id] != "person":
            return "mobility_aid"
        x1, y1, x2, y2 = box
        return "elderly" if self.classifier(img[y1:y2, x1:x2], cthresh) else "regular"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--region", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--classif-thresh", type=float, default=CLASSIFICATION_THRESHOLD)
    args = parser.parse_args()

    camera = NetworkCamera(args.host, args.port)
    frame = camera.read()
    detector = Detector(frame.shape[1::-1], args.region)

    while frame is not None:
        detections = detector(frame, DETECTION_THRESHOLD, args.classif_thresh)
        camera.send(detections)
        print(detections)
        frame = camera.read()


if __name__ == '__main__':
    main()
