import argparse
import json
import socket
import struct
from itertools import cycle
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
WINDOW = "MCU detections"
CLASS_COLORS = {
    "regular": (0, 200, 0),
    "elderly": (0, 0, 255),
    "mobility_aid": (255, 128, 0),
}
REGION_COLOR = (255, 255, 255)


def draw(img, detections, region):
    rx, ry = region[:2]
    if len(region) == 4:
        cv2.rectangle(img, region[:2], region[2:], REGION_COLOR, 2)
    for x1, y1, x2, y2, label in detections:
        color = CLASS_COLORS[label]
        cv2.rectangle(img, (rx + x1, ry + y1), (rx + x2, ry + y2), color, 2)
        cv2.putText(img, label, (rx + x1, ry + y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--region", type=int, nargs=4, default=[0, 0], metavar=("X1", "Y1", "X2", "Y2"))
    args = parser.parse_args()

    images = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in IMG_EXTS)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    with socket.create_server(("", args.port)) as server:
        print(f"waiting for MCU on port {args.port}")
        conn, addr = server.accept()
        print(f"MCU connected from {addr[0]}")
        with conn, conn.makefile("rwb") as stream:
            for path in cycle(images):
                data = path.read_bytes()
                stream.write(struct.pack(">I", len(data)) + data)
                stream.flush()
                response = stream.readline()
                if not response:
                    print("MCU disconnected")
                    break
                detections = json.loads(response)
                print(path.name, detections)

                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                cv2.imshow(WINDOW, draw(img, detections, args.region))
                if cv2.waitKey(1) == ord("q"):
                    break


if __name__ == '__main__':
    main()
