import json
import socket
import struct

import cv2
import numpy as np


class NetworkCamera:
    """network camera to mock the rapsberry's camera for demonstration purposes.
       PC sends images over network"""
    def __init__(self, host, port):
        self.stream = socket.create_connection((host, port)).makefile('rwb')

    def read(self):
        header = self.stream.read(4)
        if len(header) < 4:
            return None
        size, = struct.unpack('>I', header)
        data = self.stream.read(size)
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    def send(self, detections):
        self.stream.write(json.dumps(detections).encode() + b'\n')
        self.stream.flush()
