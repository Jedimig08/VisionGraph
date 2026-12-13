"""Publish annotated frames as a refreshed JPEG for browser debugging."""

import cv2

import state_store


class StreamSink:
    def __init__(self, path, max_width=640, quality=80):
        self.path = path
        self.max_width = int(max_width) if max_width else 0
        self.quality = int(quality)

    def publish(self, frame):
        image = frame
        if self.max_width and image.shape[1] > self.max_width:
            scale = self.max_width / float(image.shape[1])
            height = max(1, int(round(image.shape[0] * scale)))
            image = cv2.resize(
                image, (self.max_width, height), interpolation=cv2.INTER_AREA
            )
        ok, buffer = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
        )
        if ok:
            state_store.atomic_write_bytes(self.path, buffer.tobytes())
