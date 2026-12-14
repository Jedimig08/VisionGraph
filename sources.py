"""Camera stream sources shared by PC and phone.

Both platforms read CommandHub's multipart MJPEG stream over HTTP, so there is a
single source implementation.  ``MjpegSource`` reconnects automatically when the
stream drops instead of exiting the vision loop.
"""

import time
import urllib.request

import cv2
import numpy as np

STREAM_RETRY_SECONDS = 3.0


def jpeg_frames(url, timeout=20.0):
    """Yield JPEG payloads from CommandHub's multipart camera stream."""
    request = urllib.request.Request(url, headers={"User-Agent": "VisionGraph"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        buffer = b""
        while True:
            chunk = response.read(8192)
            if not chunk:
                return
            buffer += chunk
            while True:
                start = buffer.find(b"--frame")
                if start < 0:
                    if len(buffer) > 128:
                        buffer = buffer[-128:]
                    break
                if start:
                    buffer = buffer[start:]
                header_end = buffer.find(b"\r\n\r\n")
                if header_end < 0:
                    break
                header = buffer[:header_end].decode("latin1", "replace")
                length = None
                for line in header.split("\r\n"):
                    if line.lower().startswith("content-length:"):
                        try:
                            length = int(line.split(":", 1)[1].strip())
                        except ValueError:
                            length = None
                body_start = header_end + 4
                if not length or length <= 0:
                    buffer = buffer[body_start:]
                    continue
                if len(buffer) < body_start + length:
                    break
                jpeg = buffer[body_start : body_start + length]
                buffer = buffer[body_start + length :]
                yield jpeg


def decode_jpeg(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


class MjpegSource:
    """MJPEG source that transparently reconnects when the stream drops."""

    def __init__(
        self,
        url,
        timeout=20.0,
        retry_seconds=STREAM_RETRY_SECONDS,
        on_error=print,
    ):
        self.url = url
        self.timeout = timeout
        self.retry_seconds = retry_seconds
        self.on_error = on_error
        self._frames = None
        self._closed = False

    def _connect(self):
        while not self._closed:
            try:
                frames = jpeg_frames(self.url, timeout=self.timeout)
                jpeg = next(frames)
                self._frames = frames
                frame = decode_jpeg(jpeg)
                if frame is None:
                    self.on_error(
                        "Skipped an undecodable camera frame; continuing..."
                    )
                return frame
            except StopIteration:
                self._frames = None
            except Exception as exc:  # network errors, timeouts, decode failures
                self._frames = None
                self.on_error(
                    f"Unable to open camera stream: {self.url}. "
                    f"Retrying in {self.retry_seconds:g} seconds... ({exc})"
                )
            if not self._closed:
                time.sleep(self.retry_seconds)
        return None

    def read(self):
        while not self._closed:
            if self._frames is None:
                frame = self._connect()
                if frame is not None:
                    return frame
                continue
            try:
                jpeg = next(self._frames)
            except StopIteration:
                self.on_error("Camera stream ended; reconnecting...")
                self._frames = None
                continue
            except Exception as exc:
                self.on_error(f"Camera stream error; reconnecting... ({exc})")
                self._frames = None
                continue
            frame = decode_jpeg(jpeg)
            if frame is None:
                self.on_error("Skipped an undecodable camera frame; continuing...")
                continue
            return frame
        return None

    def __iter__(self):
        while not self._closed:
            frame = self.read()
            if frame is None:
                return
            yield frame

    def reopen(self, url=None):
        """Drop the current connection and start a fresh one, optionally at a new URL."""
        self.close()
        if url is not None:
            self.url = url
        self._closed = False

    def close(self):
        self._closed = True
        self._frames = None
