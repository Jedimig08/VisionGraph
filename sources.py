"""Camera stream sources shared by PC and phone.

Both platforms read CommandHub's multipart MJPEG stream over HTTP, so there is a
single source implementation.  ``MjpegSource`` reconnects automatically when the
stream drops instead of exiting the vision loop.
"""

import time
import urllib.request

import cv2
import numpy as np

import video_fixtures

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


class VideoFileSource:
    """Read frames from a local recording with deterministic video time.

    ``time`` advances by ``1 / fps`` per returned frame regardless of how fast
    the host can decode, so calibration latching and tracker expiry are
    reproducible on the PC and the phone.
    """

    is_video = True

    def __init__(self, path, loop=False, on_error=print):
        self.path = str(path)
        self.loop = bool(loop)
        self.on_error = on_error
        self._capture = None
        self._closed = False
        self._first_frame = None
        self._frames_read = 0
        self.width = 0
        self.height = 0
        self.fps = 30.0
        self.frame_count = 0
        self.time = 0.0
        self._open()

    def _open(self):
        capture = cv2.VideoCapture(self.path)
        if not capture.isOpened():
            capture.release()
            raise video_fixtures.VideoFixtureError(
                f"cannot open video {self.path}"
            )
        self._capture = capture
        self.width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        self.fps = fps if fps > 0 and np.isfinite(fps) else 30.0
        self.frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self._frames_read = 0
        self.time = 0.0
        self._first_frame = None
        if self.width <= 0 or self.height <= 0:
            ok, frame = capture.read()
            if not ok:
                raise video_fixtures.VideoFixtureError(
                    f"video {self.path} contains no decodable frames"
                )
            self._first_frame = frame
            self.height, self.width = frame.shape[:2]

    def read(self):
        if self._closed or self._capture is None:
            return None
        if self._first_frame is not None:
            frame = self._first_frame
            self._first_frame = None
        else:
            ok, frame = self._capture.read()
            if not ok:
                if not self.loop:
                    return None
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._capture.read()
                if not ok:
                    return None
        self.time = self._frames_read / self.fps
        self._frames_read += 1
        return frame

    def reopen(self, path=None):
        self.close()
        if path is not None:
            self.path = str(path)
        self._closed = False
        self._open()

    def close(self):
        self._closed = True
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __iter__(self):
        while not self._closed:
            frame = self.read()
            if frame is None:
                return
            yield frame


class DownscaleSource:
    """Wrap a video source and resize each frame to a target resolution."""

    is_video = True

    def __init__(self, source, target_size, fit="crop"):
        self.source = source
        self.target_size = (int(target_size[0]), int(target_size[1]))
        self.fit = fit
        self.width, self.height = self.target_size
        self.last_resize_seconds = 0.0

    @property
    def fps(self):
        return self.source.fps

    @property
    def time(self):
        return self.source.time

    @property
    def frame_count(self):
        return self.source.frame_count

    def read(self):
        frame = self.source.read()
        if frame is None:
            return None
        started = time.perf_counter()
        resized = video_fixtures.resize_frame(
            frame, self.target_size, fit=self.fit
        )
        self.last_resize_seconds = time.perf_counter() - started
        return resized

    def reopen(self, path=None):
        if hasattr(self.source, "reopen"):
            self.source.reopen(path)
        self.last_resize_seconds = 0.0

    def close(self):
        self.source.close()

    def __iter__(self):
        while True:
            frame = self.read()
            if frame is None:
                return
            yield frame
