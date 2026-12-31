"""Camera stream sources shared by PC and phone.

``H264WebSocketSource`` reads CommandHub's binary H.264 WebSocket stream and
decodes it with PyAV to OpenCV BGR frames, or to grayscale Y-plane frames
with ``grayscale=True`` so detection skips the colour conversion; ``MjpegSource`` remains available
for the MJPEG multipart stream.  Both sources reconnect automatically when the
stream drops instead of exiting the vision loop.
"""

import struct
import time
import urllib.request
from collections import deque

import cv2
import numpy as np

import video_fixtures

STREAM_RETRY_SECONDS = 3.0

# CommandHub frame-age header (?timestamps=1), 32 bytes big-endian:
# magic VGTS, version, flags (bit0 config), reserved, seq,
# capture elapsedRealtime ns, dequeue elapsedRealtime ns.
# Capture stamp is normalised to elapsedRealtime by CommandHub;
# Termux reads the same clock as CLOCK_BOOTTIME. Age is only honest
# phone-local (same clock both ends).
_TIMESTAMP_HEADER = struct.Struct(">4sBBHqqq")
TIMESTAMP_HEADER_BYTES = _TIMESTAMP_HEADER.size


def split_timestamp_header(message):
    """(stamp dict or None, payload bytes). No header -> (None, message)."""
    data = bytes(message)
    if len(data) <= TIMESTAMP_HEADER_BYTES or not data.startswith(b"VGTS"):
        return None, data
    magic, version, flags, _reserved, seq, capture_ns, dequeue_ns = (
        _TIMESTAMP_HEADER.unpack_from(data))
    if version != 1:
        return None, data
    stamp = {"seq": seq, "capture_ns": capture_ns,
             "dequeue_ns": dequeue_ns, "config": bool(flags & 1)}
    return stamp, data[TIMESTAMP_HEADER_BYTES:]


def boottime_now_ns():
    clock = getattr(time, "CLOCK_BOOTTIME", time.CLOCK_MONOTONIC)
    return time.clock_gettime_ns(clock)


class _Stamped:
    """Age attributes shared by H.264 sources. read() still returns
    just the frame; age rides beside it."""

    last_frame_age_ms = None
    last_frame_encode_age_ms = None
    last_frame_seq = None

    def _note_stamp(self, stamp):
        if not stamp or not stamp["capture_ns"]:
            self.last_frame_age_ms = None
            self.last_frame_encode_age_ms = None
            self.last_frame_seq = None
            return
        self.last_frame_seq = stamp["seq"]
        self.last_frame_age_ms = (boottime_now_ns() - stamp["capture_ns"]) / 1e6
        self.last_frame_encode_age_ms = (
            stamp["dequeue_ns"] - stamp["capture_ns"]) / 1e6

H264_MAX_MESSAGE_BYTES = 16 * 1024 * 1024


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


def decode_jpeg(jpeg, grayscale=False):
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), flag)


def load_h264_dependencies():
    """Import and return the optional H.264 dependencies."""
    try:
        import av
        from websockets.sync.client import connect
    except ImportError as exc:
        raise RuntimeError(
            "H.264 live streaming requires the 'av' and 'websockets' packages. "
            "Install them with 'python -m pip install av websockets', or pass "
            "--source mjpeg to use the MJPEG stream."
        ) from exc
    return av, connect


def require_h264_dependencies():
    """Raise an actionable error when the H.264 dependencies are unavailable."""
    load_h264_dependencies()


class H264WebSocketSource(_Stamped):
    """H.264 WebSocket source that decodes with PyAV and reconnects on drops."""

    def __init__(
        self,
        url,
        timeout=20.0,
        retry_seconds=STREAM_RETRY_SECONDS,
        on_error=print,
        max_message_bytes=H264_MAX_MESSAGE_BYTES,
        grayscale=False,
    ):
        self.url = url
        self.timeout = timeout
        self.retry_seconds = retry_seconds
        self.on_error = on_error
        self.max_message_bytes = int(max_message_bytes)
        self.grayscale = bool(grayscale)
        self._socket = None
        self._decoder = None
        self._frames = deque()
        self._stamps = deque()
        self._closed = False

    def _disconnect(self):
        socket, self._socket = self._socket, None
        self._decoder = None
        self._frames.clear()
        self._stamps.clear()
        if socket is not None:
            try:
                socket.close()
            except Exception:
                pass

    def _connect(self):
        av, connect = load_h264_dependencies()
        decoder = av.CodecContext.create("h264", "r")
        try:
            socket = connect(
                self.url,
                max_size=self.max_message_bytes,
                open_timeout=self.timeout,
            )
        except Exception as exc:
            self.on_error(
                f"Unable to open H.264 camera stream: {self.url}. "
                f"Retrying in {self.retry_seconds:g} seconds... ({exc})"
            )
            return None
        self._decoder = decoder
        self._socket = socket
        return self._decode_next()

    def _decode_next(self):
        while not self._closed and self._socket is not None:
            if self._frames:
                frame, stamp = self._frames.popleft()
                self._note_stamp(stamp)
                return frame
            try:
                message = self._socket.recv(timeout=self.timeout)
            except TimeoutError:
                self.on_error(
                    "H.264 camera stream timed out; reconnecting in "
                    f"{self.retry_seconds:g} seconds..."
                )
                self._disconnect()
                return None
            except Exception as exc:
                self.on_error(
                    "H.264 camera stream error; reconnecting in "
                    f"{self.retry_seconds:g} seconds... ({exc})"
                )
                self._disconnect()
                return None
            if not isinstance(message, (bytes, bytearray, memoryview)):
                continue
            stamp, payload = split_timestamp_header(message)
            if stamp is not None and not stamp["config"]:
                self._stamps.append(stamp)
            try:
                packets = self._decoder.parse(payload)
                for packet in packets:
                    for frame in self._decoder.decode(packet):
                        image = frame.to_ndarray(format="gray" if self.grayscale else "bgr24")
                        frame_stamp = self._stamps.popleft() if self._stamps else None
                        self._frames.append((np.ascontiguousarray(image), frame_stamp))
            except Exception as exc:
                self.on_error(
                    f"Skipped an undecodable H.264 chunk; continuing... ({exc})"
                )
        return None

    def read(self):
        while not self._closed:
            if self._socket is None:
                frame = self._connect()
                if frame is not None:
                    return frame
                if self._closed:
                    return None
                time.sleep(self.retry_seconds)
                continue
            frame = self._decode_next()
            if frame is not None:
                return frame
            if not self._closed and self._socket is None:
                time.sleep(self.retry_seconds)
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
        self._disconnect()




class FfmpegH264Source(_Stamped):
    """H.264 websocket source decoded by the ffmpeg CLI.

    For devices without PyAV (TCL arm32).  A pump thread forwards
    websocket messages to ffmpeg stdin; frames come back as raw
    gray (Y plane) or bgr24 over a pipe.  Heavier than PyAV (pipe
    copies, process management) but the same libavcodec decoder.
    Resolution is parsed from the stream URL ``res=WxH``.

    Reconnects on drops like H264WebSocketSource: read() returns
    None only after close().  A generation counter stops a stale
    pump thread from a dead connection writing into, or killing,
    the replacement ffmpeg process.
    """

    def __init__(self, url, timeout=20.0,
                 retry_seconds=STREAM_RETRY_SECONDS,
                 on_error=print, grayscale=False):
        import urllib.parse
        self.url = url
        self.timeout = timeout
        self.retry_seconds = retry_seconds
        self.on_error = on_error
        self.grayscale = bool(grayscale)
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        res = query.get("res", ["1280x720"])[0]
        width, height = res.lower().split("x")
        self.width, self.height = int(width), int(height)
        self.channels = 1 if grayscale else 3
        self._closed = False
        self._proc = None
        self._pump_thread = None
        self._generation = 0
        self._stamps = deque()
        import threading
        self._stamps_lock = threading.Lock()

    def _start(self):
        import subprocess
        import threading
        with self._stamps_lock:
            self._stamps.clear()
        fmt = "gray" if self.grayscale else "bgr24"
        self._generation += 1
        generation = self._generation
        self._proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-f", "h264", "-i", "-",
             "-f", "rawvideo", "-pix_fmt", fmt, "-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        proc = self._proc
        self._pump_thread = threading.Thread(
            target=self._pump, args=(generation, proc), daemon=True
        )
        self._pump_thread.start()

    def _stop_current(self):
        self._generation += 1
        proc, self._proc = self._proc, None
        self._pump_thread = None
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass

    def _pump(self, generation, proc):
        try:
            from websockets.sync.client import connect
            with connect(self.url, max_size=H264_MAX_MESSAGE_BYTES,
                         open_timeout=self.timeout) as socket:
                while not self._closed and generation == self._generation:
                    message = socket.recv(timeout=self.timeout)
                    if isinstance(message, (bytes, bytearray)):
                        stamp, payload = split_timestamp_header(message)
                        # Drop stale backlog: frames arriving already
                        # old (decoder fell behind) are skipped until
                        # the next IDR resyncs; writing P-frames only
                        # keeps age at seconds on the TCL.
                        if stamp is not None and stamp["capture_ns"]:
                            age_ms = (boottime_now_ns() - stamp["capture_ns"]) / 1e6
                            idr = bytes([0,0,0,1,0x65]) in payload or bytes([0,0,1,0x65]) in payload
                            if age_ms > 500 and not idr:
                                continue
                        if stamp is not None and not stamp["config"]:
                            with self._stamps_lock:
                                self._stamps.append(stamp)
                        proc.stdin.write(payload)
                        proc.stdin.flush()
        except Exception as exc:
            if not self._closed and generation == self._generation:
                self.on_error(
                    "ffmpeg H.264 stream error; reconnecting in "
                    f"{self.retry_seconds:g} seconds... ({exc})"
                )
                # kill ffmpeg so read() sees EOF and reconnects
                try:
                    proc.kill()
                except Exception:
                    pass

    def read(self):
        size = self.width * self.height * self.channels
        while not self._closed:
            if self._proc is None:
                try:
                    self._start()
                except Exception as exc:
                    self.on_error(
                        f"Unable to start ffmpeg decoder: {exc}. "
                        f"Retrying in {self.retry_seconds:g} seconds..."
                    )
                    time.sleep(self.retry_seconds)
                    continue
            data = self._proc.stdout.read(size)
            if data and len(data) == size:
                with self._stamps_lock:
                    stamp = self._stamps.popleft() if self._stamps else None
                self._note_stamp(stamp)
                frame = np.frombuffer(data, np.uint8)
                if self.channels == 1:
                    return frame.reshape(self.height, self.width).copy()
                return frame.reshape(self.height, self.width, 3).copy()
            # EOF / short read: stream dropped, reconnect like PyAV
            self._stop_current()
            if not self._closed:
                time.sleep(self.retry_seconds)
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
        self._stop_current()

def h264_source(url, grayscale=False, **kwargs):
    """Best H.264 source for this device: PyAV, else ffmpeg CLI."""
    try:
        require_h264_dependencies()
    except RuntimeError:
        return FfmpegH264Source(url, grayscale=grayscale, **kwargs)
    return H264WebSocketSource(url, grayscale=grayscale, **kwargs)


class RawGrayWebSocketSource:
    """Raw Y-plane websocket source (measuring/debugging transport)."""

    def __init__(self, url, timeout=20.0, on_error=print):
        self.url = url
        self.timeout = timeout
        self.on_error = on_error
        self._socket = None
        self._closed = False
        import urllib.parse
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        res = query.get("res", ["1280x720"])[0]
        width, height = res.lower().split("x")
        self.width, self.height = int(width), int(height)

    def read(self):
        while not self._closed:
            if self._socket is None:
                try:
                    from websockets.sync.client import connect
                    self._socket = connect(
                        self.url, max_size=self.width * self.height * 2,
                        open_timeout=self.timeout,
                    )
                except Exception as exc:
                    self.on_error(f"Unable to open raw gray stream: {exc}")
                    return None
            try:
                message = self._socket.recv(timeout=self.timeout)
            except Exception:
                self.close()
                return None
            if isinstance(message, (bytes, bytearray)) and \
                    len(message) == self.width * self.height:
                return np.frombuffer(bytes(message), np.uint8).reshape(
                    self.height, self.width
                ).copy()
        return None

    def close(self):
        self._closed = True
        socket, self._socket = self._socket, None
        if socket is not None:
            try:
                socket.close()
            except Exception:
                pass


class MjpegSource:
    """MJPEG source that transparently reconnects when the stream drops."""

    def __init__(
        self,
        url,
        timeout=20.0,
        retry_seconds=STREAM_RETRY_SECONDS,
        on_error=print,
        grayscale=False,
    ):
        self.url = url
        self.timeout = timeout
        self.retry_seconds = retry_seconds
        self.on_error = on_error
        self.grayscale = bool(grayscale)
        self._frames = None
        self._closed = False

    def _connect(self):
        while not self._closed:
            try:
                frames = jpeg_frames(self.url, timeout=self.timeout)
                jpeg = next(frames)
                self._frames = frames
                frame = decode_jpeg(jpeg, grayscale=self.grayscale)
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
            frame = decode_jpeg(jpeg, grayscale=self.grayscale)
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
    """Read frames from a local recording with per-frame video time.

    ``time`` is each frame's own presentation timestamp, from a
    ``<video>.timestamps.json`` sidecar when present or
    ``CAP_PROP_POS_MSEC`` otherwise, so variable-frame-rate recordings keep
    their real frame spacing regardless of how fast the host can decode.
    When no usable timestamp exists, time falls back to
    ``frames_read / fps``.  Either way calibration latching and tracker
    expiry are reproducible on the PC and the phone.
    """

    is_video = True

    def __init__(self, path, loop=False, on_error=print, grayscale=False):
        self.path = str(path)
        self.loop = bool(loop)
        self.on_error = on_error
        self.grayscale = bool(grayscale)
        self._capture = None
        self._closed = False
        self._first_frame = None
        self._timestamps = None
        self._frames_read = 0
        self._loop_offset = 0.0
        self._last_time = 0.0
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
        self._timestamps = video_fixtures.load_timestamps(self.path)
        self._frames_read = 0
        self._loop_offset = 0.0
        self._last_time = 0.0
        self.time = 0.0
        self._first_frame = None
        self._first_frame_time = None
        if self.width <= 0 or self.height <= 0:
            ok, frame = capture.read()
            if not ok:
                raise video_fixtures.VideoFixtureError(
                    f"video {self.path} contains no decodable frames"
                )
            self._first_frame_time = self._capture_time(capture)
            self._first_frame = frame
            self.height, self.width = frame.shape[:2]

    @staticmethod
    def _capture_time(capture):
        """Presentation time (seconds) of the next frame, or None."""
        try:
            msec = float(capture.get(cv2.CAP_PROP_POS_MSEC))
        except (TypeError, ValueError):
            return None
        if msec < 0 or not np.isfinite(msec):
            return None
        return msec / 1000.0

    def _frame_time(self, timestamp):
        if self._timestamps:
            timestamp = self._timestamps[
                self._frames_read % len(self._timestamps)
            ]
        if timestamp is None:
            candidate = self._loop_offset + self._frames_read / self.fps
        else:
            candidate = self._loop_offset + timestamp
        # Timestamps must never go backwards (some backends report the
        # position of the next frame, or repeat a value).
        self.time = max(candidate, self._last_time)
        self._last_time = self.time
        return self.time

    def _convert(self, frame):
        if self.grayscale and frame is not None and frame.ndim == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    def read(self):
        if self._closed or self._capture is None:
            return None
        if self._first_frame is not None:
            frame = self._first_frame
            timestamp = self._first_frame_time
            self._first_frame = None
            self._first_frame_time = None
        else:
            ok, frame = self._capture.read()
            if not ok:
                if not self.loop:
                    return None
                # Continue the clock across the wrap instead of restarting
                # at zero, so tracker expiry sees continuous time.
                self._loop_offset = self._last_time + 1.0 / self.fps
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._capture.read()
                if not ok:
                    return None
            timestamp = self._capture_time(self._capture)
        self._frame_time(timestamp)
        self._frames_read += 1
        return self._convert(frame)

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
