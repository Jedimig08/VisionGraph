"""Background transport load for evaluate.py.

Real CommandHub stream consumed beside clip replay so measured
step time includes genuine SoC contention.
"""

import threading
import time

import sources


class BackgroundLoad:
    """Real CommandHub transport load running beside clip replay.

    Detection replays a recorded clip (real markers, real step time)
    while this consumes and decodes a live transport stream, so the
    measured step includes genuine SoC contention.  Gray loads are
    verified by channel spread; a load that is not actually gray, or
    that stalls, invalidates its condition instead of silently
    comparing the wrong thing.
    """

    def __init__(self, kind, hub_url, camera_id, resolution="1280x720",
                 bitrate=8_000_000, source_factory=None):
        self.kind = kind
        self.hub_url = (hub_url or "http://127.0.0.1:8080").rstrip("/")
        self.camera_id = str(camera_id)
        self.resolution = resolution
        self.bitrate = int(bitrate)
        self._factory = source_factory
        self.frames = 0
        self.bytes = 0
        self.spread_mean = None
        self.error = None
        self.started_at = None
        self.stopped_at = None
        self._stop = threading.Event()
        self._thread = None
        self._source = None

    def url(self):
        base = self.hub_url.replace("http://", "ws://").replace("https://", "wss://")
        if self.kind == "raw":
            return f"{base}/gray-ws/{self.camera_id}?res={self.resolution}&fps=30"
        if self.kind == "mjpeg":
            gray = "&grayscale=true"
            return f"{base}/mjpeg-ws/{self.camera_id}?res={self.resolution}&fps=30{gray}"
        gray = "&grayscale=true" if self.kind == "gray" else ""
        return (f"{base}/h264-ws/{self.camera_id}?res={self.resolution}"
                f"&fps=30&bitrate={self.bitrate}{gray}")

    def _open(self):
        if self._factory is not None:
            return self._factory(self.url())
        if self.kind == "raw":
            return sources.RawGrayWebSocketSource(self.url())
        if self.kind == "mjpeg":
            return sources.MjpegSource(self.url(), grayscale=True)
        # colour load decodes full colour; gray load decodes Y only,
        # matching how VisionGraph would consume each transport.
        return sources.h264_source(
            self.url(), grayscale=(self.kind == "gray")
        )

    def start(self):
        if self.kind == "none":
            return self
        self.started_at = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        try:
            self._source = self._open()
            while not self._stop.is_set():
                frame = self._source.read()
                if frame is None:
                    if self._stop.is_set():
                        break
                    time.sleep(0.01)
                    continue
                self.frames += 1
                self.bytes += int(getattr(frame, "nbytes", 0))
                if self.frames % 30 == 0 and getattr(frame, "ndim", 0) == 3:
                    import numpy as np
                    spread = float(np.abs(
                        frame.astype(int)[:, :, 0] - frame.astype(int)[:, :, 2]
                    ).mean())
                    # keep worst observed: catches a mid-run switch
                    # from gray to colour that frame 30 alone would miss
                    if self.spread_mean is None or spread > self.spread_mean:
                        self.spread_mean = spread
        except Exception as exc:  # recorded, condition invalidated
            self.error = str(exc)

    def wait_ready(self, min_frames=30, timeout=20.0):
        """Block until the load is genuinely streaming (or timeout)."""
        if self.kind == "none":
            return True
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.frames >= min_frames:
                return True
            if self.error:
                return False
            time.sleep(0.05)
        return self.frames >= min_frames

    def stop(self):
        self._stop.set()
        if self._source is not None:
            try:
                self._source.close()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.stopped_at = time.monotonic()
        return self.summary()

    def summary(self):
        elapsed = 0.0
        if self.started_at is not None:
            end = self.stopped_at or time.monotonic()
            elapsed = max(0.0, end - self.started_at)
        valid = True
        reasons = []
        if self.kind != "none":
            if self.error:
                valid = False
                reasons.append(f"load error: {self.error}")
            if self.frames < 30:
                valid = False
                reasons.append(f"load stalled: {self.frames} frames")
            if self.kind == "gray" and self.spread_mean is not None \
                    and self.spread_mean > 1.0:
                valid = False
                reasons.append(
                    f"gray load not gray: spread {self.spread_mean:.1f}"
                )
        return {
            "kind": self.kind,
            "frames": self.frames,
            "fps": (self.frames / elapsed) if elapsed > 0 else 0.0,
            "decoded_mbps": (self.bytes * 8 / elapsed / 1e6) if elapsed > 0 else 0.0,
            "spread_mean": self.spread_mean,
            "valid": valid,
            "invalid_reasons": reasons,
        }
