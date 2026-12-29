"""VisionGraph evaluation: correctness + timing in one pass.

Recorded clips (default): replay cached downscaled variants frame by
frame, faster than real time, through the real ``visiongraph.main()``
path, judging correctness and timing from the same frames and writing
one CSV row per run.  ``--live`` measures the CommandHub camera stream
instead (timing only; no ground truth live).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import math
import os
import shutil
import statistics
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import argv_config
import camera_select
import discovery
import setup_config
import sources
import video_fixtures
import visiongraph
from tabulate import tabulate
from evaluation import cases as eval_cases
from evaluation.cases import MODES, CaseDiscoveryError, discover_video_cases
from evaluation.observations import VideoObservation
from evaluation.patching import ScopedPatches
from evaluation.verdict import verdict_reasons
from evaluation.progress import LiveProgress, format_clock, format_summary
from vision import pipeline
from vision.detection.aruco import ArucoMarkerDetector
from vision.tracking.pose import PoseEstimator
from vision.tracking.tracker import MarkerTracker

MEASURE_SECONDS = 10.0
MEASURE_VIDEO_SECONDS = 10.0
CALIBRATION_TIMEOUT_SECONDS = 60.0
DEFAULT_OUTPUT = "/sdcard/Download/visiongraph_benchmark.csv"
LOCAL_OUTPUT = "visiongraph_benchmark.csv"


def default_output():
    """CSV path when --output is not given.

    On the phone that is the Download folder; anywhere else (PC,
    server) it is a plain local file, so the benchmark just runs
    and shows its results in the terminal without needing an
    explicit path.
    """
    if Path(DEFAULT_OUTPUT).parent.is_dir():
        return DEFAULT_OUTPUT
    return LOCAL_OUTPUT
FPS_TARGETS = (30,)
MIN_WIDTH = 640
MIN_HEIGHT = 480

CSV_FIELDS = (
    "status",
    "mode",
    "camera_id",
    "resolution",
    "fps_target",
    "achieved_fps",
    "calibration_seconds",
    "measured_seconds",
    "frame_count",
    "step_median_ms",
    "step_p95_ms",
    "step_max_ms",
    "detect_median_ms",
    "detect_p95_ms",
    "aruco_calls_per_frame",
    "aruco_median_ms",
    "tracker_median_ms",
    "pose_median_ms",
    "sink_median_ms",
    "budget_ms",
    "over_budget_frames",
    "failure_reason",
    "source",
    "stream_source",
    "video",
    "source_resolution",
    "video_fps",
    "measured_video_seconds",
    "calibration_video_seconds",
    "live_frames",
    "calibrated_ratio",
    "marker4_ratio",
    "valid_pose_ratio",
    "lost_frames",
    "loss_events",
    "longest_loss_frames",
    "full_checks",
)


class BenchmarkError(RuntimeError):
    """A user-facing benchmark configuration problem."""


@dataclass(frozen=True)
class RunSpec:
    """One row of the run matrix."""

    mode: str
    resolution: str
    fps: float
    flags: tuple = ()
    video: str | None = None
    video_fps: float | None = None
    source_resolution: str | None = None
    camera_id: str | None = None
    fit: str = "pad"
    marker_area: tuple | None = None


def _marker_area_type(value):
    try:
        return argv_config.parse_marker_area(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate VisionGraph detection modes: correctness + timing "
            "over recorded clips, or timing over the live camera with --live."
        )
    )
    parser.add_argument(
        "--camera-id",
        help="CommandHub camera id (live mode; optional filter for clips)",
    )
    parser.add_argument(
        "--source",
        choices=["h264", "mjpeg"],
        default="h264",
        help="live camera stream type (default h264)",
    )
    parser.add_argument(
        "--bitrate",
        type=int,
        default=camera_select.DEFAULT_H264_BITRATE,
        help="H.264 target bitrate in bits per second",
    )
    parser.add_argument(
        "--marker-area",
        type=_marker_area_type,
        help=(
            "marker area as WxH in millimetres, e.g. 210x297 "
            "(required with --live; optional for clips to override sidecars)"
        ),
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="measure the live CommandHub camera instead of recorded clips",
    )
    parser.add_argument(
        "--video-dir",
        help="folder containing recorded clips and sidecars",
    )
    parser.add_argument(
        "--fit",
        choices=video_fixtures.FIT_MODES,
        default="pad",
        help="how to adapt a clip to each target resolution (default pad)",
    )
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=[*(spec.name for spec in eval_cases.MODE_SPECS), "all"],
        default=None,
        metavar="MODE",
        help="detection mode(s) to evaluate (default geometric; all = previous, previous-with-ROI, geometric)",
    )
    parser.add_argument(
        "--all-resolutions",
        action="store_true",
        help=(
            "run every eligible advertised resolution, "
            "creating cached variants when needed"
        ),
    )
    parser.add_argument(
        "--res",
        nargs="+",
        metavar="WxH",
        default=None,
        help="only evaluate these resolutions",
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.8,
        help="correctness coverage threshold (default 0.8)",
    )
    parser.add_argument(
        "--full-video",
        action="store_true",
        help="measure the whole clip instead of a fixed window",
    )
    parser.add_argument(
        "--measure-video-seconds",
        type=float,
        default=MEASURE_VIDEO_SECONDS,
        help=(
            "video-time seconds measured after calibration for clips "
            f"(default {MEASURE_VIDEO_SECONDS:g})"
        ),
    )
    parser.add_argument(
        "--table-style",
        default="simple",
        help="tabulate table format for the results table (default simple)",
    )
    parser.add_argument(
        "--table-mode",
        choices=("bench", "check", "both"),
        default="both",
        help="bench: timing columns; check: correctness columns; both (default)",
    )
    parser.add_argument(
        "--table-reverse",
        action="store_true",
        help="sort the results table worst to best instead of best to worst",
    )
    parser.add_argument("--hub-url", help="CommandHub base URL (skips mDNS)")
    parser.add_argument(
        "--gray",
        action="store_true",
        default=True,
        help="grayscale Y-plane frames, matching live default (default)",
    )
    parser.add_argument(
        "--color",
        dest="gray",
        action="store_false",
        help="colour frames instead of grayscale",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="also write results to this CSV path (default: no CSV)",
    )
    parser.add_argument(
        "--background-load",
        nargs="+",
        choices=["none", "color", "gray", "raw", "mjpeg"],
        default=["none"],
        metavar="LOAD",
        help="background CommandHub transport load while replaying clips; repeat conditions to compare (default none)",
    )
    parser.add_argument(
        "--background-load-res",
        default="1280x720",
        help="background load resolution WxH (default 1280x720)",
    )
    parser.add_argument(
        "--background-load-camera",
        default=None,
        help="camera id for background load (default: --camera-id)",
    )
    parser.add_argument(
        "--background-load-bitrate",
        type=int,
        default=8_000_000,
        help="background load H.264 bitrate (default 8000000)",
    )
    parser.add_argument(
        "--calibration-timeout",
        type=float,
        default=CALIBRATION_TIMEOUT_SECONDS,
        help="seconds allowed for calibration before a run is marked failed",
    )
    return parser


def discover_resolutions(camera, min_width=MIN_WIDTH, min_height=MIN_HEIGHT):
    """Return the camera's advertised >=minimum resolutions as sorted ``WxH`` strings."""
    entries = camera.get("supportedResolutions", []) if camera else []
    unique = set()
    for entry in entries:
        try:
            width = int(entry["width"])
            height = int(entry["height"])
        except (KeyError, TypeError, ValueError):
            continue
        if width >= min_width and height >= min_height:
            unique.add((width, height))
    ordered = sorted(unique, key=lambda item: (item[0] * item[1], item[0], item[1]))
    return [f"{width}x{height}" for width, height in ordered]


def select_target_camera(args, parser=None):
    """Fetch cameras, select exactly ``args.camera_id``, and list its modes."""
    try:
        cameras = camera_select.get_cameras()
    except Exception as exc:  # network and discovery failures
        raise BenchmarkError(f"could not fetch cameras from CommandHub: {exc}") from exc
    try:
        camera = setup_config.select_camera(cameras, args.camera_id)
    except (RuntimeError, ValueError, TypeError) as exc:
        raise BenchmarkError(str(exc)) from exc
    resolutions = discover_resolutions(camera)
    if not resolutions:
        raise BenchmarkError(
            f"camera {args.camera_id} advertises no usable supportedResolutions >= {MIN_WIDTH}x{MIN_HEIGHT}"
        )
    return camera, resolutions


def build_run_matrix(resolutions, fps_targets=FPS_TARGETS, modes=(('geometric', dict(MODES)['geometric']),)):
    """Build the full matrix, rotating mode order per resolution/FPS pair."""
    runs = []
    combo = 0
    for resolution in resolutions:
        for fps in fps_targets:
            rotated = eval_cases.rotated_mode_specs(
                combo, [eval_cases.mode_spec(mode) for mode, _ in modes]
            )
            for spec in rotated:
                mode, flags = spec.name, spec.flags
                runs.append(RunSpec(mode, resolution, int(fps), tuple(flags)))
            combo += 1
    return runs


def build_video_run_matrix(
    videos,
    *,
    fit="pad",
    camera_id=None,
    marker_area=None,
    modes=None,
    resolutions=None,
    all_resolutions=False,
    grayscale=True,
):
    """Build the video matrix: clips x resolutions x detection modes.

    By default each run replays the cached downscaled variant for its
    target resolution, simulating a camera delivering that resolution
    directly -- frame by frame, faster than real time.  Execution goes
    through the real ``visiongraph.main()`` path.
    """
    policy = (
        eval_cases.POLICY_ADVERTISED
        if all_resolutions
        else eval_cases.POLICY_CACHED
    )
    try:
        discovery = discover_video_cases(
            videos,
            policy=policy,
            fit=fit,
            marker_area_override=marker_area,
            camera_id=None,
            modes=eval_cases.resolve_modes(modes),
            rotate_modes=True,
            grayscale=grayscale,
        )
    except CaseDiscoveryError as exc:
        raise BenchmarkError(str(exc)) from exc
    cases = discovery.cases
    if camera_id is not None:
        cases = tuple(
            case for case in cases if case.camera_id == str(camera_id)
        )
    if resolutions:
        wanted = set(resolutions)
        cases = tuple(case for case in cases if case.target in wanted)
    if not cases:
        raise BenchmarkError(
            "no eligible video runs (check --camera-id and cached variants; "
            "create variants with --all-resolutions)"
        )
    return [
        RunSpec(
            case.mode,
            case.target,
            float(case.video_fps),
            tuple(case.flags),
            video=str(
                case.replay
                or (
                    video_fixtures.ensure_downscaled_variant(
                        case.video, case.target_size, fit=case.fit, grayscale=grayscale
                    )
                    if all_resolutions
                    else case.video
                )
            ),
            video_fps=float(case.video_fps),
            source_resolution=video_fixtures.format_resolution(
                case.target_size
            ),
            camera_id=case.camera_id or None,
            fit=case.fit,
            marker_area=case.marker_area,
        )
        for case in cases
    ]


def build_argv(
    run,
    camera_id,
    marker_area,
    output,
    hub_url=None,
    source="h264",
    bitrate=camera_select.DEFAULT_H264_BITRATE,
    grayscale=True,
):
    width, height = run.marker_area if run.marker_area is not None else marker_area
    if run.video:
        argv = [
            "--sink",
            "json",
            "--output",
            str(output),
            "--source",
            "video",
            "--video",
            str(run.video),
            "--res",
            run.resolution,
            "--marker-area",
            f"{width:g}x{height:g}",
            "--fit",
            run.fit,
        ]
        argv.append("--gray" if grayscale else "--color")
        argv.extend(run.flags)
        return argv
    argv = [
        "--sink",
        "json",
        "--output",
        str(output),
        "--camera-id",
        str(camera_id),
        "--source",
        source,
        "--res",
        run.resolution,
        "--fps",
        f"{run.fps:g}",
        "--marker-area",
        f"{width:g}x{height:g}",
    ]
    if source == "h264":
        argv.extend(["--bitrate", str(int(bitrate))])
    if hub_url:
        argv.extend(["--hub-url", hub_url])
    argv.append("--gray" if grayscale else "--color")
    argv.extend(run.flags)
    return argv


class RunState:
    """Mutable per-run measurements shared with the instrumentation wrappers."""

    def __init__(self, run):
        self.run = run
        self.video_mode = bool(run.video)
        self.roi_mode = eval_cases.mode_spec(run.mode).roi_detection
        self.calibration_started = None
        self.measured_start = None
        self.measured_end = None
        self.calibration_start_video = None
        self.measured_start_video = None
        self.measured_end_video = None
        self.current_video_time = None
        self.measuring = False
        self.stopped = False
        self.stop_reason = None
        self.failure_reason = None
        self.in_step = False
        self.current_step_aruco = 0
        self.step_ms = []
        self.step_aruco = []
        self.detect_ms = []
        self.aruco_ms = []
        self.tracker_ms = []
        self.pose_ms = []
        self.sink_ms = []
        self.read_times = []
        # Correctness facts, same definitions as the detection test.
        self.live_frames = 0
        self.calibrated_frames = 0
        self.confirmed_frames = 0
        self.marker4_frames = 0
        self.valid_pose_frames = 0
        self.modes_seen = set()
        self.full_scan_calls = 0
        self.aruco_full_calls = 0
        self.last_confirmed = False
        self.lost_frames = 0
        self.loss_events = 0
        self.longest_loss = 0
        self._current_loss = 0

    def record_correctness(self, pipe, step):
        self.live_frames += 1
        result = getattr(step, "result", None)
        estimate = getattr(step, "estimate", None)
        roi_debug = getattr(pipe, "roi_debug", None) or {}
        if roi_debug.get("mode"):
            self.modes_seen.add(roi_debug["mode"])
        if getattr(result, "calibrated", False):
            self.calibrated_frames += 1
            if 4 in (getattr(result, "live", None) or {}):
                self.marker4_frames += 1
            if getattr(estimate, "valid", False):
                self.valid_pose_frames += 1
        valid = bool(
            getattr(result, "calibrated", False)
            and getattr(estimate, "valid", False)
        )
        if valid:
            self._current_loss = 0
        else:
            self.lost_frames += 1
            self._current_loss += 1
            if self._current_loss == 1:
                self.loss_events += 1
            self.longest_loss = max(self.longest_loss, self._current_loss)
        self.last_confirmed = bool(
            getattr(result, "calibration_confirmed", False)
        )
        if self.last_confirmed:
            self.confirmed_frames += 1

    def begin(self, when, video_time=None):
        if self.measuring:
            return
        self.measuring = True
        self.measured_start = float(when)
        if video_time is not None:
            self.measured_start_video = float(video_time)

    def record_step(self, start, end):
        self.step_ms.append((end - start) * 1000.0)
        self.step_aruco.append(self.current_step_aruco)




class _FfmpegLoadSource:
    """Decode a websocket H.264 load via ffmpeg when PyAV is absent.

    TCL (arm32) has no PyAV.  ffmpeg reads the same stream and pipes
    raw frames: gray for gray load, bgr24 for colour load, so decode
    cost contention is real even without PyAV.
    """

    def __init__(self, url, grayscale, resolution):
        import subprocess
        width, height = (int(v) for v in resolution.lower().split("x"))
        self.width, self.height = width, height
        self.channels = 1 if grayscale else 3
        fmt = "gray" if grayscale else "bgr24"
        self._proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-f", "h264", "-i", "-",
             "-f", "rawvideo", "-pix_fmt", fmt, "-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        import threading
        threading.Thread(target=self._pump, args=(url,), daemon=True).start()

    def _pump(self, url):
        try:
            from websockets.sync.client import connect
            with connect(url, max_size=16 * 1024 * 1024) as socket:
                while True:
                    message = socket.recv()
                    if isinstance(message, (bytes, bytearray)):
                        self._proc.stdin.write(bytes(message))
                        self._proc.stdin.flush()
        except Exception:
            pass

    def read(self):
        import numpy as np
        size = self.width * self.height * self.channels
        data = self._proc.stdout.read(size)
        if not data or len(data) < size:
            return None
        frame = np.frombuffer(data, np.uint8)
        if self.channels == 1:
            return frame.reshape(self.height, self.width).copy()
        return frame.reshape(self.height, self.width, 3).copy()

    def close(self):
        try:
            self._proc.kill()
        except Exception:
            pass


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
        try:
            sources.require_h264_dependencies()
        except RuntimeError:
            return _FfmpegLoadSource(
                self.url(), grayscale=(self.kind == "gray"),
                resolution=self.resolution,
            )
        return sources.H264WebSocketSource(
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
                if self.frames == 30 and getattr(frame, "ndim", 0) == 3:
                    import numpy as np
                    self.spread_mean = float(np.abs(
                        frame.astype(int)[:, :, 0] - frame.astype(int)[:, :, 2]
                    ).mean())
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
            "mbps": (self.bytes * 8 / elapsed / 1e6) if elapsed > 0 else 0.0,
            "spread_mean": self.spread_mean,
            "valid": valid,
            "invalid_reasons": reasons,
        }


class Recorder:
    """Owns the current run state and the wrapper entrypoints."""

    def __init__(
        self,
        camera_id,
        measure_seconds=MEASURE_SECONDS,
        calibration_timeout=CALIBRATION_TIMEOUT_SECONDS,
        clock=time.monotonic,
        measure_video_seconds=MEASURE_VIDEO_SECONDS,
        full_video=False,
    ):
        self.full_video = bool(full_video)
        self.camera_id = str(camera_id)
        self.live_source = "h264"
        self.measure_seconds = float(measure_seconds)
        self.measure_video_seconds = float(measure_video_seconds)
        self.calibration_timeout = float(calibration_timeout)
        self.clock = clock
        self.state = None
        self.on_tick = None

    def reset(self, run):
        state = RunState(run)
        state.calibration_started = self.clock()
        self.state = state
        return state

    def _tick(self):
        callback = self.on_tick
        if callback is not None and self.state is not None:
            callback(self.state)

    def step_call(self, original, *args, **kwargs):
        state = self.state
        if state is None or state.stopped:
            return original(*args, **kwargs)
        start = self.clock()
        state.current_step_aruco = 0
        state.in_step = True
        try:
            result = original(*args, **kwargs)
        finally:
            state.in_step = False
        end = self.clock()
        if state.measuring:
            state.record_step(start, end)
            state.record_correctness(args[0] if args else None, result)
            return result
        if not state.roi_mode:
            calibrated = bool(
                getattr(getattr(result, "result", None), "calibrated", False)
            )
            if calibrated:
                state.begin(
                    start,
                    video_time=(
                        state.current_video_time if state.video_mode else None
                    ),
                )
                state.record_step(start, end)
                state.record_correctness(args[0] if args else None, result)
        return result

    def full_scan_call(self, original, *args, **kwargs):
        state = self.state
        if state is not None and state.measuring and state.in_step:
            state.full_scan_calls += 1
        return original(*args, **kwargs)

    def detect_call(self, original, *args, **kwargs):
        state = self.state
        if state is None or not (state.measuring and state.in_step):
            return original(*args, **kwargs)
        start = self.clock()
        try:
            return original(*args, **kwargs)
        finally:
            state.detect_ms.append((self.clock() - start) * 1000.0)

    def aruco_call(self, original, *args, **kwargs):
        state = self.state
        if state is None or not (state.measuring and state.in_step):
            return original(*args, **kwargs)
        frame = args[1] if len(args) > 1 else kwargs.get("frame")
        shape = getattr(frame, "shape", None)
        if shape is not None and len(shape) >= 2:
            try:
                width, height = (
                    int(part) for part in state.run.resolution.split("x")
                )
            except (TypeError, ValueError):
                width = height = None
            if width is not None and int(shape[0]) == height and int(shape[1]) == width:
                state.aruco_full_calls += 1
        start = self.clock()
        try:
            return original(*args, **kwargs)
        finally:
            state.aruco_ms.append((self.clock() - start) * 1000.0)
            state.current_step_aruco += 1

    def tracker_call(self, original, *args, **kwargs):
        state = self.state
        if state is None or not (state.measuring and state.in_step):
            return original(*args, **kwargs)
        start = self.clock()
        try:
            return original(*args, **kwargs)
        finally:
            state.tracker_ms.append((self.clock() - start) * 1000.0)

    def pose_call(self, original, *args, **kwargs):
        state = self.state
        if state is None or not (state.measuring and state.in_step):
            return original(*args, **kwargs)
        start = self.clock()
        try:
            return original(*args, **kwargs)
        finally:
            state.pose_ms.append((self.clock() - start) * 1000.0)

    def sink_call(self, original, *args, **kwargs):
        state = self.state
        if state is None or not state.measuring:
            return original(*args, **kwargs)
        start = self.clock()
        try:
            return original(*args, **kwargs)
        finally:
            state.sink_ms.append((self.clock() - start) * 1000.0)

    def finish_bootstrap_call(self, original, *args, **kwargs):
        result = original(*args, **kwargs)
        state = self.state
        if (
            state is not None
            and state.roi_mode
            and not state.measuring
            and result
        ):
            state.begin(
                self.clock(),
                video_time=(
                    state.current_video_time if state.video_mode else None
                ),
            )
        return result

    def _video_read_call(self, original, *args, **kwargs):
        state = self.state
        if state.stopped:
            self._tick()
            return None
        current = state.current_video_time
        if state.measuring:
            if (
                state.measured_start_video is not None
                and current is not None
                and current - state.measured_start_video
                >= self.measure_video_seconds
            ):
                state.stopped = True
                state.stop_reason = "measured"
                now = self.clock()
                state.measured_end = now
                state.measured_end_video = current
                self._tick()
                return None
            frame = original(*args, **kwargs)
            if frame is None:
                state.stopped = True
                state.stop_reason = "video ended"
                if not self.full_video:
                    state.failure_reason = (
                        "video ended before measurement window"
                    )
                self._tick()
                return None
            source = args[0] if args else None
            state.current_video_time = getattr(source, "time", None)
            state.read_times.append(self.clock())
            self._tick()
            return frame
        if (
            state.calibration_start_video is not None
            and current is not None
            and current - state.calibration_start_video
            >= self.calibration_timeout
        ):
            state.stopped = True
            state.stop_reason = "calibration timeout"
            state.failure_reason = "calibration timeout"
            self._tick()
            return None
        frame = original(*args, **kwargs)
        if frame is None:
            state.stopped = True
            state.stop_reason = "video ended"
            state.failure_reason = "video ended before calibration"
            self._tick()
            return None
        source = args[0] if args else None
        state.current_video_time = getattr(source, "time", None)
        if state.calibration_start_video is None:
            state.calibration_start_video = state.current_video_time
        self._tick()
        return frame

    def read_call(self, original, *args, **kwargs):
        state = self.state
        if state is None:
            return original(*args, **kwargs)
        if state.video_mode:
            return self._video_read_call(original, *args, **kwargs)
        now = self.clock()
        if state.stopped:
            self._tick()
            return None
        if state.measuring:
            if now - state.measured_start >= self.measure_seconds:
                state.stopped = True
                state.stop_reason = "measured"
                state.measured_end = now
                self._tick()
                return None
            frame = original(*args, **kwargs)
            if frame is not None:
                state.read_times.append(self.clock())
            else:
                state.failure_reason = "stream ended"
            self._tick()
            return frame
        if (
            state.calibration_started is not None
            and now - state.calibration_started >= self.calibration_timeout
        ):
            state.stopped = True
            state.stop_reason = "calibration timeout"
            state.failure_reason = "calibration timeout"
            self._tick()
            return None
        frame = original(*args, **kwargs)
        if frame is None:
            state.failure_reason = "stream ended"
        self._tick()
        return frame

    def finalize(self, run, error=None):
        state = self.state
        if state is None:
            raise RuntimeError("finalize called before reset")

        if not state.measuring:
            status = "FAIL"
            reason = state.failure_reason or "calibration timeout"
        elif error is not None:
            status = "FAIL"
            reason = state.failure_reason or _error_text(error)
        elif state.stop_reason != "measured" and not (
            self.full_video and state.stop_reason == "video ended"
        ):
            status = "FAIL"
            reason = state.failure_reason or (
                f"measurement did not reach {self.measure_seconds:g}s"
            )
        else:
            status = "PASS"
            reason = ""

        steps = state.step_ms
        frame_count = len(steps)
        measured_seconds = 0.0
        if state.measured_start is not None:
            end = state.measured_end
            if end is None:
                end = self.clock()
            measured_seconds = max(0.0, end - state.measured_start)

        if state.measured_start is not None and state.calibration_started is not None:
            calibration_seconds = max(
                0.0, state.measured_start - state.calibration_started
            )
        elif state.stop_reason == "calibration timeout":
            calibration_seconds = self.calibration_timeout
        else:
            calibration_seconds = 0.0

        measured_video_seconds = 0.0
        calibration_video_seconds = 0.0
        if state.video_mode:
            start_video = state.measured_start_video
            end_video = state.measured_end_video
            if start_video is not None:
                if end_video is None:
                    end_video = state.current_video_time
                if end_video is not None:
                    measured_video_seconds = max(0.0, end_video - start_video)
            cal_start = state.calibration_start_video
            if start_video is not None and cal_start is not None:
                calibration_video_seconds = max(0.0, start_video - cal_start)
            elif state.stop_reason == "calibration timeout":
                calibration_video_seconds = self.calibration_timeout

        if len(state.read_times) >= 2:
            span = state.read_times[-1] - state.read_times[0]
            achieved_fps = (len(state.read_times) - 1) / span if span > 0 else 0.0
        elif measured_seconds > 0:
            achieved_fps = frame_count / measured_seconds
        else:
            achieved_fps = 0.0

        budget_ms = 1000.0 / float(run.fps) if run.fps else 0.0
        over_budget = sum(1 for value in steps if value > budget_ms)
        aruco_calls = len(state.aruco_ms)

        return {
            "status": status,
            "mode": run.mode,
            "camera_id": self.camera_id,
            "resolution": run.resolution,
            "fps_target": run.fps,
            "achieved_fps": round(achieved_fps, 3),
            "calibration_seconds": round(calibration_seconds, 3),
            "measured_seconds": round(measured_seconds, 3),
            "frame_count": frame_count,
            "step_median_ms": round(_median(steps), 3),
            "step_p95_ms": round(_percentile(steps, 95), 3),
            "step_max_ms": round(max(steps), 3) if steps else 0.0,
            "detect_median_ms": round(_median(state.detect_ms), 3),
            "detect_p95_ms": round(_percentile(state.detect_ms, 95), 3),
            "aruco_calls_per_frame": round(
                aruco_calls / frame_count if frame_count else 0.0, 3
            ),
            "aruco_median_ms": round(_median(state.aruco_ms), 3),
            "tracker_median_ms": round(_median(state.tracker_ms), 3),
            "pose_median_ms": round(_median(state.pose_ms), 3),
            "sink_median_ms": round(_median(state.sink_ms), 3),
            "budget_ms": round(budget_ms, 3),
            "over_budget_frames": over_budget,
            "failure_reason": reason,
            "source": "video" if run.video else "camera",
            "stream_source": "video" if run.video else self.live_source,
            "video": Path(run.video).name if run.video else "",
            "source_resolution": run.source_resolution or run.resolution,
            "video_fps": (
                round(float(run.video_fps or run.fps), 3) if run.video else 0.0
            ),
            "measured_video_seconds": round(measured_video_seconds, 3),
            "calibration_video_seconds": round(calibration_video_seconds, 3),
            "live_frames": state.live_frames,
            "calibrated_ratio": round(
                state.calibrated_frames / state.live_frames
                if state.live_frames
                else 0.0,
                3,
            ),
            "marker4_ratio": round(
                state.marker4_frames / state.calibrated_frames
                if state.calibrated_frames
                else 0.0,
                3,
            ),
            "valid_pose_ratio": round(
                state.valid_pose_frames / state.calibrated_frames
                if state.calibrated_frames
                else 0.0,
                3,
            ),
            "lost_frames": state.lost_frames,
            "loss_events": state.loss_events,
            "longest_loss_frames": state.longest_loss,
            "full_checks": state.aruco_full_calls,
        }


def _median(values):
    return float(statistics.median(values)) if values else 0.0


def _percentile(values, percentile):
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = int(round((percentile / 100.0) * (len(ordered) - 1)))
    rank = max(0, min(len(ordered) - 1, rank))
    return float(ordered[rank])


def _error_text(error):
    if isinstance(error, SystemExit):
        return f"exited with code {error.code}"
    return f"{type(error).__name__}: {error}"


class NullWriter:
    """Discards rows; CSV is opt-in via --output."""

    def write(self, row):
        pass

    def close(self):
        pass


class CsvWriter:
    """Incremental CSV writer that flushes after every run."""

    def __init__(self, path):
        self.path = Path(path).expanduser()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        self.handle = open(self.path, "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(
            self.handle, fieldnames=CSV_FIELDS, extrasaction="ignore"
        )
        self.writer.writeheader()
        self._flush()

    def write(self, row):
        self.writer.writerow({field: row.get(field) for field in CSV_FIELDS})
        self._flush()

    def _flush(self):
        self.handle.flush()
        try:
            os.fsync(self.handle.fileno())
        except OSError:
            pass

    def close(self):
        self.handle.close()


class BenchmarkUI(LiveProgress):
    """pytest-like progress output using only the standard library."""

    def __init__(
        self,
        stream=None,
        measure_seconds=MEASURE_SECONDS,
        calibration_timeout=CALIBRATION_TIMEOUT_SECONDS,
        clock=time.monotonic,
        table_style="simple",
        table_reverse=False,
        table_mode="both",
        terminal_width=None,
    ):
        super().__init__(stream=stream, clock=clock)
        self.table_style = table_style
        self.table_reverse = table_reverse
        self.table_mode = table_mode
        self.terminal_width = terminal_width
        self.measure_seconds = float(measure_seconds)
        self.calibration_timeout = float(calibration_timeout)

    def announce(self, total):
        self.total = total
        self.start_time = self.clock()
        self._write("VisionGraph Evaluation\n")
        self._write(f"collected {total} runs\n")

    def begin_run(self, index, total, run):
        self._begin(index, total, run)

    def finish_run(self, index, total, row):
        self._finish(index, total, row)

    def summary(self, rows):
        passed = sum(1 for row in rows if row.get("status") == "PASS")
        failed = len(rows) - passed
        self._write(self._summary_line(passed, failed))
        self._write(self._table(rows))

    def _table(self, rows):
        ordered = sorted(
            rows, key=lambda r: r["achieved_fps"], reverse=not self.table_reverse
        )
        bench = [
            ("mode", lambda r: r["mode"]),
            ("res", lambda r: r["resolution"]),
            ("step", lambda r: f"{r['step_median_ms']:.2f}"),
            ("p95", lambda r: f"{r['step_p95_ms']:.2f}"),
            ("fps", lambda r: f"{r['achieved_fps']:.1f}"),
        ]
        check = [
            ("cov", lambda r: f"{r.get('valid_pose_ratio', 0):.0%}"),
            ("lost", lambda r: r.get("lost_frames", 0)),
            ("loss", lambda r: r.get("loss_events", 0)),
            ("worst", lambda r: r.get("longest_loss_frames", 0)),
            ("full", lambda r: r.get("full_checks", 0)),
        ]
        result = [("result", lambda r: r["status"])]
        if self.table_mode == "bench":
            groups = [bench + result]
        elif self.table_mode == "check":
            groups = [bench[:2] + check + result]
        else:
            groups = [bench + check + result]
        width = self.terminal_width or shutil.get_terminal_size().columns
        rendered = [self._render_table(ordered, groups[0])]
        if max(len(line) for line in rendered[0].splitlines()) > width:
            if self.table_mode == "both":
                # One wide table wraps badly in a normal terminal; the
                # same columns as two stacked tables stay readable.
                groups = [bench + result, bench[:2] + check + result]
                rendered = [
                    self._render_table(ordered, group) for group in groups
                ]
            if any(
                len(line) > width
                for table in rendered
                for line in table.splitlines()
            ):
                rendered = [
                    self._render_table(ordered, group, compact=True)
                    for group in groups
                ]
        return "\n" + "\n\n".join(rendered) + "\n"

    def _render_table(self, ordered, columns, compact=False):
        short = {
            "resolution": "res",
            "coverage": "cov",
            "worst loss": "worst",
            "full checks": "full",
        }
        headers = [
            short.get(name, name) if compact else name
            for name, _ in columns
        ]
        return tabulate(
            [[fn(row) for _, fn in columns] for row in ordered],
            headers=headers,
            tablefmt="simple" if compact else self.table_style,
        )

    def _stage_line(self, index, run, state, now):
        prefix = (
            f"[{index}/{self.total}] {run.mode} {run.resolution} "
            f"@{run.fps:.1f}fps:"
        )
        if state is not None and state.measuring and state.measured_start is not None:
            elapsed = max(0.0, now - state.measured_start)
            if self.measure_seconds == float("inf"):
                return f"{prefix} measuring {elapsed:04.1f}s (full video)"
            return (
                f"{prefix} measuring "
                f"{elapsed:04.1f}/{self.measure_seconds:.1f}s"
            )
        return f"{prefix} calibrating..."

    def _result_line(self, index, total, row):
        label = (
            f"[{index}/{total}] {row['mode']} {row['resolution']} "
            f"@{int(row['fps_target'])}fps"
        )
        if row.get("status") == "PASS":
            return (
                f"PASS {label} step={row['step_median_ms']:.2f}ms "
                f"p95={row['step_p95_ms']:.2f}ms fps={row['achieved_fps']:.1f}"
            )
        return f"FAIL {label} {row.get('failure_reason', '')}"

    def _fraction(self, state, now):
        if state is None:
            return 0.0
        if state.measuring and state.measured_start is not None:
            return min(
                1.0,
                max(0.0, (now - state.measured_start) / self.measure_seconds),
            )
        if state.calibration_started is not None and self.calibration_timeout > 0:
            return min(
                0.95,
                max(
                    0.0,
                    (now - state.calibration_started) / self.calibration_timeout,
                ),
            )
        return 0.0


_format_clock = format_clock
_format_summary = format_summary


_PATCHES = None


def install_instrumentation(recorder):
    """Wrap the live classes/functions once; safe to call repeatedly."""
    global _PATCHES
    if _PATCHES is not None and _PATCHES.installed:
        return

    def make_wrapper(dispatch):
        def build(original):
            def wrapper(*args, **kwargs):
                return dispatch(original, *args, **kwargs)

            wrapper._benchmark_wrapped = True
            return wrapper

        return build

    patches = ScopedPatches()
    patches.add(
        pipeline.VisionPipeline,
        "step",
        make_wrapper(lambda original, *a, **k: recorder.step_call(original, *a, **k)),
    )
    patches.add(
        pipeline.VisionPipeline,
        "finish_bootstrap",
        make_wrapper(
            lambda original, *a, **k: recorder.finish_bootstrap_call(
                original, *a, **k
            )
        ),
    )
    patches.add(
        pipeline,
        "find_marker_squares",
        make_wrapper(
            lambda original, *a, **k: recorder.full_scan_call(original, *a, **k)
        ),
    )
    patches.add(
        ArucoMarkerDetector,
        "detect",
        make_wrapper(
            lambda original, *a, **k: recorder.detect_call(original, *a, **k)
        ),
    )
    patches.add(
        ArucoMarkerDetector,
        "_detect_aruco",
        make_wrapper(
            lambda original, *a, **k: recorder.aruco_call(original, *a, **k)
        ),
    )
    patches.add(
        MarkerTracker,
        "update",
        make_wrapper(
            lambda original, *a, **k: recorder.tracker_call(original, *a, **k)
        ),
    )
    patches.add(
        PoseEstimator,
        "update",
        make_wrapper(lambda original, *a, **k: recorder.pose_call(original, *a, **k)),
    )
    patches.add(
        visiongraph,
        "_publish_vision_step",
        make_wrapper(lambda original, *a, **k: recorder.sink_call(original, *a, **k)),
    )
    patches.add(
        sources.MjpegSource,
        "read",
        make_wrapper(lambda original, *a, **k: recorder.read_call(original, *a, **k)),
    )
    patches.add(
        sources.H264WebSocketSource,
        "read",
        make_wrapper(lambda original, *a, **k: recorder.read_call(original, *a, **k)),
    )
    patches.add(
        sources.DownscaleSource,
        "read",
        make_wrapper(lambda original, *a, **k: recorder.read_call(original, *a, **k)),
    )
    patches.install()
    _PATCHES = patches


def uninstall_instrumentation():
    global _PATCHES
    if _PATCHES is not None:
        _PATCHES.uninstall()
        _PATCHES = None


def observation_from_state(state, row):
    """Build the shared verdict observation from benchmark run state."""
    return VideoObservation(
        live_frames=state.live_frames,
        calibrated_frames=state.calibrated_frames,
        confirmed_frames=state.confirmed_frames,
        marker4_frames=state.marker4_frames,
        valid_pose_frames=state.valid_pose_frames,
        modes_seen=frozenset(state.modes_seen),
        full_scan_calls=state.full_scan_calls,
        aruco_calls=len(state.aruco_ms),
        aruco_full_calls=state.aruco_full_calls,
        measured_video_seconds=float(row.get("measured_video_seconds") or 0.0),
        stop_reason=state.stop_reason,
        bootstrap_done=state.measuring or state.live_frames > 0,
        last_confirmed=state.last_confirmed,
        extra={"measure_started": state.measuring},
    )


def run_matrix(
    runs,
    *,
    camera_id,
    marker_area,
    writer,
    recorder,
    ui,
    workdir,
    hub_url=None,
    source="h264",
    bitrate=camera_select.DEFAULT_H264_BITRATE,
    main_func=None,
    verdict=False,
    min_coverage=0.8,
    measure_video_seconds=MEASURE_VIDEO_SECONDS,
    grayscale=True,
):
    """Run every spec, write CSV incrementally, and keep going after failures."""
    if main_func is None:
        main_func = visiongraph.main
    recorder.on_tick = ui.tick
    recorder.live_source = source
    rows = []
    total = len(runs)
    for index, run in enumerate(runs, 1):
        state_path = workdir / f"run_{index:04d}.json"
        log_path = workdir / f"run_{index:04d}.log"
        recorder.camera_id = str(run.camera_id or camera_id)
        recorder.reset(run)
        ui.begin_run(index, total, run)
        argv = build_argv(
            run,
            camera_id,
            marker_area,
            state_path,
            hub_url=hub_url,
            source=source,
            bitrate=bitrate,
            grayscale=grayscale,
        )
        error = None
        try:
            with open(log_path, "w", encoding="utf-8") as log:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    main_func(argv)
        except SystemExit as exc:
            error = exc
        except Exception as exc:  # noqa: BLE001 - recorded per run, then continue
            error = exc
        row = recorder.finalize(run, error)
        if verdict and recorder.state is not None:
            reasons = verdict_reasons(
                observation_from_state(recorder.state, row),
                run.mode,
                min_coverage,
                measure_video_seconds,
            )
            if reasons:
                row["status"] = "FAIL"
                existing = row.get("failure_reason") or ""
                row["failure_reason"] = "; ".join(
                    part for part in [existing, *reasons] if part
                )
        writer.write(row)
        ui.finish_run(index, total, row)
        rows.append(row)
    ui.summary(rows)
    return rows


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if (
        not math.isfinite(float(args.measure_video_seconds))
        or float(args.measure_video_seconds) <= 0
    ):
        parser.error("--measure-video-seconds must be a positive finite number")
    if args.bitrate <= 0:
        parser.error("--bitrate must be a positive integer")

    if not args.live:
        try:
            videos = video_fixtures.find_videos(args.video_dir)
            runs = build_video_run_matrix(
                videos,
                fit=args.fit,
                camera_id=args.camera_id,
                marker_area=args.marker_area,
                modes=args.mode,
                resolutions=args.res,
                all_resolutions=args.all_resolutions,
                grayscale=args.gray,
            )
        except (video_fixtures.VideoFixtureError, BenchmarkError) as exc:
            parser.error(str(exc))
        camera_id = str(args.camera_id) if args.camera_id else "video"
        hub_url = None
    else:
        if not args.camera_id:
            parser.error("--camera-id is required with --live")
        if not args.marker_area:
            parser.error("--marker-area is required with --live")
        if args.hub_url:
            discovery.use_static_url(args.hub_url)
        if args.source == "h264":
            try:
                sources.require_h264_dependencies()
            except RuntimeError as exc:
                parser.error(str(exc))
        try:
            camera, resolutions = select_target_camera(args, parser)
        except BenchmarkError as exc:
            parser.error(str(exc))
        selected = eval_cases.resolve_modes(args.mode)
        runs = build_run_matrix(
            resolutions,
            modes=tuple(
                (name, eval_cases.mode_spec(name).flags) for name in selected
            ),
        )
        camera_id = str(camera["id"])
        hub_url = args.hub_url

    recorder = Recorder(
        camera_id,
        measure_seconds=MEASURE_SECONDS,
        calibration_timeout=args.calibration_timeout,
        measure_video_seconds=(
            float("inf") if args.full_video else args.measure_video_seconds
        ),
        full_video=args.full_video,
    )
    ui = BenchmarkUI(
        measure_seconds=(
            float("inf") if args.full_video else MEASURE_SECONDS
        ),
        calibration_timeout=args.calibration_timeout,
        table_style=args.table_style,
        table_reverse=args.table_reverse,
        table_mode=args.table_mode,
    )
    ui.announce(len(runs))

    writer = NullWriter()
    if args.output is not None:
        try:
            writer = CsvWriter(args.output)
        except OSError as exc:
            parser.error(f"cannot write CSV output {args.output}: {exc}")

    install_instrumentation(recorder)
    rows = []
    load_summaries = []
    try:
      for load_kind in (args.background_load or ["none"]):
        load = BackgroundLoad(
            load_kind,
            hub_url or args.hub_url,
            args.background_load_camera or args.camera_id or camera_id,
            resolution=args.background_load_res,
            bitrate=args.background_load_bitrate,
        ).start()
        load.wait_ready()
        try:
          with tempfile.TemporaryDirectory(prefix="visiongraph_benchmark_") as tmp:
            condition_rows = run_matrix(
                runs,
                camera_id=camera_id,
                marker_area=args.marker_area,
                writer=writer,
                recorder=recorder,
                ui=ui,
                workdir=Path(tmp),
                hub_url=hub_url,
                source=args.source,
                bitrate=args.bitrate,
                verdict=not args.live,
                min_coverage=args.min_coverage,
                measure_video_seconds=(
                    float("inf")
                    if args.full_video
                    else args.measure_video_seconds
                ),
                grayscale=args.gray,
            )
        finally:
            summary = load.stop()
            load_summaries.append(summary)
            for row in condition_rows:
                row["background_load"] = load_kind
            rows.extend(condition_rows)
            print(
                f"background load {summary['kind']}: "
                f"{summary['frames']} frames, {summary['fps']:.1f} fps, "
                f"valid={summary['valid']}"
                + ("" if summary["valid"] else
                   " INVALID: " + "; ".join(summary["invalid_reasons"])),
                flush=True,
            )
    finally:
        uninstall_instrumentation()
        writer.close()
    if not args.live and any(row.get("status") != "PASS" for row in rows):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
