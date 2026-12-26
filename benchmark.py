"""VisionGraph benchmark over the live H.264/MJPEG stream or local video fixtures.

Live mode drives the real ``visiongraph.main()`` entrypoint in-process for every
advertised >=640x480 resolution of one explicit camera, all three detection
modes, and 30 FPS.  ``--video`` scans a local folder of recorded clips and
sidecars, replays every eligible resolution and mode with deterministic video
timestamps, and writes one machine-readable CSV row per run.

Only the standard library is used in addition to VisionGraph's own modules.  No
synthetic frames are generated and no detection logic is modified.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import math
import os
import statistics
import sys
import tempfile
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
from vision import pipeline
from vision.detection.aruco import ArucoMarkerDetector
from vision.tracking.pose import PoseEstimator
from vision.tracking.tracker import MarkerTracker

MEASURE_SECONDS = 10.0
MEASURE_VIDEO_SECONDS = 10.0
CALIBRATION_TIMEOUT_SECONDS = 60.0
DEFAULT_OUTPUT = "/sdcard/Download/visiongraph_benchmark.csv"
FPS_TARGETS = (30,)
MIN_WIDTH = 640
MIN_HEIGHT = 480

MODES = (
    ("previous", ()),
    ("previous-with-ROI", ("--roi-detection", "--previous-with-roi")),
    ("geometric", ("--roi-detection", "--geometric-detection")),
)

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
    "resize_median_ms",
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
    fit: str = "crop"
    marker_area: tuple | None = None


def _marker_area_type(value):
    try:
        return argv_config.parse_marker_area(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark realtime VisionGraph detection modes over the CommandHub "
            "camera stream."
        )
    )
    parser.add_argument(
        "--camera-id",
        help="CommandHub camera id to benchmark (live mode; optional filter with --video)",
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
            "(required live; optional with --video to override sidecars)"
        ),
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="benchmark local clips from the video folder instead of CommandHub",
    )
    parser.add_argument(
        "--video-dir",
        help="folder containing recorded clips and sidecars",
    )
    parser.add_argument(
        "--fit",
        choices=video_fixtures.FIT_MODES,
        default="crop",
        help="how to adapt a clip to each target resolution (default crop)",
    )
    parser.add_argument(
        "--measure-video-seconds",
        type=float,
        default=MEASURE_VIDEO_SECONDS,
        help=(
            "video-time seconds measured after calibration in --video mode "
            f"(default {MEASURE_VIDEO_SECONDS:g})"
        ),
    )
    parser.add_argument("--hub-url", help="CommandHub base URL (skips mDNS)")
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"CSV output path (default {DEFAULT_OUTPUT})",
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


def build_run_matrix(resolutions, fps_targets=FPS_TARGETS, modes=MODES):
    """Build the full matrix, rotating mode order per resolution/FPS pair."""
    runs = []
    combo = 0
    for resolution in resolutions:
        for fps in fps_targets:
            offset = combo % len(modes)
            rotated = list(modes[offset:]) + list(modes[:offset])
            for mode, flags in rotated:
                runs.append(RunSpec(mode, resolution, int(fps), tuple(flags)))
            combo += 1
    return runs


def build_video_run_matrix(
    videos, *, fit="crop", camera_id=None, marker_area=None
):
    """Build the video matrix: clips x eligible resolutions x detection modes."""
    runs = []
    combo = 0
    for video in videos:
        metadata = video_fixtures.load_metadata(video)
        video_camera_id = str(metadata.get("camera_id", ""))
        if camera_id is not None and video_camera_id != str(camera_id):
            continue
        clip_marker_area = marker_area
        if clip_marker_area is None:
            clip_marker_area = video_fixtures.metadata_marker_area(metadata)
        else:
            clip_marker_area = (
                float(clip_marker_area[0]),
                float(clip_marker_area[1]),
            )
        probe = video_fixtures.probe_video(video)
        source_resolution = video_fixtures.format_resolution(
            probe["resolution"]
        )
        try:
            fps = float(metadata.get("requested_fps") or 0.0)
        except (TypeError, ValueError):
            fps = 0.0
        if not math.isfinite(fps) or fps <= 0:
            try:
                fps = float(probe.get("fps") or FPS_TARGETS[0])
            except (TypeError, ValueError):
                fps = float(FPS_TARGETS[0])
        if not math.isfinite(fps) or fps <= 0:
            fps = float(FPS_TARGETS[0])
        targets = video_fixtures.target_resolutions(
            metadata, max_size=probe["resolution"]
        )
        if not targets:
            raise BenchmarkError(
                f"{Path(video).name} has no eligible resolutions >= "
                f"{MIN_WIDTH}x{MIN_HEIGHT} at or below {source_resolution}"
            )
        for target in targets:
            resolution = video_fixtures.format_resolution(target)
            fps_value = float(fps)
            offset = combo % len(MODES)
            rotated = list(MODES[offset:]) + list(MODES[:offset])
            for mode, flags in rotated:
                runs.append(
                    RunSpec(
                        mode,
                        resolution,
                        fps_value,
                        tuple(flags),
                        video=str(video),
                        video_fps=fps_value,
                        source_resolution=source_resolution,
                        camera_id=video_camera_id or None,
                        fit=fit,
                        marker_area=clip_marker_area,
                    )
                )
            combo += 1
    if not runs:
        raise BenchmarkError(
            "no eligible video runs were found in the video folder"
        )
    return runs


def build_argv(
    run,
    camera_id,
    marker_area,
    output,
    hub_url=None,
    source="h264",
    bitrate=camera_select.DEFAULT_H264_BITRATE,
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
    argv.extend(run.flags)
    return argv


class RunState:
    """Mutable per-run measurements shared with the instrumentation wrappers."""

    def __init__(self, run):
        self.run = run
        self.video_mode = bool(run.video)
        self.roi_mode = run.mode in ("previous-with-ROI", "geometric")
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
        self.resize_ms = []
        self.read_times = []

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


class Recorder:
    """Owns the current run state and the wrapper entrypoints."""

    def __init__(
        self,
        camera_id,
        measure_seconds=MEASURE_SECONDS,
        calibration_timeout=CALIBRATION_TIMEOUT_SECONDS,
        clock=time.monotonic,
        measure_video_seconds=MEASURE_VIDEO_SECONDS,
    ):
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
        return result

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

    def resize_call(self, original, *args, **kwargs):
        state = self.state
        if state is None or not state.video_mode or not state.measuring:
            return original(*args, **kwargs)
        start = self.clock()
        try:
            return original(*args, **kwargs)
        finally:
            state.resize_ms.append((self.clock() - start) * 1000.0)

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
                state.failure_reason = "video ended before measurement window"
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
        elif state.stop_reason != "measured":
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
            "resize_median_ms": round(
                _median(state.resize_ms) if run.video else 0.0, 3
            ),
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


class BenchmarkUI:
    """pytest-like progress output using only the standard library."""

    def __init__(
        self,
        stream=None,
        measure_seconds=MEASURE_SECONDS,
        calibration_timeout=CALIBRATION_TIMEOUT_SECONDS,
    ):
        self.stream = stream if stream is not None else sys.stdout
        try:
            self.tty = bool(self.stream.isatty())
        except (AttributeError, ValueError):
            self.tty = False
        self.measure_seconds = float(measure_seconds)
        self.calibration_timeout = float(calibration_timeout)
        self.total = 0
        self.start_time = None
        self.current = None
        self.last_render = 0.0
        self.block_active = False
        self.block_lines = 0

    def _write(self, text):
        self.stream.write(text)
        try:
            self.stream.flush()
        except (AttributeError, ValueError):
            pass

    def _interval(self):
        return 0.5 if self.tty else 5.0

    def announce(self, total):
        self.total = total
        self.start_time = time.monotonic()
        self._write("VisionGraph Realtime Benchmark\n")
        self._write(f"collected {total} runs\n")

    def begin_run(self, index, total, run):
        self.total = total
        self.current = (index, run)
        self.last_render = 0.0
        self.render(None, force=True)

    def tick(self, state):
        self.render(state, force=False)

    def render(self, state, force=False):
        if self.current is None:
            return
        now = time.monotonic()
        if not force and now - self.last_render < self._interval():
            return
        self.last_render = now
        index, run = self.current
        if self.tty:
            lines = [
                self._progress_line(index, state, now),
                self._stage_line(index, run, state, now),
            ]
            self._render_live(lines)
        else:
            self._write(self._stage_line(index, run, state, now) + "\n")

    def finish_run(self, index, total, row):
        if self.tty:
            self._clear_live()
        self.current = None
        self.last_render = 0.0
        self._write(self._result_line(index, total, row) + "\n")

    def summary(self, rows):
        passed = sum(1 for row in rows if row.get("status") == "PASS")
        failed = len(rows) - passed
        elapsed = time.monotonic() - self.start_time if self.start_time else 0.0
        self._write(
            "=" * 16
            + f" {passed} passed, {failed} failed in {_format_summary(elapsed)} "
            + "=" * 16
            + "\n"
        )

    def _progress_line(self, index, state, now):
        completed = index - 1
        fraction = self._run_fraction(state, now)
        overall = (completed + fraction) / self.total if self.total else 0.0
        percent = int(overall * 100)
        filled = int(round(overall * 10))
        bar = "\u2588" * filled + "\u2591" * (10 - filled)
        elapsed = now - self.start_time if self.start_time else 0.0
        eta = elapsed / overall - elapsed if overall > 0 else 0.0
        return (
            f"[{bar}] {percent:3d}% {index}/{self.total} "
            f"elapsed {_format_clock(elapsed)} ETA {_format_clock(eta)}"
        )

    def _stage_line(self, index, run, state, now):
        prefix = f"[{index}/{self.total}] {run.mode} {run.resolution} @{run.fps}fps:"
        if state is not None and state.measuring and state.measured_start is not None:
            elapsed = max(0.0, now - state.measured_start)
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

    def _run_fraction(self, state, now):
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

    def _render_live(self, lines):
        if self.block_active:
            self._write(f"\x1b[{self.block_lines}A")
        for line in lines:
            self._write("\x1b[2K" + line + "\n")
        self.block_lines = len(lines)
        self.block_active = True

    def _clear_live(self):
        if not self.block_active:
            return
        self._write(f"\x1b[{self.block_lines}A")
        for _ in range(self.block_lines):
            self._write("\x1b[2K\n")
        self._write(f"\x1b[{self.block_lines}A")
        self.block_active = False
        self.block_lines = 0


def _format_clock(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _format_summary(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60}m{seconds % 60:02d}s"


_PATCHES = []


def install_instrumentation(recorder):
    """Wrap the live classes/functions once; safe to call repeatedly."""
    if _PATCHES:
        return

    def patch(owner, name, dispatch):
        original = getattr(owner, name)
        if getattr(original, "_benchmark_wrapped", False):
            return

        def wrapper(*args, **kwargs):
            return dispatch(original, *args, **kwargs)

        wrapper._benchmark_wrapped = True
        wrapper.__wrapped__ = original
        setattr(owner, name, wrapper)
        _PATCHES.append((owner, name, original))

    patch(
        pipeline.VisionPipeline,
        "step",
        lambda original, *a, **k: recorder.step_call(original, *a, **k),
    )
    patch(
        pipeline.VisionPipeline,
        "finish_bootstrap",
        lambda original, *a, **k: recorder.finish_bootstrap_call(original, *a, **k),
    )
    patch(
        ArucoMarkerDetector,
        "detect",
        lambda original, *a, **k: recorder.detect_call(original, *a, **k),
    )
    patch(
        ArucoMarkerDetector,
        "_detect_aruco",
        lambda original, *a, **k: recorder.aruco_call(original, *a, **k),
    )
    patch(
        MarkerTracker,
        "update",
        lambda original, *a, **k: recorder.tracker_call(original, *a, **k),
    )
    patch(
        PoseEstimator,
        "update",
        lambda original, *a, **k: recorder.pose_call(original, *a, **k),
    )
    patch(
        visiongraph,
        "_publish_vision_step",
        lambda original, *a, **k: recorder.sink_call(original, *a, **k),
    )
    patch(
        sources.MjpegSource,
        "read",
        lambda original, *a, **k: recorder.read_call(original, *a, **k),
    )
    patch(
        sources.H264WebSocketSource,
        "read",
        lambda original, *a, **k: recorder.read_call(original, *a, **k),
    )
    patch(
        sources.DownscaleSource,
        "read",
        lambda original, *a, **k: recorder.read_call(original, *a, **k),
    )
    patch(
        video_fixtures,
        "resize_frame",
        lambda original, *a, **k: recorder.resize_call(original, *a, **k),
    )


def uninstall_instrumentation():
    while _PATCHES:
        owner, name, original = _PATCHES.pop()
        setattr(owner, name, original)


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

    if args.video:
        try:
            videos = video_fixtures.find_videos(args.video_dir)
            runs = build_video_run_matrix(
                videos,
                fit=args.fit,
                camera_id=args.camera_id,
                marker_area=args.marker_area,
            )
        except (video_fixtures.VideoFixtureError, BenchmarkError) as exc:
            parser.error(str(exc))
        camera_id = str(args.camera_id) if args.camera_id else "video"
        hub_url = None
    else:
        if not args.camera_id:
            parser.error("--camera-id is required unless --video is used")
        if not args.marker_area:
            parser.error("--marker-area is required unless --video is used")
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
        runs = build_run_matrix(resolutions)
        camera_id = str(camera["id"])
        hub_url = args.hub_url

    recorder = Recorder(
        camera_id,
        measure_seconds=MEASURE_SECONDS,
        calibration_timeout=args.calibration_timeout,
        measure_video_seconds=args.measure_video_seconds,
    )
    ui = BenchmarkUI(
        measure_seconds=MEASURE_SECONDS,
        calibration_timeout=args.calibration_timeout,
    )
    ui.announce(len(runs))

    try:
        writer = CsvWriter(args.output)
    except OSError as exc:
        parser.error(f"cannot write CSV output {args.output}: {exc}")

    install_instrumentation(recorder)
    try:
        with tempfile.TemporaryDirectory(prefix="visiongraph_benchmark_") as tmp:
            run_matrix(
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
            )
    finally:
        uninstall_instrumentation()
        writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
