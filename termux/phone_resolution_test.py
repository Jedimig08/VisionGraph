"""Measure CommandHub H.264 throughput at every advertised phone resolution.

Run this directly in Termux to find which resolutions the phone can capture at
a usable frame rate.  It reports frame arrivals, decoded frames, effective FPS,
and frame brightness for each advertised resolution.
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent.parent))

import argparse
import json

import machine_config
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import h264_utils

DEFAULT_SECONDS = 5.0
DEFAULT_FPS = 30.0
DEFAULT_BITRATE = 8_000_000
DEFAULT_OUTPUT = "phone_resolution_probe.json"
BLACK_FRAME_THRESHOLD = 2.0
REALTIME_RATIO = 0.8
PARTIAL_RATIO = 0.2


class ThroughputTestError(RuntimeError):
    """A resolution-probe setup or analysis problem."""


def _resolution_type(value):
    try:
        return h264_utils._parse_resolution(value)
    except h264_utils.PhoneRecordError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_stream_url(hub_url, camera_id, resolution, fps, bitrate):
    width, height = resolution
    return h264_utils._h264_url(
        hub_url, camera_id, int(width), int(height), float(fps), int(bitrate)
    )


def _sample_brightness(video_path):
    try:
        import cv2
    except ImportError:
        return None
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return None
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        indices = sorted({0, count // 2, count - 1}.intersection(range(max(count, 0))))
        values = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if ok and frame is not None:
                values.append(float(frame.mean()))
        if not values:
            return None
        return max(values)
    finally:
        capture.release()


def classify_result(effective_fps, requested_fps, brightness, check_brightness):
    if check_brightness and brightness is not None and brightness < BLACK_FRAME_THRESHOLD:
        return "black"
    if not math.isfinite(effective_fps) or effective_fps <= 0:
        return "no-data"
    ratio = effective_fps / requested_fps
    if ratio >= REALTIME_RATIO:
        return "realtime"
    if ratio >= PARTIAL_RATIO:
        return "partial"
    return "slow"


def probe_resolution(
    hub_url,
    camera_id,
    resolution,
    fps,
    bitrate,
    seconds,
    work_dir,
    *,
    timeout=h264_utils.IDLE_TIMEOUT_SECONDS,
    check_brightness=True,
    capture=None,
    remux=None,
    probe=None,
    brightness=None,
    clock=time.monotonic,
    printer=print,
    signal_handlers=False,
):
    width, height = resolution
    label = h264_utils.format_resolution(resolution)
    url = build_stream_url(hub_url, camera_id, resolution, fps, bitrate)
    raw_path = Path(work_dir) / f"capture_{label}.h264"
    mp4_path = Path(work_dir) / f"capture_{label}.mp4"
    result = {
        "resolution": label,
        "requested_fps": float(fps),
        "status": "no-data",
        "frames_arrived": 0,
        "frames_decoded": 0,
        "elapsed_seconds": 0.0,
        "delivery_fps": 0.0,
        "arrival_fps": 0.0,
        "effective_fps": 0.0,
        "realtime_seconds": 0.0,
        "brightness": None,
        "bytes": 0,
        "error": None,
    }
    try:
        capture_fn = capture or h264_utils._capture_raw
        stats = capture_fn(
            url,
            raw_path,
            seconds,
            timeout=timeout,
            progress_interval=0.0,
            clock=clock,
            printer=printer,
            signal_handlers=signal_handlers,
        )
        arrivals = len(stats.frame_times)
        elapsed = float(stats.elapsed)
        result.update(
            {
                "frames_arrived": arrivals,
                "elapsed_seconds": round(elapsed, 3),
                "delivery_fps": round(arrivals / max(elapsed, 1e-9), 3),
                "bytes": stats.bytes_written,
            }
        )
        if arrivals < 2:
            return result
        arrival_fps = h264_utils._playback_fps(
            stats.frame_times, arrivals, elapsed, fps
        )
        realtime_seconds = arrivals / arrival_fps if arrival_fps > 0 else 0.0
        result["arrival_fps"] = round(arrival_fps, 3)
        result["realtime_seconds"] = round(realtime_seconds, 3)
        remux_fn = remux or h264_utils._remux_h264
        probe_fn = probe or h264_utils._probe_video
        remux_fn(
            raw_path, mp4_path, arrival_fps, frame_times=stats.frame_times
        )
        info = probe_fn(mp4_path)
        decoded = int(info["frames"])
        effective_fps = decoded / max(elapsed, 1e-9)
        brightness_fn = brightness or _sample_brightness
        sample = brightness_fn(mp4_path) if check_brightness else None
        result.update(
            {
                "frames_decoded": decoded,
                "effective_fps": round(effective_fps, 3),
                "brightness": None if sample is None else round(sample, 3),
                "status": classify_result(
                    effective_fps, float(fps), sample, check_brightness
                ),
            }
        )
        return result
    finally:
        for path in (raw_path, mp4_path):
            try:
                path.unlink()
            except OSError:
                pass


def _viewer_is_running(runner):
    try:
        completed = runner(
            ["visiongraph-service", "status"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    output = f"{getattr(completed, 'stdout', '') or ''}\n{getattr(completed, 'stderr', '') or ''}"
    return "viewer is running" in output


def _run_viewer_command(runner, action):
    try:
        runner(
            ["visiongraph-service", action],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return True


def select_resolutions(camera, explicit, min_width, min_height):
    supported = h264_utils.normalize_resolutions(camera.get("supportedResolutions"))
    if explicit:
        return list(explicit)
    return [
        resolution
        for resolution in supported
        if resolution[0] >= min_width and resolution[1] >= min_height
    ]


def format_result_line(result):
    status = result["status"]
    brightness = result.get("brightness")
    bright_text = "n/a" if brightness is None else f"{brightness:.1f}"
    return (
        f"{result['resolution']:>12}: {status:<8} "
        f"arrived={result['frames_arrived']:>4} "
        f"decoded={result['frames_decoded']:>4} "
        f"effective={result['effective_fps']:>6.2f}fps "
        f"cadence={result['arrival_fps']:>6.2f}fps "
        f"video={result['realtime_seconds']:>6.2f}s "
        f"brightness={bright_text}"
    )


def run_probe(args, printer=print, runner=None, clock=time.monotonic):
    runner = runner or subprocess.run
    cameras = h264_utils._fetch_cameras(args.hub_url, timeout=args.timeout)
    camera = h264_utils._select_camera(cameras, args.camera_id)
    resolutions = select_resolutions(
        camera, args.res, args.min_width, args.min_height
    )
    if not resolutions:
        raise ThroughputTestError("no advertised resolutions matched the filters")
    paused = False
    if not args.keep_viewer:
        paused = _viewer_is_running(runner) and _run_viewer_command(runner, "stop")
    results = []
    directory = tempfile.TemporaryDirectory(prefix="visiongraph-probe-")
    try:
        for resolution in resolutions:
            label = h264_utils.format_resolution(resolution)
            printer(f"Testing {label} ...", flush=True)
            try:
                result = probe_resolution(
                    args.hub_url,
                    args.camera_id,
                    resolution,
                    args.fps,
                    args.bitrate,
                    args.seconds,
                    directory.name,
                    timeout=args.timeout,
                    check_brightness=not args.no_brightness,
                    clock=clock,
                    printer=printer,
                    signal_handlers=True,
                )
            except Exception as exc:
                result = {
                    "resolution": label,
                    "requested_fps": float(args.fps),
                    "status": "error",
                    "frames_arrived": 0,
                    "frames_decoded": 0,
                    "elapsed_seconds": 0.0,
                    "delivery_fps": 0.0,
                    "arrival_fps": 0.0,
                    "effective_fps": 0.0,
                    "realtime_seconds": 0.0,
                    "brightness": None,
                    "bytes": 0,
                    "error": str(exc),
                }
            results.append(result)
            printer(format_result_line(result), flush=True)
            if result.get("error"):
                printer(f"  error: {result['error']}", flush=True)
    finally:
        directory.cleanup()
        if paused:
            _run_viewer_command(runner, "start")
    report = {
        "camera_id": str(args.camera_id),
        "hub_url": args.hub_url,
        "requested_fps": float(args.fps),
        "bitrate": int(args.bitrate),
        "seconds_per_resolution": float(args.seconds),
        "camera": h264_utils._camera_summary(camera),
        "results": results,
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    printer(f"Report: {output}", flush=True)
    return report


def build_parser():
    parser = argparse.ArgumentParser(
        description="Test phone H.264 throughput at every advertised resolution"
    )
    parser.add_argument("--camera-id", default=None, help="CommandHub camera id (default: saved machine config)")
    parser.add_argument(
        "--res",
        action="append",
        type=_resolution_type,
        help="only test this WxH resolution; repeat to select several",
    )
    parser.add_argument(
        "--fps", type=float, default=DEFAULT_FPS, help="requested FPS per test"
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=DEFAULT_SECONDS,
        help="wall-clock seconds per resolution",
    )
    parser.add_argument(
        "--bitrate", type=int, default=DEFAULT_BITRATE, help="H.264 bitrate"
    )
    parser.add_argument("--min-width", type=int, default=0)
    parser.add_argument("--min-height", type=int, default=0)
    parser.add_argument(
        "--timeout",
        type=float,
        default=h264_utils.IDLE_TIMEOUT_SECONDS,
        help="idle timeout per stream",
    )
    parser.add_argument("--hub-url", default=h264_utils.DEFAULT_HUB_URL)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--keep-viewer",
        action="store_true",
        help="do not pause and restart the phone viewer",
    )
    parser.add_argument(
        "--no-brightness",
        action="store_true",
        help="skip black-frame detection",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not args.camera_id:
        args.camera_id = machine_config.load_camera_id()
    if not args.camera_id:
        print("--camera-id is required (no saved camera in machine config)", file=sys.stderr)
        return 2
    if args.fps <= 0 or args.seconds <= 0 or args.bitrate <= 0 or args.timeout <= 0:
        print("fps, seconds, bitrate, and timeout must be positive", file=sys.stderr)
        return 2
    try:
        run_probe(args)
    except Exception as exc:
        print(f"Resolution probe failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
