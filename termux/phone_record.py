"""Termux worker: record CommandHub H.264 on the phone.

PC orchestration lives in record_video.py; shared capture/remux helpers
live in h264_utils.py.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
import argparse, datetime, json, math, os, signal, sys, tempfile, time
from pathlib import Path
import h264_utils as _h
from h264_utils import (PhoneRecordError, CaptureStats, format_resolution, normalize_resolutions, parse_marker_area, _marker_area_type, _normalize_hub_url, _http_url, _h264_url, _validate_h264_fps, _validate_bitrate, _parse_resolution, _fetch_cameras, _select_camera, _requested_resolution, _has_vcl_nal, _open_websocket, _capture_raw, _format_fps, _parse_rate, _aligned_frame_seconds, _remux_h264_timed, _remux_h264, _probe_video, _playback_fps, _write_json_atomic, _camera_summary, DEFAULT_PHONE_HOST, DEFAULT_PHONE_DIR, PHONE_RESULT_PREFIX, DEFAULT_SECONDS, DEFAULT_FPS, DEFAULT_BITRATE, DEFAULT_HUB_URL, H264_MAX_MESSAGE_BYTES, CONNECT_TIMEOUT_SECONDS, IDLE_TIMEOUT_SECONDS, REMUX_TIMEOUT_SECONDS, PROGRESS_INTERVAL_SECONDS, TIMESTAMP_TIME_BASE, _START_CODE)  # noqa: F401 - re-exported for existing callers/tests

def record(args):
    seconds = float(args.seconds)
    if not math.isfinite(seconds) or seconds <= 0:
        raise PhoneRecordError("--seconds must be a positive finite number")
    fps = _validate_h264_fps(args.fps)
    bitrate = _validate_bitrate(args.bitrate)
    marker_width, marker_height = args.marker_area
    hub_url = args.hub_url or DEFAULT_HUB_URL

    cameras = _fetch_cameras(hub_url)
    camera = _select_camera(cameras, args.camera_id)
    supported = normalize_resolutions(camera.get("supportedResolutions", []))
    requested = _requested_resolution(args.res, supported)
    # Colour recording. CommandHub has mono/gl grayscale modes;
    # phone_record does not request them yet.
    stream_url = _h264_url(
        hub_url, camera["id"], requested[0], requested[1], fps, bitrate,
    )
    requested_text = format_resolution(requested)
    marker_text = f"{float(marker_width):g}x{float(marker_height):g}"
    target_frames = max(1, int(round(seconds * fps)))
    print(
        f"Phone recording camera {camera['id']} "
        f"({camera.get('facing')} {camera.get('type')}) at {requested_text} "
        f"@{fps} fps H.264 {bitrate} bps for {seconds:g}s ({target_frames} "
        f"target frames), marker area {marker_text} mm",
        flush=True,
    )
    print(f"Connecting on the phone to {stream_url}...", flush=True)

    if args.work_dir:
        work_dir = Path(args.work_dir).expanduser()
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="visiongraph-phone-"))
    raw_path = work_dir / "capture.h264"
    provisional_mp4 = work_dir / "capture.mp4"
    stats = _capture_raw(stream_url, raw_path, seconds)
    if stats.bytes_written <= 0:
        raise PhoneRecordError("no H.264 data was received from CommandHub")
    if not stats.frame_times:
        raise PhoneRecordError("the H.264 stream contained no video frames")

    playback_fps = _playback_fps(
        stats.frame_times,
        len(stats.frame_times),
        stats.elapsed,
        fps,
    )
    _remux_h264(
        raw_path, provisional_mp4, playback_fps, frame_times=stats.frame_times
    )
    probe = _probe_video(provisional_mp4)
    actual = (probe["width"], probe["height"])
    actual_text = format_resolution(actual)
    if actual != requested:
        print(
            f"CommandHub delivered {actual_text} instead of requested "
            f"{requested_text}; recording {actual_text}",
            flush=True,
        )
    frames = int(probe["frames"])
    delivered_fps = float(probe.get("fps") or 0.0)
    actual_fps = delivered_fps if delivered_fps > 0 else playback_fps
    delivery_fps = frames / max(stats.elapsed, 1e-9)
    video_seconds = frames / actual_fps
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    stem = (
        f"camera{camera['id']}_{actual_text}_"
        f"{_format_fps(actual_fps)}fps_{stamp}"
    )
    video_path = work_dir / f"{stem}.mp4"
    os.replace(provisional_mp4, video_path)
    try:
        raw_path.unlink()
    except OSError:
        pass

    metadata = {
        "camera_id": str(camera.get("id")),
        "camera": _camera_summary(camera),
        "requested_resolution": requested_text,
        "recorded_resolution": actual_text,
        "marker_area": {
            "width": float(marker_width),
            "height": float(marker_height),
        },
        "requested_fps": float(fps),
        "fps": round(actual_fps, 3),
        "delivery_fps": round(delivery_fps, 3),
        "encoded_fps": round(actual_fps, 3),
        "target_fps": float(fps),
        "frames": frames,
        "target_frames": target_frames,
        "seconds": round(video_seconds, 3),
        "target_seconds": float(seconds),
        "frame_times": [
            round(float(t) - float(stats.frame_times[0]), 3)
            for t in stats.frame_times
        ],
        "supported_resolutions": [
            format_resolution(resolution) for resolution in supported
        ],
        "source": "h264",
        "grayscale": False,
        "bitrate": int(bitrate),
        "codec": probe["codec"],
        "interrupted": bool(stats.interrupted),
        "recorded_on": "termux",
        "recorded_at": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
    }
    sidecar = video_path.with_suffix(".json")
    _write_json_atomic(sidecar, metadata)
    print(
        f"Saved {frames} frames ({video_seconds:.2f}s realtime video, "
        f"{actual_fps:.3f} fps, {delivery_fps:.2f} fps delivered) "
        f"to {video_path}",
        flush=True,
    )
    print(f"Metadata: {sidecar}", flush=True)
    exit_code = 130 if stats.interrupted else 0
    result = {
        "video_path": str(video_path.resolve()),
        "sidecar_path": str(sidecar.resolve()),
        "work_dir": str(work_dir.resolve()),
        "exit_code": exit_code,
        "metadata": metadata,
    }
    print(PHONE_RESULT_PREFIX + json.dumps(result, sort_keys=True), flush=True)
    return exit_code


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Record CommandHub's H.264 stream on Termux to MP4 and write the "
            "VisionGraph sidecar. Usually invoked by record_video.py --phone."
        )
    )
    parser.add_argument("--camera-id", required=True, help="CommandHub camera id")
    parser.add_argument(
        "--seconds",
        type=float,
        default=DEFAULT_SECONDS,
        help=f"wall-clock recording seconds (default {DEFAULT_SECONDS:g})",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help=f"requested H.264 FPS, must be an integer (default {DEFAULT_FPS:g})",
    )
    parser.add_argument(
        "--bitrate",
        type=int,
        default=DEFAULT_BITRATE,
        help=f"H.264 bitrate in bits per second (default {DEFAULT_BITRATE})",
    )
    parser.add_argument("--res", help="requested resolution; default camera maximum")
    parser.add_argument(
        "--marker-area",
        required=True,
        type=_marker_area_type,
        help="marker area as WxH in millimetres, e.g. 600x400",
    )
    parser.add_argument(
        "--hub-url",
        default=DEFAULT_HUB_URL,
        help=f"CommandHub base URL on the phone (default {DEFAULT_HUB_URL})",
    )
    parser.add_argument(
        "--work-dir",
        help="working/output directory; default a fresh temporary directory",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return record(args)
    except (PhoneRecordError, ValueError, OSError) as exc:
        print(f"Phone recording failed: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - user-facing CLI error
        print(f"Phone recording failed: {exc}", file=sys.stderr)
        return 2


