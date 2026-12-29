"""Record CommandHub's H.264 stream on the phone and copy clips to the PC.

On Termux, ``phone_record.py`` connects to CommandHub over the loopback
interface, stores the raw Annex B H.264 stream, remuxes it to MP4 with
``ffmpeg -c:v copy``, and writes the usual VisionGraph sidecar.  The PC
orchestrates it with ``record_video.py --phone``, which pauses the phone
viewer while recording, streams progress over SSH, and copies the finished
clip and metadata back with ``scp``.
"""

from __future__ import annotations

import argparse
import datetime
import fractions
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PHONE_HOST = "visiongraph-phone"
DEFAULT_PHONE_DIR = "~/VisionGraph"
PHONE_RESULT_PREFIX = "PHONE_RECORD_RESULT "
DEFAULT_SECONDS = 30.0
DEFAULT_FPS = 30.0
DEFAULT_BITRATE = 8_000_000
DEFAULT_HUB_URL = "http://127.0.0.1:8080"
H264_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
CONNECT_TIMEOUT_SECONDS = 10.0
IDLE_TIMEOUT_SECONDS = 20.0
REMUX_TIMEOUT_SECONDS = 300.0
PROGRESS_INTERVAL_SECONDS = 5.0
TIMESTAMP_TIME_BASE = 1_000_000
_START_CODE = re.compile(b"\x00\x00\x01")


class PhoneRecordError(RuntimeError):
    """A phone recorder, SSH, transfer, or remux problem."""


@dataclass
class CaptureStats:
    messages: int = 0
    bytes_written: int = 0
    frame_times: list[float] = field(default_factory=list)
    elapsed: float = 0.0
    interrupted: bool = False


def format_resolution(resolution):
    width, height = resolution
    return f"{int(width)}x{int(height)}"


def normalize_resolutions(entries):
    resolutions = set()
    for entry in entries or []:
        try:
            if isinstance(entry, dict):
                width = int(entry.get("width", 0))
                height = int(entry.get("height", 0))
            elif isinstance(entry, (tuple, list)) and len(entry) == 2:
                width, height = int(entry[0]), int(entry[1])
            else:
                parts = str(entry).lower().replace("x", ":").split(":")
                if len(parts) != 2:
                    continue
                width, height = int(parts[0]), int(parts[1])
        except (TypeError, ValueError):
            continue
        if width > 0 and height > 0:
            resolutions.add((width, height))
    return sorted(resolutions, key=lambda item: (item[0] * item[1], item[0], item[1]))


def parse_marker_area(value):
    if not value:
        raise ValueError("marker area must look like 600x400")
    parts = str(value).lower().replace("x", ":").split(":")
    if len(parts) != 2:
        raise ValueError("marker area must look like 600x400")
    try:
        width, height = float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise ValueError("marker area must look like 600x400") from exc
    if not (math.isfinite(width) and math.isfinite(height) and width > 0 and height > 0):
        raise ValueError("marker area dimensions must be finite and positive")
    return width, height


def _marker_area_type(value):
    try:
        return parse_marker_area(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _normalize_hub_url(hub_url):
    text = str(hub_url or "").strip()
    if not text:
        raise PhoneRecordError("CommandHub URL must not be empty")
    if "://" not in text:
        text = "http://" + text
    parts = urllib.parse.urlsplit(text)
    if not parts.netloc:
        raise PhoneRecordError(f"invalid CommandHub URL {hub_url!r}")
    return parts


def _http_url(hub_url, route):
    parts = _normalize_hub_url(hub_url)
    path = parts.path.rstrip("/") + route
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _h264_url(hub_url, camera_id, width, height, fps, bitrate, grayscale=False):
    parts = _normalize_hub_url(hub_url)
    scheme = {
        "http": "ws",
        "https": "wss",
        "ws": "ws",
        "wss": "wss",
    }.get(parts.scheme.lower())
    if scheme is None:
        raise PhoneRecordError(f"unsupported CommandHub URL scheme {parts.scheme!r}")
    path = parts.path.rstrip("/") + "/h264-ws/" + urllib.parse.quote(
        str(camera_id), safe=""
    )
    params = {
        "res": format_resolution((width, height)),
        "fps": int(fps),
        "bitrate": int(bitrate),
    }
    if grayscale:
        params["grayscale"] = "true"
    query = urllib.parse.urlencode(params)
    return urllib.parse.urlunsplit((scheme, parts.netloc, path, query, ""))


def _validate_h264_fps(fps):
    try:
        value = float(fps)
    except (TypeError, ValueError) as exc:
        raise PhoneRecordError(f"H.264 FPS must be an integer; got {fps!r}") from exc
    if not math.isfinite(value) or value <= 0 or value != int(value):
        raise PhoneRecordError(f"H.264 FPS must be a positive integer; got {fps!r}")
    return int(value)


def _validate_bitrate(bitrate):
    try:
        value = int(bitrate)
    except (TypeError, ValueError) as exc:
        raise PhoneRecordError(
            f"H.264 bitrate must be a positive integer; got {bitrate!r}"
        ) from exc
    if value <= 0:
        raise PhoneRecordError(
            f"H.264 bitrate must be a positive integer; got {bitrate!r}"
        )
    return value


def _parse_resolution(value):
    parts = str(value).lower().replace("x", ":").split(":")
    if len(parts) != 2:
        raise PhoneRecordError("resolution must look like 640x480")
    try:
        width, height = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise PhoneRecordError("resolution must look like 640x480") from exc
    if width <= 0 or height <= 0:
        raise PhoneRecordError("resolution dimensions must be positive")
    return width, height


def _fetch_cameras(hub_url, timeout=CONNECT_TIMEOUT_SECONDS):
    url = _http_url(hub_url, "/api/cameras")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            data = json.load(response)
    except Exception as exc:
        raise PhoneRecordError(
            f"could not read CommandHub cameras from {url}: {exc}"
        ) from exc
    if not isinstance(data, list):
        raise PhoneRecordError(f"CommandHub cameras response from {url} is not a list")
    return data


def _select_camera(cameras, camera_id):
    if not cameras:
        raise PhoneRecordError("CommandHub reported no cameras")
    for camera in cameras:
        if str(camera.get("id")) == str(camera_id):
            return camera
    available = ", ".join(str(camera.get("id")) for camera in cameras)
    raise PhoneRecordError(
        f"camera {camera_id} is not available; available cameras: {available}"
    )


def _requested_resolution(value, supported):
    if not supported:
        raise PhoneRecordError("camera advertises no supportedResolutions")
    if value is None:
        return max(supported, key=lambda item: (item[0] * item[1], item[0], item[1]))
    requested = _parse_resolution(value)
    if requested not in set(supported):
        available = ", ".join(format_resolution(item) for item in supported)
        raise PhoneRecordError(
            f"resolution {format_resolution(requested)} is not advertised by the "
            f"camera; available: {available}"
        )
    return requested


def _has_vcl_nal(data):
    for match in _START_CODE.finditer(data):
        index = match.end()
        if index < len(data) and (data[index] & 0x1F) in (1, 5):
            return True
    return False


def _open_websocket(url, max_size, open_timeout):
    try:
        from websockets.sync.client import connect
    except ImportError as exc:
        raise PhoneRecordError(
            "H.264 recording requires the 'websockets' package; install it with "
            "'python -m pip install websockets'"
        ) from exc
    return connect(url, max_size=max_size, open_timeout=open_timeout)


def _capture_raw(
    stream_url,
    raw_path,
    seconds,
    *,
    timeout=IDLE_TIMEOUT_SECONDS,
    progress_interval=PROGRESS_INTERVAL_SECONDS,
    connect=None,
    clock=time.monotonic,
    printer=print,
    signal_handlers=True,
    max_message_bytes=H264_MAX_MESSAGE_BYTES,
):
    connect_factory = connect or _open_websocket
    stats = CaptureStats()
    started = float(clock())
    deadline = started + float(seconds)
    last_activity = started
    last_progress = started
    previous_sigterm = None
    installed_signal = False

    def request_stop(_signum, _frame):
        raise KeyboardInterrupt

    if signal_handlers:
        try:
            previous_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, request_stop)
            installed_signal = True
        except (ValueError, OSError):
            previous_sigterm = None

    connection = None
    try:
        try:
            connection = connect_factory(
                stream_url,
                max_size=max_message_bytes,
                open_timeout=min(float(timeout), CONNECT_TIMEOUT_SECONDS),
            )
        except Exception as exc:
            raise PhoneRecordError(
                f"could not open H.264 camera stream {stream_url}: {exc}"
            ) from exc
        with connection as socket, open(raw_path, "wb") as handle:
            while True:
                now = float(clock())
                if now >= deadline:
                    break
                if now - last_activity > float(timeout):
                    raise PhoneRecordError(
                        f"H.264 camera stream timed out after {float(timeout):g}s "
                        "without data"
                    )
                poll = min(1.0, max(0.0, deadline - now))
                try:
                    message = socket.recv(timeout=poll)
                except TimeoutError:
                    continue
                except KeyboardInterrupt:
                    stats.interrupted = True
                    printer(
                        "\nPhone recording interrupted; finishing the clip...",
                        flush=True,
                    )
                    break
                except Exception as exc:
                    raise PhoneRecordError(
                        "H.264 camera stream ended before recording finished: "
                        f"{exc}"
                    ) from exc
                if not isinstance(message, (bytes, bytearray, memoryview)):
                    continue
                data = bytes(message)
                handle.write(data)
                stats.messages += 1
                stats.bytes_written += len(data)
                now = float(clock())
                last_activity = now
                if _has_vcl_nal(data):
                    stats.frame_times.append(now)
                if (
                    progress_interval
                    and now - last_progress >= progress_interval
                    and stats.frame_times
                ):
                    elapsed = max(now - started, 1e-9)
                    printer(
                        f"Phone recording: {len(stats.frame_times)} frames, "
                        f"{stats.bytes_written / 1_048_576:.1f} MiB in "
                        f"{elapsed:.1f}s "
                        f"({len(stats.frame_times) / elapsed:.2f} fps)",
                        flush=True,
                    )
                    last_progress = now
    except KeyboardInterrupt:
        stats.interrupted = True
        printer(
            "\nPhone recording interrupted; finishing the clip...", flush=True
        )
    finally:
        if installed_signal:
            try:
                signal.signal(signal.SIGTERM, previous_sigterm)
            except (ValueError, OSError):
                pass
        stats.elapsed = max(0.0, float(clock()) - started)
    return stats


def _format_fps(value):
    text = f"{float(value):.3f}".rstrip("0").rstrip(".")
    return text or "0"


def _parse_rate(value):
    try:
        numerator, denominator = str(value or "").split("/")
        rate = float(numerator) / float(denominator)
    except (ValueError, ZeroDivisionError):
        return None
    return rate if math.isfinite(rate) and rate > 0 else None


def _aligned_frame_seconds(count, frame_times):
    if not frame_times or count <= 0:
        return None
    times = [max(0.0, float(t) - float(frame_times[0])) for t in frame_times]
    if len(times) == 1:
        return [0.0] * count
    if len(times) == count:
        return times
    span = times[-1]
    if span <= 0:
        return [0.0] * count
    if len(times) < count:
        return [span * index / (count - 1) for index in range(count)]
    last = len(times) - 1
    return [
        times[int(round(index * last / (count - 1)))] for index in range(count)
    ]


def _remux_h264_timed(raw_path, mp4_path, frame_times):
    try:
        import av
    except ImportError as exc:
        raise PhoneRecordError(
            "timestamped H.264 remux requires the 'av' package; install it "
            "with 'python -m pip install av'"
        ) from exc
    source = None
    destination = None
    try:
        source = av.open(str(raw_path), format="h264")
        destination = av.open(
            str(mp4_path), "w", format="mp4", options={"movflags": "+faststart"}
        )
        in_stream = source.streams.video[0]
        out_stream = destination.add_stream_from_template(in_stream)
        out_stream.time_base = fractions.Fraction(1, TIMESTAMP_TIME_BASE)
        packets = [
            packet
            for packet in source.demux(in_stream)
            if packet.buffer_size > 0
        ]
        stamps = _aligned_frame_seconds(len(packets), frame_times)
        if not stamps:
            raise PhoneRecordError("recorded clip contains no H.264 frames")
        for packet, seconds in zip(packets, stamps):
            ticks = int(round(seconds * TIMESTAMP_TIME_BASE))
            packet.time_base = out_stream.time_base
            packet.pts = ticks
            packet.dts = ticks
            destination.mux(packet)
    except PhoneRecordError:
        raise
    except Exception as exc:
        raise PhoneRecordError(
            f"could not remux the H.264 stream with arrival timestamps: {exc}"
        ) from exc
    finally:
        if destination is not None:
            destination.close()
        if source is not None:
            source.close()


def _remux_h264(raw_path, mp4_path, fps, frame_times=None):
    if frame_times:
        return _remux_h264_timed(raw_path, mp4_path, frame_times)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise PhoneRecordError(
            "ffmpeg is required on the phone to remux H.264 to MP4; install it "
            "with 'pkg install ffmpeg'"
        )
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-fflags",
        "+genpts",
        "-f",
        "h264",
        "-r",
        f"{float(fps):.6f}",
        "-i",
        str(raw_path),
        "-an",
        "-c:v",
        "copy",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=REMUX_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError as exc:
        raise PhoneRecordError(f"ffmpeg not found: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise PhoneRecordError("ffmpeg timed out while remuxing the H.264 clip") from exc
    if completed.returncode != 0 or not Path(mp4_path).is_file():
        detail = (completed.stderr or completed.stdout or "").strip()
        raise PhoneRecordError(
            "ffmpeg could not remux the H.264 stream to MP4"
            + (f": {detail}" if detail else "")
        )


def _probe_video(path):
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise PhoneRecordError(
            "ffprobe is required to inspect the recorded clip; install it with "
            "'pkg install ffmpeg'"
        )
    command = [
        ffprobe,
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,nb_read_frames,nb_frames,"
        "avg_frame_rate,r_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
    except FileNotFoundError as exc:
        raise PhoneRecordError(f"ffprobe not found: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise PhoneRecordError("ffprobe timed out while inspecting the clip") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise PhoneRecordError(
            "ffprobe could not inspect the recorded clip"
            + (f": {detail}" if detail else "")
        )
    try:
        payload = json.loads(completed.stdout or "{}")
    except ValueError as exc:
        raise PhoneRecordError(f"ffprobe returned invalid JSON: {exc}") from exc
    streams = payload.get("streams") if isinstance(payload, dict) else None
    if not streams:
        raise PhoneRecordError("recorded clip has no video stream")
    stream = streams[0]
    try:
        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
        raw_frames = stream.get("nb_read_frames") or stream.get("nb_frames") or 0
        frames = int(float(raw_frames))
    except (TypeError, ValueError) as exc:
        raise PhoneRecordError("ffprobe returned invalid video metadata") from exc
    if width <= 0 or height <= 0 or frames <= 0:
        raise PhoneRecordError("recorded clip contains no decodable video frames")
    fps = (
        _parse_rate(stream.get("avg_frame_rate"))
        or _parse_rate(stream.get("r_frame_rate"))
        or 0.0
    )
    return {
        "width": width,
        "height": height,
        "frames": frames,
        "codec": str(stream.get("codec_name") or "h264"),
        "fps": fps,
    }


def _playback_fps(frame_times, frames, elapsed, requested_fps):
    if len(frame_times) >= 2:
        span = frame_times[-1] - frame_times[0]
        if span > 0:
            value = (len(frame_times) - 1) / span
            if math.isfinite(value) and value > 0:
                return value
    if frames > 1 and elapsed > 0:
        value = frames / elapsed
        if math.isfinite(value) and value > 0:
            return value
    return float(requested_fps)


def _write_json_atomic(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(temporary, path)


def _camera_summary(camera):
    keys = ("id", "facing", "type", "focalLength", "isPhysical")
    return {key: camera.get(key) for key in keys if key in camera}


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
    grayscale = bool(getattr(args, "gray", True))
    stream_url = _h264_url(
        hub_url, camera["id"], requested[0], requested[1], fps, bitrate,
        grayscale=grayscale,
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
        "grayscale": grayscale,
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
        "--gray",
        action="store_true",
        default=True,
        help="record the grayscale stream, matching live default (default)",
    )
    parser.add_argument(
        "--color",
        dest="gray",
        action="store_false",
        help="record the colour stream instead of grayscale",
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


def _remote_dir_expr(remote_dir):
    text = str(remote_dir)
    if text == "~":
        return "$HOME"
    if text.startswith("~/"):
        rest = text[2:]
        return "$HOME/" + shlex.quote(rest) if rest else "$HOME"
    return shlex.quote(text)


def _phone_ssh_prefix(port=None):
    command = ["ssh"]
    if port:
        command.extend(["-p", str(port)])
    return command


def _phone_scp_prefix(port=None):
    command = ["scp"]
    if port:
        command.extend(["-P", str(port)])
    return command


def build_remote_capture_command(args):
    marker_width, marker_height = args.marker_area
    capture_args = [
        "python3",
        "phone_record.py",
        "--camera-id",
        str(args.camera_id),
        "--seconds",
        f"{float(args.seconds):g}",
        "--fps",
        f"{float(args.fps):g}",
        "--bitrate",
        str(int(args.bitrate)),
        "--marker-area",
        f"{float(marker_width):g}x{float(marker_height):g}",
    ]
    if getattr(args, "res", None):
        capture_args.extend(["--res", str(args.res)])
    if getattr(args, "hub_url", None):
        capture_args.extend(["--hub-url", str(args.hub_url)])
    capture_command = " ".join(shlex.quote(part) for part in capture_args)
    directory = _remote_dir_expr(args.phone_dir)
    return (
        f"cd {directory} && "
        "paused=0; "
        "if command -v visiongraph-service >/dev/null 2>&1 && "
        "visiongraph-service status 2>/dev/null | "
        "grep -q 'viewer is running'; then "
        "visiongraph-service stop >/dev/null 2>&1 && paused=1; fi; "
        "cleanup() { if [ \"$paused\" = 1 ]; then paused=0; "
        "visiongraph-service start >/dev/null 2>&1 || true; fi; }; "
        "trap cleanup EXIT; trap 'cleanup; exit 130' INT TERM; "
        f"{capture_command}"
    )


def _unique_local_video(folder, remote_video_path):
    folder = Path(folder)
    name = Path(remote_video_path).name
    video = folder / name
    stem = video.stem
    suffix = video.suffix or ".mp4"
    counter = 1
    while video.exists() or video.with_suffix(".json").exists():
        video = folder / f"{stem}-{counter}{suffix}"
        counter += 1
    return video


def record_on_phone(
    args,
    local_video_dir,
    *,
    popen=subprocess.Popen,
    runner=subprocess.run,
    printer=print,
):
    host = str(args.phone)
    port = getattr(args, "phone_port", None)
    remote_command = build_remote_capture_command(args)
    ssh_command = _phone_ssh_prefix(port) + [host, remote_command]
    printer(f"[phone] recording on {host} via Termux...", flush=True)
    try:
        process = popen(
            ssh_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except FileNotFoundError as exc:
        raise PhoneRecordError(f"ssh not found: {exc}") from exc

    result = None
    if process.stdout is not None:
        for line in process.stdout:
            if line.startswith(PHONE_RESULT_PREFIX):
                payload = line[len(PHONE_RESULT_PREFIX) :].strip()
                try:
                    result = json.loads(payload)
                except ValueError as exc:
                    raise PhoneRecordError(
                        f"phone recorder returned invalid result JSON: {exc}"
                    ) from exc
            else:
                printer(line, end="", flush=True)
    returncode = process.wait()
    if not isinstance(result, dict):
        raise PhoneRecordError(
            f"phone recording failed on {host} (ssh exit code {returncode})"
        )
    for key in ("video_path", "sidecar_path", "work_dir"):
        if not isinstance(result.get(key), str) or not result[key]:
            raise PhoneRecordError(f"phone recorder result is missing {key}")

    folder = Path(local_video_dir).expanduser()
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PhoneRecordError(f"cannot create video folder {folder}: {exc}") from exc
    local_video = _unique_local_video(folder, result["video_path"])
    local_sidecar = local_video.with_suffix(".json")

    copies = (
        (result["video_path"], local_video, "video"),
        (result["sidecar_path"], local_sidecar, "metadata sidecar"),
    )
    created = []
    try:
        for remote_path, local_path, label in copies:
            printer(f"[phone] copying {label} from {host}...", flush=True)
            command = _phone_scp_prefix(port) + [
                f"{host}:{remote_path}",
                str(local_path),
            ]
            try:
                completed = runner(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                )
            except FileNotFoundError as exc:
                raise PhoneRecordError(f"scp not found: {exc}") from exc
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout or "").strip()
                raise PhoneRecordError(
                    f"could not copy {label} from {host}"
                    + (f": {detail}" if detail else "")
                )
            created.append(local_path)
    except Exception:
        for path in created:
            try:
                path.unlink()
            except OSError:
                pass
        raise

    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    printer(
        f"Saved {metadata.get('frames', '?')} frames "
        f"({float(metadata.get('seconds') or 0):.2f}s realtime video, "
        f"{float(metadata.get('fps') or 0):.3f} fps, "
        f"{float(metadata.get('delivery_fps') or 0):.2f} fps delivered) to "
        f"{local_video}",
        flush=True,
    )
    printer(f"Metadata: {local_sidecar}", flush=True)

    if getattr(args, "keep_phone_files", False):
        printer(f"Phone recording files kept at {result['work_dir']}", flush=True)
    else:
        cleanup_command = _phone_ssh_prefix(port) + [
            host,
            "rm -rf -- " + shlex.quote(result["work_dir"]),
        ]
        try:
            cleaned = runner(
                cleanup_command,
                check=False,
                capture_output=True,
                text=True,
            )
            if cleaned.returncode != 0:
                detail = (cleaned.stderr or cleaned.stdout or "").strip()
                printer(
                    f"warning: could not remove phone recording directory "
                    f"{result['work_dir']}" + (f": {detail}" if detail else ""),
                    flush=True,
                )
        except FileNotFoundError as exc:
            raise PhoneRecordError(f"ssh not found while cleaning up: {exc}") from exc
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
