"""Shared H.264 capture/remux helpers (PC and Termux)."""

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

import sources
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


def _h264_url(hub_url, camera_id, width, height, fps, bitrate):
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
                data = sources.split_timestamp_header(bytes(message))[1]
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




def channel_spread(rgb):
    """Mean per-pixel max-min channel spread; 0.0 is truly gray."""
    import numpy as np

    frame = np.asarray(rgb).astype(np.int16)
    return float(np.mean(frame.max(axis=2) - frame.min(axis=2)))



def _split_annex_b(data):
    """[(nal_type, bytes_with_start_code)] for an Annex B message.

    A websocket message may carry several NAL units. Bytes before the
    first start code (should not happen) are returned as type None.
    """
    starts = []
    index = 0
    while True:
        found = data.find(b"\x00\x00\x01", index)
        if found < 0:
            break
        # 00 00 00 01: the extra zero belongs to this start code.
        start = found - 1 if found > 0 and data[found - 1] == 0 else found
        if not starts or start > starts[-1][0]:
            starts.append((start, found + 3))
        index = found + 3
    if not starts:
        return [(None, data)] if data else []
    units = []
    if starts[0][0] > 0:
        units.append((None, data[:starts[0][0]]))
    for position, (start, header) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(data)
        nal_type = data[header] & 0x1F if header < len(data) else None
        units.append((nal_type, data[start:end]))
    return units


class _H264Recorder:
    """collect() transform: start kept recording at the first IDR.

    CommandHub sends SPS/PPS at connect, inside the warmup window that
    collect() discards; recording from warmup end therefore started
    mid-GOP with no SPS/PPS and could not be remuxed (Galaxy smoke
    rerun 2026-12-28). Cache SPS/PPS whenever seen, discard everything
    until the first IDR (NAL type 5) at/after warmup end, then write
    cached SPS/PPS followed by that message with any in-band SPS/PPS
    removed, so the file starts SPS, PPS, IDR exactly once. Later
    messages pass through untouched (in-band repeats are legal).
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self._sps = None
        self._pps = None
        self._started = False

    def __call__(self, data, kept_by_time):
        units = _split_annex_b(data)
        for nal_type, unit in units:
            if nal_type == 7:
                self._sps = unit
            elif nal_type == 8:
                self._pps = unit
        if not kept_by_time or self._started:
            return kept_by_time, data
        if not any(nal_type == 5 for nal_type, _unit in units):
            return False, data  # pre-IDR: discarded, counted by collect()
        if self._sps is None or self._pps is None:
            missing = "SPS" if self._sps is None else "PPS"
            raise PhoneRecordError(
                f"H.264 stream reached its first IDR without {missing}; "
                "refusing to write an unremuxable recording"
            )
        self._started = True
        rest = b"".join(
            unit for nal_type, unit in units if nal_type not in (7, 8)
        )
        return True, self._sps + self._pps + rest



@dataclass
class CollectStats:
    messages: int = 0
    bytes_written: int = 0
    frame_times: list = field(default_factory=list)
    discarded_messages: int = 0
    elapsed: float = 0.0
    interrupted: bool = False
    connection_attempts: int = 0

class _StreamEnded(PhoneRecordError):
    pass

def record_stream(url, *, connect, clock, warmup_seconds, seconds, is_frame,
            on_message, min_frames=0, max_seconds=None,
            stop_at_min_frames=False, idle_timeout=10.0, sleep=time.sleep,
            connect_attempts=3,
            retry_delays=(2.0, 5.0), transform=None, corner_mode=False):
    """One recorder. corner_mode=True gates H.264 to SPS/PPS+first IDR.

    Receive messages, discarding warmup, until the cell is satisfied.

    Stops at ``seconds`` of kept data once ``min_frames`` frames arrived,
    or at ``max_seconds`` regardless. ``on_message(data, kept)`` may raise
    CaptureError to fail the cell (raw length validation lives there).
    ``transform(data, kept_by_time) -> (kept, payload)`` may further gate
    or rewrite messages (H.264 SPS/PPS + first-IDR gating lives there);
    stats count only the payload actually kept. A transform with a
    ``reset()`` method is reset before each connection attempt.

    A stream that closes/errors before any kept frame is retried with
    backoff (CommandHub pipeline-switch race, smoke test 2026-12-28);
    each attempt gets a fresh warmup/recording window. A failure after
    kept frames exist is never restarted here: it fails the cell under
    the session retry-once rules, so a partial recording is not silently
    replaced by a different capture.
    """
    # corner_mode: caller supplies _H264Recorder transform for H.264 cells;
    # raw corner cells pass no transform. Flag records intent/scope.
    stats = CollectStats()
    overall_started = float(clock())
    try:
        for attempt in range(1, int(connect_attempts) + 1):
            stats.connection_attempts = attempt
            reset = getattr(transform, "reset", None)
            if callable(reset):
                reset()
            try:
                _collect_once(
                    url, stats, connect=connect, clock=clock,
                    warmup_seconds=warmup_seconds, seconds=seconds,
                    is_frame=is_frame, on_message=on_message,
                    min_frames=min_frames, max_seconds=max_seconds,
                    stop_at_min_frames=stop_at_min_frames,
                    idle_timeout=idle_timeout, transform=transform,
                )
                return stats
            except _StreamEnded:
                # Kept messages may already be written to the .part file
                # even before the first VCL frame; never append a second
                # stream to a partial recording.
                if (stats.frame_times or stats.messages
                        or attempt >= int(connect_attempts)):
                    raise
                delay = retry_delays[min(attempt - 1, len(retry_delays) - 1)] \
                    if retry_delays else 0.0
                if delay > 0:
                    sleep(delay)
    finally:
        stats.elapsed = max(0.0, float(clock()) - overall_started)
    return stats


def _collect_once(url, stats, *, connect, clock, warmup_seconds, seconds,
                  is_frame, on_message, min_frames, max_seconds,
                  stop_at_min_frames, idle_timeout, transform=None):
    started = float(clock())
    warmup_end = started + float(warmup_seconds)
    deadline = warmup_end + float(seconds)
    hard_deadline = warmup_end + float(max_seconds or seconds)
    last_activity = started
    try:
        connection = connect(
            url, max_size=64 * 1024 * 1024,
            open_timeout=10.0,
        )
    except Exception as exc:
        raise _StreamEnded(f"could not open stream {url}: {exc}") from exc
    with connection as socket:
        while True:
            now = float(clock())
            frames = len(stats.frame_times)
            if frames >= min_frames and (
                now >= deadline or (stop_at_min_frames and frames > 0)
            ):
                break
            if now >= hard_deadline:
                break
            if now - last_activity > float(idle_timeout):
                raise _StreamEnded(
                    f"stream timed out after {idle_timeout:g}s without data"
                )
            poll = min(1.0, max(0.0, hard_deadline - now))
            try:
                message = socket.recv(timeout=poll)
            except TimeoutError:
                continue
            except KeyboardInterrupt:
                stats.interrupted = True
                break
            except Exception as exc:
                raise _StreamEnded(f"stream ended early: {exc}") from exc
            if not isinstance(message, (bytes, bytearray, memoryview)):
                continue
            data = sources.split_timestamp_header(bytes(message))[1]
            now = float(clock())
            last_activity = now
            kept = now >= warmup_end
            payload = data
            if transform is not None:
                kept, payload = transform(data, kept)
            on_message(payload, kept)
            if not kept:
                stats.discarded_messages += 1
                continue
            stats.messages += 1
            stats.bytes_written += len(payload)
            if is_frame(payload):
                stats.frame_times.append(now)


