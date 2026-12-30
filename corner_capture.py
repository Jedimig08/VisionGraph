"""Capture corner-deviation sessions from CommandHub on the phone.

Part one of the plan (corner_session.py is the shared contract):
quality captures (.gray raw / .mp4 H.264 + sidecars), sustained
stats-only runs, and a smoke test. cv2/PyAV/websockets are imported
lazily where a path needs them, so tests inject fakes instead.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import signal
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import corner_session
import machine_config
import phone_record
import state_store
from corner_session import Cell

DEFAULT_HUB_URL = "http://127.0.0.1:8080"
# Raw 4000x3000 is 12 MB per message; leave generous headroom.
MAX_MESSAGE_BYTES = 64 * 1024 * 1024
CONNECT_TIMEOUT_SECONDS = 10.0
# CommandHub can close the first stream after idle / a transport switch
# with no frames (Galaxy smoke test 2026-12-28); retry before recording.
CONNECT_ATTEMPTS = 3
CONNECT_RETRY_DELAYS = (2.0, 5.0)
# Below this mean Y the scene is effectively dark; a capture would
# measure a black frame, not the transport (light-off, 2026-12-28).
MIN_BRIGHTNESS = 20.0
# Real gray has channel spread 0; colour is ~36-48 on the Galaxy.
# Anything above this is not gray, whatever the flag claimed
# (mono-effect fake, 2026-12-29).
MAX_GRAY_SPREAD = 2.0


class CaptureError(RuntimeError):
    """A capture cell or session problem."""


@dataclass
class CollectStats:
    messages: int = 0
    bytes_written: int = 0
    frame_times: list = field(default_factory=list)
    discarded_messages: int = 0
    elapsed: float = 0.0
    interrupted: bool = False
    connection_attempts: int = 0


class _StreamEnded(CaptureError):
    """Stream closed/timed out; retryable only before kept frames."""


# --- best-effort device state (never fails a capture) ---------------------

def thermal_snapshot():
    """Read /sys/class/thermal zones; None where unavailable."""
    try:
        zones = {}
        for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
            try:
                temp = int((zone / "temp").read_text().strip())
                kind = (zone / "type").read_text().strip()
            except (OSError, ValueError):
                continue
            zones[kind or zone.name] = temp / 1000.0 if temp > 1000 else float(temp)
        return zones or None
    except OSError:
        return None


def battery_snapshot():
    """Read /sys/class/power_supply; None where unavailable."""
    try:
        for supply in sorted(Path("/sys/class/power_supply").glob("*")):
            capacity = supply / "capacity"
            if capacity.is_file():
                result = {"percent": int(capacity.read_text().strip())}
                status = supply / "status"
                if status.is_file():
                    result["status"] = status.read_text().strip()
                return result
    except (OSError, ValueError):
        pass
    return None


# --- CommandHub URLs and preflight ----------------------------------------

def _ws_base(hub_url):
    text = str(hub_url or "").strip()
    if "://" not in text:
        text = "http://" + text
    parts = urllib.parse.urlsplit(text)
    if not parts.netloc:
        raise CaptureError(f"invalid CommandHub URL {hub_url!r}")
    scheme = {"http": "ws", "https": "wss", "ws": "ws", "wss": "wss"}.get(
        parts.scheme.lower()
    )
    if scheme is None:
        raise CaptureError(f"unsupported CommandHub URL scheme {parts.scheme!r}")
    return scheme, parts.netloc, parts.path.rstrip("/")


def cell_url(hub_url, camera_id, cell, fps):
    scheme, netloc, base = _ws_base(hub_url)
    resolution = corner_session.format_resolution(cell.resolution)
    if cell.transport == "raw":
        path = f"{base}/gray-ws/{urllib.parse.quote(str(camera_id), safe='')}"
        # Workaround, delete when CommandHub is fixed: startH264Camera
        # does not update activeGrayscale/activeRawGray, so a raw request
        # at the same res/fps as the running H.264 stream thinks raw is
        # already active and never switches (zero frames, 2026-12-29).
        # fps-1 mismatches the stale state and forces the switch.
        query = {"res": resolution, "fps": max(1, int(fps) - 1)}
    else:
        path = f"{base}/h264-ws/{urllib.parse.quote(str(camera_id), safe='')}"
        query = {
            "res": resolution,
            "fps": int(fps),
            "bitrate": cell.bitrate_bps,
        }
        if cell.transport == "h264-gray":
            query["grayscale"] = "true"
    return urllib.parse.urlunsplit(
        (scheme, netloc, path, urllib.parse.urlencode(query), "")
    )


def _fetch_json(url, timeout=CONNECT_TIMEOUT_SECONDS):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def _resolution_pairs(payload):
    """Every {width, height} pair anywhere in a JSON payload."""
    pairs = set()
    if isinstance(payload, dict):
        width, height = payload.get("width"), payload.get("height")
        if isinstance(width, int) and isinstance(height, int):
            pairs.add((width, height))
        for value in payload.values():
            pairs |= _resolution_pairs(value)
    elif isinstance(payload, list):
        for value in payload:
            pairs |= _resolution_pairs(value)
    return pairs


def preflight(args, cells, fetch_json=None, disk_usage=None):
    """Check CommandHub, the camera, advertised resolutions and disk."""
    fetch_json = fetch_json or _fetch_json
    scheme, netloc, base = _ws_base(args.hub_url)
    http_scheme = "https" if scheme == "wss" else "http"
    root = f"{http_scheme}://{netloc}{base}"
    try:
        cameras = fetch_json(f"{root}/api/cameras")
    except Exception as exc:
        raise CaptureError(f"CommandHub not reachable at {root}: {exc}") from exc
    if not isinstance(cameras, list):
        raise CaptureError("CommandHub /api/cameras did not return a list")
    camera = next(
        (item for item in cameras if str(item.get("id")) == str(args.camera_id)),
        None,
    )
    if camera is None:
        available = ", ".join(str(item.get("id")) for item in cameras)
        raise CaptureError(
            f"camera {args.camera_id} not available; available: {available}"
        )
    supported = _resolution_pairs(camera.get("supportedResolutions") or [])
    try:
        capabilities = fetch_json(f"{root}/api/camera/capabilities")
        supported |= _resolution_pairs(capabilities)
    except Exception:
        pass  # capabilities are a bonus check; /api/cameras already answered
    needed = {cell.resolution for cell in cells}
    if supported and not needed <= supported:
        missing = ", ".join(
            corner_session.format_resolution(item)
            for item in sorted(needed - supported)
        )
        raise CaptureError(f"camera {args.camera_id} does not advertise: {missing}")
    estimated = corner_session.estimate_bytes(cells, args.seconds, args.fps)
    video_dir = Path(args.video_dir)
    probe_dir = video_dir if video_dir.exists() else video_dir.parent
    free = (disk_usage or shutil.disk_usage)(probe_dir).free
    if free < estimated:
        raise CaptureError(
            f"not enough free disk: need about {estimated / 1e9:.2f} GB, "
            f"have {free / 1e9:.2f} GB"
        )
    return {
        "camera": phone_record._camera_summary(camera),
        "supported_resolutions": [
            corner_session.format_resolution(item) for item in sorted(supported)
        ],
        "estimated_bytes": estimated,
        "free_bytes": free,
    }


# --- websocket collection ---------------------------------------------------

def _default_connect(url, max_size, open_timeout):
    return phone_record._open_websocket(url, max_size, open_timeout)


def collect(url, *, connect, clock, warmup_seconds, seconds, is_frame,
            on_message, min_frames=0, max_seconds=None,
            stop_at_min_frames=False, idle_timeout=10.0, sleep=time.sleep,
            connect_attempts=CONNECT_ATTEMPTS,
            retry_delays=CONNECT_RETRY_DELAYS, transform=None):
    """Receive messages, discarding warmup, until the cell is satisfied.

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
            url, max_size=MAX_MESSAGE_BYTES,
            open_timeout=CONNECT_TIMEOUT_SECONDS,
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
            data = bytes(message)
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


def _cell_timing(cell, seconds):
    """(seconds, min_frames, max_seconds, stop_at_min_frames) per cell."""
    if cell.transport != "raw":
        return seconds, 0, seconds, False
    if cell.role == "drift-check":
        return seconds, 30, seconds, True
    if cell.kind == "smoke-test" and cell.resolution == corner_session.RESOLUTIONS[-1]:
        return min(seconds, 5.0), 10, 5.0, True
    return seconds, 50, max(seconds, 20.0), False


# --- scene sanity: brightness and real-gray verification -------------------

def frame_brightness(frame_bytes):
    """Mean Y of a raw frame; 0 is black, ~114 is the lit marker scene."""
    if not frame_bytes:
        return 0.0
    return sum(frame_bytes) / len(frame_bytes)


def channel_spread(rgb):
    """Mean per-pixel max-min channel spread; 0.0 is truly gray."""
    import numpy as np

    frame = np.asarray(rgb).astype(np.int16)
    return float(np.mean(frame.max(axis=2) - frame.min(axis=2)))


def first_frame_spread(path):
    """Channel spread of a recorded clip's first frame; None w/o PyAV."""
    try:
        import av
    except ImportError:
        return None
    container = av.open(str(path))
    try:
        for frame in container.decode(video=0):
            return channel_spread(frame.to_ndarray(format="rgb24"))
    finally:
        container.close()
    return None


# --- marker bootstrap check -------------------------------------------------

def default_marker_checker(frame_bytes, cell):
    """Sorted ArUco marker ids found; None if cv2/vision is missing.

    Uses the existing ArucoMarkerDetector (its detect() with no priors
    is the ArUco bootstrap route). Full-frame find_marker_squares finds
    nothing on the real scene (shadow/scribbles, smoke test 2026-12-28)
    while ArUco finds the markers, so squares are not used here.
    """
    try:
        import cv2
        import numpy as np

        from vision.detection.aruco import ArucoMarkerDetector
    except ImportError:
        return None
    frame = np.frombuffer(frame_bytes, dtype=np.uint8).reshape(
        cell.height, cell.width
    )
    # Detector processing variants expect BGR (they convert BGR -> gray).
    bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    _corners, ids, _rejected = ArucoMarkerDetector().detect(bgr)
    if ids is None:
        return []
    return sorted({int(marker_id) for marker_id in np.asarray(ids).reshape(-1)})


def check_group_markers(args, resolution, connect, clock, checker, printer,
                        sleep=time.sleep):
    """Grab one raw frame at this resolution and confirm markers show."""
    probe = Cell(0, "quality", resolution, "raw", "reference")
    url = cell_url(args.hub_url, args.camera_id, probe, args.fps)
    grabbed = []

    def on_message(data, kept):
        if len(data) != probe.frame_bytes:
            raise CaptureError(
                f"raw frame is {len(data)} bytes, expected {probe.frame_bytes}"
            )
        if kept and not grabbed:
            grabbed.append(data)

    stats = collect(
        url, connect=connect, clock=clock,
        warmup_seconds=args.warmup_seconds, seconds=5.0,
        is_frame=lambda data: True, on_message=on_message,
        min_frames=1, max_seconds=5.0, stop_at_min_frames=True,
        idle_timeout=args.idle_timeout, sleep=sleep,
    )
    if not grabbed:
        raise CaptureError(
            f"no raw frame at {corner_session.format_resolution(resolution)} "
            "for marker check"
        )
    brightness = frame_brightness(grabbed[0])
    printer(
        f"scene brightness {brightness:.1f} at "
        f"{corner_session.format_resolution(resolution)}"
    )
    if brightness < MIN_BRIGHTNESS:
        raise CaptureError(
            f"scene too dark at "
            f"{corner_session.format_resolution(resolution)} "
            f"(brightness {brightness:.1f} < {MIN_BRIGHTNESS:g}); "
            "turn the light on before capturing"
        )
    verdict = checker(grabbed[0], probe)
    if verdict is None:
        printer("marker check unavailable (no cv2/vision); continuing")
        return None
    # Checker contract: iterable of found ids (legacy True means pass).
    found = [0, 1, 2, 3, 4] if verdict is True else sorted(
        {int(marker_id) for marker_id in verdict}
    )
    printer(
        f"marker check {corner_session.format_resolution(resolution)}: "
        f"ArUco ids {found} "
        f"(connection attempts {stats.connection_attempts})"
    )
    if len([marker_id for marker_id in found if 0 <= marker_id <= 4]) < 3:
        raise CaptureError(
            f"corner markers not found at "
            f"{corner_session.format_resolution(resolution)} "
            f"(ArUco ids {found}, need at least 3 of 0-4); "
            "aborting this resolution group"
        )
    return found


# --- H.264 recording gate ---------------------------------------------------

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
            raise CaptureError(
                f"H.264 stream reached its first IDR without {missing}; "
                "refusing to write an unremuxable recording"
            )
        self._started = True
        rest = b"".join(
            unit for nal_type, unit in units if nal_type not in (7, 8)
        )
        return True, self._sps + self._pps + rest


# --- quality cells ----------------------------------------------------------

@dataclass
class Context:
    args: object
    session: dict
    session_dir: Path
    connect: object
    clock: object
    printer: object
    remux: object
    probe: object
    preflight_info: dict
    sleep: object = time.sleep
    spread: object = None  # first_frame_spread, injectable for tests


def _write_sidecar(context, cell, stats, file_format, extra):
    sidecar = corner_session.build_sidecar(
        cell,
        session_id=context.session["session_id"],
        device=context.session["device"],
        camera_id=context.args.camera_id,
        requested_fps=context.args.fps,
        frame_times=stats.frame_times,
        elapsed=stats.elapsed,
        message_count=stats.messages,
        byte_count=stats.bytes_written,
        file_format=file_format,
        camera=context.preflight_info.get("camera"),
        supported_resolutions=context.preflight_info.get("supported_resolutions"),
        marker_area=context.session.get("marker_area"),
        warmup_seconds=context.args.warmup_seconds,
        thermal=thermal_snapshot(),
        battery=battery_snapshot(),
        interrupted=stats.interrupted,
        connection_attempts=stats.connection_attempts,
        extra={"discarded_messages": stats.discarded_messages, **extra},
    )
    return sidecar


def capture_quality_cell(context, cell):
    args = context.args
    url = cell_url(args.hub_url, args.camera_id, cell, args.fps)
    seconds, min_frames, max_seconds, stop_at_min = _cell_timing(cell, args.seconds)
    stamp = datetime.datetime.now()
    if cell.transport == "raw":
        part = context.session_dir / f"{cell.sequence:03d}_capture.gray.part"
        handle = open(part, "wb")

        def on_message(data, kept):
            if len(data) != cell.frame_bytes:
                raise CaptureError(
                    f"raw frame is {len(data)} bytes, "
                    f"expected {cell.frame_bytes}"
                )
            if kept:
                handle.write(data)

        try:
            stats = collect(
                url, connect=context.connect, clock=context.clock,
                warmup_seconds=args.warmup_seconds, seconds=seconds,
                is_frame=lambda data: True, on_message=on_message,
                min_frames=min_frames, max_seconds=max_seconds,
                stop_at_min_frames=stop_at_min, idle_timeout=args.idle_timeout,
                sleep=context.sleep,
            )
        finally:
            handle.close()
        frames = len(stats.frame_times)
        if frames == 0:
            raise CaptureError("no raw frames received")
        if part.stat().st_size != frames * cell.frame_bytes:
            raise CaptureError("raw file size does not match frame count")
        stem = corner_session.build_stem(
            cell, args.device_name, args.camera_id,
            corner_session.effective_fps(stats.frame_times), stamp,
        )
        data_path = context.session_dir / f"{stem}.gray"
        os.replace(part, data_path)
        sidecar = _write_sidecar(
            context, cell, stats, "raw-y-u8", {"data_file": data_path.name}
        )
    else:
        # Temp input must end in .h264: PyAV/ffmpeg format detection
        # fails on a trailing .part suffix (smoke rerun 2026-12-28).
        part = context.session_dir / f"{cell.sequence:03d}_capture.part.h264"
        handle = open(part, "wb")

        def on_message(data, kept):
            if kept:
                handle.write(data)

        try:
            stats = collect(
                url, connect=context.connect, clock=context.clock,
                warmup_seconds=args.warmup_seconds, seconds=seconds,
                is_frame=phone_record._has_vcl_nal, on_message=on_message,
                idle_timeout=args.idle_timeout, sleep=context.sleep,
                transform=_H264Recorder(),
            )
        finally:
            handle.close()
        if not stats.frame_times:
            raise CaptureError("H.264 stream contained no video frames")
        fps = corner_session.effective_fps(stats.frame_times)
        provisional = context.session_dir / f"{cell.sequence:03d}_capture.part.mp4"
        try:
            context.remux(part, provisional, fps or args.fps, stats.frame_times)
            probe = context.probe(provisional)
        except Exception as exc:
            provisional.unlink(missing_ok=True)
            raise CaptureError(f"H.264 remux/probe failed: {exc}") from exc
        recorded = (probe["width"], probe["height"])
        if recorded != cell.resolution:
            provisional.unlink(missing_ok=True)
            raise CaptureError(
                f"CommandHub delivered "
                f"{corner_session.format_resolution(recorded)} instead of "
                f"{corner_session.format_resolution(cell.resolution)}"
            )
        extra = {"probe_frames": probe["frames"],
                 "codec": probe.get("codec") or "h264"}
        if cell.transport == "h264-gray":
            # Never trust the grayscale flag: verify the recording is
            # actually gray before it enters the session as evidence.
            spread = (context.spread or first_frame_spread)(provisional)
            extra["gray_channel_spread"] = spread
            if spread is not None and spread > MAX_GRAY_SPREAD:
                provisional.unlink(missing_ok=True)
                raise CaptureError(
                    f"grayscale stream is not gray (channel spread "
                    f"{spread:.1f} > {MAX_GRAY_SPREAD:g}); refusing to "
                    "record it as a gray cell"
                )
        stem = corner_session.build_stem(
            cell, args.device_name, args.camera_id, fps, stamp
        )
        data_path = context.session_dir / f"{stem}.mp4"
        os.replace(provisional, data_path)
        part.unlink(missing_ok=True)
        sidecar = _write_sidecar(
            context, cell, stats, "mp4-h264",
            {"data_file": data_path.name, **extra},
        )
    sidecar_path = context.session_dir / f"{stem}.json"
    state_store.atomic_write_bytes(
        sidecar_path,
        json.dumps(sidecar, indent=2, sort_keys=True).encode("utf-8"),
    )
    return {
        "stem": stem,
        "data_file": data_path.name,
        "sidecar": sidecar_path.name,
        "frames": sidecar["frames"],
        "fps": sidecar["fps"],
        "interrupted": stats.interrupted,
        "connection_attempts": stats.connection_attempts,
    }


# --- sustained cells --------------------------------------------------------

def _default_decoder(cell):
    """Callable message -> list of Y frames (bytes or numpy arrays)."""
    if cell.transport == "raw":
        def decode_raw(data):
            if len(data) != cell.frame_bytes:
                raise CaptureError(
                    f"raw frame is {len(data)} bytes, "
                    f"expected {cell.frame_bytes}"
                )
            return [data]
        return decode_raw
    try:
        import av
        import numpy as np
    except ImportError as exc:
        raise CaptureError(
            "sustained H.264 runs need PyAV on the phone"
        ) from exc
    codec = av.CodecContext.create("h264", "r")

    def decode_h264(data):
        # Same route as the live viewer (sources.py): parse the
        # websocket message into packets first, skip undecodable
        # chunks. Feeding messages straight to decode() as packets
        # fails with InvalidDataError on the real stream.
        frames = []
        try:
            packets = codec.parse(bytes(data))
        except Exception:
            return frames
        for packet in packets:
            try:
                decoded = codec.decode(packet)
            except Exception:
                continue
            for frame in decoded:
                plane = frame.planes[0]
                rows = np.frombuffer(bytes(plane), dtype=np.uint8).reshape(
                    frame.height, plane.line_size
                )
                frames.append(rows[:, : frame.width].copy())
        return frames

    return decode_h264


class PipelineStep:
    """Timed real pipeline step for one sustained cell.

    Reuses VisionPipeline exactly as the live viewer does
    (visiongraph.py): bootstrap_step() until calibration locks and
    bootstrap is ready, finish_bootstrap(), then step() with geometric
    + ROI detection and sentinel checks enabled. No invented detection.

    Frames arrive as Y (raw bytes or decoded Y plane). The pipeline
    expects BGR (its ArUco processing variants convert BGR -> gray), so
    each frame is converted gray -> BGR inside the timed region; that
    conversion cost is honestly included in step_ms and recorded in
    the sustained stats as step_frame_format.
    """

    def __init__(self, marker_area):
        try:
            import cv2
            import numpy as np

            from vision.pipeline import VisionPipeline
        except ImportError as exc:
            raise CaptureError(
                "sustained runs need OpenCV and the vision package "
                "on the phone"
            ) from exc
        area = corner_session.parse_marker_area(marker_area)
        if area is None:
            raise CaptureError(
                "sustained runs need the real marker area for the "
                "VisionPipeline step; pass --marker-area WxH"
            )
        self._cv2 = cv2
        self._np = np
        self.pipeline = VisionPipeline(
            area["width"], area["height"],
            roi_detection=True, geometric_detection=True,
            sentinel_enabled=True,
        )
        self.bootstrapped = False
        self.last_result = None

    def __call__(self, frame, cell):
        np = self._np
        if isinstance(frame, (bytes, bytearray)):
            frame = np.frombuffer(bytes(frame), dtype=np.uint8).reshape(
                cell.height, cell.width
            )
        started = time.perf_counter()
        bgr = self._cv2.cvtColor(frame, self._cv2.COLOR_GRAY2BGR)
        if self.bootstrapped:
            step = self.pipeline.step(bgr)
        else:
            step = self.pipeline.bootstrap_step(bgr)
            if step.result.calibrated and self.pipeline.bootstrap_ready:
                self.pipeline.finish_bootstrap()
                self.bootstrapped = True
        self.last_result = step.result
        return (time.perf_counter() - started) * 1000.0

    def status(self):
        result = self.last_result
        return {
            "bootstrapped": bool(self.bootstrapped),
            "bootstrap_ready": bool(self.pipeline.bootstrap_ready),
            "calibrated": bool(getattr(result, "calibrated", False)),
            "calibration_confirmed": bool(
                self.pipeline.calibration_confirmed
            ),
            "prior_ids": sorted(
                int(marker_id) for marker_id in (self.pipeline.priors or {})
            ),
        }


def capture_sustained_cell(context, cell, step=None, decoder=None):
    args = context.args
    url = cell_url(args.hub_url, args.camera_id, cell, args.fps)
    process = step
    if process is None:
        marker_area = args.marker_area or context.session.get("marker_area")
        process = PipelineStep(marker_area)
    thermal_start = thermal_snapshot()
    stats = CollectStats()
    step_ms = []
    counts = {"arrived": 0, "processed": 0, "dropped": 0}
    overall_started = float(context.clock())

    def run_once():
        # Fresh decoder per attempt: a retried H.264 stream must not
        # inherit codec state from the closed connection.
        decode = decoder or _default_decoder(cell)
        started = float(context.clock())
        warmup_end = started + float(args.warmup_seconds)
        deadline = warmup_end + float(args.seconds)
        last_activity = started
        try:
            connection = context.connect(
                url, max_size=MAX_MESSAGE_BYTES,
                open_timeout=CONNECT_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            raise _StreamEnded(f"could not open stream {url}: {exc}") from exc
        with connection as socket:
            while float(context.clock()) < deadline:
                now = float(context.clock())
                if now - last_activity > float(args.idle_timeout):
                    raise _StreamEnded(
                        f"stream timed out after {args.idle_timeout:g}s "
                        "without data"
                    )
                latest = None
                # Receive one message, then drain whatever queued behind
                # it, keeping only the newest frame for the step.
                first = True
                while True:
                    poll = min(1.0, max(0.0, deadline - float(context.clock())))
                    try:
                        message = socket.recv(timeout=poll if first else 0)
                    except TimeoutError:
                        break
                    except KeyboardInterrupt:
                        stats.interrupted = True
                        break
                    except Exception as exc:
                        raise _StreamEnded(
                            f"stream ended early: {exc}"
                        ) from exc
                    first = False
                    if not isinstance(message, (bytes, bytearray, memoryview)):
                        continue
                    data = bytes(message)
                    now = float(context.clock())
                    last_activity = now
                    if now < warmup_end:
                        stats.discarded_messages += 1
                        decode(data)  # keep the H.264 decoder in sync
                        continue
                    stats.messages += 1
                    stats.bytes_written += len(data)
                    for frame in decode(data):
                        counts["arrived"] += 1
                        stats.frame_times.append(now)
                        if latest is not None:
                            counts["dropped"] += 1
                        latest = frame
                    if float(context.clock()) >= deadline:
                        break
                if latest is not None:
                    step_ms.append(round(float(process(latest, cell)), 3))
                    counts["processed"] += 1
                if stats.interrupted:
                    break

    try:
        for attempt in range(1, CONNECT_ATTEMPTS + 1):
            stats.connection_attempts = attempt
            try:
                run_once()
                break
            except _StreamEnded:
                # Retry only before kept frames; a partial sustained
                # run is a cell failure, not a silent restart.
                if (stats.frame_times or stats.messages
                        or attempt >= CONNECT_ATTEMPTS):
                    raise
                context.sleep(CONNECT_RETRY_DELAYS[
                    min(attempt - 1, len(CONNECT_RETRY_DELAYS) - 1)])
    finally:
        stats.elapsed = max(0.0, float(context.clock()) - overall_started)
    arrived = counts["arrived"]
    if arrived == 0:
        raise CaptureError("no frames received during sustained run")
    fps = corner_session.effective_fps(stats.frame_times)
    stem = corner_session.build_stem(
        cell, args.device_name, args.camera_id, fps, datetime.datetime.now()
    )
    status_fn = getattr(process, "status", None)
    sidecar = _write_sidecar(
        context, cell, stats, "json-stats",
        {
            "data_file": None,
            "step_ms": step_ms,
            "step_frame_format": (
                "y-gray-to-bgr+VisionPipeline.step"
                if isinstance(process, PipelineStep) else "injected-step"
            ),
            "pipeline_status": status_fn() if callable(status_fn) else None,
            "arrived_frames": arrived,
            "processed_frames": counts["processed"],
            "dropped_frames": counts["dropped"],
            "fps_split": corner_session.fps_split(stats.frame_times),
            "thermal_start": thermal_start,
            "thermal_end": thermal_snapshot(),
        },
    )
    out_dir = context.session_dir / "sustained"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path = out_dir / f"{stem}.json"
    state_store.atomic_write_bytes(
        stats_path, json.dumps(sidecar, indent=2, sort_keys=True).encode("utf-8")
    )
    return {
        "stem": stem,
        "data_file": None,
        "sidecar": f"sustained/{stats_path.name}",
        "frames": arrived,
        "fps": sidecar["fps"],
        "interrupted": stats.interrupted,
        "connection_attempts": stats.connection_attempts,
    }


# --- session runner ---------------------------------------------------------

def _cells_for(args, kind):
    resolutions = corner_session.parse_resolutions(args.resolutions)
    if kind == "quality":
        return corner_session.quality_cells(
            resolutions, corner_session.parse_bitrates(args.bitrates),
            reverse=getattr(args, "reverse_order", False),
        )
    if kind == "sustained":
        return corner_session.sustained_cells(resolutions, fps=args.fps)
    return corner_session.smoke_test_cells()


def run_session(args, kind, *, connect=None, clock=time.monotonic,
                sleep=time.sleep, printer=print, remux=None, probe=None,
                step=None, decoder=None, marker_checker=None, spread=None,
                fetch_json=None, disk_usage=None, run_preflight=True):
    connect = connect or _default_connect
    remux = remux or phone_record._remux_h264
    probe = probe or phone_record._probe_video
    marker_checker = marker_checker or default_marker_checker
    if args.seconds is None:
        args.seconds = 60.0 if kind == "sustained" else 5.0

    if args.session_dir:
        session_dir = Path(args.session_dir)
        session = corner_session.load_session(session_dir)
        kind = session["kind"]
        cells = [Cell.from_dict(entry) for entry in session["cells"]]
        session["status"] = "running"
        if args.marker_area:
            session["marker_area"] = corner_session.parse_marker_area(
                args.marker_area
            )
    else:
        if kind == "sustained" and not args.marker_area:
            raise CaptureError(
                "sustained runs need the real marker area for the "
                "VisionPipeline step; pass --marker-area WxH "
                "(quality and smoke-test do not need it)"
            )
        cells = _cells_for(args, kind)
        session = corner_session.new_session(
            kind, args.device_name, args.camera_id, cells,
            marker_area=args.marker_area,
        )
        session_dir = (
            Path(args.video_dir) / "corner-deviation" / session["session_id"]
        )
        if session_dir.exists():
            raise CaptureError(f"session folder already exists: {session_dir}")
        session_dir.mkdir(parents=True)
    if kind == "sustained" and not (
        args.marker_area or session.get("marker_area")
    ):
        raise CaptureError(
            "sustained runs need the real marker area for the "
            "VisionPipeline step; pass --marker-area WxH "
            "(quality and smoke-test do not need it)"
        )
    pending = corner_session.pending_cells(session, cells)
    skipped = len(cells) - len(pending)
    info = {"camera": None, "supported_resolutions": []}
    if run_preflight and pending:
        info = preflight(args, pending, fetch_json=fetch_json,
                         disk_usage=disk_usage)
        session["preflight"] = info
    corner_session.write_session(session_dir, session)
    context = Context(args, session, session_dir, connect, clock, printer,
                      remux, probe, info, sleep=sleep, spread=spread)
    printer(
        f"{kind} session {session['session_id']}: {len(pending)} cells to "
        f"capture, {skipped} already complete"
    )

    completed = failed = 0
    consecutive_failures = 0
    groups = []
    for cell in pending:
        if cell.resolution not in groups:
            groups.append(cell.resolution)
    checked_groups = set()
    attempted = 0
    status = "complete"
    for cell in pending:
        if kind in ("quality", "smoke-test") and cell.resolution not in checked_groups:
            if len(groups) > 1 and cell.resolution == groups[-1] \
                    and checked_groups and args.group_cooldown_seconds > 0:
                printer(f"cooldown {args.group_cooldown_seconds:g}s before "
                        f"{corner_session.format_resolution(cell.resolution)}")
                sleep(args.group_cooldown_seconds)
            if not args.no_marker_check:
                check_group_markers(args, cell.resolution, connect, clock,
                                    marker_checker, printer, sleep=sleep)
            checked_groups.add(cell.resolution)
        if kind == "sustained" and attempted and args.cooldown_seconds > 0:
            printer(f"cooldown {args.cooldown_seconds:g}s")
            sleep(args.cooldown_seconds)
        attempted += 1
        entry = corner_session.cell_state(session, cell)
        result = None
        for _attempt in range(2):  # one retry, then the cell is failed
            entry["attempts"] += 1
            corner_session.mark_cell(session, cell, "running")
            corner_session.write_session(session_dir, session)
            printer(f"[{cell.sequence}/{len(cells)}] {cell.key}")
            try:
                if kind == "sustained":
                    result = capture_sustained_cell(
                        context, cell, step=step, decoder=decoder
                    )
                else:
                    result = capture_quality_cell(context, cell)
            except KeyboardInterrupt:
                session["status"] = "paused"
                corner_session.mark_cell(session, cell, "pending")
                corner_session.write_session(session_dir, session)
                return _summary(session, session_dir, "paused",
                                completed, failed, skipped)
            except Exception as exc:
                corner_session.mark_cell(session, cell, "failed", error=exc)
                corner_session.write_session(session_dir, session)
                printer(f"  failed: {exc}")
                result = None
                continue
            break
        if result is None:
            failed += 1
            consecutive_failures += 1
            if consecutive_failures >= 2:
                status = "stopped"
                printer("two consecutive failures; stopping session")
                break
            continue
        consecutive_failures = 0
        completed += 1
        corner_session.mark_cell(session, cell, "complete", result=result)
        corner_session.write_session(session_dir, session)
        printer(f"  {result['frames']} frames, {result['fps']} fps")
        if result.get("interrupted"):
            status = "paused"
            break
    if status == "complete" and failed:
        status = "complete-with-failures"
    session["status"] = status
    corner_session.write_session(session_dir, session)
    return _summary(session, session_dir, status, completed, failed, skipped)


def _summary(session, session_dir, status, completed, failed, skipped):
    return {
        "session_id": session["session_id"],
        "session_dir": str(session_dir),
        "status": status,
        "completed": completed,
        "failed": failed,
        "skipped": skipped,
    }


# --- CLI ----------------------------------------------------------------------

def _add_common(parser):
    parser.add_argument("--hub-url", default=DEFAULT_HUB_URL,
                        help="CommandHub base URL (default %(default)s)")
    parser.add_argument("--camera-id", default=None,
                        help="CommandHub camera id (default: saved machine config)")
    parser.add_argument("--device-name", default="galaxy",
                        help="device name for filenames (default %(default)s)")
    parser.add_argument("--video-dir", default="videos",
                        help="videos folder (default %(default)s)")
    parser.add_argument("--fps", type=int, default=30,
                        help="requested fps (default %(default)s)")
    parser.add_argument("--warmup-seconds", type=float, default=1.0,
                        help="discard this much stream first (default %(default)s)")
    parser.add_argument("--seconds", type=float, default=None,
                        help="record seconds per cell (quality 5, sustained 60)")
    parser.add_argument("--cooldown-seconds", type=float, default=60.0,
                        help="sustained cooldown between runs (default %(default)s)")
    parser.add_argument("--group-cooldown-seconds", type=float, default=60.0,
                        help="cooldown before the last resolution group")
    parser.add_argument("--resolutions", default=None,
                        help="comma-separated subset, e.g. 640x480,960x720")
    parser.add_argument("--bitrates", default=None,
                        help="comma-separated Mbps subset, e.g. 2,4,8")
    parser.add_argument("--marker-area", default=None,
                        help="board size WxH mm; required for sustained "
                             "(VisionPipeline step), optional otherwise, "
                             "stored in session")
    parser.add_argument("--session-dir", default=None,
                        help="resume this existing session folder")
    parser.add_argument("--idle-timeout", type=float, default=10.0,
                        help="fail a cell after this long without data")
    parser.add_argument("--reverse-order", action="store_true",
                        help="quality: flip bitrate/transport order per "
                             "group (second pass cancels order drift)")
    parser.add_argument("--no-marker-check", action="store_true",
                        help="skip the per-group marker bootstrap check")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Capture corner-deviation test sessions from CommandHub."
    )
    subparsers = parser.add_subparsers(dest="kind", required=True)
    for kind, help_text in (
        ("quality", "55 quality captures + 5 raw drift repeats"),
        ("sustained", "15 sustained fps runs, stats JSON only"),
        ("smoke-test", "one cell per transport at 640x480 + raw 4000x3000"),
    ):
        sub = subparsers.add_parser(kind, help=help_text)
        _add_common(sub)
    return parser


def main(argv=None, **deps):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.camera_id:
        args.camera_id = machine_config.load_camera_id()
    if not args.camera_id:
        parser.error("--camera-id is required (no saved camera in machine config)")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    try:
        corner_session.parse_resolutions(args.resolutions)
        corner_session.parse_bitrates(args.bitrates)
        corner_session.parse_marker_area(args.marker_area)
    except ValueError as exc:
        parser.error(str(exc))

    def request_stop(_signum, _frame):
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, request_stop)
    except (ValueError, OSError):
        pass
    try:
        summary = run_session(args, args.kind, **deps)
    except CaptureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        f"{summary['status']}: {summary['completed']} captured, "
        f"{summary['failed']} failed, {summary['skipped']} skipped "
        f"({summary['session_dir']})"
    )
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
