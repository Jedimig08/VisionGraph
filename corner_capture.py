"""Capture corner-deviation sessions from CommandHub on the phone.

Part one of the plan (corner_session.py is the shared contract):
quality captures (.gray raw / .mp4 H.264 + sidecars) and a smoke test. cv2/PyAV/websockets are imported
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
import h264_utils
from h264_utils import CollectStats, _StreamEnded, _split_annex_b, channel_spread, record_stream  # noqa: F401
def collect(url, **kwargs):
    """Corner mode of the one recorder (h264_utils.record_stream)."""
    kwargs.setdefault("corner_mode", True)
    try:
        return record_stream(url, **kwargs)
    except h264_utils.PhoneRecordError as exc:
        raise CaptureError(str(exc)) from exc
from h264_utils import _H264Recorder as _BaseH264Recorder
class _H264Recorder(_BaseH264Recorder):
    def __call__(self, data, kept_by_time):
        try:
            return super().__call__(data, kept_by_time)
        except h264_utils.PhoneRecordError as exc:
            raise CaptureError(str(exc)) from exc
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
        query = {"res": resolution, "fps": int(fps)}
    else:
        path = f"{base}/h264-ws/{urllib.parse.quote(str(camera_id), safe='')}"
        query = {
            "res": resolution,
            "fps": int(fps),
            "bitrate": cell.bitrate_bps,
        }
        if cell.transport == "h264-gl":
            query["grayscale"] = "gl"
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
        "camera": h264_utils._camera_summary(camera),
        "supported_resolutions": [
            corner_session.format_resolution(item) for item in sorted(supported)
        ],
        "estimated_bytes": estimated,
        "free_bytes": free,
    }


# --- websocket collection ---------------------------------------------------

def _default_connect(url, max_size, open_timeout):
    return h264_utils._open_websocket(url, max_size, open_timeout)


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
                is_frame=h264_utils._has_vcl_nal, on_message=on_message,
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
        if cell.transport == "h264-gl":
            # Never trust the grayscale flag: verify the recording is
            # actually gray before it enters the session as evidence.
            spread = (context.spread or first_frame_spread)(provisional)
            extra["gray_channel_spread"] = spread
            if spread is not None and spread > MAX_GRAY_SPREAD:
                provisional.unlink(missing_ok=True)
                raise CaptureError(
                    f"grayscale stream is not gray (channel spread "
                    f"{spread:.1f} > {MAX_GRAY_SPREAD:g}); refusing to "
                    "record it as a GL gray cell"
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


# --- session runner ---------------------------------------------------------

def _cells_for(args, kind):
    resolutions = corner_session.parse_resolutions(args.resolutions)
    if kind == "quality":
        return corner_session.quality_cells(
            resolutions, corner_session.parse_bitrates(args.bitrates),
            reverse=getattr(args, "reverse_order", False),
        )
    return corner_session.smoke_test_cells()


def run_session(args, kind, *, connect=None, clock=time.monotonic,
                sleep=time.sleep, printer=print, remux=None, probe=None,
                step=None, decoder=None, marker_checker=None, spread=None,
                fetch_json=None, disk_usage=None, run_preflight=True):
    connect = connect or _default_connect
    remux = remux or h264_utils._remux_h264
    probe = probe or h264_utils._probe_video
    marker_checker = marker_checker or default_marker_checker
    if args.seconds is None:
        args.seconds = 5.0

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
        attempted += 1
        entry = corner_session.cell_state(session, cell)
        result = None
        for _attempt in range(2):  # one retry, then the cell is failed
            entry["attempts"] += 1
            corner_session.mark_cell(session, cell, "running")
            corner_session.write_session(session_dir, session)
            printer(f"[{cell.sequence}/{len(cells)}] {cell.key}")
            try:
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
