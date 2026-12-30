"""Shared matrix/schema/session contract for the corner-deviation test.

Imported by corner_capture.py (part one, phone) and the future
corner_analyze.py (part two, server) so both agree on formats.
Standard library only (plus state_store): no cv2/av/websockets.
"""

from __future__ import annotations

import datetime
import json
import math
from dataclasses import dataclass
from pathlib import Path

import state_store

# All advertised 4:3 sizes on Galaxy camera 2 (verified 2026-12-28).
RESOLUTIONS = ((640, 480), (960, 720), (1440, 1080), (1920, 1440), (4000, 3000))
# H.264 bitrate sweep, Mbps.
BITRATES_MBPS = (2, 4, 8, 16, 32)
TRANSPORTS = ("raw", "h264-colour", "h264-gl")
# Sessions recorded before 2026-12-30 called the GL grayscale cell
# "h264-gray"; keep reading those, but write the explicit name now.
LEGACY_TRANSPORT_ALIASES = {"h264-gray": "h264-gl"}
PURPOSE = "corner-deviation"
SESSION_FILE = "session.json"

# Sustained H.264 bitrate scaling, mirroring camera_select.scaled_bitrate:
# 0.09 bits/pixel/frame, floored at 8 Mbps, capped at 50 Mbps.
_BITS_PER_PIXEL_FRAME = 0.09
_MIN_BITRATE_BPS = 8_000_000
_MAX_BITRATE_BPS = 50_000_000


def normalize_transport(transport):
    """Return the current transport name for a stored/legacy name."""
    return LEGACY_TRANSPORT_ALIASES.get(str(transport), str(transport))


class SessionError(RuntimeError):
    """A corner-deviation session or sidecar problem."""


def format_resolution(resolution):
    width, height = resolution
    return f"{int(width)}x{int(height)}"


def parse_resolution(value):
    parts = str(value).lower().replace("x", ":").split(":")
    if len(parts) != 2:
        raise ValueError(f"resolution must look like 640x480, got {value!r}")
    try:
        width, height = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ValueError(f"resolution must look like 640x480, got {value!r}") from exc
    if width <= 0 or height <= 0:
        raise ValueError(f"resolution dimensions must be positive, got {value!r}")
    return width, height


def parse_resolutions(value):
    """Parse a comma-separated resolution subset, keeping matrix order."""
    if value is None:
        return RESOLUTIONS
    requested = [parse_resolution(part) for part in str(value).split(",") if part.strip()]
    if not requested:
        raise ValueError("at least one resolution is required")
    unknown = [item for item in requested if item not in RESOLUTIONS]
    if unknown:
        known = ", ".join(format_resolution(item) for item in RESOLUTIONS)
        raise ValueError(
            f"unknown resolution {format_resolution(unknown[0])}; known: {known}"
        )
    return tuple(item for item in RESOLUTIONS if item in requested)


def parse_bitrates(value):
    """Parse a comma-separated Mbps subset, keeping ascending order."""
    if value is None:
        return BITRATES_MBPS
    try:
        requested = [float(part) for part in str(value).split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"bitrates must look like 2,4,8, got {value!r}") from exc
    if not requested or any(item <= 0 for item in requested):
        raise ValueError("bitrates must be positive Mbps values")
    return tuple(sorted(set(requested)))


def parse_marker_area(value):
    if value is None:
        return None
    if isinstance(value, dict):
        width, height = float(value["width"]), float(value["height"])
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        width, height = float(value[0]), float(value[1])
    else:
        parts = str(value).lower().replace("x", ":").split(":")
        if len(parts) != 2:
            raise ValueError(f"marker area must look like 600x400, got {value!r}")
        width, height = float(parts[0]), float(parts[1])
    if not (math.isfinite(width) and math.isfinite(height) and width > 0 and height > 0):
        raise ValueError("marker area dimensions must be finite and positive")
    return {"width": width, "height": height}


def scaled_bitrate_bps(width, height, fps):
    """Sustained-run H.264 bitrate for a resolution at a requested fps."""
    scaled = int(width) * int(height) * float(fps) * _BITS_PER_PIXEL_FRAME
    return int(max(_MIN_BITRATE_BPS, min(_MAX_BITRATE_BPS, scaled)))


@dataclass(frozen=True)
class Cell:
    """One capture in a session matrix."""

    sequence: int
    kind: str  # "quality", "sustained" or "smoke-test"
    resolution: tuple
    transport: str  # one of TRANSPORTS
    role: str  # "reference", "quality", "drift-check" or "sustained"
    bitrate_mbps: float | None = None

    def __post_init__(self):
        object.__setattr__(
            self, "transport", normalize_transport(self.transport))

    @property
    def width(self):
        return int(self.resolution[0])

    @property
    def height(self):
        return int(self.resolution[1])

    @property
    def frame_bytes(self):
        return self.width * self.height

    @property
    def bitrate_bps(self):
        if self.bitrate_mbps is None:
            return None
        return int(round(float(self.bitrate_mbps) * 1_000_000))

    @property
    def grayscale(self):
        return self.transport in ("raw", "h264-gl")

    @property
    def mode(self):
        if self.transport == "raw" and self.role == "drift-check":
            return "raw-drift"
        return self.transport

    @property
    def key(self):
        bitrate = "" if self.bitrate_mbps is None else f"-{_format_number(self.bitrate_mbps)}mbps"
        return (
            f"{self.kind}:{format_resolution(self.resolution)}:"
            f"{self.mode}{bitrate}"
        )

    def to_dict(self):
        return {
            "key": self.key,
            "sequence": self.sequence,
            "kind": self.kind,
            "resolution": format_resolution(self.resolution),
            "transport": self.transport,
            "role": self.role,
            "bitrate_mbps": self.bitrate_mbps,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            sequence=int(data["sequence"]),
            kind=str(data["kind"]),
            resolution=parse_resolution(data["resolution"]),
            transport=str(data["transport"]),
            role=str(data["role"]),
            bitrate_mbps=data.get("bitrate_mbps"),
        )


def quality_cells(resolutions=RESOLUTIONS, bitrates_mbps=BITRATES_MBPS,
                  reverse=False):
    """The 60-cell quality matrix, in capture order.

    Resolution groups ascending; inside a group the raw reference, then
    colour/GL-gray pairs per bitrate ascending, then the raw drift repeat.
    With the full matrix that is 55 quality captures plus 5 drift repeats.
    reverse=True flips bitrate and transport order inside each group
    (reference first, drift last either way), so a second pass cancels
    time/order drift instead of confounding it with bitrate.
    """
    bitrates = list(reversed(bitrates_mbps)) if reverse else list(bitrates_mbps)
    transports = ("h264-gl", "h264-colour") if reverse else (
        "h264-colour", "h264-gl")
    cells = []
    for resolution in resolutions:
        cells.append(Cell(len(cells) + 1, "quality", resolution, "raw", "reference"))
        for bitrate in bitrates:
            for transport in transports:
                cells.append(
                    Cell(len(cells) + 1, "quality", resolution, transport,
                         "quality", float(bitrate))
                )
        cells.append(
            Cell(len(cells) + 1, "quality", resolution, "raw", "drift-check")
        )
    return cells


def sustained_cells(resolutions=RESOLUTIONS, fps=30):
    """The 15 sustained runs: every resolution x raw/colour/GL gray.

    H.264 runs use the scaled bitrate the live system would use; raw has
    no bitrate. Transports interleave inside each resolution group.
    """
    cells = []
    for resolution in resolutions:
        bitrate_mbps = scaled_bitrate_bps(resolution[0], resolution[1], fps) / 1e6
        cells.append(Cell(len(cells) + 1, "sustained", resolution, "raw", "sustained"))
        for transport in ("h264-colour", "h264-gl"):
            cells.append(
                Cell(len(cells) + 1, "sustained", resolution, transport,
                     "sustained", bitrate_mbps)
            )
    return cells


def smoke_test_cells(bitrate_mbps=8.0):
    """One cell per transport at 640x480 plus a short raw 4000x3000 cell."""
    small = RESOLUTIONS[0]
    large = RESOLUTIONS[-1]
    return [
        Cell(1, "smoke-test", small, "raw", "reference"),
        Cell(2, "smoke-test", small, "h264-colour", "quality", float(bitrate_mbps)),
        Cell(3, "smoke-test", small, "h264-gl", "quality", float(bitrate_mbps)),
        Cell(4, "smoke-test", large, "raw", "reference"),
    ]


def _format_number(value):
    text = f"{float(value):.3f}".rstrip("0").rstrip(".")
    return text or "0"


def build_stem(cell, device_name, camera_id, fps, timestamp):
    """Final filename stem; fps is the measured effective fps.

    ``timestamp`` is a ``datetime`` or a preformatted ``YYYYMMDD-HHMMSS``
    string. Sustained stems carry a ``_sustained`` marker before the fps.
    """
    if isinstance(timestamp, datetime.datetime):
        timestamp = timestamp.strftime("%Y%m%d-%H%M%S")
    bitrate = ""
    if cell.bitrate_mbps is not None:
        bitrate = f"-{_format_number(cell.bitrate_mbps)}mbps"
    sustained = "_sustained" if cell.kind == "sustained" else ""
    return (
        f"{cell.sequence:03d}_{device_name}_camera{camera_id}_"
        f"{format_resolution(cell.resolution)}_{cell.mode}{bitrate}"
        f"{sustained}_{_format_number(fps)}fps_{timestamp}"
    )


def effective_fps(frame_times):
    """(frames - 1) / arrival span; 0.0 when it cannot be measured."""
    times = [float(t) for t in frame_times or []]
    if len(times) < 2:
        return 0.0
    span = times[-1] - times[0]
    if span <= 0:
        return 0.0
    return (len(times) - 1) / span


def fps_split(frame_times, window_seconds=10.0):
    """Effective fps over the first and last windows of a sustained run."""
    times = [float(t) for t in frame_times or []]
    if len(times) < 2:
        return {"first_window_fps": 0.0, "last_window_fps": 0.0}
    start, end = times[0], times[-1]
    first = [t for t in times if t - start <= window_seconds]
    last = [t for t in times if end - t <= window_seconds]
    return {
        "first_window_fps": round(effective_fps(first), 3),
        "last_window_fps": round(effective_fps(last), 3),
        "window_seconds": float(window_seconds),
    }


def estimate_bytes(cells, seconds, fps):
    """Worst-case stored bytes for a cell list (disk preflight)."""
    total = 0
    for cell in cells:
        if cell.kind == "sustained":
            continue  # stats JSON only, no video
        if cell.transport == "raw":
            duration = min(float(seconds), 30.0 / float(fps)) \
                if cell.role == "drift-check" else float(seconds)
            total += int(cell.frame_bytes * float(fps) * duration)
        elif cell.bitrate_bps:
            total += int(cell.bitrate_bps * float(seconds) / 8)
    return total


# --- sidecar schema -------------------------------------------------------

REQUIRED_SIDECAR_FIELDS = (
    "purpose", "session_id", "status", "camera_id", "device", "transport",
    "grayscale", "role", "sequence", "requested_resolution",
    "recorded_resolution", "requested_fps", "fps", "delivery_fps",
    "frames", "seconds", "frame_times", "message_count", "byte_count",
    "file_format", "recorded_at", "connection_attempts",
)


def build_sidecar(cell, *, session_id, device, camera_id, requested_fps,
                  frame_times, elapsed, message_count, byte_count,
                  file_format, recorded_resolution=None, camera=None,
                  supported_resolutions=None, marker_area=None, codec=None,
                  warmup_seconds=0.0, thermal=None, battery=None,
                  interrupted=False, connection_attempts=1, extra=None):
    """Build one cell sidecar, extending the phone_record.py field set."""
    times = [float(t) for t in frame_times or []]
    relative = [round(t - times[0], 6) for t in times] if times else []
    fps = effective_fps(times)
    frames = len(times)
    sidecar = {
        "purpose": PURPOSE,
        "session_id": session_id,
        "status": "complete",
        "camera_id": str(camera_id),
        "camera": camera,
        "device": device,
        "transport": cell.transport,
        "grayscale": bool(cell.grayscale),
        "role": cell.role,
        "kind": cell.kind,
        "sequence": cell.sequence,
        "cell_key": cell.key,
        "requested_resolution": format_resolution(cell.resolution),
        "recorded_resolution": recorded_resolution
        or format_resolution(cell.resolution),
        "marker_area": parse_marker_area(marker_area),
        "requested_fps": float(requested_fps),
        "fps": round(fps, 3),
        "effective_fps": round(fps, 3),
        "delivery_fps": round(frames / elapsed, 3) if elapsed > 0 else 0.0,
        "encoded_fps": round(fps, 3),
        "frames": frames,
        "seconds": round(times[-1] - times[0], 3) if len(times) >= 2 else 0.0,
        "elapsed_seconds": round(float(elapsed), 3),
        "frame_times": relative,
        "supported_resolutions": list(supported_resolutions or []),
        "source": "raw-y" if cell.transport == "raw" else "h264",
        "bitrate": cell.bitrate_bps,
        "bitrate_mbps": cell.bitrate_mbps,
        "codec": codec or ("raw-y-u8" if cell.transport == "raw" else "h264"),
        "file_format": file_format,
        "frame_bytes": cell.frame_bytes if cell.transport == "raw" else None,
        "warmup_discarded_seconds": float(warmup_seconds),
        "message_count": int(message_count),
        "byte_count": int(byte_count),
        "connection_attempts": int(connection_attempts),
        "thermal": thermal,
        "battery": battery,
        "interrupted": bool(interrupted),
        "recorded_on": "termux",
        "recorded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    if extra:
        sidecar.update(extra)
    errors = validate_sidecar(sidecar)
    if errors:
        raise SessionError("invalid sidecar: " + "; ".join(errors))
    return sidecar


def validate_sidecar(sidecar):
    """Return a list of schema problems; empty means valid."""
    if not isinstance(sidecar, dict):
        return ["sidecar must be a JSON object"]
    errors = [
        f"missing field {field}"
        for field in REQUIRED_SIDECAR_FIELDS
        if field not in sidecar
    ]
    if errors:
        return errors
    if sidecar["purpose"] != PURPOSE:
        errors.append(f"purpose must be {PURPOSE!r}")
    if normalize_transport(sidecar["transport"]) not in TRANSPORTS:
        errors.append(f"unknown transport {sidecar['transport']!r}")
    if not isinstance(sidecar["frame_times"], list):
        errors.append("frame_times must be a list")
    elif sidecar["frames"] != len(sidecar["frame_times"]):
        errors.append("frames does not match frame_times length")
    attempts = sidecar["connection_attempts"]
    if not isinstance(attempts, int) or isinstance(attempts, bool) \
            or attempts < 1:
        errors.append("connection_attempts must be a positive integer")
    for field in ("requested_resolution", "recorded_resolution"):
        try:
            parse_resolution(sidecar[field])
        except (TypeError, ValueError):
            errors.append(f"{field} is not a WxH resolution")
    return errors


# --- session.json ---------------------------------------------------------

def new_session(kind, device_name, camera_id, cells, marker_area=None,
                extra=None, now=None):
    moment = now or datetime.datetime.now()
    session = {
        "purpose": PURPOSE,
        "session_id": (
            f"{moment.strftime('%Y%m%d-%H%M%S')}_{device_name}_"
            f"camera{camera_id}_{kind}"
        ),
        "kind": kind,
        "status": "running",
        "device": {"name": device_name},
        "camera_id": str(camera_id),
        "marker_area": parse_marker_area(marker_area),
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "cells": [
            {**cell.to_dict(), "status": "pending", "attempts": 0,
             "failures": [], "result": None}
            for cell in cells
        ],
    }
    if extra:
        session.update(extra)
    return session


def write_session(session_dir, session):
    path = Path(session_dir) / SESSION_FILE
    payload = json.dumps(session, indent=2, sort_keys=True).encode("utf-8")
    state_store.atomic_write_bytes(path, payload)
    return path


def load_session(session_dir):
    path = Path(session_dir) / SESSION_FILE
    try:
        session = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SessionError(f"no {SESSION_FILE} in {session_dir}") from exc
    except (OSError, ValueError) as exc:
        raise SessionError(f"cannot read {path}: {exc}") from exc
    if not isinstance(session, dict) or session.get("purpose") != PURPOSE:
        raise SessionError(f"{path} is not a corner-deviation session")
    for entry in session.get("cells", []):
        if isinstance(entry, dict):
            if "transport" in entry:
                entry["transport"] = normalize_transport(entry["transport"])
            if "key" in entry:
                entry["key"] = str(entry["key"]).replace(
                    "h264-gray", "h264-gl")
    return session


def cell_state(session, cell):
    for entry in session["cells"]:
        if entry["key"] == cell.key:
            return entry
    raise SessionError(f"cell {cell.key} is not in this session")


def mark_cell(session, cell, status, result=None, error=None):
    entry = cell_state(session, cell)
    entry["status"] = status
    if result is not None:
        entry["result"] = result
    if error is not None:
        entry["failures"].append(
            {
                "attempt": entry["attempts"],
                "error": str(error),
                "at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
        )
    return entry


def pending_cells(session, cells):
    """Cells not yet complete, in matrix order (resume skips the rest)."""
    return [
        cell for cell in cells
        if cell_state(session, cell)["status"] != "complete"
    ]
