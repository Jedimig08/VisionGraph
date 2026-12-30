"""Machine defaults that stay the same between runs.

The marker area is a physical property of the board: it does not change
between runs, so passing ``--marker-area`` every time is busywork and a
chance to type the wrong size.  It is saved once to
``machine.json`` in the VisionGraph directory and reused; an explicit
``--marker-area`` flag always overrides the saved value and updates it.
The file is local to each machine's checkout and is not committed.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent / "machine.json"


def _validate(width, height):
    width = float(width)
    height = float(height)
    if not (math.isfinite(width) and math.isfinite(height)) or width <= 0 or height <= 0:
        raise ValueError("Marker-area dimensions must be finite and positive")
    return width, height


def load_marker_area(path=None):
    """Return the saved (width_mm, height_mm), or None when no file exists."""
    source = CONFIG_PATH if path is None else Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Saved machine config is not valid JSON: {source}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Machine config must be a JSON object")
    if "marker_width_mm" not in payload and "marker_height_mm" not in payload:
        return None
    try:
        return _validate(payload["marker_width_mm"], payload["marker_height_mm"])
    except KeyError as exc:
        raise ValueError(f"Machine config is missing {exc.args[0]}") from exc


def save_marker_area(width_mm, height_mm, path=None):
    """Persist the marker area, preserving any other saved defaults."""
    width, height = _validate(width_mm, height_mm)
    destination = CONFIG_PATH if path is None else Path(path)
    payload = {}
    try:
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if isinstance(existing, dict):
            payload = existing
    except (OSError, json.JSONDecodeError):
        pass
    payload["marker_width_mm"] = width
    payload["marker_height_mm"] = height
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


def load_camera_id(path=None):
    """Return the saved camera id as a string, or None when unset."""
    source = CONFIG_PATH if path is None else Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as exc:
        raise ValueError(f"Saved machine config is not valid JSON: {source}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Machine config must be a JSON object")
    camera_id = payload.get("camera_id")
    if camera_id is None:
        return None
    camera_id = str(camera_id).strip()
    return camera_id or None


def save_camera_id(camera_id, path=None):
    """Persist the camera id, preserving any other saved defaults."""
    camera_id = str(camera_id).strip()
    if not camera_id:
        raise ValueError("Camera id must not be empty")
    destination = CONFIG_PATH if path is None else Path(path)
    payload = {}
    try:
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if isinstance(existing, dict):
            payload = existing
    except (OSError, json.JSONDecodeError):
        pass
    payload["camera_id"] = camera_id
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


STREAM_GRAYSCALE_MODES = ("color", "mono", "gl")


def _normalize_grayscale_mode(mode):
    mode = str(mode or "").strip().lower()
    if mode in ("colour", "off"):
        mode = "color"
    if mode not in STREAM_GRAYSCALE_MODES:
        raise ValueError(
            "stream_setup grayscale_mode must be one of color, mono, gl"
        )
    return mode


def _validate_stream_setup(resolution, fps, grayscale_mode):
    if isinstance(resolution, (tuple, list)) and len(resolution) == 2:
        width, height = resolution
    else:
        match = re.fullmatch(r"\s*(\d+)x(\d+)\s*", str(resolution).lower())
        if not match:
            raise ValueError("stream_setup resolution must look like 960x720")
        width, height = match.groups()
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError("stream_setup resolution must be positive")
    fps = float(fps)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("stream_setup fps must be positive and finite")
    if fps.is_integer():
        fps = int(fps)
    return {
        "resolution": f"{width}x{height}",
        "fps": fps,
        "grayscale_mode": _normalize_grayscale_mode(grayscale_mode),
    }


def load_stream_setup(path=None):
    """Return saved stream setup dict, or None when unset."""
    source = CONFIG_PATH if path is None else Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as exc:
        raise ValueError(f"Saved machine config is not valid JSON: {source}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Machine config must be a JSON object")
    setup = payload.get("stream_setup")
    if setup is None:
        return None
    if not isinstance(setup, dict):
        raise ValueError("stream_setup must be a JSON object")
    try:
        return _validate_stream_setup(
            setup["resolution"], setup["fps"], setup["grayscale_mode"]
        )
    except KeyError as exc:
        raise ValueError(f"stream_setup is missing {exc.args[0]}") from exc


def save_stream_setup(resolution, fps, grayscale_mode, path=None):
    """Persist stream setup, preserving any other saved defaults."""
    setup = _validate_stream_setup(resolution, fps, grayscale_mode)
    destination = CONFIG_PATH if path is None else Path(path)
    payload = {}
    try:
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if isinstance(existing, dict):
            payload = existing
    except (OSError, json.JSONDecodeError):
        pass
    payload["stream_setup"] = setup
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination
