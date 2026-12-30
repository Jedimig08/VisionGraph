"""Machine defaults that stay the same between runs.

The marker area is a physical property of the board: it does not change
between runs, so passing ``--marker-area`` every time is busywork and a
chance to type the wrong size.  It is saved once to
``machine.json`` in the VisionGraph directory and reused; an explicit
``--marker-area`` flag always overrides the saved value and updates it.
The file is local to each machine's checkout and is not committed.
It also holds the default live stream setup (resolution and requested fps)
and the benchmarked preferred stream mode for each resolution.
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


def normalize_grayscale_mode(mode, context="stream mode"):
    mode = str(mode or "").strip().lower()
    if mode in ("colour", "off"):
        mode = "color"
    if mode not in STREAM_GRAYSCALE_MODES:
        raise ValueError(f"{context} must be one of color, mono, gl")
    return mode


def _normalize_resolution(resolution, context="stream_setup resolution"):
    if isinstance(resolution, (tuple, list)) and len(resolution) == 2:
        width, height = resolution
    else:
        match = re.fullmatch(r"\s*(\d+)x(\d+)\s*", str(resolution).lower())
        if not match:
            raise ValueError(f"{context} must look like 960x720")
        width, height = match.groups()
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError(f"{context} must be positive")
    return f"{width}x{height}"


def _validate_fps(fps):
    fps = float(fps)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("stream_setup fps must be positive and finite")
    if fps.is_integer():
        fps = int(fps)
    return fps


def _load_stream_payload(path):
    source = CONFIG_PATH if path is None else Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as exc:
        raise ValueError(f"Saved machine config is not valid JSON: {source}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Machine config must be a JSON object")
    return payload


def _existing_payload(destination):
    try:
        payload = json.loads(destination.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return payload
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _write_payload(payload, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


def _validate_stream_setup(setup):
    if not isinstance(setup, dict):
        raise ValueError("stream_setup must be a JSON object")
    try:
        resolution = _normalize_resolution(setup["resolution"])
        fps = _validate_fps(setup["fps"])
    except KeyError as exc:
        raise ValueError(f"stream_setup is missing {exc.args[0]}") from exc
    if "grayscale_mode" in setup:
        normalize_grayscale_mode(setup["grayscale_mode"])
    return {"resolution": resolution, "fps": fps}


def _validate_stream_modes(modes):
    if not isinstance(modes, dict):
        raise ValueError("stream_modes_by_resolution must be a JSON object")
    validated = {}
    for resolution, mode in modes.items():
        key = _normalize_resolution(
            resolution, "stream_modes_by_resolution resolution"
        )
        validated[key] = normalize_grayscale_mode(
            mode, "stream_modes_by_resolution mode"
        )
    return validated


def _strip_legacy_mode(payload):
    setup = payload.get("stream_setup")
    if isinstance(setup, dict):
        setup.pop("grayscale_mode", None)


def load_stream_setup(path=None):
    """Return saved {resolution, fps}, or None when unset."""
    payload = _load_stream_payload(path)
    if payload is None or payload.get("stream_setup") is None:
        return None
    return _validate_stream_setup(payload["stream_setup"])


def load_stream_modes_by_resolution(path=None):
    """Return validated per-resolution modes, migrating legacy stream_setup."""
    payload = _load_stream_payload(path)
    if payload is None:
        return {}
    modes = payload.get("stream_modes_by_resolution")
    if modes is not None:
        return _validate_stream_modes(modes)
    setup = payload.get("stream_setup")
    if isinstance(setup, dict) and setup.get("grayscale_mode") is not None:
        validated = _validate_stream_setup(setup)
        return {
            validated["resolution"]: normalize_grayscale_mode(
                setup["grayscale_mode"]
            )
        }
    return {}


def save_stream_setup(resolution, fps, path=None):
    """Persist default resolution/fps, preserving any other saved defaults."""
    setup = _validate_stream_setup({"resolution": resolution, "fps": fps})
    destination = CONFIG_PATH if path is None else Path(path)
    payload = _existing_payload(destination)
    payload["stream_setup"] = setup
    _strip_legacy_mode(payload)
    return _write_payload(payload, destination)


def save_stream_modes_by_resolution(modes, path=None):
    """Persist per-resolution modes, preserving any other saved defaults."""
    validated = _validate_stream_modes(modes)
    destination = CONFIG_PATH if path is None else Path(path)
    payload = _existing_payload(destination)
    payload["stream_modes_by_resolution"] = validated
    _strip_legacy_mode(payload)
    return _write_payload(payload, destination)


def save_stream_config(resolution, fps, modes, path=None):
    """Validate and persist default stream setup and mode table in one write."""
    setup = _validate_stream_setup({"resolution": resolution, "fps": fps})
    validated_modes = _validate_stream_modes(modes)
    destination = CONFIG_PATH if path is None else Path(path)
    payload = _existing_payload(destination)
    payload["stream_setup"] = setup
    payload["stream_modes_by_resolution"] = validated_modes
    _strip_legacy_mode(payload)
    return _write_payload(payload, destination)
