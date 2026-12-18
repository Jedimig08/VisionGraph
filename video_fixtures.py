"""Local video fixtures, sidecar metadata, and resolution downscaling.

Recorded clips live outside git in ``videos/`` by default.  Each clip has a
JSON sidecar with the camera's advertised resolutions so the detection test and
the benchmark can replay the same recording at every supported resolution.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import cv2
import numpy as np

import state_store

DEFAULT_VIDEO_DIR = Path(__file__).resolve().parent / "videos"
VIDEO_EXTENSIONS = (".avi", ".mp4", ".mov", ".mkv", ".m4v")
MIN_WIDTH = 640
MIN_HEIGHT = 480
FIT_MODES = ("crop", "stretch")


class VideoFixtureError(RuntimeError):
    """A missing or invalid local video fixture."""


def default_video_dir():
    override = os.environ.get("VISIONGRAPH_VIDEO_DIR")
    return Path(override).expanduser() if override else DEFAULT_VIDEO_DIR


def resolve_video_dir(path=None):
    return Path(path).expanduser() if path else default_video_dir()


def require_video_dir(path=None):
    directory = resolve_video_dir(path)
    if not directory.is_dir():
        raise VideoFixtureError(
            f"video folder {directory} does not exist; record one with "
            "record_video.py first"
        )
    return directory


def find_videos(path=None):
    directory = require_video_dir(path)
    videos = sorted(
        item
        for item in directory.iterdir()
        if item.is_file() and item.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise VideoFixtureError(
            f"video folder {directory} contains no videos; record one with "
            "record_video.py first"
        )
    return videos


def sidecar_path(video):
    return Path(video).with_suffix(".json")


def load_metadata(video):
    path = sidecar_path(video)
    if not path.is_file():
        raise VideoFixtureError(
            f"missing sidecar {path}; re-record the clip with record_video.py"
        )
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise VideoFixtureError(f"cannot read sidecar {path}: {exc}") from exc
    if not isinstance(metadata, dict):
        raise VideoFixtureError(f"sidecar {path} must contain a JSON object")
    if not metadata.get("supported_resolutions"):
        raise VideoFixtureError(
            f"sidecar {path} has no supported_resolutions list"
        )
    return metadata


def save_metadata(video, metadata):
    path = sidecar_path(video)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(metadata, indent=2, sort_keys=True).encode("utf-8")
    state_store.atomic_write_bytes(path, payload)
    return path


def metadata_marker_area(metadata):
    """Return the recorded ``(width, height)`` marker area in millimetres."""
    raw = metadata.get("marker_area") if isinstance(metadata, dict) else None
    try:
        if isinstance(raw, dict):
            width = float(raw["width"])
            height = float(raw["height"])
        elif isinstance(raw, (list, tuple)) and len(raw) == 2:
            width, height = float(raw[0]), float(raw[1])
        else:
            parts = str(raw).lower().replace("x", ":").split(":")
            if len(parts) != 2:
                raise ValueError("marker area must look like 600x400")
            width, height = float(parts[0]), float(parts[1])
    except (KeyError, TypeError, ValueError) as exc:
        raise VideoFixtureError(
            "sidecar has no valid marker_area; re-record the clip with "
            "record_video.py or pass --marker-area"
        ) from exc
    if not (math.isfinite(width) and math.isfinite(height) and width > 0 and height > 0):
        raise VideoFixtureError(
            "sidecar marker_area must have positive finite millimetre dimensions"
        )
    return width, height


def write_resolution_list(directory, camera_id, resolutions):
    """Write a human-readable ``camera<id>_resolutions.txt`` list."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"camera{camera_id}_resolutions.txt"
    lines = [format_resolution(resolution) for resolution in resolutions]
    state_store.atomic_write_bytes(
        path, ("\n".join(lines) + "\n").encode("utf-8")
    )
    return path


def parse_resolution(value):
    if isinstance(value, (tuple, list)) and len(value) == 2:
        width, height = int(value[0]), int(value[1])
    else:
        parts = str(value).lower().replace("x", ":").split(":")
        if len(parts) != 2:
            raise ValueError("resolution must look like 640x480")
        width, height = int(parts[0]), int(parts[1])
    if width <= 0 or height <= 0:
        raise ValueError("resolution dimensions must be positive")
    return width, height


def format_resolution(resolution):
    width, height = parse_resolution(resolution)
    return f"{width}x{height}"


def normalize_resolutions(entries):
    """Return unique positive ``(width, height)`` pairs sorted by pixel count."""
    resolutions = set()
    for entry in entries or []:
        try:
            if isinstance(entry, dict):
                width = int(entry.get("width", 0))
                height = int(entry.get("height", 0))
            else:
                width, height = parse_resolution(entry)
        except (TypeError, ValueError):
            continue
        if width > 0 and height > 0:
            resolutions.add((width, height))
    return sorted(resolutions, key=lambda item: (item[0] * item[1], item[0], item[1]))


def metadata_resolutions(metadata):
    return normalize_resolutions(metadata.get("supported_resolutions", []))


def target_resolutions(metadata, max_size=None, min_width=MIN_WIDTH, min_height=MIN_HEIGHT):
    """Filter a sidecar's resolution list for replayable benchmark targets."""
    resolutions = metadata_resolutions(metadata)
    if max_size is not None:
        max_width, max_height = int(max_size[0]), int(max_size[1])
        resolutions = [
            (width, height)
            for width, height in resolutions
            if width <= max_width and height <= max_height
        ]
    return [
        (width, height)
        for width, height in resolutions
        if width >= min_width and height >= min_height
    ]


def probe_video(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VideoFixtureError(f"cannot open video {path}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    return {
        "width": width,
        "height": height,
        "fps": fps if fps > 0 else 30.0,
        "frame_count": frames,
        "resolution": (width, height),
    }


def _crop_box(source_size, target_size):
    source_width, source_height = int(source_size[0]), int(source_size[1])
    target_width, target_height = int(target_size[0]), int(target_size[1])
    if target_width > source_width or target_height > source_height:
        raise VideoFixtureError(
            f"target {target_width}x{target_height} is larger than the "
            f"recorded source {source_width}x{source_height}"
        )
    source_aspect = source_width / float(source_height)
    target_aspect = target_width / float(target_height)
    if abs(source_aspect - target_aspect) < 1e-9:
        return 0, 0, source_width, source_height
    if source_aspect > target_aspect:
        crop_width = int(round(source_height * target_aspect))
        crop_width = max(1, min(source_width, crop_width))
        x = (source_width - crop_width) // 2
        return x, 0, crop_width, source_height
    crop_height = int(round(source_width / target_aspect))
    crop_height = max(1, min(source_height, crop_height))
    y = (source_height - crop_height) // 2
    return 0, y, source_width, crop_height


def resize_frame(frame, target_size, fit="crop"):
    """Return ``frame`` at ``target_size`` using the requested fit policy."""
    if fit not in FIT_MODES:
        raise ValueError(f"fit must be one of {', '.join(FIT_MODES)}")
    target_width, target_height = int(target_size[0]), int(target_size[1])
    source_height, source_width = frame.shape[:2]
    if target_width == source_width and target_height == source_height:
        return frame
    if fit == "stretch":
        return cv2.resize(
            frame, (target_width, target_height), interpolation=cv2.INTER_AREA
        )
    x, y, crop_width, crop_height = _crop_box(
        (source_width, source_height), (target_width, target_height)
    )
    cropped = frame[y : y + crop_height, x : x + crop_width]
    return cv2.resize(
        cropped, (target_width, target_height), interpolation=cv2.INTER_AREA
    )
