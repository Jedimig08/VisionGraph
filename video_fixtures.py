"""Local video fixtures, sidecar metadata, and resolution downscaling.

Recorded clips live outside git in ``videos/`` by default.  Each clip has a
JSON sidecar with the camera's advertised resolutions so the detection test and
the benchmark can replay the same recording at every supported resolution.
"""

from __future__ import annotations

import fractions
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

import state_store

DEFAULT_VIDEO_DIR = Path(__file__).resolve().parent / "videos"
DOWNSCALED_DIR_NAME = ".downscaled"
VARIANT_CODEC = "libx264"
VARIANT_CRF = "12"
VIDEO_EXTENSIONS = (".avi", ".mp4", ".mov", ".mkv", ".m4v")
MIN_WIDTH = 640
MIN_HEIGHT = 480
FIT_MODES = ("crop", "stretch", "pad")


class VideoFixtureError(RuntimeError):
    """A missing or invalid local video fixture."""


class CachedVariant(NamedTuple):
    """One existing downscaled video and its baked-in replay properties."""

    path: Path
    target_size: tuple
    fit: str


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


def timestamps_path(video):
    return Path(video).with_suffix(".timestamps.json")


def save_timestamps(video, times):
    path = timestamps_path(video)
    payload = json.dumps([round(float(t), 6) for t in times]).encode("utf-8")
    state_store.atomic_write_bytes(path, payload)
    return path


def load_timestamps(video):
    path = timestamps_path(video)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, list) or not data:
        return None
    result = []
    for value in data:
        try:
            timestamp = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(timestamp) or timestamp < 0:
            return None
        result.append(timestamp)
    return result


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


def resize_frame(frame, target_size, fit="pad"):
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
    if fit == "pad":
        scale = min(
            target_width / float(source_width),
            target_height / float(source_height),
        )
        scaled_width = max(1, int(round(source_width * scale)))
        scaled_height = max(1, int(round(source_height * scale)))
        resized = cv2.resize(
            frame, (scaled_width, scaled_height), interpolation=cv2.INTER_AREA
        )
        channels = 1 if frame.ndim == 2 else frame.shape[2]
        shape = (
            (target_height, target_width)
            if channels == 1
            else (target_height, target_width, channels)
        )
        padded = np.zeros(shape, dtype=frame.dtype)
        x = (target_width - scaled_width) // 2
        y = (target_height - scaled_height) // 2
        padded[y : y + scaled_height, x : x + scaled_width] = resized
        return padded
    x, y, crop_width, crop_height = _crop_box(
        (source_width, source_height), (target_width, target_height)
    )
    cropped = frame[y : y + crop_height, x : x + crop_width]
    return cv2.resize(
        cropped, (target_width, target_height), interpolation=cv2.INTER_AREA
    )


def variant_path(video, target_size, fit="pad", grayscale=False):
    if fit not in FIT_MODES:
        raise ValueError(f"fit must be one of {', '.join(FIT_MODES)}")
    width, height = parse_resolution(target_size)
    stem = f"{Path(video).stem}_{width}x{height}_{fit}"
    if grayscale:
        stem += "_gray"
    return Path(video).parent / DOWNSCALED_DIR_NAME / f"{stem}.mp4"


def cached_variants(video, grayscale=None):
    """Return existing, valid downscaled variants belonging to ``video``.

    Unlike :func:`ensure_downscaled_variant`, this read-only enumerator never
    creates or repairs files.  A matching cache entry is considered invalid
    when its metadata is missing, stale, or inconsistent with the video.
    """
    source = Path(video)
    directory = source.parent / DOWNSCALED_DIR_NAME
    if not directory.is_dir():
        return []
    try:
        source_mtime = source.stat().st_mtime_ns
    except OSError as exc:
        raise VideoFixtureError(f"cannot stat source video {source}: {exc}") from exc

    fit_pattern = "|".join(re.escape(fit) for fit in FIT_MODES)
    pattern = re.compile(
        rf"^{re.escape(source.stem)}_(\d+)x(\d+)_({fit_pattern})(_gray)?\.mp4$"
    )
    variants = []
    for path in sorted(directory.iterdir(), key=lambda item: item.name):
        if not path.is_file():
            continue
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        if grayscale is not None and bool(match.group(4)) != bool(grayscale):
            continue
        try:
            target = parse_resolution((int(match.group(1)), int(match.group(2))))
        except (TypeError, ValueError) as exc:
            raise VideoFixtureError(
                f"invalid cached variant {path}: invalid target resolution"
            ) from exc
        timestamps = load_timestamps(path)
        if not timestamps:
            raise VideoFixtureError(
                f"cached variant {path} has missing or invalid timestamps sidecar"
            )
        if path.stat().st_mtime_ns < source_mtime:
            raise VideoFixtureError(
                f"cached variant {path} is older than source video {source}"
            )
        probe = probe_video(path)
        if probe["resolution"] != target:
            raise VideoFixtureError(
                f"cached variant {path} resolution {probe['resolution']} does not "
                f"match filename target {target}"
            )
        if len(timestamps) != probe["frame_count"]:
            raise VideoFixtureError(
                f"cached variant {path} has {len(timestamps)} timestamps but "
                f"{probe['frame_count']} frames"
            )
        variants.append(CachedVariant(path, target, match.group(3)))
    return variants


def ensure_downscaled_variant(video, target_size, fit="pad", printer=print, grayscale=False):
    """Return a cached downscaled video at ``target_size``, creating it once.

    Native-resolution targets replay the original clip.  Variants carry a
    ``.timestamps.json`` sidecar with each frame's real presentation time so
    variable-frame-rate spacing survives the constant-rate re-encode.
    """
    source_path = Path(video)
    target = parse_resolution(target_size)
    if fit not in FIT_MODES:
        raise ValueError(f"fit must be one of {', '.join(FIT_MODES)}")
    probe = probe_video(source_path)
    if target == probe["resolution"]:
        return source_path
    variant = variant_path(source_path, target, fit=fit, grayscale=grayscale)
    timestamps = load_timestamps(variant)
    if (
        variant.is_file()
        and timestamps
        and variant.stat().st_mtime_ns >= source_path.stat().st_mtime_ns
        and len(timestamps) == probe_video(variant)["frame_count"]
    ):
        return variant

    try:
        variant.parent.mkdir(parents=True, exist_ok=True)
    except FileExistsError:
        if not variant.parent.is_dir():
            raise
    if printer is not None:
        printer(
            f"Creating downscaled variant {variant} "
            f"({format_resolution(target)}, {fit})..."
        )
    try:
        import av
    except ImportError as exc:
        raise VideoFixtureError(
            "creating downscaled variants requires the 'av' package; "
            "install it with 'python -m pip install av'"
        ) from exc
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{variant.stem}.", suffix=".tmp.mp4", dir=variant.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    temporary_timestamps = timestamps_path(temporary)
    fps = float(probe["fps"])
    capture = cv2.VideoCapture(str(source_path))
    output = None
    times = []
    try:
        if not capture.isOpened():
            raise VideoFixtureError(f"cannot open video {source_path}")
        output = av.open(str(temporary), "w", format="mp4")
        stream = output.add_stream(
            VARIANT_CODEC, rate=fractions.Fraction(str(round(fps, 6)))
        )
        codec_ctx = getattr(stream, "cctx", stream)
        codec_ctx.width = int(target[0])
        codec_ctx.height = int(target[1])
        codec_ctx.pix_fmt = "gray" if grayscale else "yuv444p"
        codec_ctx.options = {"crf": VARIANT_CRF, "preset": "veryfast"}
        gray_frames = None
        if grayscale:
            gray_container = av.open(str(source_path))
            gray_frames = (
                frame.to_ndarray(format="gray")
                for frame in gray_container.decode(video=0)
            )
        while True:
            if grayscale:
                frame = next(gray_frames, None)
                ok = frame is not None
            else:
                ok, frame = capture.read()
            if not ok:
                break
            try:
                msec = float(capture.get(cv2.CAP_PROP_POS_MSEC)) if not grayscale else -1.0
            except (TypeError, ValueError):
                msec = -1.0
            if grayscale:
                capture.grab()
                try:
                    msec = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                except (TypeError, ValueError):
                    msec = -1.0
            resized = resize_frame(frame, target, fit=fit)
            if grayscale:
                encoded = av.VideoFrame.from_ndarray(
                    np.ascontiguousarray(resized), format="gray"
                )
            else:
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                encoded = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(encoded):
                output.mux(packet)
            timestamp = msec / 1000.0 if msec >= 0 and math.isfinite(msec) else None
            if timestamp is None:
                timestamp = len(times) / fps
            times.append(max(timestamp, times[-1] if times else 0.0))
        for packet in stream.encode():
            output.mux(packet)
        output.close()
        output = None
        if not times:
            raise VideoFixtureError(f"video {source_path} contains no decodable frames")
        save_timestamps(temporary, times)
        os.replace(temporary_timestamps, timestamps_path(variant))
        os.replace(temporary, variant)
        return variant
    except BaseException:
        for path in (temporary, temporary_timestamps):
            try:
                path.unlink()
            except OSError:
                pass
        raise
    finally:
        if output is not None:
            output.close()
        capture.release()
