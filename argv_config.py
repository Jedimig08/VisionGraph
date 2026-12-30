"""Shared argv parsing and validation for VisionGraph camera configuration."""

from __future__ import annotations

import argparse
import math
from types import SimpleNamespace

import camera_select
import limit_area
import machine_config
import setup_config


class ConfigError(ValueError):
    """A command-line configuration problem with a user-facing message."""


RAW_LIMIT_FLAGS = (
    "xmin-mm",
    "ymin-mm",
    "xmax-mm",
    "ymax-mm",
    "margin-mm",
)


def flag_index(argv, flag):
    """Return the argv position of ``--flag``, or len(argv) when absent."""
    values = list(argv or [])
    try:
        return values.index("--" + flag.lstrip("-"))
    except ValueError:
        return len(values)


def format_error(argv, flag, message, options=()):
    index = flag_index(argv, flag)
    lines = [f"argv[{index}] (--{flag.lstrip('-')}): {message}"]
    if options:
        lines.append("Available options:")
        lines.extend(f"  {option}" for option in options)
    return "\n".join(lines)


def camera_options(cameras):
    return [
        " ".join(
            value
            for value in (str(camera.get("id", "")), camera.get("facing"), camera.get("type"))
            if value
        )
        for camera in cameras
    ]


def resolution_options(camera):
    return [
        f"{int(entry['width'])}x{int(entry['height'])}"
        for entry in camera.get("supportedResolutions", [])
    ]


def parse_marker_area(value):
    """Parse a marker-area size like ``600x400`` (width x height, mm)."""
    if not value:
        return None
    parts = str(value).lower().replace("x", ":").split(":")
    if len(parts) != 2:
        raise ValueError("marker area must look like 600x400")
    try:
        width, height = float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise ValueError("marker area must look like 600x400") from exc
    setup_config.validate_dimensions(width, height)
    return width, height


def add_arguments(parser, *, marker_area=False, limit=False):
    """Add the shared configuration flags to an argparse parser."""
    parser.add_argument("--camera-id")
    parser.add_argument(
        "--res",
        help="stream resolution for this run only (default: benchmark "
        "resolution in stream_setup)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        help="stream fps for this run only (default: benchmark fps in "
        "stream_setup)",
    )
    parser.add_argument(
        "--grayscale-mode",
        choices=["color", "colour", "mono", "gl"],
        help="force CommandHub stream mode for this run only: color, mono, "
        "or gl (default: benchmark mode for --res in "
        "stream_modes_by_resolution, else color)",
    )
    if marker_area:
        parser.add_argument("--marker-area", help="marker area as WxH in mm, e.g. 600x400")
        parser.add_argument("--marker-width", type=float, help=argparse.SUPPRESS)
        parser.add_argument("--marker-height", type=float, help=argparse.SUPPRESS)
    if limit:
        parser.add_argument("--limit-scale", type=float)
        parser.add_argument("--warning-scale", type=float)
        for flag in RAW_LIMIT_FLAGS:
            parser.add_argument("--" + flag, type=float)
    return parser


def resolve(
    argv,
    args,
    cameras=None,
    *,
    require_marker_area=False,
    require_limit=False,
    limit_path=None,
):
    """Validate argv values and return a normalized configuration dict."""
    if cameras is None:
        cameras = camera_select.get_cameras()

    camera_id = str(getattr(args, "camera_id", "") or "").strip()
    if not camera_id:
        try:
            camera_id = machine_config.load_camera_id() or ""
        except (OSError, ValueError) as exc:
            raise ConfigError(
                format_error(argv, "camera-id", f"invalid saved machine config: {exc}")
            ) from exc
    if not camera_id:
        raise ConfigError(
            format_error(argv, "camera-id", "missing", camera_options(cameras))
        )
    if str(getattr(args, "camera_id", "") or "").strip():
        try:
            machine_config.save_camera_id(camera_id)
        except OSError:
            pass
    try:
        camera = setup_config.select_camera(cameras, camera_id)
    except (RuntimeError, ValueError, TypeError) as exc:
        raise ConfigError(
            format_error(argv, "camera-id", str(exc), camera_options(cameras))
        ) from exc

    try:
        saved_setup = machine_config.load_stream_setup()
        saved_modes = machine_config.load_stream_modes_by_resolution()
    except (OSError, ValueError) as exc:
        raise ConfigError(
            format_error(argv, "res", f"invalid saved machine config: {exc}")
        ) from exc

    raw_resolution = getattr(args, "res", None)
    if not raw_resolution and saved_setup:
        raw_resolution = saved_setup["resolution"]
    if not raw_resolution:
        raise ConfigError(
            format_error(argv, "res", "missing", resolution_options(camera))
        )
    try:
        resolution = setup_config.parse_resolution(raw_resolution)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            format_error(argv, "res", str(exc), resolution_options(camera))
        ) from exc
    supported = {
        (int(entry["width"]), int(entry["height"]))
        for entry in camera.get("supportedResolutions", [])
    }
    if supported and tuple(resolution) not in supported:
        raise ConfigError(
            format_error(
                argv,
                "res",
                f"unsupported {resolution[0]}x{resolution[1]}",
                resolution_options(camera),
            )
        )

    fps = getattr(args, "fps", None)
    if fps is None and saved_setup:
        fps = saved_setup["fps"]
    try:
        fps = float(fps)
    except (TypeError, ValueError) as exc:
        raise ConfigError(format_error(argv, "fps", "missing or not a number")) from exc
    if not math.isfinite(fps) or fps <= 0:
        raise ConfigError(format_error(argv, "fps", "must be a positive finite number"))

    forced_mode = getattr(args, "grayscale_mode", None)
    if forced_mode:
        try:
            grayscale_mode = machine_config.normalize_grayscale_mode(
                forced_mode, "grayscale-mode"
            )
        except ValueError as exc:
            raise ConfigError(format_error(argv, "grayscale-mode", str(exc))) from exc
    else:
        resolution_key = f"{resolution[0]}x{resolution[1]}"
        grayscale_mode = saved_modes.get(resolution_key, "color")
    # Benchmark owns the saved default resolution/fps/mode table. Explicit
    # --res/--fps/--grayscale-mode flags affect this run only.

    config = {
        "camera": camera,
        "cameras": cameras,
        "camera_id": str(camera.get("id", "")),
        "resolution": tuple(resolution),
        "fps": fps,
        "grayscale_mode": grayscale_mode,
        "marker_width": None,
        "marker_height": None,
        "area": None,
        "source": "mjpeg",
        "video": None,
    }

    _resolve_marker_area(
        argv,
        args,
        config,
        require_marker_area=require_marker_area,
    )
    if require_limit:
        config["area"] = _resolve_limit(argv, args, config, limit_path)
    return config


def resolve_video(
    argv,
    args,
    *,
    require_marker_area=False,
    require_limit=False,
    limit_path=None,
    default_marker_area=None,
):
    """Resolve video-source settings without contacting CommandHub."""
    config = {
        "camera": None,
        "cameras": [],
        "camera_id": None,
        "resolution": None,
        "fps": None,
        "grayscale_mode": "color",
        "marker_width": None,
        "marker_height": None,
        "area": None,
        "source": "video",
        "video": getattr(args, "video", None),
    }
    _resolve_marker_area(
        argv,
        args,
        config,
        require_marker_area=require_marker_area,
        default_marker_area=default_marker_area,
    )
    if require_limit:
        config["area"] = _resolve_limit(argv, args, config, limit_path)
    return config


def _resolve_marker_area(
    argv, args, config, *, require_marker_area=False, default_marker_area=None
):
    if not require_marker_area:
        return
    raw_area = getattr(args, "marker_area", None)
    if not raw_area and default_marker_area is not None:
        if isinstance(default_marker_area, str):
            raw_area = default_marker_area
        else:
            width, height = default_marker_area
            raw_area = f"{float(width):g}x{float(height):g}"
    if raw_area:
        try:
            width, height = parse_marker_area(raw_area)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                format_error(argv, "marker-area", str(exc), ["600x400"])
            ) from exc
        config["marker_width"] = width
        config["marker_height"] = height
        if getattr(args, "marker_area", None):
            _remember_marker_area(width, height)
        return
    try:
        saved = machine_config.load_marker_area()
    except (OSError, ValueError) as exc:
        raise ConfigError(
            format_error(argv, "marker-area", f"invalid saved machine config: {exc}")
        ) from exc
    if saved is not None:
        config["marker_width"], config["marker_height"] = saved
        return
    width = getattr(args, "marker_width", None)
    height = getattr(args, "marker_height", None)
    if width is None and height is None:
        raise ConfigError(
            format_error(argv, "marker-area", "missing (use WxH in mm)", ["600x400"])
        )
    for flag, key in (("marker-width", "marker_width"), ("marker-height", "marker_height")):
        value = getattr(args, key, None)
        try:
            value = float(value)
            setup_config.validate_dimensions(value, value)
        except (TypeError, ValueError) as exc:
            raise ConfigError(format_error(argv, flag, "missing or invalid")) from exc
        config[key] = value


def _remember_marker_area(width, height):
    """Persist a marker area given on the command line; failure is non-fatal."""
    try:
        machine_config.save_marker_area(width, height)
    except OSError:
        pass


def _remember_limit(area, limit_path):
    """Persist a limit area built from flags so later runs can omit them.

    Tests and callers that pass an explicit ``limit_path`` are left alone; only
    the real default location is written, and a write failure is non-fatal.
    """
    if limit_path is not None:
        return
    try:
        limit_area.save(area)
    except OSError:
        pass


def _resolve_limit(argv, args, config, limit_path):
    raw = [getattr(args, flag.replace("-", "_"), None) for flag in RAW_LIMIT_FLAGS]
    if any(value is not None for value in raw):
        if any(value is None for value in raw):
            missing = next(
                flag for flag in RAW_LIMIT_FLAGS
                if getattr(args, flag.replace("-", "_"), None) is None
            )
            raise ConfigError(format_error(argv, missing, "missing for raw limit area"))
        try:
            area = limit_area.LimitArea(*(float(value) for value in raw))
        except (TypeError, ValueError) as exc:
            raise ConfigError(format_error(argv, "margin-mm", str(exc))) from exc
        _remember_limit(area, limit_path)
        return area

    scale = getattr(args, "limit_scale", None)
    warning = getattr(args, "warning_scale", None)
    if scale is not None or warning is not None:
        if scale is None:
            raise ConfigError(format_error(argv, "limit-scale", "missing"))
        if warning is None:
            raise ConfigError(format_error(argv, "warning-scale", "missing"))
        try:
            area = limit_area.from_scales(
                config["marker_width"],
                config["marker_height"],
                float(scale),
                float(warning),
            )
        except (TypeError, ValueError) as exc:
            raise ConfigError(format_error(argv, "warning-scale", str(exc))) from exc
        _remember_limit(area, limit_path)
        return area

    try:
        saved = limit_area.load(limit_path)
    except (OSError, ValueError) as exc:
        raise ConfigError(format_error(argv, "limit-scale", f"invalid saved limit area: {exc}")) from exc
    if saved is None:
        raise ConfigError(
            format_error(
                argv,
                "limit-scale",
                "no saved limit area; supply scale factors or raw mm bounds",
                [
                    "--limit-scale 2 --warning-scale 1.8",
                    "--xmin-mm ... --ymin-mm ... --xmax-mm ... --ymax-mm ... --margin-mm ...",
                ],
            )
        )
    return saved


def namespace(**values):
    """Small helper for tests and callers that do not use argparse."""
    return SimpleNamespace(**values)
