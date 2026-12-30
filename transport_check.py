"""Live transport check and per-resolution mode benchmark.

Single-check answers "how many fps does this phone/mode deliver right now,
and is gray actually gray" for CommandHub H.264 modes (colour, mono, gl)
and raw Y.  ``--benchmark`` sweeps every supported resolution in colour,
mono and gl, verifies real gray by decoded-frame channel spread, cross-checks
CommandHub stats (CameraX fallback or mode mismatch invalidates a cell),
and writes the chosen modes and default setup to ``machine.json``.

Reuses sources.h264_source for decoding and corner_capture.channel_spread
for gray verification; CommandHub stats are cross-checked so a silent
fallback or fake gray mode is flagged, not reported as success (mono fake,
2026-12-29).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request

import camera_select
import discovery
import machine_config
import setup_config
import sources
from corner_capture import MAX_GRAY_SPREAD, channel_spread

MODES = ("colour", "mono", "gl", "raw")
BENCHMARK_MODES = ("colour", "mono", "gl")
STORE_MODE = {"colour": "color", "mono": "mono", "gl": "gl"}
MODE_RANK = {"mono": 0, "gl": 1, "colour": 2}
SINGLE_SECONDS = 10.0
BENCHMARK_SECONDS = 8.0
DEFAULT_MIN_FPS = 15.0
MODE_FPS_CUTOFF = 1.0
STATS_INTERVAL_SECONDS = 1.0
DECODER_LAG_MIN_GAP_FPS = 5.0
DECODER_LAG_MAX_RATIO = 0.8


def mode_url(hub_url, camera_id, mode, resolution, fps=30, bitrate=8_000_000):
    base = hub_url.rstrip("/").replace("http://", "ws://").replace(
        "https://", "wss://"
    )
    camera = urllib.parse.quote(str(camera_id), safe="")
    if mode == "raw":
        return f"{base}/gray-ws/{camera}?res={resolution}&fps={fps}"
    url = (
        f"{base}/h264-ws/{camera}?res={resolution}"
        f"&fps={fps}&bitrate={int(bitrate)}"
    )
    if mode in ("mono", "gl"):
        url += f"&grayscale={mode}"
    return url


def fetch_stats(hub_url, timeout=5.0):
    try:
        with urllib.request.urlopen(
            hub_url.rstrip("/") + "/api/camera/stats", timeout=timeout
        ) as response:
            stats = json.load(response)
            return stats if isinstance(stats, dict) else {}
    except Exception:
        return {}


def stats_has_camerax_fallback(stats):
    warnings = camera_select.stats_warnings(
        stats, "color", warn_unavailable=False
    )
    return any("CameraX" in warning for warning in warnings)


def stats_mode_mismatch(mode, stats):
    expected = "color" if mode == "colour" else mode
    warnings = camera_select.stats_warnings(
        stats, expected, warn_unavailable=False
    )
    return any("mismatch" in warning for warning in warnings)


def apply_stats(row, stats):
    stats = stats or {}
    row["pipeline"] = stats.get("h264Pipeline")
    row["grayscale_mode"] = stats.get("grayscaleMode")
    row["locks"] = stats.get("locksApplied")
    encoded = stats.get("encodedFps", stats.get("currentFps"))
    try:
        row["encoded_fps"] = float(encoded) if encoded is not None else None
    except (TypeError, ValueError):
        row["encoded_fps"] = None
    row["decoded_fps"] = row.get("fps", 0.0)
    row["stats"] = stats
    row["camerax_fallback"] = stats_has_camerax_fallback(stats)
    row["verdict"] = (
        "no frames"
        if row.get("frames", 0) <= 0
        else verdict_for(
            row["mode"], row["spread"], stats,
            encoded_fps=row["encoded_fps"],
            decoded_fps=row["decoded_fps"],
        )
    )
    return row


def check_mode(mode, url, seconds=10.0, source_factory=None,
               stats=None, clock=time.monotonic, stats_fetch=None):
    """Decode one mode; return fps/spread/brightness/verdict row."""
    factory = source_factory or (
        lambda u: sources.h264_source(u, grayscale=False)
        if mode != "raw"
        else sources.RawGrayWebSocketSource(u)
    )
    source = factory(url)
    frames = 0
    spread = None
    brightness = None
    first = None
    last_stats_at = None
    current_stats = dict(stats or {})
    start = clock()
    try:
        while clock() - start < seconds:
            frame = source.read()
            if frame is None:
                break
            if first is None:
                first = clock()
            frames += 1
            if frames == 60 or (spread is None and frames > 10):
                if getattr(frame, "ndim", 0) == 3:
                    spread = channel_spread(frame)
                    brightness = float(frame.mean())
                else:
                    spread = 0.0
                    brightness = float(frame.mean())
            if stats_fetch is not None:
                now = clock()
                if (
                    last_stats_at is None
                    or now - last_stats_at >= STATS_INTERVAL_SECONDS
                ):
                    fetched = stats_fetch()
                    if isinstance(fetched, dict) and fetched:
                        current_stats = fetched
                    last_stats_at = now
    finally:
        source.close()
    if stats_fetch is not None:
        fetched = stats_fetch()
        if isinstance(fetched, dict) and fetched:
            current_stats = fetched
    elapsed = max(0.001, clock() - (first or start))
    fps = frames / elapsed if frames else 0.0
    row = {
        "mode": mode,
        "frames": frames,
        "fps": fps,
        "spread": spread,
        "brightness": brightness,
    }
    return apply_stats(row, current_stats)


def verdict_for(mode, spread, stats, encoded_fps=None, decoded_fps=None):
    if mode == "raw":
        return "raw ok"

    stats = stats or {}
    suffix = "; CameraX fallback" if stats_has_camerax_fallback(stats) else ""
    if not stats:
        suffix += "; stats unavailable"
    if (
        encoded_fps is not None
        and decoded_fps is not None
        and encoded_fps - decoded_fps >= DECODER_LAG_MIN_GAP_FPS
        and decoded_fps < encoded_fps * DECODER_LAG_MAX_RATIO
    ):
        suffix += (
            f"; DECODER LAG encoded {encoded_fps:.1f} "
            f"decoded {decoded_fps:.1f}"
        )

    if mode in ("mono", "gl"):
        if spread is None:
            return f"unmeasured gray (no spread){suffix}"
        if spread > MAX_GRAY_SPREAD:
            return f"NOT GRAY (spread {spread:.1f}){suffix}"
        reported = stats.get("grayscaleMode")
        if reported and reported != mode:
            return f"mode mismatch: stats={reported}{suffix}"
        return f"gray ok{suffix}"
    return f"colour ok{suffix}"


def mode_is_valid(row):
    """A cell is valid for mode choice only with real evidence and no fallback."""
    mode = row.get("mode")
    if mode not in BENCHMARK_MODES:
        return False
    stats = row.get("stats") or {}
    if row.get("camerax_fallback") or stats_has_camerax_fallback(stats):
        return False
    if row.get("frames", 0) <= 0 or row.get("fps", 0) <= 0:
        return False
    if mode == "colour":
        return True
    spread = row.get("spread")
    if spread is None or spread > MAX_GRAY_SPREAD:
        return False
    return not stats_mode_mismatch(mode, stats)


def choose_mode_for_resolution(rows):
    """Pick stored mode for one resolution: fastest - 1 fps, mono > gl > colour."""
    valid = {row["mode"]: row for row in rows if mode_is_valid(row)}
    if not valid:
        return None
    cutoff = max(row["fps"] for row in valid.values()) - MODE_FPS_CUTOFF
    if "mono" in valid and valid["mono"]["fps"] >= cutoff:
        return STORE_MODE["mono"]
    if "gl" in valid and valid["gl"]["fps"] >= cutoff:
        return STORE_MODE["gl"]
    best = min(
        valid.items(),
        key=lambda item: (-item[1]["fps"], MODE_RANK[item[0]]),
    )
    return STORE_MODE[best[0]]


def choose_modes(rows):
    """Return {resolution: stored_mode} and mark chosen rows in place."""
    by_resolution = {}
    for row in rows:
        row["chosen"] = False
        by_resolution.setdefault(row["resolution"], []).append(row)
    modes = {}
    for resolution, group in by_resolution.items():
        chosen = choose_mode_for_resolution(group)
        if chosen is not None:
            modes[resolution] = chosen
            for row in group:
                row["chosen"] = STORE_MODE[row["mode"]] == chosen
    return modes


def resolution_order(resolution):
    width, height = setup_config.parse_resolution(resolution)
    return width * height, width, height


def pick_default_resolution(modes, rows):
    """Return (resolution, exceeded_15_fps); highest pixel count above 15 fps."""
    chosen_fps = {}
    for row in rows:
        resolution = row.get("resolution")
        mode = row.get("mode")
        if (
            resolution in modes
            and mode in STORE_MODE
            and STORE_MODE[mode] == modes[resolution]
        ):
            chosen_fps[resolution] = row["fps"]
    fast = [key for key, fps in chosen_fps.items() if fps > DEFAULT_MIN_FPS]
    if fast:
        return max(fast, key=resolution_order), True
    if not chosen_fps:
        return None, False
    best = max(
        chosen_fps,
        key=lambda key: (chosen_fps[key], *resolution_order(key)),
    )
    return best, False


def benchmark_resolutions(camera):
    """Deduplicated supported resolutions, descending by pixel count."""
    unique = {
        (int(res["width"]), int(res["height"]))
        for res in camera.get("supportedResolutions", [])
        if int(res.get("width", 0)) > 0 and int(res.get("height", 0)) > 0
    }
    ordered = sorted(
        unique,
        key=lambda res: (res[0] * res[1], res[0], res[1]),
        reverse=True,
    )
    return [f"{width}x{height}" for width, height in ordered]


def error_row(mode, resolution, bitrate, error):
    row = apply_stats(
        {
            "mode": mode,
            "resolution": resolution,
            "bitrate": bitrate,
            "frames": 0,
            "fps": 0.0,
            "spread": None,
            "brightness": None,
            "chosen": False,
        },
        {},
    )
    row["verdict"] = f"error: {error}"
    return row


def benchmark_sweep(
    hub_url,
    camera_id,
    resolutions,
    fps=30,
    seconds=BENCHMARK_SECONDS,
    bitrate=None,
    check=None,
    stats_fetch=None,
    source_factory=None,
):
    """Measure colour/mono/gl for every resolution; one failed cell is non-fatal."""
    check = check or check_mode
    stats_fetch = stats_fetch or (lambda: fetch_stats(hub_url))
    rows = []
    for resolution in resolutions:
        width, height = setup_config.parse_resolution(resolution)
        rate_bits = (
            camera_select.scaled_bitrate(width, height, fps)
            if bitrate is None
            else int(bitrate)
        )
        for mode in BENCHMARK_MODES:
            url = mode_url(
                hub_url, camera_id, mode, resolution,
                fps=fps, bitrate=rate_bits,
            )
            try:
                row = check(
                    mode,
                    url,
                    seconds=seconds,
                    stats_fetch=stats_fetch,
                    source_factory=source_factory,
                )
                row["resolution"] = resolution
                row["bitrate"] = rate_bits
                rows.append(row)
            except Exception as exc:
                rows.append(error_row(mode, resolution, rate_bits, exc))
    return rows


def format_benchmark_table(rows):
    from tabulate import tabulate

    table = [
        [
            r["resolution"],
            r["mode"],
            "-" if r.get("encoded_fps") is None else f"{r['encoded_fps']:.1f}",
            f"{r.get('decoded_fps', r['fps']):.1f}",
            "-" if r["spread"] is None else f"{r['spread']:.1f}",
            "-" if r["brightness"] is None else f"{r['brightness']:.0f}",
            r.get("pipeline") or "-",
            r.get("grayscale_mode") or "-",
            r.get("locks") if r.get("locks") is not None else "-",
            r["verdict"],
            "yes" if r.get("chosen") else "",
        ]
        for r in rows
    ]
    return tabulate(
        table,
        headers=["res", "mode", "enc_fps", "dec_fps", "spread", "bright", "pipeline",
                 "grayMode", "locks", "verdict", "chosen"],
    )


def format_benchmark_summary(
    rows,
    modes,
    default_resolution,
    above_threshold,
    requested_fps,
    config_path=None,
    status="not written",
):
    lines = [format_benchmark_table(rows), "", "Chosen:"]
    for resolution in dict.fromkeys(row["resolution"] for row in rows):
        if resolution in modes:
            lines.append(f"  {resolution} -> {modes[resolution]}")
    if default_resolution is None:
        lines.append("Default: none (no valid mode delivered frames)")
    else:
        if not above_threshold:
            lines.append(
                f"Warning: no resolution exceeded {DEFAULT_MIN_FPS:g} fps"
            )
        lines.append(
            f"Default: {default_resolution} @ {requested_fps} fps requested, "
            f"mode {modes[default_resolution]}"
        )
    if config_path is not None:
        lines.append(f"Config: {config_path} ({status})")
    return "\n".join(lines)


def run_benchmark_cli(args, camera_id, parser):
    if args.resolutions:
        try:
            resolutions = [
                setup_config.format_resolution(setup_config.parse_resolution(value))
                for value in args.resolutions
            ]
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))
    else:
        try:
            cameras = camera_select.get_cameras()
            camera = setup_config.select_camera(cameras, camera_id)
        except (RuntimeError, ValueError, TypeError) as exc:
            parser.error(str(exc))
        resolutions = benchmark_resolutions(camera)
        if not resolutions:
            parser.error(f"camera {camera_id} reports no supported resolutions")

    seconds = args.seconds if args.seconds is not None else BENCHMARK_SECONDS
    rows = benchmark_sweep(
        args.hub_url,
        camera_id,
        resolutions,
        fps=args.fps,
        seconds=seconds,
        bitrate=args.bitrate,
    )
    modes = choose_modes(rows)
    default_resolution, above_threshold = pick_default_resolution(modes, rows)

    write_error = None
    summary_modes = modes
    summary_default = default_resolution
    summary_fps = args.fps
    if default_resolution is not None and args.write_config:
        try:
            write_modes = modes
            write_default = default_resolution
            write_fps = args.fps
            if args.resolutions:
                # A subset retest updates only the resolutions it measured;
                # it must not wipe rows or the default from a full benchmark.
                existing_modes = (
                    machine_config.load_stream_modes_by_resolution()
                )
                write_modes = {**existing_modes, **modes}
                existing_setup = machine_config.load_stream_setup()
                if (
                    existing_setup
                    and existing_setup["resolution"] in write_modes
                ):
                    write_default = existing_setup["resolution"]
                    write_fps = existing_setup["fps"]
            machine_config.save_stream_config(
                write_default, write_fps, write_modes
            )
            summary_modes = write_modes
            summary_default = write_default
            summary_fps = write_fps
        except (OSError, ValueError) as exc:
            write_error = exc
    if not args.write_config:
        status = "not written"
    elif write_error is None and default_resolution is not None:
        status = "written"
    else:
        status = "failed"

    print(format_benchmark_summary(
        rows,
        summary_modes,
        summary_default,
        above_threshold,
        summary_fps,
        config_path=machine_config.CONFIG_PATH,
        status=status,
    ))
    if args.bitrate is not None:
        print(
            f"Note: explicit --bitrate {args.bitrate} used for all resolutions; "
            "bitrate is not scaled, so cells are less comparable"
        )
    if write_error is not None:
        print(f"Failed to write machine config: {write_error}", file=sys.stderr)
        return 1
    if default_resolution is None:
        print(
            "Benchmark failed: no valid mode delivered frames; "
            "keep CommandHub foreground on the phone and check the connection. "
            "Config not written.",
            file=sys.stderr,
        )
        return 1
    if not args.write_config:
        print("Config not written (pass --write-config to save)")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Benchmark examples (CommandHub must be foreground on the phone):\n"
            "  python transport_check.py --benchmark --write-config\n"
            "  python transport_check.py --benchmark --write-config --seconds 8 --fps 30\n"
            "  python transport_check.py --benchmark --resolutions 640x480 960x720\n"
        ),
    )
    parser.add_argument(
        "--hub-url",
        default=None,
        help="CommandHub base URL (default: saved hub URL, else "
        "http://127.0.0.1:8080 on the phone)",
    )
    parser.add_argument("--camera-id", default=None)
    parser.add_argument(
        "--res",
        default="960x720",
        help="single-check resolution (benchmark uses --resolutions or all "
        "supported resolutions for the camera, descending by pixel count)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="requested H.264 fps (default: 30; stored as requested fps)",
    )
    parser.add_argument(
        "--bitrate",
        type=int,
        default=None,
        help="single-check default 8000000; benchmark scales bitrate per "
        "resolution unless this is set",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help=f"decoded-frame measurement seconds per mode (single-check "
        f"default {SINGLE_SECONDS:g}, benchmark default {BENCHMARK_SECONDS:g})",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=list(MODES),
        help="single-check modes (colour mono gl raw)",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="benchmark colour/mono/gl at every supported resolution, choose "
        "a mode per resolution and a default resolution, and optionally write "
        "machine.json",
    )
    parser.add_argument(
        "--write-config",
        action="store_true",
        help="with --benchmark, write chosen modes and default setup to "
        "machine.json (omitting it only prints results)",
    )
    parser.add_argument(
        "--resolutions",
        nargs="+",
        default=None,
        help="with --benchmark, WIDTHxHEIGHT resolutions to test instead of "
        "every supported resolution reported by CommandHub",
    )
    args = parser.parse_args(argv)
    if args.hub_url:
        discovery.use_static_url(args.hub_url)
    else:
        args.hub_url = discovery.load_last_hub_url() or discovery.LOCAL_HUB_URL
    if args.benchmark and args.modes != list(MODES):
        parser.error(
            "--modes is only for single-check mode; benchmark always tests "
            "colour, mono, gl"
        )
    if not args.benchmark and (args.write_config or args.resolutions):
        parser.error("--write-config and --resolutions require --benchmark")

    try:
        camera_id = args.camera_id or machine_config.load_camera_id()
    except (OSError, ValueError) as exc:
        parser.error(f"invalid saved machine config: {exc}")
    if not camera_id:
        parser.error("no --camera-id and none saved in machine config")

    if args.benchmark:
        return run_benchmark_cli(args, camera_id, parser)

    seconds = args.seconds if args.seconds is not None else SINGLE_SECONDS
    bitrate = args.bitrate if args.bitrate is not None else 8_000_000
    rows = []
    for mode in args.modes:
        url = mode_url(
            args.hub_url, camera_id, mode, args.res,
            fps=args.fps, bitrate=bitrate,
        )
        row = check_mode(
            mode,
            url,
            seconds=seconds,
            stats_fetch=lambda: fetch_stats(args.hub_url),
        )
        if row["frames"] == 0:
            apply_stats(row, fetch_stats(args.hub_url))
        rows.append(row)

    from tabulate import tabulate

    table = [
        [
            r["mode"],
            "-" if r.get("encoded_fps") is None else f"{r['encoded_fps']:.1f}",
            f"{r.get('decoded_fps', r['fps']):.1f}",
            "-" if r["spread"] is None else f"{r['spread']:.1f}",
            "-" if r["brightness"] is None else f"{r['brightness']:.0f}",
            r["pipeline"] or "-",
            r["grayscale_mode"] or "-",
            r["locks"],
            r["verdict"],
        ]
        for r in rows
    ]
    print(tabulate(
        table,
        headers=["mode", "enc_fps", "dec_fps", "spread", "bright", "pipeline",
                 "grayMode", "locks", "verdict"],
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
