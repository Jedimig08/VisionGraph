"""Live transport check: decoded fps and real-gray verification.

Answers "how many fps does this phone/mode deliver right now, and
is gray actually gray" for CommandHub H.264 modes (colour, mono,
gl) and raw Y.  Reuses sources.h264_source for decoding and
corner_capture.channel_spread for gray verification; CommandHub
stats are cross-checked so a silent fallback or fake gray mode is
flagged, not reported as success (mono fake, 2026-12-29).
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request

import camera_select
import machine_config
import sources
from corner_capture import MAX_GRAY_SPREAD, channel_spread

MODES = ("colour", "mono", "gl", "raw")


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
            return json.load(response)
    except Exception:
        return {}


def check_mode(mode, url, seconds=10.0, source_factory=None,
               stats=None, clock=time.monotonic):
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
    finally:
        source.close()
    elapsed = max(0.001, clock() - (first or start))
    fps = frames / elapsed if frames else 0.0
    stats = stats or {}
    verdict = verdict_for(mode, spread, stats)
    return {
        "mode": mode,
        "frames": frames,
        "fps": fps,
        "spread": spread,
        "brightness": brightness,
        "pipeline": stats.get("h264Pipeline"),
        "grayscale_mode": stats.get("grayscaleMode"),
        "locks": stats.get("locksApplied"),
        "verdict": verdict,
    }


def verdict_for(mode, spread, stats):
    if mode == "raw":
        return "raw ok"

    warnings = camera_select.stats_warnings(
        stats,
        "color" if mode == "colour" else mode,
        warn_unavailable=False,
    )
    fallback = [w for w in warnings if "CameraX" in w]
    suffix = "; CameraX fallback" if fallback else ""

    if mode in ("mono", "gl"):
        if spread is not None and spread > MAX_GRAY_SPREAD:
            return f"NOT GRAY (spread {spread:.1f}){suffix}"
        reported = stats.get("grayscaleMode")
        if reported and reported != mode:
            return f"mode mismatch: stats={reported}{suffix}"
        return f"gray ok{suffix}"
    return f"colour ok{suffix}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub-url", default="http://127.0.0.1:8080")
    parser.add_argument("--camera-id", default=None)
    parser.add_argument("--res", default="960x720")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--bitrate", type=int, default=8_000_000)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument(
        "--modes", nargs="+", choices=MODES, default=list(MODES)
    )
    args = parser.parse_args(argv)
    camera_id = args.camera_id or machine_config.load_camera_id()
    if not camera_id:
        parser.error("no --camera-id and none saved in machine config")

    rows = []
    for mode in args.modes:
        url = mode_url(
            args.hub_url, camera_id, mode, args.res,
            fps=args.fps, bitrate=args.bitrate,
        )
        # stats after stream starts: check_mode reads first, so fetch
        # stats lazily via a wrapper row update below
        row = check_mode(mode, url, seconds=args.seconds)
        stats = fetch_stats(args.hub_url)
        row["pipeline"] = stats.get("h264Pipeline")
        row["grayscale_mode"] = stats.get("grayscaleMode")
        row["locks"] = stats.get("locksApplied")
        row["verdict"] = verdict_for(mode, row["spread"], stats)
        rows.append(row)

    from tabulate import tabulate

    table = [
        [
            r["mode"],
            f"{r['fps']:.1f}",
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
        headers=["mode", "fps", "spread", "bright", "pipeline",
                 "grayMode", "locks", "verdict"],
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
