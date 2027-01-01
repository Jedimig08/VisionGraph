#!/usr/bin/env python3
"""Transport measure: mode/res/fps. Phone encodes (CommandHub) + phone
decodes (Termux probe) ONLY. Default modes mono,colour; GL (adds ~1 frame age) only when explicitly
requested. No raw: not a live candidate, corner capture owns raw reference.

Measures only. The one verdict is measurement integrity: ``valid`` says
the numbers describe what they claim (no stall, stats present, mode and
pipeline as requested, no backlog-inflated fps). Quality judgement --
decoder lag, fake gray, darkness, gaps, decay, below-target fps -- is
the future chooser's job, from the raw numbers reported here. Wrong
data is worse than little data. Miguel rule 2026-12-30/31.

Example Galaxy: python3 transport_measure.py --hub-url http://127.0.0.1:8080 --camera-id 2 --modes colour,mono --res 2560x1920,1920x1440,960x720 --fps 30,24,20
Example TCL: ... --camera-id 0 --modes mono,colour --res 1280x720,960x720,640x480 --fps 20,15 --torch on
"""
import argparse
import json
import statistics
import sys
import threading
import time
import urllib.parse
import urllib.request

sys.path.insert(0, ".")
import sources


def channel_spread(rgb):
    import numpy as np

    f = np.asarray(rgb).astype(np.int16)
    return float(np.mean(f.max(axis=2) - f.min(axis=2)))


def stats(hub):
    try:
        with urllib.request.urlopen(hub.rstrip("/") + "/api/camera/stats", timeout=5) as r:
            data = json.load(r)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def integrity_reasons(mode, spread_max, st, enc, dec, frames, stalled=False):
    """Reasons the measurement itself cannot be trusted. Empty = valid.

    Quality is not judged here: lagging, fake-gray, dark, gappy, decaying
    and below-target cells are valid measurements of bad settings.
    """
    reasons = []
    if stalled:
        reasons.append("stall: no frames within stall timeout")
    if frames < 2:
        reasons.append("empty/short run")
    if not st:
        reasons.append("stats unavailable")
        return reasons
    pipeline = str(st.get("h264Pipeline") or "")
    if "camerax" in pipeline.lower():
        reasons.append("CameraX fallback")
    reported = st.get("grayscaleMode")
    if mode in ("mono", "gl"):
        if spread_max is None:
            reasons.append("gray unmeasured")
        if reported and reported != mode:
            reasons.append(f"mode mismatch stats={reported}")
    if mode == "colour" and reported and reported not in ("color", "off"):
        reasons.append(f"mode mismatch stats={reported}")
    if enc and dec > float(enc) * 1.15 + 1:
        reasons.append("backlog: decoded>encoded")
    return reasons


def window_fps(arrivals, start, end):
    pts = [t for t in arrivals if start <= t < end]
    if len(pts) < 2:
        return None
    return round((len(pts) - 1) / (pts[-1] - pts[0]), 2)


def probe_cell(hub_url, camera_id, res, mode, fps, warmup, seconds, torch, bitrate_mbps=None, exposure_ms=0, iso=0):
    base = hub_url.rstrip("/").replace("https://", "wss://").replace("http://", "ws://")
    camera = urllib.parse.quote(str(camera_id), safe="")
    w, h = map(int, res.split("x"))
    bitrate = int(bitrate_mbps*1_000_000) if bitrate_mbps else int(min(50_000_000, max(8_000_000, w * h * fps * 0.09)))
    url = f"{base}/h264-ws/{camera}?res={res}&fps={fps}&bitrate={bitrate}&timestamps=1" + (f"&exposureMs={exposure_ms}&iso={iso}" if exposure_ms and iso else "")
    if mode in ("mono", "gl"):
        url += f"&grayscale={mode}"
    if torch:
        try:
            req = urllib.request.Request(
                hub_url.rstrip("/") + "/api/camera/control?torch="
                + ("true" if torch == "on" else "false"),
                method="POST",
            )
            urllib.request.urlopen(req, timeout=5).read()
        except Exception as e:
            return {"res": res, "mode": mode, "valid": False,
                    "invalid_reasons": [f"torch control failed {e}"]}
    src = sources.h264_source(url, grayscale=False)
    arrivals, spreads, brights, ages, encode_ages, seqs = [], [], [], [], [], []
    # Threading design (Miguel 2027-01-01): reader thread only reads
    # frames + records age; analysis thread does spread/brightness on
    # latest frame only (queue size 1, stale frames dropped).
    latest = {"frame": None, "seq": -1}
    latest_lock = threading.Lock()
    stop_analysis = threading.Event()

    def analysis_loop():
        seen = -1
        while not stop_analysis.is_set():
            with latest_lock:
                frame, seq = latest["frame"], latest["seq"]
            if frame is None or seq == seen:
                stop_analysis.wait(0.005)
                continue
            seen = seq
            spreads.append(channel_spread(frame) if getattr(frame, "ndim", 0) == 3 else 0.0)
            brights.append(float(frame.mean()))

    analysis_thread = threading.Thread(target=analysis_loop, daemon=True)
    analysis_thread.start()
    first = measure_start = None
    warm = 0
    # Stats HTTP before/after only: polling inside the read loop stalls
    # frame reads and inflates age p95 with our own waiting time.
    st = stats(hub_url) or {}
    stalled, last_frame_at = False, None
    try:
        while True:
            frame = src.read()
            if frame is None:
                break
            now = time.monotonic()
            if last_frame_at is not None and now - last_frame_at > 10.0:
                stalled = True
                break
            last_frame_at = now
            if first is None:
                first = now
            if measure_start is None:
                warm += 1
                if now - first >= warmup:
                    measure_start = now
                    arrivals, ages, encode_ages, seqs = [], [], [], []
                continue
            arrivals.append(now)
            if getattr(src, "last_frame_age_ms", None) is not None:
                ages.append(src.last_frame_age_ms)
                encode_ages.append(src.last_frame_encode_age_ms)
                seqs.append(src.last_frame_seq)
            if len(arrivals) % 30 == 1:
                with latest_lock:
                    latest["frame"] = frame
                    latest["seq"] = len(arrivals)
            if now - measure_start >= seconds:
                break
    finally:
        stop_analysis.set()
        analysis_thread.join(timeout=2)
        src.close()
    st = stats(hub_url) or st
    enc = st.get("encodedFps", st.get("currentFps"))
    try:
        enc = float(enc) if enc is not None else None
    except (TypeError, ValueError):
        enc = None
    elapsed = (arrivals[-1] - arrivals[0]) if len(arrivals) >= 2 else 0
    dec = (len(arrivals) - 1) / elapsed if elapsed else 0
    gaps = [b - a for a, b in zip(arrivals, arrivals[1:])]
    spread_max = max(spreads) if spreads else None
    reasons = integrity_reasons(mode, spread_max, st, enc, dec, len(arrivals), stalled)

    def pct(values, q):
        if not values:
            return None
        ordered = sorted(values)
        return round(ordered[min(len(ordered) - 1, int(len(ordered) * q))], 2)

    seq_gaps = sum(1 for a, b in zip(seqs, seqs[1:]) if b != a + 1)
    return {
        "label": "", "res": res, "mode": mode, "torch": torch, "stats": st,
        "warmup_frames_discarded": warm,
        "frames": len(arrivals), "elapsed": round(elapsed, 3),
        "enc_fps": enc, "dec_fps": round(dec, 2),
        "dec_fps_first10s": window_fps(arrivals, arrivals[0], arrivals[0] + 10) if arrivals else None,
        "dec_fps_last10s": window_fps(arrivals, arrivals[-1] - 10, arrivals[-1] + 1) if arrivals else None,
        "spread_median": round(statistics.median(spreads), 3) if spreads else None,
        "spread_max": round(spread_max, 3) if spread_max is not None else None,
        "bright_median": round(statistics.median(brights), 2) if brights else None,
        "gap_median_ms": round(statistics.median(gaps) * 1000, 2) if gaps else None,
        "gap_p95_ms": round(sorted(gaps)[min(len(gaps) - 1, int(len(gaps) * 0.95))] * 1000, 2) if gaps else None,
        "age_p50_ms": pct(ages, 0.5), "age_p95_ms": pct(ages, 0.95),
        "age_max_ms": round(max(ages), 2) if ages else None,
        "encode_age_p50_ms": pct(encode_ages, 0.5),
        "age_samples": len(ages), "seq_gaps": seq_gaps,
        "pipeline": st.get("h264Pipeline"), "grayMode": st.get("grayscaleMode"),
        "locks": st.get("locksApplied"),
        "valid": not reasons, "invalid_reasons": reasons,
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--hub-url", required=True)
    p.add_argument("--camera-id", required=True)
    p.add_argument("--modes", default="mono,colour")
    p.add_argument("--res", required=True)
    p.add_argument("--fps", default="30,24,20,15")
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--warmup", type=float, default=5)
    p.add_argument("--torch")
    p.add_argument("--bitrate-mbps", help="comma list, overrides formula")
    p.add_argument("--exposure-ms", type=float, default=0)
    p.add_argument("--iso", type=int, default=0)
    p.add_argument("--out", default="transport_results.json")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    assert set(a.modes.split(",")) <= {"mono", "colour", "gl"}, "modes: mono,colour,gl only"
    cells = []
    for mode in a.modes.split(","):
        for res in a.res.split(","):
            for fps in map(int, a.fps.split(",")):
                for bitrate_mbps in ([float(x) for x in a.bitrate_mbps.split(",")] if a.bitrate_mbps else [None]):
                    if a.dry_run:
                        d = {"dec_fps": fps * 0.99, "enc_fps": fps, "gap_p95_ms": 1000 / fps,
                             "age_p50_ms": 120.0, "age_p95_ms": 140.0,
                             "dec_fps_first10s": fps, "dec_fps_last10s": fps,
                             "spread_median": 0, "bright_median": 100,
                             "valid": True, "invalid_reasons": []}
                    else:
                        d = probe_cell(a.hub_url, a.camera_id, res, mode, fps,
                                       a.warmup, a.seconds, a.torch, bitrate_mbps, a.exposure_ms, a.iso)
                    cell = {"mode": mode, "res": res, "fps": fps, "bitrate_mbps": bitrate_mbps,
                            "exposure_ms": a.exposure_ms or None, "iso": a.iso or None,
                            "dec_fps": d.get("dec_fps"), "enc_fps": d.get("enc_fps"),
                            "spread": d.get("spread_median"), "bright": d.get("bright_median"),
                            "gap_p95_ms": d.get("gap_p95_ms"),
                            "age_p50_ms": d.get("age_p50_ms"),
                        "age_p95_ms": d.get("age_p95_ms"),
                        "valid": d.get("valid", False),
                        "invalid_reasons": d.get("invalid_reasons", []), "raw": d}
                cells.append(cell)
                print(json.dumps({k: v for k, v in cell.items() if k != "raw"}), flush=True)
    print("\n| mode | res | fps | dec | enc | spread | bright | gap_p95 | age_p50 | age_p95 | valid |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cells:
        verdict = "VALID" if c["valid"] else "INVALID " + "; ".join(c["invalid_reasons"])
        print(f"| {c['mode']} | {c['res']} | {c['fps']} | {c['dec_fps']} | {c['enc_fps']} "
              f"| {c['spread']} | {c['bright']} | {c['gap_p95_ms']} "
              f"| {c['age_p50_ms']} | {c['age_p95_ms']} | {verdict} |")
    json.dump({"cells": cells}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
