"""Part two: PSNR / edge-error analysis of a corner-deviation quality session.

Standard image-quality metrics, no detection. For each resolution the raw
reference frames are averaged into a clean reference image; raw drift frames
against that mean give the noise floor. Every H.264 cell (colour/GL-gray x
bitrate) is compared against the same reference: PSNR on the Y plane and
mean absolute Y error inside an edge mask built from the reference.
Signed mean offset and offset-corrected PSNR are reported alongside, so a
pipeline range/coefficient offset is not confused with codec damage; the
verdict still uses plain PSNR. Actual bitrate comes from sidecar bytes.

Verdict: minimum bitrate per resolution/transport where PSNR is within
1 dB of the noise floor and edge MAE within 1.5x the noise floor, plus the
derived bits/pixel/frame for colour and GL gray.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - zetoserver/Galaxy have cv2
    cv2 = None

# Old sessions called the GL grayscale cell "h264-gray".
LEGACY_TRANSPORT_ALIASES = {"h264-gray": "h264-gl"}
SAMPLE_FRAMES = 25
PSNR_TOLERANCE_DB = 1.0
EDGE_TOLERANCE = 1.5


def parse_resolution(text):
    w, h = text.lower().split("x")
    return int(w), int(h)


def load_cells(session_dir):
    cells = []
    for path in sorted(Path(session_dir).glob("*.json")):
        if path.name == "session.json":
            continue
        cell = json.loads(path.read_text())
        cell["transport"] = LEGACY_TRANSPORT_ALIASES.get(
            cell.get("transport"), cell.get("transport"))
        cell["_sidecar"] = path.name
        cells.append(cell)
    cells.sort(key=lambda c: c["sequence"])
    return cells


def iter_gray_frames(session_dir, cell, max_frames=None):
    """Yield sampled Y frames (uint8 HxW) from a .gray or .mp4 cell."""
    path = Path(session_dir) / cell["data_file"]
    w, h = parse_resolution(cell["requested_resolution"])
    total = cell.get("probe_frames") or cell["frames"]
    count = min(max_frames or SAMPLE_FRAMES, total)
    wanted = set(np.linspace(0, total - 1, count).astype(int).tolist())
    if path.suffix == ".gray":
        data = np.memmap(path, dtype=np.uint8, mode="r")
        n = data.size // (w * h)
        frames = data.reshape(n, h, w)
        for i in sorted(wanted):
            if i < n:
                yield np.array(frames[i])
    else:
        import av

        container = av.open(str(path))
        try:
            for i, frame in enumerate(container.decode(video=0)):
                if i not in wanted:
                    continue
                plane = frame.planes[0]
                arr = np.frombuffer(bytes(plane), dtype=np.uint8)
                arr = arr.reshape(frame.height, plane.line_size)[:, : frame.width]
                yield arr.copy()
        finally:
            container.close()


def reference_mean(session_dir, cell):
    """Mean of all raw reference frames, float64."""
    path = Path(session_dir) / cell["data_file"]
    w, h = parse_resolution(cell["requested_resolution"])
    if path.suffix == ".gray":
        data = np.memmap(path, dtype=np.uint8, mode="r")
        n = data.size // (w * h)
        frames = data.reshape(n, h, w)
        return frames.mean(axis=0, dtype=np.float64), n
    total = 0
    acc = None
    for frame in iter_gray_frames(session_dir, cell, max_frames=10**9):
        acc = frame.astype(np.float64) if acc is None else acc + frame
        total += 1
    return acc / total, total


def edge_mask(reference):
    """Strong-gradient pixels of the reference, dilated ~3 px."""
    gx = np.zeros_like(reference)
    gy = np.zeros_like(reference)
    gx[:, 1:-1] = reference[:, 2:] - reference[:, :-2]
    gy[1:-1, :] = reference[2:, :] - reference[:-2, :]
    grad = np.hypot(gx, gy)
    threshold = max(30.0, float(np.percentile(grad, 99.0)))
    mask = (grad >= threshold).astype(np.uint8)
    if cv2 is not None:
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.dilate(mask, kernel)
    return mask.astype(bool)


def _psnr(mse):
    return float("inf") if mse == 0 else 10.0 * math.log10(255.0**2 / mse)


def frame_metrics(frame, reference, mask):
    diff = frame.astype(np.float64) - reference
    offset = float(np.mean(diff))
    corrected = diff - offset
    return {
        "psnr": _psnr(float(np.mean(diff * diff))),
        "edge_mae": float(np.mean(np.abs(diff[mask]))) if mask.any() else float("nan"),
        "mean_offset": offset,
        "psnr_offset_corrected": _psnr(float(np.mean(corrected * corrected))),
    }


def actual_bitrate_mbps(cell):
    """Wire bitrate from sidecar bytes over elapsed time, or None."""
    byte_count = cell.get("byte_count")
    seconds = cell.get("elapsed_seconds") or cell.get("seconds")
    if not byte_count or not seconds:
        return None
    return float(byte_count) * 8.0 / float(seconds) / 1e6


def cell_metrics(session_dir, cell, reference, mask, max_frames=None):
    rows = []
    for frame in iter_gray_frames(session_dir, cell, max_frames=max_frames):
        if frame.shape != reference.shape:
            frame = frame[: reference.shape[0], : reference.shape[1]]
        rows.append(frame_metrics(frame, reference, mask))
    if not rows:
        return None
    return {
        "frames_sampled": len(rows),
        "psnr_mean": float(np.mean([r["psnr"] for r in rows])),
        "psnr_min": float(np.min([r["psnr"] for r in rows])),
        "edge_mae_mean": float(np.mean([r["edge_mae"] for r in rows])),
        "mean_offset": float(np.mean([r["mean_offset"] for r in rows])),
        "psnr_offset_corrected_mean": float(
            np.mean([r["psnr_offset_corrected"] for r in rows])
        ),
    }


def analyze(session_dir, max_frames=None):
    cells = load_cells(session_dir)
    by_resolution = {}
    for cell in cells:
        by_resolution.setdefault(cell["requested_resolution"], []).append(cell)

    results = {"session": str(session_dir), "resolutions": {}}
    for resolution in sorted(by_resolution, key=lambda r: parse_resolution(r)[0]):
        group = by_resolution[resolution]
        reference_cell = next(c for c in group if c["role"] == "reference")
        reference, ref_frames = reference_mean(session_dir, reference_cell)
        mask = edge_mask(reference)

        drift = next((c for c in group if c["role"] == "drift-check"), None)
        noise = (
            cell_metrics(session_dir, drift, reference, mask, max_frames)
            if drift
            else None
        )

        rows = []
        for cell in group:
            if cell["role"] != "quality":
                continue
            metrics = cell_metrics(session_dir, cell, reference, mask, max_frames)
            rows.append(
                {
                    "transport": cell["transport"],
                    "bitrate_mbps": cell.get("bitrate_mbps"),
                    "effective_fps": cell.get("effective_fps") or cell.get("fps"),
                    "actual_bitrate_mbps": actual_bitrate_mbps(cell),
                    **(metrics or {}),
                }
            )
        results["resolutions"][resolution] = {
            "reference_frames": ref_frames,
            "edge_mask_fraction": float(mask.mean()),
            "noise_floor": noise,
            "cells": rows,
        }
    results["verdict"] = verdict(results)
    return results


def verdict(results):
    out = {}
    for resolution, data in results["resolutions"].items():
        w, h = parse_resolution(resolution)
        noise = data["noise_floor"]
        entry = {}
        for transport in ("h264-colour", "h264-gl"):
            rows = sorted(
                (r for r in data["cells"] if r["transport"] == transport),
                key=lambda r: r["bitrate_mbps"],
            )
            chosen = None
            if noise:
                for row in rows:
                    if (
                        row["psnr_mean"] >= noise["psnr_mean"] - PSNR_TOLERANCE_DB
                        and row["edge_mae_mean"]
                        <= noise["edge_mae_mean"] * EDGE_TOLERANCE
                    ):
                        chosen = row
                        break
            if chosen:
                bpp = chosen["bitrate_mbps"] * 1e6 / (w * h * 30)
                entry[transport] = {
                    "min_bitrate_mbps": chosen["bitrate_mbps"],
                    "bits_per_pixel_frame": round(bpp, 4),
                }
            else:
                entry[transport] = None
        out[resolution] = entry
    return out


def print_table(results):
    try:
        from tabulate import tabulate
    except ImportError:
        tabulate = None
    for resolution, data in results["resolutions"].items():
        noise = data["noise_floor"]
        print(f"\n{resolution}  (reference frames: {data['reference_frames']}, "
              f"edge mask: {data['edge_mask_fraction']:.1%} of pixels)")
        if noise:
            print(f"  noise floor (raw drift vs reference mean): "
                  f"PSNR {noise['psnr_mean']:.2f} dB, "
                  f"edge MAE {noise['edge_mae_mean']:.3f}")
        rows = []
        for row in sorted(data["cells"],
                          key=lambda r: (r["transport"], r["bitrate_mbps"])):
            rows.append([
                row["transport"],
                f"{row['bitrate_mbps']:g}",
                f"{row['actual_bitrate_mbps']:.2f}"
                if row.get("actual_bitrate_mbps") else "-",
                f"{row['psnr_mean']:.2f}",
                f"{row['psnr_offset_corrected_mean']:.2f}",
                f"{row['mean_offset']:+.2f}",
                f"{row['edge_mae_mean']:.3f}",
                f"{row['effective_fps']:.1f}" if row["effective_fps"] else "-",
            ])
        headers = ["transport", "cfg Mbps", "actual Mbps", "PSNR",
                   "PSNR corr", "offset", "edge MAE", "fps"]
        if tabulate:
            print(tabulate(rows, headers=headers, tablefmt="simple"))
        else:
            print("  ".join(headers))
            for row in rows:
                print("  ".join(row))
    print("\nVerdict (min bitrate within 1 dB PSNR / 1.5x edge MAE of noise floor):")
    for resolution, entry in results["verdict"].items():
        parts = []
        for transport in ("h264-colour", "h264-gl"):
            value = entry[transport]
            if value:
                parts.append(
                    f"{transport} {value['min_bitrate_mbps']:g} Mbps "
                    f"({value['bits_per_pixel_frame']} bits/px/frame)"
                )
            else:
                parts.append(f"{transport} not reached")
        print(f"  {resolution}: " + "; ".join(parts))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dir")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-frames", type=int, default=SAMPLE_FRAMES)
    parser.add_argument("--csv", default=None)
    args = parser.parse_args(argv)

    results = analyze(args.session_dir, max_frames=args.max_frames)
    print_table(results)

    output_dir = Path(args.output_dir or args.session_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(results, indent=1))
    if args.csv:
        lines = ["resolution,transport,bitrate_mbps,actual_bitrate_mbps,"
                 "psnr_mean,psnr_min,psnr_offset_corrected_mean,mean_offset,"
                 "edge_mae_mean,effective_fps"]
        for resolution, data in results["resolutions"].items():
            for row in data["cells"]:
                lines.append(
                    f"{resolution},{row['transport']},{row['bitrate_mbps']},"
                    f"{row.get('actual_bitrate_mbps')},"
                    f"{row['psnr_mean']:.3f},{row['psnr_min']:.3f},"
                    f"{row['psnr_offset_corrected_mean']:.3f},"
                    f"{row['mean_offset']:.4f},"
                    f"{row['edge_mae_mean']:.4f},{row['effective_fps']}"
                )
        Path(args.csv).write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
