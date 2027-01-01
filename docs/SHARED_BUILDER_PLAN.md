# Shared builder + chooser plan

Status: plan only, nothing built. Evidence: `docs/TRANSPORT_FINDINGS.md`.
Earlier design sketch: `docs/MBPS_COUPLING_2026-12-31.md` (grid, precision
knee, `max_stale_ms`); this plan supersedes its scoring with frame age.

## Why

Config is per-camera, but tools assemble stream params themselves and drift.
Lesson: CommandHub config-switch hang — flow key and active config built in
two places, disagreed, client collected an empty flow. One builder, one key.

## Per-camera config

Camera 2 first (`galaxy:2`), other cameras added as entries, same shape.

```json
"cameras": {
  "galaxy:2": {
    "mode": "colour", "res": "1920x1440", "fps": 30,
    "bitrate_mbps": null, "exposure_ms": null, "iso": null,
    "bootstrap_scale": 0.5, "max_stale_ms": null
  }
}
```

| Field | Null means |
|---|---|
| `bitrate_mbps` | formula: pixels × fps × 0.09, clamped 8–50 Mbps |
| `exposure_ms` / `iso` | AE auto |
| `max_stale_ms` | unset, see Staleness |

Explicit CLI flags override one run only, never write config.

## Builder

One function: camera entry + overrides → stream config + websocket URL.
Callers: `transport_measure.py`, corner capture, live pipeline. No caller
assembles params or URLs itself.

## Chooser grid

| Axis | Values |
|---|---|
| Mode | colour; mono probe (below); GL excluded |
| Res | 1920x1440, 1440x1080, 1280x720, 960x720 |
| FPS | 30, 24, 20 |
| Bitrate | formula, 2, 4 Mbps |
| Exposure | AE, manual candidates per camera |

- GL excluded from chooser: +32–37 ms age, same fps, bitrate saving not
  needed. Explicit `--modes gl` measuring stays.
- Mono: one fake-check cell per camera. Spread > 2 → fake, cut for that
  camera, no grid. Real mono (TCL) earns the full grid. Galaxy mono fake on
  cameras 0 and 2, so Galaxy grid is colour-only in practice.
- Pruned grid, short-screen ~10 s/cell, confirm top 5 at ~30 s/cell.
  Full cross-product is too many cells at 35 s each.

## Recorded per cell

dec/enc fps, spread, brightness, gap p95, age p50, encode-age p50, seq gaps,
bitrate/exposure/iso actually requested. Future: detection T-step on captured
frames, corner deviation when board visible. Age p95 not trusted until
stats-polling inflation is fixed; rank on p50.

## Choosing rule

1. Integrity valid only: no stall, backlog, mode mismatch, CameraX fallback,
   stats missing. Lagging cell is invalid data, step down res/fps.
2. Fake gray cut (spread > 2).
3. Calibration-feasible: bootstrap works at that res/scale (strings break
   markers 0/1 above 1920x1440 today).
4. Rank: age p50 first, then decoded fps, then corner deviation.
5. Clean below target counts at actual fps; encoded fps never substitutes
   for decoded.

## Staleness

`max_stale_ms` stays null until carriage speed and allowed error are known:
`max_stale_ms = allowed_error_mm / carriage_speed_mm_per_s × 1000`.
Provisional design note only: warn >2 frames old, max 3 frames, caps
100/150 ms — Galaxy encoder-output age already approaches this, so do not
enforce yet. Prediction uses measured age (`pose + velocity × age`), not
the cap.

## Known numbers (phone-local, torch lit)

| Setup | Age p50 | Note |
|---|---:|---|
| Galaxy cam2 colour 1920x1440@30 AE | ~137 ms | live path |
| Galaxy cam2 manual 4 ms/ISO2500 + 2 Mbps | 107–116 ms | precision unproven, not adopted |
| Galaxy cam0 manual 1 ms/ISO1250 + 2 Mbps | 106.4 ms | FOV vs cam2 untested |
| TCL mono 960x720@20 | ~669–794 ms | floor ~650 ms even 640x480@15 |

## Order of work

1. Builder + per-camera config; migrate `transport_measure.py`.
2. Migrate corner capture and live pipeline callers.
3. Chooser: short-screen, confirm top, writes camera entry with evidence.
4. Board-facing test validates precision (manual exposure) and FOV
   (camera 0 vs 2); only then defaults become real.
