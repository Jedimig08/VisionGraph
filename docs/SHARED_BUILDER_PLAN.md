# Shared builder + chooser plan

Status: plan only, nothing built. Evidence: `docs/TRANSPORT_FINDINGS.md`.
Earlier design sketch: `docs/MBPS_COUPLING_2026-12-31.md` (grid, precision
knee, `max_stale_ms`); this plan supersedes its scoring with frame age.

## Why

Config is per-camera, but tools assemble stream params themselves and drift.
Lesson: CommandHub config-switch hang — flow key and active config built in
two places, disagreed, client collected an empty flow. One builder, one key.

## Per-camera config

Camera 2 first (`2`), other cameras added as entries, same shape.

```json
"cameras": {
  "2": {
    "mode": "colour", "res": "1920x1440", "fps": 30,
    "bitrate_mbps": null, "exposure_ms": null, "iso": null,
    "bootstrap_scale": 0.5, "max_stale_ms": null,
    "profiles": { "fast": {}, "medium": {}, "slow": {} }
  }
}
```

| Field | Null means |
|---|---|
| `bitrate_mbps` | formula: pixels × fps × 0.09, clamped 8–50 Mbps |
| `exposure_ms` / `iso` | AE auto |
| `max_stale_ms` | unset, see Staleness |

Explicit CLI flags override one run only, never write config. `profiles`
holds the chooser's three picks per camera (below); empty until chosen.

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

dec/enc fps, spread, brightness, gap p95 (recorded, not scored — age
supersedes it for freshness; gap stays as burst/stall diagnostic), age p50,
encode-age p50, seq gaps,
bitrate/exposure/iso actually requested. Future: detection T-step on captured
frames, corner deviation when board visible. Age gate/rank on p95, not p50 (Miguel 2027-01-01: worst-case
frames are what control feels; p50 recorded for diagnosis only).
Stats polling removed from read loop 2027-01-01; p95 still ~216 ms
Galaxy colour 1920x1440@30 torch off (p50 128.8), bursts real.
Max-age caps were calibrated on p50 and must be recalibrated for
p95 after pure-read-loop fix + re-measure; provisional p95 caps
slow 200 / medium 150 / fast 130 ms age p95, confirmed Miguel
2027-01-01 after threaded measure Galaxy p95 ~135 ms AE.

## Choosing rule

1. Integrity valid only: no stall, backlog, mode mismatch, CameraX fallback,
   stats missing. Lagging cell is invalid data, step down res/fps.
2. Fake gray cut (spread > 2).
3. Calibration-feasible: bootstrap works at that res/scale (strings break
   markers 0/1 above 1920x1440 today).
4. Gates, then rank — no pure weighted score. Precision is a gate, not a
   trade: bootstrap succeeds, corner deviation and jitter under the
   profile's thresholds. Survivors rank by age p95, then decoded fps.
   Weights only if gates leave ties worth breaking.
5. Clean below target counts at actual fps; encoded fps never substitutes
   for decoded.

## Speed profiles

Three defaults per camera, picked by task, not one compromise forever.
Chooser runs the grid once, applies each profile's gates/ranking to the
same cells, writes all three picks.

| Profile | Priority | Direction |
|---|---|---|
| fast | age first, precision gate loose | manual short exposure, low bitrate, lower res if needed |
| medium | balanced | manual moderate, formula bitrate |
| slow | precision first, age gate loose | AE, higher bitrate/res |

All profiles are for drawing, at different speed/precision trade-offs:
fast drawing, medium drawing, slow precise drawing. Relative speeds:
slow 0.01, medium 0.05, fast 0.15 board-widths/s (starting values,
tunable).

## Relative scale

Absolute mm/ms thresholds do not survive resizing the machine: 5 mm/s and
1 px deviation mean different things on 100 mm vs 1000 mm boards. Budgets
are relative, converted through calibration:

- `mm_per_px = board_width_mm / board_width_px` from calibration corners.
- Allowed error as fraction of board width (or marker size):
  `allowed_error_mm = frac × board_width_mm`.
- Speed as board-widths/s: `speed_bw_s = speed_mm_s / board_width_mm`.
- Deviation gate in px converts: `deviation_mm = deviation_px × mm_per_px`,
  compared against the relative budget, never a bare px number alone.
- Staleness inherits this: `max_stale_ms` from relative error and speed
  (below), so profiles keep meaning when board/markers change size.

## Staleness

Staleness is in milliseconds, never frames: 2 frames at 20 fps is 100 ms,
at 30 fps 67 ms - frame counts mean nothing without fps. Confirmed
2027-01-01, max age per profile (first gate, before precision ranking):

| Profile | Speed | Max age | Stale error at cap |
|---|---|---:|---:|
| slow | 0.01 bw/s | 200 ms | 0.20% of board width |
| medium | 0.05 bw/s | 150 ms | 0.75% of board width |
| fast | 0.15 bw/s | 130 ms | 1.95% of board width |

Stale error = speed x age. Galaxy cam2 AE ~137 ms passes slow/medium,
fails fast; manual + 2 Mbps ~107-116 ms passes fast (precision
unproven). Prediction uses measured age (pose + velocity x age), not
the cap; caps gate chooser picks and live staleness warnings.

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
3. Chooser: short-screen, confirm top, writes fast/medium/slow picks
   per camera with evidence.
4. Board-facing test validates precision (manual exposure) and FOV
   (camera 0 vs 2); only then defaults become real.

## Decision logic (agreed 2027-01-01)

All thresholds are configurable defaults, never hard-coded: profile
speeds, max age, max deviation, max jitter. They live in ONE global
profiles section in machine.json, separate from cameras - the numbers
that pick defaults are not per-camera. Only the picks (chosen
settings + evidence) are per camera. Builder never overwrites the
global profiles section; Miguel edits it, or CLI flag overrides one
run and saves nothing.

Step 1 - kill bad cells (all profiles): integrity invalid (stall,
decoder backlog, torch fail, CameraX fallback, mode mismatch),
fake-gray mono. GL never in grid, explicit measuring only.

Step 2 - age gate, first filter: slow age p95 <=200 ms, medium
<=150 ms, fast <=130 ms (phone-local; confirmed Miguel 2027-01-01).
Galaxy camera2 colour AE p95 ~135 passes slow+medium, fails fast.

Step 3 - precision gates, provisional defaults until board-facing
corner test, % of board width (A4 297 mm in brackets):
slow deviation mean <=0.10% (0.30 mm), jitter std <=0.05% (0.15 mm);
medium <=0.20% (0.59 mm), <=0.10% (0.30 mm);
fast <=0.40% (1.19 mm), <=0.20% (0.59 mm).
Deviation = systematic offset (wrong on average); jitter = frame-to-
frame noise. Deviation p95 recorded, gate added after real data.

Step 4 - rank survivors, age first always, every profile including
slow (Miguel 2027-01-01: under the age cap is already loose, so
freshness wins; precision is a gate in step 3, not the ranking).
Within-5% counts as tie: lowest age p95, then lowest deviation,
then lowest jitter, then highest dec fps.

Step 5 - write pick + evidence per camera per profile: settings,
age p50+p95, dec fps, deviation, jitter, date, cells killed and why.
No survivor: relax precision gate first, age cap last, pick marked
degraded with failed gate named. Never silent, never empty.

Profiles are open-ended: slow/medium/fast are just the three shipped
defaults. Miguel can add any profile by adding an entry to the global
profiles section (e.g. "super_fast": speed 0.30 bw/s, max_age_ms 100,
looser deviation/jitter) or delete one; builder loops over whatever
profiles exist and writes a pick per profile per camera. No rank_by
field (removed 2027-01-01): ranking rule is fixed in builder code,
custom profiles need no code change.

Example machine.json (top half Miguel edits, bottom half builder
writes; builder never touches profiles):

```json
{
  "board": {"width_mm": 297, "height_mm": 210},
  "profiles": {
    "slow":       {"speed_bw_s": 0.01, "max_age_ms": 200, "max_deviation_frac": 0.0010, "max_jitter_frac": 0.0005},
    "medium":     {"speed_bw_s": 0.05, "max_age_ms": 150, "max_deviation_frac": 0.0020, "max_jitter_frac": 0.0010},
    "fast":       {"speed_bw_s": 0.15, "max_age_ms": 130, "max_deviation_frac": 0.0040, "max_jitter_frac": 0.0020},
    "super_fast": {"speed_bw_s": 0.30, "max_age_ms": 80,  "max_deviation_frac": 0.0080, "max_jitter_frac": 0.0040}
  },
  "cameras": {
    "2": {
      "picks": {
        "slow": {
          "mode": "colour", "width": 1920, "height": 1440, "fps": 30,
          "bitrate_mbps": 8, "exposure_ms": null, "iso": null,
          "measured": {"age_p50_ms": 137.2, "dec_fps": 29.9,
                       "deviation_frac": 0.0008, "jitter_frac": 0.0004},
          "degraded": false, "chosen_at": "2027-01-05T14:30:00"
        },
        "fast": {
          "mode": "colour", "width": 1920, "height": 1440, "fps": 30,
          "bitrate_mbps": 2, "exposure_ms": 4, "iso": 2500,
          "measured": {"age_p50_ms": 115.8, "dec_fps": 29.8,
                       "deviation_frac": 0.0035, "jitter_frac": 0.0018},
          "degraded": false, "chosen_at": "2027-01-05T14:30:00"
        }
      }
    }
  }
}
```

Ranking rule fixed in builder code (no rank_by field): age first
always, every profile including slow and custom profiles.

## Threading design (Miguel, 2027-01-01) - required, not optional

Reading frames and analysing frames are separate threads, always:

- Reader thread: only reads frames and records header age/seq and
  arrival time. Nothing else. No HTTP stats, no spread, no
  brightness, no detection. It must never wait on analysis.
- Analysis thread: spread, brightness, deviation, detection - on
  frames handed over from the reader.
- Hand-off queue size 1, latest frame only: analysis drops stale
  frames instead of queueing them. A queued backlog is fake age.
- Stats HTTP before/after a cell only, never inside either loop
  during measurement.

Why: anything in the read loop stalls reads, frames queue unread,
and measured age includes our own waiting time (stats polling did
exactly this; spread/brightness sampling is the same class).
Age p95 is only honest when the reader does nothing but read.
Same design for live pipeline: capture thread, detection always
on the latest frame only.
