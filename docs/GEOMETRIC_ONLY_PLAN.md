# Geometric-only cleanup plan

Audit 2027-01-01, `/tmp/vg-verdict` at `0954b1d`. Geometric is the only
live detection mode; `geometric-no-sentinel` stays as opt-in variant.
This plan removes dead mode plumbing and ROI-era naming in stages.
Nothing here changes detection maths.

## Audit: what actually exists

| Piece | Lines | State |
|---|---:|---|
| `evaluation/cases.py` ModeSpec/MODE_SPECS | ~110 of 263 | Only `geometric` + `geometric-no-sentinel` remain; generic mode machinery now serves 2 specs differing by one bool |
| `vision/pipeline.py` | 524 | Bootstrap (144-350), `debug_full_frame` (365-390), tracking `step` (391-507) |
| `vision/detection/aruco.py` | 452 | `_detect_with_priors` (177-381) is the live tracking detect; `_detect_aruco` (382-430) full-frame, used by bootstrap seed only |
| `vision/roi.py` | 86 | RoiConfig + box helpers, used by pipeline, aruco, pose |
| `vision/detection/geometric.py` | 302 | Live, keep |
| `vision/tracking/tracker.py` | 627 | Live, keep |
| `vision/detection/subpixel.py` | 828 | Live refinement, keep |

Key finding: **ROI detection is not a dead mode.** `_detect_with_priors`
searches small boxes around prior marker positions — that is the
geometric tracking step (T step), sentinel corner checks included.
Deleting it deletes tracking. What is dead is the *naming and mode
plumbing* around it: `roi_debug`, `geometric-roi` mode strings,
`--debug-roi`, RoiConfig as a separate concept, and generic
multi-mode machinery in evaluate/cases.

Previous modes (full-frame ArUco tracking, ROI redetection as a mode)
are already gone from `MODE_SPECS`. No second detection path runs.

## Stage 1 — easy removals (naming + plumbing, no maths)

| Change | Files | ~Lines |
|---|---|---:|
| Rename `roi_debug` → `debug`, mode strings `geometric-roi`/`roi` → `geometric` | pipeline, aruco, evaluate, overlay, window_sink, visiongraph | rename only |
| `--debug-roi` → `--debug` (keep alias one release) | visiongraph.py | ~5 |
| Collapse ModeSpec machinery: `sentinel_enabled` bool direct, drop `rotated_mode_specs`, `MODES` legacy pairs, `ALL_MODES` | evaluation/cases.py, evaluate.py | −60 |
| `debug_full_frame` only under `--debug`; drop always-built debug dicts in bootstrap/step when debug off | pipeline.py | −40 |
| Merge `vision/roi.py` RoiConfig fields into detector config; box helpers move to aruco.py | roi.py deleted, aruco, pipeline, pose | −30 net |

Tests affected: test_pipeline (roi_debug asserts), test_overlay,
test_marker_tracking (geometric-roi names), test_evaluation_cases
(mode machinery), test_vision_package, test_visiongraph.
Rename asserts, delete mode-machinery tests. No behaviour tests lost.

Verification: full suite on zetoserver real OpenCV; evaluate replay
same clip before/after — B step, T step, fps, pose output identical;
live smoke Galaxy geometric + geometric-no-sentinel.

## Stage 2 — harder restructuring

| Change | Why hard |
|---|---|
| Split pipeline bootstrap vs tracking into separate classes | Shared priors/sentinel state; bootstrap strings problem and downscaled-search rebuild land here |
| Sentinel strengthening (rotation around checked corner) | Touches tracker invalidation + pipeline scheduling together |
| Marker code: geometric.py + aruco.py candidate selection merge | Precision-critical; needs corner-deviation A/B, not just suite |
| `_detect_aruco` processing variants (CLAHE/adaptive) prune | Bootstrap seed depends on it; measure seed success per variant first |
| Tracker calibration candidate machinery simplify | Import/confirm flows used by live + evaluate |

Each Stage 2 item: own commit, precision measured before/after,
Miguel approval per item. Not bundled.

## Do NOT remove

- `_detect_with_priors` prior-box search — the T step itself.
- Sentinel + no-sentinel variant.
- ArUco bootstrap/recovery and carriage seed.
- Subpixel refinement, C accelerator, 24 samples/edge.
- Debug overlay capability (rename only) — needed for board tests.

## Risks

- Rename churn breaking overlay/evaluate debug consumers: grep-complete
  rename in one commit, suite catches.
- Debug-dict removal hiding diagnostics used in findings: keep behind
  `--debug`, verify overlay still renders.
- Stage 2 precision regressions: deviation A/B gate, revert on loss.

## Order

1. Stage 1 as one commit series, suite + replay identical, push on approval.
2. Board precision/FOV test (manual exposure, camera 0 vs 2).
3. Stage 2 items one at a time, bootstrap rebuild first.
