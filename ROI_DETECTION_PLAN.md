# ROI Detection Plan — three detection modes

Status: implemented, except for the planned optimization in section 6. This file supersedes all earlier drafts.

## 1. Modes

There are exactly three detection modes.

| Mode | Flags | Behavior |
|---|---|---|
| Previous | none | Original full-frame detector and tracker. No geometry seed, no ROI restriction. |
| Previous with ROI | `--roi-detection --previous-with-roi` | Full-frame geometric bootstrap seeds ROI boxes from the four corner markers. The carriage is assumed to be inside those four corners. Previous detection then runs only inside those ROI boxes. |
| Geometric | `--roi-detection --geometric-detection` | ArUco confirms the middle marker (ID `4`) and seeds its ROI. The four corners are found geometrically. Live detection is geometric only, inside ROI boxes only. |

`--roi-detection` is the master ROI flag. It requires exactly one of
`--previous-with-roi` or `--geometric-detection`. `--carriage-border-only` has
been removed. `--marker-size-ratio` defaults to `1.8`.

Both ROI modes do one full-frame bootstrap before the main loop. After
calibration, they never scan the full frame again. Geometric mode waits for ArUco
to confirm the middle marker before finishing calibration. If bootstrap cannot
calibrate within 15 seconds, VisionGraph exits with a clear error. There is no
960x720 retry and no second full-frame detector pass.

## 2. Geometric detection rules

- Contours only initialize rough square candidates. Final corners come from
  `subpixel_refiner.locate_square_in_box`, which samples outer edges, fits lines,
  and intersects them.
- In geometric mode, ArUco confirms the middle marker once during bootstrap;
  its decoded corners seed the carriage ROI. Live geometric ROI detection refines
  it by edges but does not decode it again.
- Corner candidates are confirmed only when they have a dark outer border and a
  light inner square. `confirm_black_white_marker` warps the candidate to a
  normalized square, samples the border and center, and rejects inverted,
  all-dark, or low-contrast shapes.
- If one corner marker is confirmed, its area becomes the reference. Other
  corner markers must be within `--marker-size-ratio`; the carriage is exempt.
- Corner IDs are assigned by image position: `0=TL`, `1=TR`, `3=BR`, `2=BL`,
  carriage `4` inside the corner quad.
- Carriage corners remain ordered statelessly by image position, and measured
  tilt is still published. Angle is never fixed at 0.
- The homography, millimetre conversion, warning area, and JSON schema are
  unchanged.

## 3. Bootstrap and ROI seeding

Bootstrap runs once at native resolution:

1. In geometric mode, use full-frame ArUco only to confirm the middle marker
   (ID `4`) and remember its corners as the carriage seed.
2. Find dark quadrilateral candidates geometrically.
3. Confirm dark border + light inner square for corner candidates.
4. Assign the four corners by image position.
5. Use a confirmed corner as the size reference and reject outsized corners.
6. Select the carriage from remaining confirmed candidates inside the corner
   quad; in geometric mode the ArUco-confirmed carriage overrides this.
7. Refine each selected candidate with edge-line fitting.
8. Feed detections into the unchanged tracker to build calibration. Geometric
   mode does not finish calibration until the carriage seed exists.

After calibration:

- `finish_bootstrap()` copies calibration corners into live ROI priors.
- Geometric mode sets `priors[4]` from the ArUco-confirmed carriage seed.
- Previous-with-ROI mode seeds an undetected carriage geometrically from the
  center of the four corner priors.
- The main loop calls `detect(frame, priors)` only. In ROI modes, no priors or a
  full-frame miss returns no detection instead of triggering a full-frame scan.

## 4. Debug

`--debug-roi` shows:

- candidate polygons, assignment, and area;
- ArUco-confirmed carriage seed and its status;
- black/white confirmation pass/fail and reason;
- reference size and size rejects;
- ROI boxes and refined corners;
- current mode and status strings (`bootstrap`, `full`, `geometric-roi`,
  `previous-roi`).

`--debug-frames PATH` publishes the same overlay as `/debug/snapshot.jpg` on the
phone viewer. Phone config keys are `ROI_DETECTION`, `PREVIOUS_WITH_ROI`,
`GEOMETRIC_DETECTION`, `MARKER_SIZE_RATIO`, `ROI_DEBUG`, and `DEBUG_FRAMES`.

## 5. Validation

Run:

```
./.venv/bin/python -m unittest discover -s tests -b
```

Tests cover synthetic black/white markers, inverted/all-dark rejection, size
filtering with carriage exemption, geometry-seeded carriage ROI, ROI-only
detection with no full-frame detector calls, previous-inside-ROI crop mapping,
mode validation, debug overlay, and bootstrap timeout with no retry.

## 6. Planned optimization: ROI-only pose refinement

**Status: planned, not implemented.**

When pose refinement is active, `PoseEstimator.update()` currently passes the
full frame to `subpixel_refiner.refine_marker_corners()` for marker 4. That
function converts the full frame to grayscale before sampling the four marker
edges. Consequently, the full-corner and sentinel paths both pay the full-frame
conversion cost; sentinel only reduces detector ROI work.

The proposed optimization is to refine marker 4 inside a padded ROI:

`full frame -> marker-4 ROI crop -> grayscale crop -> sample edges -> map corners back`

The crop must include enough margin for the edge-search radius and preserve
border behavior. Cropping exactly to the marker can change refinement results.
Refined corners must be translated back to full-frame coordinates before the
homography is applied.

This could reduce full-frame grayscale conversion and memory traffic, especially
at 4K, but it requires a code change and validation. Validate corner and pose
results against the current full-frame path across resolutions and edge cases,
and benchmark the full pipeline before enabling it.
