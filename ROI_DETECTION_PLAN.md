# ROI Detection Plan — string-tolerant, decode-free detection at 1440×1080

Status: agreed, implementation starting with M1. Companion to `SESSION_CONTEXT.md`.
Supersedes all earlier drafts of this file.

Origin: corner markers `0,1` fail to *decode* with ArUco at native `1440x1080`
when a cord (polargraph string) crosses the marker. Full-frame detection is also
~90 ms at 1440 vs ~33 ms at 960, and `MjpegSource` never drops stale frames, so
latency grows unbounded when processing is slower than delivery.

Fix: locate the markers by their **black border geometry** instead of decoding
bits. In steady state, run detection only in small ROIs. Nothing is re-printed,
no decoder parameters are tuned, and the homography / mm / angle maths stay
exactly as they are.

---

## 1. Milestones

`M1`–`M4` are planning labels, not code concepts. Each is a self-contained,
testable chunk, feature-flagged so it can be reverted independently.

| Label | Delivers |
|---|---|
| **M1** | Geometric detector (`locate_square_in_box` + helpers), full-frame geometric bootstrap at 1440, calibration. **Start here.** |
| **M2** | Carriage border-only: locate the carriage by its border, order its 4 corners by image position, keep measuring the real tilt. |
| **M3** | Cheap corner anchor patches replace corner detection after lock (the "track the corner to see if its position changed" request). |
| **M4** | Threaded I/O / stale-frame dropping in `MjpegSource`, CLI flags, validation. |

---

## 2. Vocabulary (for reference)

- `MjpegSource` — input: reads JPEGs from CommandHub's MJPEG stream
  (`sources.py:17-58`).
- `VisionPipeline` — the brain: owns `detector`, `tracker`, `pose`
  (`pipeline.py:52-66`). `step(frame)` runs all three and returns a `Step`
  containing the tracker result, pose estimate, sequence number, timestamp
  (`pipeline.py:68-76`). It knows nothing about cameras or outputs.
- Sink — output destination. `JsonSink` writes the pose state file for the phone
  viewer (`json_sink.py:9-19`); `WindowSink` draws an OpenCV window on the PC;
  an optional debug sink publishes an annotated JPEG. Runtime loop:
  `source.read()` → `pipe.step(frame)` → `sink.handle(step, frame)`
  (`visiongraph.py:175-273`).

---

## 3. Goals / non-goals

Goals
- Recover `0,1,2,3` at 1440 with a cord over a marker.
- Make 1440 detection cheaper than today's 960 full-frame scan.
- Keep `angle_deg` — the carriage can be tilted by a few degrees and the code
  corrects it. Angle is measured from the ordered marker edge
  (`pose_estimator.py:49`), smoothed (`pose_estimator.py:77`), published
  (`snapshot.py:29`, `overlay.py:174`), and used by `angle_error_degrees`
  (`pose_estimator.py:44`).
- Bound latency.
- Leave `_make_calibration` / `_corrected_corners` unchanged.

Non-goals
- Fixing `angle_deg` at 0.
- Replacing marker 4 with an unlabelled square without an ordering rule.
- Calibration persistence (removed earlier; not reintroduced).
- Changing the JSON state schema.

---

## 4. Why geometry survives the cord

ArUco decodes the inner bit grid, so a cord corrupting any cell rejects the
whole marker. The border method only needs the outer black square:

- `_edge_points` (`subpixel_refiner.py:125`) samples perpendicular to each
  expected edge and keeps the gradient peak **closest to the expected edge**
  (`subpixel_refiner.py:160`); a cord offset from the edge loses.
- `_fit_line` (`subpixel_refiner.py:178-214`) rejects outlier samples via
  median/MAD, discarding the few samples where the cord crosses an edge.
- `_intersect` (`subpixel_refiner.py:221`) computes each corner from two fitted
  **lines**. A line is fixed by its visible portion, so a corner hidden under
  the cord is recovered by extrapolating the clean parts of its two edges.

Use the edge-line scan/refit path as the **final** corner source. Raw
`findContours`+`approxPolyDP` can be fooled by a dark cord fused to the border;
contours are only used to *initialize* the rough square.

---

## 5. Confirmed decisions

1. No bit-decode in steady state; ArUco only as a fallback/narrow path.
2. Corner IDs assigned by image position, matching `_make_calibration`'s order
   (`marker_tracking.py:575-598`): `0=TL, 1=TR, 3=BR, 2=BL`.
3. Carriage corners ordered **statelessly** from the 4 points alone:
   `0=min(y+x), 1=min(y−x), 2=max(y+x), 3=max(y−x)`. Previous corners are only
   a seed for where to scan, never a source of identity. Tilt <45° is confirmed;
   camera mirroring is irrelevant. Angle is still measured from edge `0→1` —
   a 5° tilt reports ≈5°.
4. After lock, a small grayscale patch per corner handles movement detection.
5. Everything feature-flagged off by default; `960` full-frame remains fallback.

---

## 6. Bootstrap (agreed)

Bootstrap is a **waiting phase before the main loop** that uses the *new*
geometric detector over the **full frame at 1440** — no ArUco pass, no 960
handoff, no homography scaling. ArUco's old decode failure on `0,1` is avoided
because bootstrap never decodes bits.

```
create source / pipeline / sink
        |
        v
BOOTSTRAP (full-frame geometric detection, 1440)
  frame = source.read()
  find dark quadrilateral contours over the whole frame
  relative heuristics -> 4 corner squares + carriage square
  refine each with locate_square_in_box (contour supplies initial corners)
  assign IDs by position: 0=TL, 1=TR, 3=BR, 2=BL, 4=carriage
  step = pipe.step(frame)          # homography builds exactly as today
  sink.handle(step, frame)         # viewer sees calibration_pending
  repeat until pipe.calibration_confirmed
        |
        v
finish_bootstrap(frame):
  seed corner ROIs from calibration_sources
  seed carriage ROI + ordered corners from tracks[4]
  capture corner anchor patches
  enable ROI / border-only / anchor mode
        |
        v
MAIN LOOP (lightweight): 1 carriage ROI + 4 patch comparisons
```

**Relative size heuristics (agreed):** do not require a known marker pixel
size. Collect all dark quadrilaterals, keep the group whose areas cluster
together — the five markers are similar-sized and static, unlike shadows,
text, board borders. This mirrors `choose_detection_candidates`
(`marker_tracking.py:196-236`). Combine with the position prior (four near the
image corners, one central). Area bounds are derived from the first successful
frame rather than hard-coded.

**Timeout (agreed):** keep looping and publish state every frame so there is no
silent hang; print a status line every ~3 s. After ~15 s with no calibration,
fall back to the known-good **full-frame ArUco at 960** (`source.reopen`,
existing code). After a further ~15 s, exit with a clear error. Reuse
`CALIBRATION_RETRY_SECONDS = 15` (`visiongraph.py:43`). Respect the SIGTERM flag
(`visiongraph.py:166-173`).

Bootstrap-specific new code is only "find candidate squares in the whole frame
+ filter by area cluster/position"; refinement already lives in
`locate_square_in_box`.

---

## 7. Work items

### M1 — geometric detector + bootstrap
- [ ] `subpixel_refiner.locate_square_in_box(gray, box, approx_corners=None,
      config=None)` — crop, initialize from previous corners or
      `_largest_quadrilateral`, edge-scan → `_fit_line` → `_intersect`, return
      corners in **frame** coordinates (add box offset).
- [ ] `_largest_quadrilateral`, `_close_square` (parallelogram closure when one
      edge/corner is hidden), `scaled_config(search_radius_px,
      max_corner_shift_px)` for resolution scaling.
- [ ] `marker_tracking.RoiConfig`, `detect_roi`, cached priors inside
      `ArucoMarkerDetector`; `detect()` gains `priors=None` and a branch — old
      behavior unchanged when the flag is off.
- [ ] Full-frame candidate-square finder with area clustering + position prior.
- [ ] Bootstrap phase in `visiongraph.py` / `pipeline.py` with timeout,
      fallback, state publishing, SIGTERM handling, and `finish_bootstrap`.
- [ ] Tests: synthetic square + cord overlay, hidden corner, ROI offsets,
      reacquire, bootstrap candidate selection.
- [ ] **Gate:** native `1440x1080` frame with the cord over `0,1`.

### M2 — carriage border-only (`--carriage-border-only`)
- [ ] `subpixel_refiner.order_corners_by_position` (stateless, §5.3).
- [ ] Carriage ROI seeded from `tracks[4].corners`; border detection + ordering;
      feed ordered corners into `PoseEstimator` unchanged.
- [ ] Fall back to ArUco only if border fit fails, then velocity coast
      (`pose_estimator.py:285-303`). Never fall back on angle magnitude.
- [ ] Tests: ±5°/±15° tilt → correct labels and correct `angle_deg`; fit
      failure → ArUco fallback.

### M3 — corner anchor monitor
- [ ] At lock store per-corner position + small grayscale patch
      (48×48 @1440, 32×32 @960, zero-mean normalized).
- [ ] `MarkerTracker.update(..., frame=None)` gains `frame`
      (`marker_tracking.py:728`); `pipeline.step` passes it.
- [ ] Compare with `cv2.matchTemplate(..., TM_CCOEFF_NORMED)`; feed booleans
      into existing `movement_samples` (`marker_tracking.py:429`); keep the
      3-of-4 majority and N-frame persistence; invalidate as today
      (`marker_tracking.py:636-648`).
- [ ] With `frame is None`, keep the current detection-based invalidation so
      existing tests still pass (`test_marker_tracking.py:459-475, 548-560`).

### M4 — latency
- [ ] Threaded `MjpegSource` producer (read + `cv2.imdecode`) handing frames to
      the main thread through `queue.Queue(maxsize=1)`, which drops stale
      frames by construction. Keep the synchronous path behind a flag.
- [ ] `--threaded-source` / `--drop-stale`; verify on the phone. OpenCV already
      parallelizes internally (~153% CPU observed), so do **not** add detection
      worker threads — one producer + one main thread only.
- [ ] Tests: newest frame wins, reconnect works, close/join is clean.

---

## 8. Data flow (target)

```
frame 1440x1080
  -> bootstrap: find candidate squares -> locate_square_in_box -> homography
  -> locked: detector.detect(frame, priors)
       corner patch checks + 1 carriage border ROI
       carriage border -> order_corners_by_position -> ordered corners
  -> MarkerTracker.update(corners, ids, ..., frame=frame)   (unchanged)
  -> PoseEstimator.update(result, frame)                    (unchanged)
  -> sink.handle(step, frame)
```

---

## 9. Flags

`--roi-detection`, `--carriage-border-only`, `--threaded-source`,
`--corner-box-px`, `--carriage-box-px`, `--cord-mask` (optional; needs anchor
calibration). All off by default until validated on the phone.

---

## 10. Tests

`./.venv/bin/python -m unittest discover -s tests`
- `tests/test_subpixel_refiner.py` — locate-in-box, cord overlay, hidden corner,
  stateless ordering, resolution scaling.
- `tests/test_marker_tracking.py` — ROI detect, priors, position→ID mapping,
  reacquire, anchor monitor, no-frame fallback.
- `tests/test_sources.py` — threaded producer, stale drop, reconnect.
- Synthetic fixtures only; render squares, overlay thin dark lines at several
  offsets/angles (including over a corner), assert corner recovery.

---

## 11. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Cord hides a calibration corner | edge-line intersection + square closure; contour only initializes |
| Contour fused with dark cord | final corners always from edge-scan/fit/intersect |
| Wrong candidates in full-frame bootstrap | area clustering + four-corner/center position prior |
| Carriage border fit fails | ArUco decode fallback, then ≤0.3 s velocity coast |
| Tilt approaching 45° | confirmed <45°; geometric ordering valid |
| False unlock from cord on a corner | 3-of-4 majority + N-frame persistence |
| Bootstrap hangs | 15 s retry + 960 ArUco fallback + 15 s error exit; SIGTERM respected |
| Phone threading concerns | one producer + one consumer, flag-controlled, phone test before default |

---

## 12. Rollback

Every feature is a flag: `--roi-detection` off restores current full-frame
ArUco; `--threaded-source` off restores synchronous reads. No state schema or
calibration format changes.

---

## 13. Next actions

1. Implement M1 helpers + detector + bootstrap behind flags.
2. Run the 1440 frame with the cord over `0,1` through the gate.
3. Only then enable flags and proceed to M2–M4.
