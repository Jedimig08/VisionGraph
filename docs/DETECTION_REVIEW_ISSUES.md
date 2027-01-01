# Detection review issues

> **Status 2027-01-01: superseded / historical.** Live truth: `docs/TRANSPORT_FINDINGS.md`, `docs/SHARED_BUILDER_PLAN.md`, `docs/OVERVIEW.md`. Kept for history; do not plan from this file.


Review of commit `eac848e` ("adapt detection to resolution, cache
downscaled variants, and optimize ROI"), 2026-12-25. These are open
concerns to check, not confirmed bugs. The commit itself is a step in the
right direction: cached downscaled variants with a timestamps sidecar,
resolution-adaptive detection parameters scaled from a 960px base, an ROI
montage that runs ArUco once over stitched marker crops, a calibration
deadline, expanded tests, and updated plan/README.

## 1. Lossless variants may eat the speed win

Variants are encoded as lossless H.264 (`libx264`, CRF 0, `yuv444p`)
because `mp4v` artefacts dropped marginal corner markers. Lossless files
are huge and slower to decode than a normal MP4, so the resize cost that
was removed may be partly replaced by decode cost and disk usage.

Check: variant file sizes, and the average detection fps printed at the
end of `video_detection_test.py` before vs after this commit. If decode
cost is significant, try a high-quality but not lossless setting (for
example CRF 10-14, `yuv444p`) and confirm marginal markers still
calibrate.

## 2. Variant cache can reuse a half-written file

`ensure_downscaled_variant` trusts a variant when the file exists, a
timestamps sidecar loads, and the variant is newer than the source. If
creation crashes or is interrupted midway, a partial variant file can be
newer than the source; combined with a sidecar left from an earlier run,
the incomplete file would be reused as if it were valid.

Fix: encode to a temporary file in the same directory and rename it over
the variant only after encoding and the timestamps sidecar both succeed.

## 3. Two ArUco parameter jumps need justification

- `adaptiveThreshWinSizeMax` jumps from 41 to about 164 as soon as the
  detection scale passes 1.0. That is a cliff, not a ramp, so frames just
  above 960px get very different thresholding from frames just below.
- `errorCorrectionRate` rose from 0.5 to 1.0, accepting markers with the
  maximum number of bit errors. That can recover marginal markers, but it
  also raises the risk of false marker IDs.

Both may be right for the current footage, but each should be tied to a
failing case that needs it, and ideally covered by a test or a comment
explaining why.

## 4. ROI montage seams and duplicate IDs

The previous-ROI path stitches marker crops side by side into one montage
and runs ArUco once. Two risks:

- Markers near a slot boundary could form false contours across the seam
  between neighbouring slots (or against the black padding).
- When the same marker ID is detected more than once in the montage, the
  first candidate is taken, not the one closest to the prior position.

Probably rare, but this is where a strange intermittent bug would hide.
Preferring the candidate nearest the prior, and rejecting candidates that
cross a slot boundary, would close both.

## 5. Calibration cap is frame-based, not time-based

A case that cannot calibrate stops after 120 frames or 15s of video time,
whichever comes first. At 60fps, 120 frames is only about 2 seconds, so
the 15s limit rarely matters and a slow-but-possible calibration at high
frame rates could be cut off early.

Consider making the deadline primarily time-based (for example 15s of
video time, with a much higher frame cap as a safety net), or scaling the
frame cap by the clip's fps.

## Open question

What did the detection test print after this commit: average detection
fps before vs after, and does every case still pass?

## Resolutions (2026-12-25)

1. **Variant size/decode:** switched from CRF 0 to CRF 10–12 (`VARIANT_CRF =
   "12"`, `yuv444p`). Verified 12/12 cases at 640x480–1280x720 calibrate
   with CRF 10 and 12; CRF 12 variants are ~3–5x smaller and decode at
   least as fast as CRF 0.
2. **Atomic cache writes:** `ensure_downscaled_variant` encodes to a hidden
   temporary MP4 + timestamps sidecar in the same directory and replaces the
   final files with `os.replace` only after both succeed; temporary files are
   cleaned up on any failure. Test: `test_interrupted_variant_creation_leaves_no_partial_cache`.
3. **ArUco parameters:** `adaptiveThreshWinSizeMax` is now a smooth ramp
   (`41·scale²`) with `10·scale^1.5` step, verified on 4K frames.
   `errorCorrectionRate = 1.0` is documented in `configure_aruco_params` as
   required for the noisy corner marker 2; test:
   `test_aruco_params_scale_smoothly_without_a_cliff`.
4. **Montage seams/duplicates:** candidates crossing a slot boundary are
   rejected, and when a marker ID appears more than once the candidate
   closest to the prior position wins. Test:
   `test_previous_with_roi_prefers_nearest_candidate_and_rejects_seam_crossers`.
5. **Calibration deadline:** primarily 15s of video time with an fps-scaled
   30s-worth-of-frames safety cap (`max(120, 30·fps)`), so high-fps clips
   are no longer cut off at ~2s.

**Open question answer:** 48/48 cases pass after the fixes (100% marker 4
and valid pose). A later optimization shares one float32 grayscale conversion
per frame and caches the marker warp masks, raising geometric to 10.9 fps
average (faster than prev-ROI at all 16 resolutions). In a single-process
run on cached variants geometric averages 50.8 fps (prev 6.9, prev-with-ROI
19.0), exceeding the camera's 27.19 fps up to 4000x1800. The 3-worker matrix
averages (1.5 prev / 4.2 prev-with-ROI / 10.9 geometric, overall 3.1 fps) are
depressed by CPU oversubscription — OpenCV uses 4 threads per worker.

## New review issues (2026-12-26)

Review of the changes after the resolutions above: shared grayscale and
cached warp masks (`672d81c`), updated fps documentation (`8b14894`),
rotating sentinel corner (`7361199`), and the planned marker-4 padded-ROI
refinement (`6b5e6d5`). Worst first.

### 1. Sentinel check is too forgiving

One calibration corner is checked every 15 frames, so a full cycle is 60
frames. The movement threshold is 2% of the frame diagonal — roughly 88
pixels at 4K. The board can move a lot, or rotate around the sentinel
corner, while pose keeps using stale calibration. At low frame rates the
full cycle also takes seconds of wall-clock time.

Fix idea: smaller threshold (scaled to marker size, not frame diagonal),
shorter rotation, and a full check when any checked corner is missing or
moves at all beyond noise.

### 2. Variant cache can go stale

The cache key is filename + resolution + fit + modification time. It does
not include CRF/codec/resize version, so changing `VARIANT_CRF` does not
regenerate existing variants. Two source clips with the same stem but
different extensions also collide on the same variant path. A source
replaced with an older modification time is treated as unchanged.

Fix idea: include codec settings and a cache-format version in the variant
filename or a metadata sidecar, and hash or size-check the source.

### 3. Parallel variant creation can race

Temporary files have fixed names (`.<variant>.tmp.mp4`). Multiple workers
creating the same variant at once can delete or overwrite each other's
temporary files.

Fix idea: unique temporary names per process, or a lock file per variant.

### 4. Two-file cache replace is not atomic as a pair

The variant video and timestamps sidecar are replaced one after the other.
A crash between them leaves a mismatched pair that the mtime check may
accept.

Fix idea: write both to a fresh directory and swap, or validate that the
timestamps count matches the video frame count before trusting the cache.

### 5. ArUco settings are tuned to the recorded footage

`errorCorrectionRate = 1.0` helps noisy marker 2 but increases false-ID
risk elsewhere. The adaptive-threshold window at 4K is about 713 px
(`41 * scale^2`), verified on the current clips, not generally.

Fix idea: keep the settings, but document the false-ID risk and test on
different footage/lighting before relying on them live.

### 6. Benchmarks may overstate live performance

Cached CRF-12 replay is not live camera/network input, and 48/48 passing
is one scene/clip family. Geometric at 50.8 fps single-process is real
for that test, but not yet proof for live use. The 3-worker numbers are
depressed by CPU oversubscription (OpenCV threads per worker), so
single-process numbers are the ones to trust.

### 7. Complexity is growing

`marker_tracking.py` is about 62k characters with several modes and
optimisation layers. Each optimisation (montage, shared grayscale,
sentinel, planned padded-ROI refinement) needs its own validation, or
bugs hide between modes.

### Suggested fix order

1. Sentinel threshold/cycle.
2. Variant cache key and temp-name races.
3. Live-input benchmark before trusting replay fps.

## Geometric-mode downside (2026-12-26)

Geometric detection is the fastest live mode and passes the current replay
matrix, but it should not be treated as the only detection method in the
system.

Geometric detection finds dark quadrilateral candidates and assigns marker
IDs by position/prior. It does not decode an ArUco ID, so by itself it does
not prove that the carriage square is really marker `4`, or that a corner
square is the corner it was assigned to. A false square, changed lighting,
occlusion, board movement, or a similar-looking object inside an ROI can
produce a fast but wrong pose.

Keep the current split:

- ArUco bootstrap/recovery confirms identity, especially marker `4`.
- Geometric ROI detection does the fast live tracking.
- Sentinel/full-corner checks watch for board movement and stale calibration.
- Previous and previous-with-ROI remain useful as test baselines, debugging
  comparisons, and fallback modes.

Do not delete the other modes until geometric mode has survived different
lighting, occlusion, board movement, false-square scenes, and live
camera/network input — not only cached replay. Before autonomous motor
movement, identity confirmation and recovery matter more than raw fps: a
fast wrong pose is worse than a slower correct one.
