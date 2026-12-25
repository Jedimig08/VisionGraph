# Detection review issues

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
