# Future plan: pre-downscaled variant files for the detection test

> **Status 2027-01-01: superseded / historical.** Live truth: `docs/TRANSPORT_FINDINGS.md`, `docs/SHARED_BUILDER_PLAN.md`, `docs/OVERVIEW.md`. Kept for history; do not plan from this file.


Status: implemented 2026-12-24 (written earlier the same day).

## Problem

`video_detection_test.py` replays each recorded clip at every eligible
resolution and detection mode. Today every replay wraps the clip in
`DownscaleSource` (`sources.py`), which resizes every frame in memory on
every run. The same clip/resolution pair is therefore decoded and resized
again for each mode and each test run, even though the result is identical
every time. That resize work is pure overhead: it is not what the test is
measuring, and it makes the test slower than detection alone requires.

Note the test already runs faster than realtime: the 8-second measurement
window is video time, frames are processed as fast as the host can decode
and detect, and per-frame timestamps come from the recording itself
(`CAP_PROP_POS_MSEC`, since commit `2c18b05`), so variable-frame-rate clips
keep their real frame spacing.

## Goal

Create downscaled files once, then replay those files directly. Per case
the test should only pay decode + detection, and every detection mode
should see byte-identical frames.

## Plan

1. **Cached variant files.** For each clip + target resolution + fit
   (`crop`/`stretch`), generate
   `videos/.downscaled/<clip>_<WxH>_<fit>.mp4` once. Reuse it on later
   runs; regenerate only when the source clip is newer than the variant.
   A target equal to the recorded resolution needs no variant: replay the
   original clip. `videos/` is already gitignored, so variants never land
   in git.
2. **Preserve real timestamps.** An encoded variant has a constant frame
   rate, which would lose the variable-fps timing of the original
   recording. Generation therefore also writes
   `<variant>.timestamps.json` with each frame's real presentation time
   (seconds), and `VideoFileSource` uses that sidecar when present,
   falling back to `CAP_PROP_POS_MSEC` and then `frames_read / fps`.
   Time must never go backwards, and looping continues the clock across
   the wrap.
3. **Detection test replays files directly.** `video_detection_test.py`
   opens the variant file instead of wrapping the clip in
   `DownscaleSource`. No per-frame resizing in the test loop.
4. **Keep `DownscaleSource` for live paths.** The benchmark and live
   stream have no file to pre-create, so runtime resizing stays there.
   Only file replay changes.
5. **Tests.** Variant creation and cache reuse (second call does not
   regenerate), native-resolution passthrough (no variant created),
   timestamps sidecar round-trip, and variable-fps spacing preserved
   through a variant.

## Trade-offs

- **Disk:** extra files under `videos/.downscaled/`, one per
  clip/resolution/fit combination actually tested.
- **Re-encoding:** making a variant means decode -> resize -> encode
  again. That second compression adds artefacts (softer edges,
  blockiness) versus resizing raw frames in memory, so detection results
  at a given resolution may shift slightly compared with today. Arguably
  it is more realistic: a real camera sending that lower resolution would
  also be compressing it. A lossless variant would avoid the artefacts
  but at much larger file sizes; decide if that ever matters.
- **First-run cost:** the first run per clip/resolution pays generation;
  every run after is faster. Generation should print what it is creating
  so the first run does not look like a hang.

## Open questions

- Generate variants automatically on first use (as planned above), or via
  an explicit command the user runs beforehand?
- Should the benchmark's file-replay cases use variants too, or stay on
  runtime resizing so it keeps measuring resize cost?
- Codec/quality for variants: implemented as lossless H.264 (`libx264`, CRF 0,
  `yuv444p`) via PyAV. `mp4v` via OpenCV was tried first but its artefacts
  dropped marginal corner markers and broke calibration.
