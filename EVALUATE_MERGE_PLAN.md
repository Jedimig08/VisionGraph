# Merge check + bench into one pass — plan

Status: executed 2026-12-27. Existing code pushed to GitHub as 292624b;
merge implemented in local commits (verdict extraction, correctness facts
in benchmark, merged both pass), then fully merged at Miguel's direction:
check deleted, --all-resolutions moved to benchmark, remote_run detection
now runs evaluate.py both. Pending Miguel's review before push.

## Why now

`check` (video_detection_test.py) and `bench` (benchmark.py) used to differ
in input: check replayed cached downscaled variants, bench decoded the
native clip and resized every frame. Since bench video mode now also
replays cached variants by default (`--native` keeps the old workload),
both tools replay the same files frame by frame, faster than real time.
The remaining differences are only the measurement window (5s vs 10s of
video) and what they report (correctness verdict vs timings/CSV).
`evaluate.py both` therefore replays every case twice.

## Goal

One pass per case that collects correctness **and** timing from the same
frames, so `evaluate.py both --mode geometric` does half the replay work.

## Design

- Keep `check` and `bench` commands working unchanged for single-purpose
  runs. Bench **live camera** mode and `--native` stay bench-only; check
  has no live equivalent and native is a different workload.
- `evaluate.py both` becomes a single merged pass instead of two
  sequential tool runs:
  - Replay each cached case once through the real `visiongraph.main()`
    path (bench's execution path, so timings stay honest).
  - During that pass, also record the correctness facts check uses:
    calibrated frames, marker-4 frames, valid-pose frames, live frames.
  - Apply check's verdict rules (coverage threshold, failure reasons)
    to those facts; print one line per case with PASS/FAIL plus the
    timing summary (step ms, p95, fps).
  - Exit non-zero if any case fails correctness.
  - Still write the benchmark CSV rows.
- Window: use one measurement window for the merged pass. Bench's 10s
  window contains check's 5s; correctness over the longer window is the
  stricter test. Keep `--measure-video-seconds` adjustable.
- Shared verdict logic must live in one place (evaluation package) so
  check and the merged pass cannot drift apart.

## Steps

1. Push existing local commits to GitHub first (done before executing).
2. Extract check's verdict rules into `evaluation/verdict.py`; make
   video_detection_test.py use it (behaviour unchanged, tests green).
3. Teach benchmark's instrumentation to record correctness facts per run
   (calibrated / marker4 / pose / live frames) alongside timings, and
   include them in the CSV row.
4. Add merged mode to evaluate.py `both`: single pass via benchmark with
   verdicts applied; arguments keep working (`--mode`, `--res`, `--fit`,
   `--video-dir`, `--marker-area`, `--` bench extras).
5. Tests: verdict extraction, correctness facts in bench rows, merged
   both exit codes (pass, correctness fail, bench fail).
6. Verify on zetoserver: full unit suite, then
   `evaluate.py both --mode geometric` — expect 16/16 PASS with timing
   lines in roughly the bench-only time (~1m25s), not check+bench.
7. Update README (both = one merged pass) and this plan's status.
   Commits stay local until Miguel says push, same as before.

## Risks

- Instrumentation overhead could distort timings: correctness recording
  is a few counter increments per frame on data already computed; verify
  bench fps does not regress versus the pre-merge run (219.4 fps at
  640x480 geometric on zetoserver).
- Verdict drift if rules are copied instead of shared — step 2 exists
  to prevent that.
- Live/`--native` bench paths must not gain verdict requirements they
  cannot satisfy; verdicts apply to the merged cached pass.
