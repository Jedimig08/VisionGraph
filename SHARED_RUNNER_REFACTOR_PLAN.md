# Shared Runner Refactor Plan

Status: implemented locally 2026-12-27 (phases 0-6), awaiting Miguel's
review and push. Written 2026-12-27 against `433b646`.

Implementation notes: `evaluation/` now owns mode specs, case discovery
(explicit cached/advertised/benchmark-video policies), progress mechanics,
scoped patching, and direct replay observations. Detection verdicts stay in
`video_detection_test.py`; benchmark timing, live mode, mode rotation, and
CSV stay in `benchmark.py`, which still runs the real `visiongraph.main()`
path so resize timing is unchanged. No `evaluate.py`, no shims.

## Goal

Remove duplication between `video_detection_test.py` and `benchmark.py`
without merging them into one large tool and without changing what either
command means.

The two entry points stay separate:

- `video_detection_test.py` remains the correctness gate. It answers:
  does detection work?
- `benchmark.py` remains the performance tool. It answers:
  how fast is it, live or over recorded clips?

They should share case discovery, mode definitions, progress rendering, and
eventually the recorded-video replay observations. They should not share
defaults or verdicts.

## Current overlap

Both tools currently duplicate:

- detection mode names and their pipeline/CLI flags;
- clip discovery, sidecar metadata, marker-area handling, and camera filters;
- eligible-resolution selection;
- case/run matrix construction;
- progress UI, clock formatting, live terminal redraw, and summaries;
- calibration/measurement phase handling;
- monkey-patch instrumentation and restoration.

Current sizes at the plan baseline:

- `benchmark.py`: about 1,174 lines;
- `video_detection_test.py`: about 855 lines;
- their test files: about 1,897 lines combined.

## Important differences to preserve

Do not flatten these differences during the refactor:

| Area | Detection test | Benchmark |
| --- | --- | --- |
| Purpose | correctness pass/fail | timing and CSV |
| Default fit | `pad` | `pad` |
| Default video window | 5 video seconds | 10 video seconds |
| Default targets | native plus cached variants | eligible advertised resolutions |
| Cached variants | replay existing files; `--all-resolutions` may create them | video mode currently goes through `visiongraph.main()` and may resize during replay |
| Execution path | direct `VisionPipeline` | real `visiongraph.main()` entry point |
| Calibration deadline | 15 video seconds, fps-scaled frame cap | configurable timeout, default 60 seconds |
| Output | reasons, coverage ratios, average detection fps, exit code | incremental CSV, timing percentiles, failure reason |
| Live camera | no | yes |
| Mode order | requested order | rotated by resolution to reduce ordering bias |

In particular, benchmark video timing includes the real application path and
resize behaviour. Detection replay uses cached variant files and does not
resize per frame. A shared runner must not silently turn one measurement into
the other.

## Proposed structure

```text
evaluation/
  __init__.py
  cases.py        # mode specs, VideoCase, discovery and target policies
  progress.py     # shared terminal progress rendering
  observations.py # raw per-case observation dataclasses
  video_runner.py # direct recorded-video replay, used first by detection
  patching.py     # scoped instrumentation context manager
```

Keep these as thin command adapters:

```text
video_detection_test.py
benchmark.py
remote_run.py
```

Do not create a new `evaluate.py` in the first refactor. A single command with
`check` and `bench` subcommands can be considered only after behaviour parity
is proven; the existing commands should remain available either way.

## Shared data model

Introduce one immutable case description for recorded video:

```python
@dataclass(frozen=True)
class VideoCase:
    video: Path
    camera_id: str
    marker_area: tuple[float, float]
    target_size: tuple[int, int]
    mode: str
    fit: str
    replay: Path | None
    source_resolution: tuple[int, int]
    video_fps: float
```

`replay=None` means the execution adapter is responsible for creating or
selecting the replay source. A concrete `replay` path means replay that exact
file and do not create or repair cache entries.

Mode definitions should live in `evaluation/cases.py` and provide both:

- direct pipeline keyword arguments for the detection runner;
- CLI flags for `visiongraph.main()` in benchmark mode.

That prevents the mode names and flags drifting apart again.

## Target-selection policies

Case discovery should take an explicit policy instead of encoding defaults in
the shared code:

- `cached`: native clip plus valid cached variants matching the requested
  fit, optionally filtered by resolution;
- `advertised`: every eligible advertised resolution, optionally filtered;
- `benchmark-video`: advertised resolutions with benchmark ordering and
  camera filtering.

The adapters choose the policy and defaults. Shared code must not decide that
cached coverage and full advertised coverage are equivalent.

Discovery returns both cases and human-readable coverage notes/warnings so
the detection command can keep printing reduced-coverage warnings exactly
where users see them.

## Phase 0: characterise before moving code

Before extracting anything:

1. Record current `--help` output for both commands.
2. Record representative case matrices for:
   - detection default cached mode;
   - detection `--all-resolutions`;
   - detection `--res ...`;
   - benchmark `--video`;
   - benchmark live matrix construction.
3. Record representative detection rows and benchmark CSV rows using fakes.
4. Run the relevant test files on a machine with real OpenCV.
5. Note the current baseline failures separately; do not fix unrelated
   failures inside the refactor.

Acceptance: the refactor can prove which outputs changed intentionally and
which did not change at all.

## Phase 1: extract modes and case discovery

Move only pure or near-pure logic first:

- mode specs and mode resolution;
- marker-area parsing helpers that are genuinely shared;
- clip metadata/probe handling;
- target-policy selection;
- `VideoCase` construction;
- benchmark mode-order rotation as an explicit ordering option.

Keep `benchmark.RunSpec` and detection case dictionaries at the adapter edge
initially, converting from `VideoCase`. This avoids a big-bang rewrite of both
tools and their tests.

Add `tests/test_evaluation_cases.py` for:

- cached versus advertised coverage;
- fit filtering;
- resolution filtering;
- camera filtering;
- marker-area override versus sidecar;
- mode ordering and rotation;
- empty/invalid target errors;
- coverage warning text.

Acceptance: both commands build the same matrices as Phase 0 for the same
inputs, including ordering.

## Phase 2: extract progress rendering

Move the duplicated terminal mechanics into `evaluation/progress.py`:

- TTY detection;
- redraw interval;
- live block clear/redraw;
- clock and summary formatting;
- elapsed/ETA progress line.

Keep tool-specific stage and result lines in the adapters. Detection progress
is driven by bootstrap/measuring video time; benchmark progress is driven by
calibration/measurement wall or video time. Shared rendering must accept a
small progress snapshot rather than forcing both tools into one state machine.

Acceptance: piped output remains stable enough for logs, TTY output still
redraws in place, and summaries keep their current fields.

## Phase 3: scoped instrumentation

Replace ad-hoc patch/restore pairs with one context manager in
`evaluation/patching.py`.

Requirements:

- every patch is restored on success, failure, and exception;
- nested or repeated installation is either rejected clearly or reference
  counted correctly;
- patch targets are the current `vision.*` implementation modules;
- tests patch the shared runner's imported names, not dead compatibility
  paths;
- instrumentation can be disabled for timing-sensitive paths.

Detection needs counters for full-frame scans and ArUco calls. Benchmark
needs timing wrappers around pipeline, detector, tracker, pose, sink, source
reads, and resize. Those observers can share patching mechanics without
sharing measurement semantics.

Acceptance: a failing case cannot leak wrappers into the next case or into
unrelated tests.

## Phase 4: direct video replay observations

Extract detection's direct replay loop into
`evaluation/video_runner.py`, returning raw observations rather than a
pass/fail verdict:

```python
@dataclass
class VideoObservation:
    bootstrap_frames: int
    live_frames: int
    calibrated_frames: int
    confirmed_frames: int
    marker4_frames: int
    valid_pose_frames: int
    modes_seen: frozenset[str]
    full_scan_calls: int
    aruco_calls: int
    aruco_full_calls: int
    measured_video_seconds: float
    wall_seconds: float
    stop_reason: str | None
    calibration_detail: str | None
```

The runner owns:

- opening and closing the replay source;
- bootstrap and live loops;
- calibration deadline handling supplied by the caller;
- progress callbacks;
- invariant counters;
- raw timing.

`video_detection_test.py` owns:

- CLI defaults;
- coverage policy choice;
- converting observations into reasons;
- coverage thresholds;
- summary and exit code.

Acceptance: detection rows, reasons, average fps, and exit codes match the
characterised baseline for fake and recorded fixtures.

## Phase 5: benchmark adapter parity

Only after Phases 1-4 are stable, adapt benchmark video mode to consume
`VideoCase` while preserving its current execution path:

- still call `visiongraph.main()` in-process;
- still write CSV incrementally;
- still rotate mode order;
- still record resize timing when resize happens;
- still support live CommandHub runs unchanged.

Do not switch benchmark video replay to the direct detection runner in the
same change. That would change what is being timed. If a direct-runner
benchmark is wanted later, add it as an explicitly named mode and compare it
against the application-path benchmark on the same clips.

Acceptance: benchmark CSV schema and representative rows are unchanged apart
from timing noise; live matrix construction is unchanged.

## Phase 6: shrink the adapters

After parity:

- delete duplicated helpers from both entry points;
- keep argument parsing, defaults, output formatting, and verdict/CSV logic in
  the adapters;
- update README command descriptions only where structure changed;
- update `remote_run.py` only if command forwarding changes;
- migrate tests in small batches, one test file at a time, running the full
  relevant suite after each batch.

Do not repeat the earlier big-bang test migration. A test import or patch
target change is not proven by compilation alone.

## Risks

- **Coverage drift:** cached-only detection can look like full coverage.
  Keep explicit policies and warnings.
- **Timing contamination:** correctness counters and progress callbacks can
  change benchmark numbers. Keep observers optional and measure overhead.
- **Patch-target drift:** wrappers must patch the objects actually called.
  Add tests that fail if instrumentation observes zero calls unexpectedly.
- **Ordering bias:** benchmark mode rotation is deliberate; detection order is
  user-facing. Preserve both.
- **Calibration semantics:** bootstrap-ready, calibration-active, and
  calibration-confirmed are different states. Do not collapse them.
- **Resize semantics:** cached replay, native replay, and per-frame resize are
  different workloads. Label them in observations and CSV provenance.
- **Failure isolation:** one bad clip or case should not corrupt later cases,
  leak patches, or lose already-written CSV rows.

## Definition of done

- Both existing commands keep their names, defaults, and meanings.
- Shared code owns modes, case discovery, progress mechanics, patching, and
  direct video observations.
- Detection verdict logic stays in `video_detection_test.py`.
- Benchmark timing, live mode, and CSV logic stay in `benchmark.py`.
- No compatibility shims are reintroduced.
- Relevant tests pass with real OpenCV, and at least one recorded-clip run
  confirms detection coverage and benchmark CSV output on real fixtures.
- README explains the split in one short paragraph: shared evaluation engine,
  separate correctness and performance commands.
