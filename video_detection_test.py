"""Functional detection checks over local video fixtures.

For every clip in the video folder and every eligible advertised resolution, run
all three detection modes for a 5 second video-time window after calibration
and report whether calibration, marker ``4`` tracking, pose validity, and the
mode-specific ROI invariants held.  Progress redraws live in a terminal and is
flushed periodically when piped.  No timing values are asserted; use
``benchmark.py --video`` for performance numbers.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass

import argv_config
import sources
import video_fixtures
from vision import pipeline

MODES = (
    ("previous", ()),
    ("previous-with-ROI", ("--roi-detection", "--previous-with-roi")),
    ("geometric", ("--roi-detection", "--geometric-detection")),
)
DEFAULT_MODES = tuple(name for name, _ in MODES)
DEFAULT_MIN_COVERAGE = 0.8
MEASURE_VIDEO_SECONDS = 5.0
CALIBRATION_ESTIMATE_SECONDS = 60.0
MAX_CALIBRATION_VIDEO_SECONDS = 15.0
MAX_CALIBRATION_FRAME_SECONDS = 30.0


class DetectionTestError(RuntimeError):
    """A fixture or argument problem that prevents running a test."""


@dataclass
class CaseProgress:
    """Live progress snapshot for the currently running detection case."""

    phase: str = "calibrating"
    elapsed_video: float = 0.0
    bootstrap_frames: int = 0
    live_frames: int = 0
    started_wall: float = 0.0


class DetectionUI:
    """Benchmark-style live progress for detection test cases."""

    def __init__(
        self,
        stream=None,
        measure_seconds=MEASURE_VIDEO_SECONDS,
        clock=time.monotonic,
        tty_interval=0.5,
        plain_interval=5.0,
    ):
        self.stream = stream if stream is not None else sys.stdout
        try:
            self.tty = bool(self.stream.isatty())
        except (AttributeError, ValueError):
            self.tty = False
        self.measure_seconds = float(measure_seconds)
        self.clock = clock
        self.tty_interval = float(tty_interval)
        self.plain_interval = float(plain_interval)
        self.total = 0
        self.start_time = None
        self.current = None
        self.last_render = 0.0
        self.block_active = False
        self.block_lines = 0

    def _write(self, text):
        self.stream.write(text)
        try:
            self.stream.flush()
        except (AttributeError, ValueError):
            pass

    def _interval(self):
        return self.tty_interval if self.tty else self.plain_interval

    def announce(self, total):
        self.total = total
        self.start_time = self.clock()
        self._write("VisionGraph Realtime Video Detection\n")
        self._write(
            f"collected {total} cases, measuring "
            f"{self.measure_seconds:g}s after calibration\n"
        )

    def begin_case(self, index, total, case):
        self.total = total
        self.current = (index, case)
        self.last_render = 0.0
        self.render(None, force=True)

    def tick(self, state):
        self.render(state, force=False)

    def render(self, state, force=False):
        if self.current is None:
            return
        now = self.clock()
        if not force and now - self.last_render < self._interval():
            return
        self.last_render = now
        index, case = self.current
        if self.tty:
            lines = [
                self._progress_line(index, state, now),
                self._stage_line(index, case, state),
            ]
            self._render_live(lines)
        else:
            self._write(self._stage_line(index, case, state) + "\n")

    def finish_case(self, index, total, row):
        if self.tty:
            self._clear_live()
        self.current = None
        self.last_render = 0.0
        self._write(self._result_line(index, total, row) + "\n")
        for reason in row.get("reasons", ()):
            self._write(f"       - {reason}\n")

    def summary(self, rows):
        passed = sum(1 for row in rows if row.get("passed"))
        failed = len(rows) - passed
        elapsed = (
            self.clock() - self.start_time if self.start_time is not None else 0.0
        )
        self._write(
            "=" * 16
            + f" {passed} passed, {failed} failed in {_format_summary(elapsed)} "
            + "=" * 16
            + "\n"
        )
        total_frames = sum(row.get("live_frames", 0) for row in rows)
        total_wall = sum(row.get("wall_seconds", 0.0) for row in rows)
        if total_wall > 0:
            average_fps = total_frames / total_wall
            self._write(f"Average detection: {average_fps:.1f} fps\n")

    def _progress_line(self, index, state, now):
        completed = index - 1
        fraction = self._case_fraction(state, now)
        overall = (completed + fraction) / self.total if self.total else 0.0
        percent = int(overall * 100)
        filled = int(round(overall * 10))
        bar = "\u2588" * filled + "\u2591" * (10 - filled)
        elapsed = now - self.start_time if self.start_time is not None else 0.0
        eta = elapsed / overall - elapsed if overall > 0 else 0.0
        return (
            f"[{bar}] {percent:3d}% {index}/{self.total} "
            f"elapsed {_format_clock(elapsed)} ETA {_format_clock(eta)}"
        )

    def _stage_line(self, index, case, state):
        prefix = f"[{index}/{self.total}] {case['mode']} {case['target']}:"
        if state is not None and state.phase == "measuring":
            return (
                f"{prefix} measuring "
                f"{state.elapsed_video:04.1f}/{self.measure_seconds:.1f}s"
            )
        if state is not None and state.phase == "bootstrap":
            return f"{prefix} bootstrap ({state.bootstrap_frames} frames)..."
        return f"{prefix} calibrating..."

    def _result_line(self, index, total, row):
        status = "PASS" if row.get("passed") else "FAIL"
        return (
            f"{status} [{index}/{total}] {row['mode']} {row['target']} "
            f"live={row['live_frames']} "
            f"calibrated={row['calibrated_ratio']:.0%} "
            f"marker4={row['marker4_ratio']:.0%} "
            f"pose={row['valid_ratio']:.0%} "
            f"measured={row.get('measured_video_seconds', 0.0):.1f}s"
        )

    def _case_fraction(self, state, now):
        if state is not None and state.phase == "measuring":
            if self.measure_seconds <= 0:
                return 0.0
            return min(
                1.0,
                max(0.0, state.elapsed_video / self.measure_seconds),
            )
        if state is not None and state.started_wall and CALIBRATION_ESTIMATE_SECONDS > 0:
            return min(
                0.95,
                max(0.0, (now - state.started_wall) / CALIBRATION_ESTIMATE_SECONDS),
            )
        return 0.0

    def _render_live(self, lines):
        if self.block_active:
            self._write(f"\x1b[{self.block_lines}A")
        for line in lines:
            self._write("\x1b[2K" + line + "\n")
        self.block_lines = len(lines)
        self.block_active = True

    def _clear_live(self):
        if not self.block_active:
            return
        self._write(f"\x1b[{self.block_lines}A")
        for _ in range(self.block_lines):
            self._write("\x1b[2K\n")
        self._write(f"\x1b[{self.block_lines}A")
        self.block_active = False
        self.block_lines = 0


def _format_clock(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _format_summary(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60}m{seconds % 60:02d}s"


def _validate_measure_seconds(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError) as exc:
        raise DetectionTestError(
            f"--measure-video-seconds: {value!r} is not a number"
        ) from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise DetectionTestError(
            "--measure-video-seconds must be a positive finite number"
        )
    return seconds


def _positive_seconds(value):
    try:
        return _validate_measure_seconds(value)
    except DetectionTestError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Run untimed detection checks over local VisionGraph video fixtures"
        )
    )
    parser.add_argument(
        "--video-dir",
        help="folder containing recorded clips and sidecars",
    )
    parser.add_argument(
        "--marker-area",
        help=(
            "marker area as WxH in millimetres, e.g. 600x400 "
            "(default: the marker area saved in each clip's sidecar)"
        ),
    )
    parser.add_argument(
        "--res",
        nargs="+",
        help=(
            "limit replay to these target resolutions, e.g. 640x480 960x720; "
            "when combined with --all-cached, filter cached targets"
        ),
    )
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument(
        "--all-cached",
        action="store_true",
        help=(
            "run the native clip and valid cached variants matching --fit; "
            "do not create or repair variants (default when --res is omitted)"
        ),
    )
    target_group.add_argument(
        "--all-resolutions",
        action="store_true",
        help=(
            "run every eligible advertised resolution, creating cached "
            "variants when needed; use this for full resolution coverage"
        ),
    )
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=DEFAULT_MODES + ("all",),
        dest="modes",
        required=True,
        help="detection mode(s) to run; 'all' selects all three",
    )
    parser.add_argument(
        "--fit",
        choices=video_fixtures.FIT_MODES,
        default="pad",
        help="how to adapt a clip to the target resolution (default pad)",
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=DEFAULT_MIN_COVERAGE,
        help=(
            "minimum fraction of calibrated live frames that must detect marker 4 "
            f"and have a valid pose (default {DEFAULT_MIN_COVERAGE:g})"
        ),
    )
    parser.add_argument(
        "--measure-video-seconds",
        type=_positive_seconds,
        default=MEASURE_VIDEO_SECONDS,
        help=(
            "video seconds to check after calibration in each case "
            f"(default {MEASURE_VIDEO_SECONDS:g})"
        ),
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="optional cap on live frames per case (debugging only)",
    )
    return parser


def _parse_marker_area(value):
    try:
        return argv_config.parse_marker_area(value)
    except (TypeError, ValueError) as exc:
        raise DetectionTestError(f"--marker-area: {exc}") from exc


def _parse_res_filter(values):
    if not values:
        return None
    parsed = []
    for value in values:
        try:
            parsed.append(video_fixtures.parse_resolution(value))
        except (TypeError, ValueError) as exc:
            raise DetectionTestError(f"--res {value}: {exc}") from exc
    return set(parsed)


def _resolve_modes(values):
    if values is None:
        return DEFAULT_MODES
    if isinstance(values, str):
        values = [values]
    values = tuple(values)
    if "all" in values:
        if len(values) != 1:
            raise DetectionTestError("--mode all cannot be combined with other modes")
        return DEFAULT_MODES
    unknown = set(values) - set(DEFAULT_MODES)
    if unknown:
        raise DetectionTestError(
            "unknown detection mode(s): " + ", ".join(sorted(unknown))
        )
    return values


def _mode_kwargs(mode):
    if mode == "previous-with-ROI":
        return {
            "roi_detection": True,
            "previous_with_roi": True,
            "geometric_detection": False,
        }
    if mode == "geometric":
        return {
            "roi_detection": True,
            "previous_with_roi": False,
            "geometric_detection": True,
        }
    return {
        "roi_detection": False,
        "previous_with_roi": False,
        "geometric_detection": False,
    }


def _instrument_live(pipe, target):
    counts = {"full_scan": 0, "aruco": 0, "aruco_full": 0}
    target_width, target_height = int(target[0]), int(target[1])
    original_find = pipeline.find_marker_squares

    def counted_find(*args, **kwargs):
        counts["full_scan"] += 1
        return original_find(*args, **kwargs)

    original_aruco = pipe.detector._detect_aruco

    def counted_aruco(frame, *args, **kwargs):
        counts["aruco"] += 1
        shape = getattr(frame, "shape", None)
        if (
            shape is not None
            and len(shape) >= 2
            and int(shape[0]) == target_height
            and int(shape[1]) == target_width
        ):
            counts["aruco_full"] += 1
        return original_aruco(frame, *args, **kwargs)

    pipeline.find_marker_squares = counted_find
    pipe.detector._detect_aruco = counted_aruco
    return counts, original_find, original_aruco


def _restore_live(pipe, original_find, original_aruco):
    pipeline.find_marker_squares = original_find
    pipe.detector._detect_aruco = original_aruco


def run_case(
    video,
    target,
    mode,
    marker_area,
    fit="pad",
    max_frames=None,
    min_coverage=0.8,
    measure_seconds=MEASURE_VIDEO_SECONDS,
    on_progress=None,
    replay=None,
):
    measure_seconds = _validate_measure_seconds(measure_seconds)
    marker_width, marker_height = marker_area
    if replay is None:
        replay = video_fixtures.ensure_downscaled_variant(
            video, target, fit=fit
        )
    wrapped = sources.VideoFileSource(replay)
    source_fps = float(getattr(wrapped, "fps", 0.0) or 30.0)
    calibration_frame_cap = max(
        120, int(round(MAX_CALIBRATION_FRAME_SECONDS * source_fps))
    )
    try:
        pipe = pipeline.VisionPipeline(
            marker_width,
            marker_height,
            marker_size_ratio=1.8,
            **_mode_kwargs(mode),
        )
        reasons = []
        bootstrap_frames = 0
        live_frames = 0
        calibrated_frames = 0
        confirmed_frames = 0
        marker4_calibrated = 0
        valid_calibrated = 0
        last_confirmed = False
        modes_seen = set()
        bootstrap_done = True
        measure_start_video = None
        measured_video_seconds = 0.0
        stop_reason = None
        progress = CaseProgress(started_wall=time.monotonic())

        def report(phase, **updates):
            progress.phase = phase
            for name, value in updates.items():
                setattr(progress, name, value)
            if on_progress is not None:
                on_progress(progress)

        bootstrap_start_video = None
        bootstrap_stopped_early = False
        if pipe.roi_detection:
            bootstrap_done = False
            while True:
                frame = wrapped.read()
                if frame is None:
                    break
                if bootstrap_start_video is None:
                    bootstrap_start_video = float(wrapped.time)
                bootstrap_frames += 1
                report("bootstrap", bootstrap_frames=bootstrap_frames)
                step = pipe.bootstrap_step(frame, now=wrapped.time)
                if step.result.calibrated and getattr(pipe, "bootstrap_ready", True):
                    pipe.finish_bootstrap()
                    measure_start_video = float(wrapped.time)
                    bootstrap_done = True
                    break
                if max_frames is not None and bootstrap_frames >= max_frames:
                    break
                if (
                    bootstrap_frames >= calibration_frame_cap
                    or float(wrapped.time) - bootstrap_start_video
                    >= MAX_CALIBRATION_VIDEO_SECONDS
                ):
                    bootstrap_stopped_early = True
                    break
            if not bootstrap_done:
                detail = ""
                if bootstrap_stopped_early:
                    detail = (
                        f" (stopped after {bootstrap_frames} frames / "
                        f"{float(wrapped.time) - bootstrap_start_video:.1f}s)"
                    )
                reasons.append("calibration not reached during bootstrap" + detail)
            else:
                priors = pipe.priors or {}
                missing_priors = {0, 1, 2, 3, 4} - set(priors)
                if missing_priors:
                    reasons.append(
                        "bootstrap priors missing marker ids "
                        + ",".join(str(i) for i in sorted(missing_priors))
                    )

        counts, original_find, original_aruco = _instrument_live(pipe, target)
        # Wall-clock time for the live loop only (bootstrap/calibration
        # excluded): detection fps = live frames / wall seconds.  This
        # includes decode and detection of the cached variant at this
        # resolution and mode, with no per-frame resizing.
        live_started_wall = time.perf_counter()
        live_start_video = None
        calibration_stopped_early = False
        try:
            while bootstrap_done:
                if (
                    measure_start_video is not None
                    and float(wrapped.time) - measure_start_video >= measure_seconds
                ):
                    stop_reason = "measured"
                    break
                if max_frames is not None and live_frames >= max_frames:
                    stop_reason = "max frames"
                    break
                frame = wrapped.read()
                if frame is None:
                    stop_reason = "video ended"
                    break
                live_frames += 1
                if live_start_video is None:
                    live_start_video = float(wrapped.time)
                step = pipe.step(frame, now=wrapped.time)
                result = step.result
                estimate = step.estimate
                last_confirmed = bool(result.calibration_confirmed)
                roi_debug = pipe.roi_debug or {}
                modes_seen.add(roi_debug.get("mode"))
                if result.calibrated:
                    calibrated_frames += 1
                    if 4 in result.live:
                        marker4_calibrated += 1
                    if estimate.valid:
                        valid_calibrated += 1
                if result.calibration_confirmed:
                    confirmed_frames += 1
                if result.calibrated and measure_start_video is None:
                    measure_start_video = float(wrapped.time)
                if measure_start_video is not None:
                    measured_video_seconds = max(
                        0.0, float(wrapped.time) - measure_start_video
                    )
                    report(
                        "measuring",
                        elapsed_video=measured_video_seconds,
                        live_frames=live_frames,
                        bootstrap_frames=bootstrap_frames,
                    )
                else:
                    report(
                        "calibrating",
                        elapsed_video=0.0,
                        live_frames=live_frames,
                        bootstrap_frames=bootstrap_frames,
                    )
                if measure_start_video is None and (
                    live_frames >= calibration_frame_cap
                    or float(wrapped.time) - live_start_video
                    >= MAX_CALIBRATION_VIDEO_SECONDS
                ):
                    calibration_stopped_early = True
                    stop_reason = "calibration deadline"
                    break
        finally:
            wall_seconds = time.perf_counter() - live_started_wall
            _restore_live(pipe, original_find, original_aruco)

        if bootstrap_done:
            if live_frames == 0:
                reasons.append("no live frames were processed")
            if calibrated_frames == 0:
                detail = ""
                if calibration_stopped_early:
                    detail = (
                        f" (stopped after {live_frames} frames / "
                        f"{float(wrapped.time) - live_start_video:.1f}s)"
                    )
                reasons.append(
                    "calibration never became active during live frames" + detail
                )
            else:
                marker_ratio = marker4_calibrated / float(calibrated_frames)
                valid_ratio = valid_calibrated / float(calibrated_frames)
                if marker_ratio < min_coverage:
                    reasons.append(
                        f"marker 4 detected in {marker_ratio:.1%} of calibrated "
                        f"frames (need {min_coverage:.0%})"
                    )
                if valid_ratio < min_coverage:
                    reasons.append(
                        f"valid pose in {valid_ratio:.1%} of calibrated frames "
                        f"(need {min_coverage:.0%})"
                    )

        if (
            measure_start_video is not None
            and measured_video_seconds < measure_seconds
        ):
            if stop_reason == "video ended":
                reasons.append(
                    f"video ended after {measured_video_seconds:.1f}s of the "
                    f"{measure_seconds:g}s measurement window"
                )
            elif stop_reason == "max frames":
                reasons.append(
                    f"measurement window stopped at {measured_video_seconds:.1f}/"
                    f"{measure_seconds:g}s by --max-frames"
                )

        if calibrated_frames and not last_confirmed:
            reasons.append("calibration was not confirmed by the end of the clip")

        if mode == "previous":
            if counts["aruco_full"] <= 0:
                reasons.append("previous mode did not use live full-frame ArUco")
        elif mode == "previous-with-ROI":
            if "previous-roi" not in modes_seen:
                reasons.append("previous-with-ROI did not report previous-roi mode")
            if counts["full_scan"] != 0:
                reasons.append(
                    f"full-frame scan happened {counts['full_scan']} time(s) "
                    "after bootstrap"
                )
            if counts["aruco_full"] != 0:
                reasons.append(
                    f"full-frame ArUco happened {counts['aruco_full']} time(s) "
                    "after bootstrap"
                )
        else:
            if "geometric-roi" not in modes_seen:
                reasons.append("geometric mode did not report geometric-roi mode")
            if counts["full_scan"] != 0:
                reasons.append(
                    f"full-frame scan happened {counts['full_scan']} time(s) "
                    "after bootstrap"
                )
            if counts["aruco"] != 0:
                reasons.append(
                    f"ArUco was called {counts['aruco']} time(s) during live "
                    "geometric tracking"
                )

        calibrated_ratio = (
            calibrated_frames / float(live_frames)
            if live_frames
            else 0.0
        )
        marker_ratio = (
            marker4_calibrated / float(calibrated_frames)
            if calibrated_frames
            else 0.0
        )
        valid_ratio = (
            valid_calibrated / float(calibrated_frames)
            if calibrated_frames
            else 0.0
        )
        return {
            "passed": not reasons,
            "reasons": reasons,
            "mode": mode,
            "target": video_fixtures.format_resolution(target),
            "bootstrap_frames": bootstrap_frames,
            "live_frames": live_frames,
            "calibrated_frames": calibrated_frames,
            "calibrated_ratio": calibrated_ratio,
            "confirmed_frames": confirmed_frames,
            "marker4_ratio": marker_ratio,
            "valid_ratio": valid_ratio,
            "aruco_calls": counts["aruco"],
            "aruco_full_calls": counts["aruco_full"],
            "full_scan_calls": counts["full_scan"],
            "modes_seen": sorted(mode for mode in modes_seen if mode),
            "measure_video_seconds": measure_seconds,
            "measured_video_seconds": measured_video_seconds,
            "wall_seconds": wall_seconds,
            "detection_fps": (
                live_frames / wall_seconds if wall_seconds > 0 else 0.0
            ),
            "realtime_factor": (
                measured_video_seconds / wall_seconds
                if wall_seconds > 0
                else 0.0
            ),
            "stop_reason": stop_reason,
        }
    finally:
        wrapped.close()


def run_all(args):
    res_values = getattr(args, "res", None)
    all_resolutions = getattr(args, "all_resolutions", False)
    all_cached = (
        getattr(args, "all_cached", False)
        or (res_values is None and not all_resolutions)
    )
    if all_cached and all_resolutions:
        raise DetectionTestError(
            "--all-cached and --all-resolutions cannot be combined"
        )

    modes = _resolve_modes(getattr(args, "modes", None))
    fit = getattr(args, "fit", "pad")
    videos = video_fixtures.find_videos(args.video_dir)
    marker_area_override = (
        _parse_marker_area(args.marker_area) if args.marker_area else None
    )
    res_filter = _parse_res_filter(res_values)
    measure_seconds = _validate_measure_seconds(
        getattr(args, "measure_video_seconds", MEASURE_VIDEO_SECONDS)
    )
    video_headers = []
    if all_cached:
        video_headers.append(
            "Coverage: cached variants only (native clip plus existing "
            "downscaled variants); advertised resolutions without a cached "
            "variant are not tested. Use --all-resolutions for full coverage."
        )
    cases = []
    for video in videos:
        metadata = video_fixtures.load_metadata(video)
        marker_area = marker_area_override or video_fixtures.metadata_marker_area(
            metadata
        )
        probe = video_fixtures.probe_video(video)
        if all_cached:
            # Include the native clip even when it is below the normal --res
            # eligibility floor. Cached variants must match --fit.
            targets = [(probe["resolution"], video, fit)]
            variants = video_fixtures.cached_variants(video)
            if not variants and res_filter is None:
                video_headers.append(
                    f"Warning: {video.name} has no cached variants, so only "
                    "the native resolution will be tested."
                )
            for variant in variants:
                if variant.fit == fit:
                    targets.append((variant.target_size, variant.path, variant.fit))
            if res_filter is not None:
                targets = [
                    target
                    for target in targets
                    if target[0] in res_filter
                ]
        else:
            targets = video_fixtures.target_resolutions(
                metadata, max_size=probe["resolution"]
            )
            if res_filter is not None:
                targets = [target for target in targets if target in res_filter]
            targets = [(target, None, fit) for target in targets]
        if not targets:
            raise video_fixtures.VideoFixtureError(
                f"{video.name}: no eligible resolutions to test "
                f"(need width >= {video_fixtures.MIN_WIDTH} and height >= "
                f"{video_fixtures.MIN_HEIGHT})"
            )
        camera_id = metadata.get("camera_id", "?")
        video_headers.append(
            f"Video {video.name}: camera {camera_id}, "
            f"{video_fixtures.format_resolution(probe['resolution'])} @ "
            f"{probe['fps']:g} fps, marker area "
            f"{marker_area[0]:g}x{marker_area[1]:g} mm, "
            f"{len(targets)} target resolution(s)"
        )
        for target, replay, case_fit in targets:
            for mode in modes:
                cases.append(
                    {
                        "video": video,
                        "camera_id": str(camera_id),
                        "marker_area": marker_area,
                        "target_size": target,
                        "target": video_fixtures.format_resolution(target),
                        "mode": mode,
                        "fit": case_fit,
                        "replay": replay,
                    }
                )

    for header in video_headers:
        print(header)
    ui = DetectionUI(measure_seconds=measure_seconds)
    ui.announce(len(cases))
    rows = []
    any_failure = False
    for index, case in enumerate(cases, 1):
        ui.begin_case(index, len(cases), case)
        run_kwargs = {
            "fit": case["fit"],
            "max_frames": args.max_frames,
            "min_coverage": args.min_coverage,
            "measure_seconds": measure_seconds,
            "on_progress": ui.tick,
        }
        if case["replay"] is not None:
            run_kwargs["replay"] = case["replay"]
        row = run_case(
            case["video"],
            case["target_size"],
            case["mode"],
            case["marker_area"],
            **run_kwargs,
        )
        row["video"] = case["video"].name
        row["camera_id"] = case["camera_id"]
        rows.append(row)
        ui.finish_case(index, len(cases), row)
        if not row["passed"]:
            any_failure = True
    ui.summary(rows)
    return 1 if any_failure else 0


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0.0 <= args.min_coverage <= 1.0:
        parser.error("--min-coverage must be between 0 and 1")
    try:
        return run_all(args)
    except (video_fixtures.VideoFixtureError, DetectionTestError) as exc:
        print(f"Video detection test failed to start: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - user-facing CLI error
        print(f"Video detection test failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
