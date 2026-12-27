"""Functional detection checks over local video fixtures.

For every clip in the video folder and every eligible advertised resolution, run
all three detection modes for a 5 second video-time window after calibration
and report whether calibration, marker ``4`` tracking, pose validity, and the
mode-specific ROI invariants held.  Progress redraws live in a terminal and is
flushed periodically when piped.  No timing values are asserted; use
``benchmark.py --video`` for performance numbers.

This command is the correctness gate.  Case discovery, progress mechanics,
instrumentation patching, and the direct replay loop live in the shared
``evaluation`` package; defaults, coverage policy, verdicts, and exit codes
stay here.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import argv_config
import sources
import video_fixtures
from evaluation import cases as eval_cases
from evaluation.cases import (
    DEFAULT_MODES,
    MODES,
    CaseDiscoveryError,
    VideoCase,
    discover_video_cases,
)
from evaluation.observations import CaseProgress
from evaluation.progress import LiveProgress, format_clock, format_summary
from evaluation.video_runner import run_video_case
from vision import pipeline

DEFAULT_MIN_COVERAGE = 0.8
MEASURE_VIDEO_SECONDS = 5.0
CALIBRATION_ESTIMATE_SECONDS = 60.0
MAX_CALIBRATION_VIDEO_SECONDS = 15.0
MAX_CALIBRATION_FRAME_SECONDS = 30.0

__all__ = [
    "MODES",
    "DEFAULT_MODES",
    "CaseProgress",
    "DetectionTestError",
    "DetectionUI",
    "build_parser",
    "main",
    "run_all",
    "run_case",
]


class DetectionTestError(RuntimeError):
    """A fixture or argument problem that prevents running a test."""


def _case_field(case, name):
    if isinstance(case, dict):
        return case[name]
    return getattr(case, name)


class DetectionUI(LiveProgress):
    """Benchmark-style live progress for detection test cases."""

    def __init__(
        self,
        stream=None,
        measure_seconds=MEASURE_VIDEO_SECONDS,
        clock=time.monotonic,
        tty_interval=0.5,
        plain_interval=5.0,
    ):
        super().__init__(
            stream=stream,
            clock=clock,
            tty_interval=tty_interval,
            plain_interval=plain_interval,
        )
        self.measure_seconds = float(measure_seconds)

    def announce(self, total):
        self.total = total
        self.start_time = self.clock()
        self._write("VisionGraph Realtime Video Detection\n")
        self._write(
            f"collected {total} cases, measuring "
            f"{self.measure_seconds:g}s after calibration\n"
        )

    def begin_case(self, index, total, case):
        self._begin(index, total, case)

    def finish_case(self, index, total, row):
        self._finish(index, total, row)
        for reason in row.get("reasons", ()):
            self._write(f"       - {reason}\n")

    def summary(self, rows):
        passed = sum(1 for row in rows if row.get("passed"))
        failed = len(rows) - passed
        self._write(self._summary_line(passed, failed))
        total_frames = sum(row.get("live_frames", 0) for row in rows)
        total_wall = sum(row.get("wall_seconds", 0.0) for row in rows)
        if total_wall > 0:
            average_fps = total_frames / total_wall
            self._write(f"Average detection: {average_fps:.1f} fps\n")

    def _stage_line(self, index, case, state, now=None):
        prefix = (
            f"[{index}/{self.total}] {_case_field(case, 'mode')} "
            f"{_case_field(case, 'target')}:"
        )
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

    def _fraction(self, state, now):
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


_format_clock = format_clock
_format_summary = format_summary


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
    try:
        return eval_cases.resolve_modes(values)
    except ValueError as exc:
        raise DetectionTestError(str(exc)) from exc


def _mode_kwargs(mode):
    return eval_cases.mode_kwargs(mode)


def _verdict_reasons(observation, mode, min_coverage, measure_seconds):
    reasons = []
    if not observation.bootstrap_done:
        reasons.append(
            "calibration not reached during bootstrap"
            + (observation.calibration_detail or "")
        )
    elif observation.bootstrap_priors_missing:
        reasons.append(
            "bootstrap priors missing marker ids "
            + ",".join(str(i) for i in observation.bootstrap_priors_missing)
        )

    if observation.bootstrap_done:
        if observation.live_frames == 0:
            reasons.append("no live frames were processed")
        if observation.calibrated_frames == 0:
            reasons.append(
                "calibration never became active during live frames"
                + (observation.calibration_stop_detail or "")
            )
        else:
            marker_ratio = observation.marker4_frames / float(
                observation.calibrated_frames
            )
            valid_ratio = observation.valid_pose_frames / float(
                observation.calibrated_frames
            )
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
        observation.extra.get("measure_started")
        and observation.measured_video_seconds < measure_seconds
    ):
        if observation.stop_reason == "video ended":
            reasons.append(
                f"video ended after {observation.measured_video_seconds:.1f}s of the "
                f"{measure_seconds:g}s measurement window"
            )
        elif observation.stop_reason == "max frames":
            reasons.append(
                f"measurement window stopped at "
                f"{observation.measured_video_seconds:.1f}/"
                f"{measure_seconds:g}s by --max-frames"
            )

    if observation.calibrated_frames and not observation.last_confirmed:
        reasons.append("calibration was not confirmed by the end of the clip")

    if mode == "previous":
        if observation.aruco_full_calls <= 0:
            reasons.append("previous mode did not use live full-frame ArUco")
    elif mode == "previous-with-ROI":
        if "previous-roi" not in observation.modes_seen:
            reasons.append("previous-with-ROI did not report previous-roi mode")
        if observation.full_scan_calls != 0:
            reasons.append(
                f"full-frame scan happened {observation.full_scan_calls} time(s) "
                "after bootstrap"
            )
        if observation.aruco_full_calls != 0:
            reasons.append(
                f"full-frame ArUco happened {observation.aruco_full_calls} time(s) "
                "after bootstrap"
            )
    else:
        if "geometric-roi" not in observation.modes_seen:
            reasons.append("geometric mode did not report geometric-roi mode")
        if observation.full_scan_calls != 0:
            reasons.append(
                f"full-frame scan happened {observation.full_scan_calls} time(s) "
                "after bootstrap"
            )
        if observation.aruco_calls != 0:
            reasons.append(
                f"ArUco was called {observation.aruco_calls} time(s) during live "
                "geometric tracking"
            )
    return reasons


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
    case = VideoCase(
        video=Path(video),
        camera_id="",
        marker_area=tuple(marker_area),
        target_size=tuple(target),
        mode=mode,
        fit=fit,
        replay=Path(replay) if replay is not None else None,
        source_resolution=tuple(target),
        video_fps=0.0,
    )
    observation = run_video_case(
        case,
        measure_seconds=measure_seconds,
        max_frames=max_frames,
        on_progress=on_progress,
        max_calibration_video_seconds=MAX_CALIBRATION_VIDEO_SECONDS,
        max_calibration_frame_seconds=MAX_CALIBRATION_FRAME_SECONDS,
    )
    reasons = _verdict_reasons(observation, mode, min_coverage, measure_seconds)
    calibrated_ratio = (
        observation.calibrated_frames / float(observation.live_frames)
        if observation.live_frames
        else 0.0
    )
    marker_ratio = (
        observation.marker4_frames / float(observation.calibrated_frames)
        if observation.calibrated_frames
        else 0.0
    )
    valid_ratio = (
        observation.valid_pose_frames / float(observation.calibrated_frames)
        if observation.calibrated_frames
        else 0.0
    )
    wall_seconds = observation.wall_seconds
    return {
        "passed": not reasons,
        "reasons": reasons,
        "mode": mode,
        "target": video_fixtures.format_resolution(target),
        "bootstrap_frames": observation.bootstrap_frames,
        "live_frames": observation.live_frames,
        "calibrated_frames": observation.calibrated_frames,
        "calibrated_ratio": calibrated_ratio,
        "confirmed_frames": observation.confirmed_frames,
        "marker4_ratio": marker_ratio,
        "valid_ratio": valid_ratio,
        "aruco_calls": observation.aruco_calls,
        "aruco_full_calls": observation.aruco_full_calls,
        "full_scan_calls": observation.full_scan_calls,
        "modes_seen": sorted(observation.modes_seen),
        "measure_video_seconds": measure_seconds,
        "measured_video_seconds": observation.measured_video_seconds,
        "wall_seconds": wall_seconds,
        "detection_fps": (
            observation.live_frames / wall_seconds if wall_seconds > 0 else 0.0
        ),
        "realtime_factor": (
            observation.measured_video_seconds / wall_seconds
            if wall_seconds > 0
            else 0.0
        ),
        "stop_reason": observation.stop_reason,
    }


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
    try:
        discovery = discover_video_cases(
            videos,
            policy=(
                eval_cases.POLICY_CACHED
                if all_cached
                else eval_cases.POLICY_ADVERTISED
            ),
            modes=modes,
            fit=fit,
            marker_area_override=marker_area_override,
            res_filter=res_filter,
        )
    except CaseDiscoveryError as exc:
        raise video_fixtures.VideoFixtureError(str(exc)) from exc

    for message in discovery.messages:
        print(message)
    cases = discovery.cases
    ui = DetectionUI(measure_seconds=measure_seconds)
    ui.announce(len(cases))
    rows = []
    any_failure = False
    for index, case in enumerate(cases, 1):
        ui.begin_case(index, len(cases), case)
        run_kwargs = {
            "fit": case.fit,
            "max_frames": args.max_frames,
            "min_coverage": args.min_coverage,
            "measure_seconds": measure_seconds,
            "on_progress": ui.tick,
        }
        if case.replay is not None:
            run_kwargs["replay"] = case.replay
        row = run_case(
            case.video,
            case.target_size,
            case.mode,
            case.marker_area,
            **run_kwargs,
        )
        row["video"] = case.video.name
        row["camera_id"] = case.camera_id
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
