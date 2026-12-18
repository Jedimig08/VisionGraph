"""Untimed functional detection checks over local video fixtures.

For every clip in the video folder and every eligible advertised resolution, run
all three detection modes and report whether calibration, marker ``4`` tracking,
pose validity, and the mode-specific ROI invariants held.  No timing values are
asserted; use ``benchmark.py --video`` for performance numbers.
"""

from __future__ import annotations

import argparse
import sys

import argv_config
import marker_tracking
import pipeline
import sources
import video_fixtures

MODES = (
    ("previous", ()),
    ("previous-with-ROI", ("--roi-detection", "--previous-with-roi")),
    ("geometric", ("--roi-detection", "--geometric-detection")),
)
DEFAULT_MODES = tuple(name for name, _ in MODES)
DEFAULT_MIN_COVERAGE = 0.8


class DetectionTestError(RuntimeError):
    """A fixture or argument problem that prevents running a test."""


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
        help="limit replay to these target resolutions, e.g. 640x480 960x720",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=DEFAULT_MODES,
        default=list(DEFAULT_MODES),
        help="detection modes to run (default all three)",
    )
    parser.add_argument(
        "--fit",
        choices=video_fixtures.FIT_MODES,
        default="crop",
        help="how to adapt a clip to the target resolution (default crop)",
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
    original_find = marker_tracking.find_marker_squares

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

    marker_tracking.find_marker_squares = counted_find
    pipe.detector._detect_aruco = counted_aruco
    return counts, original_find, original_aruco


def _restore_live(pipe, original_find, original_aruco):
    marker_tracking.find_marker_squares = original_find
    pipe.detector._detect_aruco = original_aruco


def run_case(video, target, mode, marker_area, fit="crop", max_frames=None, min_coverage=0.8):
    marker_width, marker_height = marker_area
    source = sources.VideoFileSource(video)
    wrapped = None
    try:
        wrapped = sources.DownscaleSource(source, target, fit=fit)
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
        last_calibrated = False
        last_confirmed = False
        modes_seen = set()
        bootstrap_done = True

        if pipe.roi_detection:
            bootstrap_done = False
            while True:
                frame = wrapped.read()
                if frame is None:
                    break
                bootstrap_frames += 1
                step = pipe.bootstrap_step(frame, now=wrapped.time)
                if step.result.calibrated and getattr(pipe, "bootstrap_ready", True):
                    pipe.finish_bootstrap()
                    bootstrap_done = True
                    break
                if max_frames is not None and bootstrap_frames >= max_frames:
                    break
            if not bootstrap_done:
                reasons.append("calibration not reached during bootstrap")
            else:
                priors = pipe.priors or {}
                missing_priors = {0, 1, 2, 3, 4} - set(priors)
                if missing_priors:
                    reasons.append(
                        "bootstrap priors missing marker ids "
                        + ",".join(str(i) for i in sorted(missing_priors))
                    )

        counts, original_find, original_aruco = _instrument_live(pipe, target)
        try:
            while bootstrap_done:
                frame = wrapped.read()
                if frame is None:
                    break
                if max_frames is not None and live_frames >= max_frames:
                    break
                live_frames += 1
                step = pipe.step(frame, now=wrapped.time)
                result = step.result
                estimate = step.estimate
                last_calibrated = bool(result.calibrated)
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
        finally:
            _restore_live(pipe, original_find, original_aruco)

        if live_frames == 0:
            reasons.append("no live frames were processed")
        if calibrated_frames == 0:
            reasons.append("calibration never became active during live frames")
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
        }
    finally:
        if wrapped is not None:
            wrapped.close()
        else:
            source.close()


def run_all(args):
    videos = video_fixtures.find_videos(args.video_dir)
    marker_area_override = (
        _parse_marker_area(args.marker_area) if args.marker_area else None
    )
    res_filter = _parse_res_filter(args.res)
    rows = []
    any_failure = False
    for video in videos:
        metadata = video_fixtures.load_metadata(video)
        marker_area = marker_area_override or video_fixtures.metadata_marker_area(
            metadata
        )
        probe = video_fixtures.probe_video(video)
        targets = video_fixtures.target_resolutions(
            metadata, max_size=probe["resolution"]
        )
        if res_filter is not None:
            targets = [target for target in targets if target in res_filter]
        if not targets:
            raise video_fixtures.VideoFixtureError(
                f"{video.name}: no eligible resolutions to test "
                f"(need width >= {video_fixtures.MIN_WIDTH} and height >= "
                f"{video_fixtures.MIN_HEIGHT})"
            )
        camera_id = metadata.get("camera_id", "?")
        print(
            f"Video {video.name}: camera {camera_id}, "
            f"{video_fixtures.format_resolution(probe['resolution'])} @ "
            f"{probe['fps']:g} fps, marker area "
            f"{marker_area[0]:g}x{marker_area[1]:g} mm, "
            f"{len(targets)} target resolution(s)"
        )
        for target in targets:
            for mode in args.modes:
                row = run_case(
                    video,
                    target,
                    mode,
                    marker_area,
                    fit=args.fit,
                    max_frames=args.max_frames,
                    min_coverage=args.min_coverage,
                )
                row["video"] = video.name
                row["camera_id"] = str(camera_id)
                rows.append(row)
                status = "PASS" if row["passed"] else "FAIL"
                print(
                    f"  {status} {row['target']:>9s} {mode:<17s} "
                    f"live={row['live_frames']} "
                    f"calibrated={row['calibrated_ratio']:.0%} "
                    f"marker4={row['marker4_ratio']:.0%} "
                    f"pose={row['valid_ratio']:.0%}"
                )
                for reason in row["reasons"]:
                    print(f"       - {reason}")
                if not row["passed"]:
                    any_failure = True
    passed = sum(1 for row in rows if row["passed"])
    failed = len(rows) - passed
    print(f"{passed} passed, {failed} failed")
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
