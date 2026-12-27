"""Direct recorded-video replay, returning raw observations.

This runner replays cached variant files (creating them only when the case
has no concrete replay path and the caller chose an advertised policy).  It
never resizes per frame.  Benchmark video timing goes through the real
``visiongraph.main()`` path instead and must not be swapped for this
runner: cached replay and per-frame resize are different workloads.
"""

from __future__ import annotations

import time

import sources
import video_fixtures
from vision import pipeline

from evaluation.cases import mode_kwargs
from evaluation.observations import CaseProgress, VideoObservation
from evaluation.patching import ScopedPatches

MAX_CALIBRATION_VIDEO_SECONDS = 15.0
MAX_CALIBRATION_FRAME_SECONDS = 30.0


def _instrumentation(pipe, target, counts):
    target_width, target_height = int(target[0]), int(target[1])

    def make_counted_find(original):
        def counted_find(*args, **kwargs):
            counts["full_scan"] += 1
            return original(*args, **kwargs)

        return counted_find

    def make_counted_aruco(original):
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
            return original(frame, *args, **kwargs)

        return counted_aruco

    patches = ScopedPatches()
    patches.add(pipeline, "find_marker_squares", make_counted_find)
    patches.add(pipe.detector, "_detect_aruco", make_counted_aruco)
    return patches


def run_video_case(
    case,
    *,
    measure_seconds,
    max_frames=None,
    on_progress=None,
    max_calibration_video_seconds=MAX_CALIBRATION_VIDEO_SECONDS,
    max_calibration_frame_seconds=MAX_CALIBRATION_FRAME_SECONDS,
):
    """Replay one case directly and return a :class:`VideoObservation`."""
    marker_width, marker_height = case.marker_area
    replay = case.replay
    replay_kind = "cached"
    if replay is None:
        replay = video_fixtures.ensure_downscaled_variant(
            case.video, case.target_size, fit=case.fit
        )
        replay_kind = "native" if replay == case.video else "created-variant"
    elif replay == case.video:
        replay_kind = "native"
    wrapped = sources.VideoFileSource(replay)
    source_fps = float(getattr(wrapped, "fps", 0.0) or 30.0)
    calibration_frame_cap = max(
        120, int(round(max_calibration_frame_seconds * source_fps))
    )
    observation = VideoObservation(replay_kind=replay_kind)
    try:
        pipe = pipeline.VisionPipeline(
            marker_width,
            marker_height,
            marker_size_ratio=1.8,
            **mode_kwargs(case.mode),
        )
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
                    >= max_calibration_video_seconds
                ):
                    bootstrap_stopped_early = True
                    break
            if not bootstrap_done:
                if bootstrap_stopped_early:
                    observation.calibration_detail = (
                        f" (stopped after {bootstrap_frames} frames / "
                        f"{float(wrapped.time) - bootstrap_start_video:.1f}s)"
                    )
            else:
                priors = pipe.priors or {}
                observation.bootstrap_priors_missing = tuple(
                    sorted({0, 1, 2, 3, 4} - set(priors))
                )

        counts = {"full_scan": 0, "aruco": 0, "aruco_full": 0}
        # Wall-clock time for the live loop only (bootstrap/calibration
        # excluded): detection fps = live frames / wall seconds.  This
        # includes decode and detection of the cached variant at this
        # resolution and mode, with no per-frame resizing.
        live_started_wall = time.perf_counter()
        live_start_video = None
        calibration_stopped_early = False
        try:
            with _instrumentation(pipe, case.target_size, counts):
                while bootstrap_done:
                    if (
                        measure_start_video is not None
                        and float(wrapped.time) - measure_start_video
                        >= measure_seconds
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
                        >= max_calibration_video_seconds
                    ):
                        calibration_stopped_early = True
                        stop_reason = "calibration deadline"
                        break
        finally:
            wall_seconds = time.perf_counter() - live_started_wall

        if calibration_stopped_early and live_start_video is not None:
            observation.calibration_stop_detail = (
                f" (stopped after {live_frames} frames / "
                f"{float(wrapped.time) - live_start_video:.1f}s)"
            )
        observation.bootstrap_frames = bootstrap_frames
        observation.live_frames = live_frames
        observation.calibrated_frames = calibrated_frames
        observation.confirmed_frames = confirmed_frames
        observation.marker4_frames = marker4_calibrated
        observation.valid_pose_frames = valid_calibrated
        observation.modes_seen = frozenset(m for m in modes_seen if m)
        observation.full_scan_calls = counts["full_scan"]
        observation.aruco_calls = counts["aruco"]
        observation.aruco_full_calls = counts["aruco_full"]
        observation.measured_video_seconds = measured_video_seconds
        observation.wall_seconds = wall_seconds
        observation.stop_reason = stop_reason
        observation.bootstrap_done = bootstrap_done
        observation.calibration_stopped_early = calibration_stopped_early
        observation.last_confirmed = last_confirmed
        observation.extra["measure_started"] = measure_start_video is not None
        return observation
    finally:
        wrapped.close()
