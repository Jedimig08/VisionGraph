"""Shared correctness verdict rules for recorded-video evaluation.

Both the detection test (check) and the merged evaluate pass apply these
rules to a VideoObservation, so the two cannot drift apart.
"""

from __future__ import annotations


def verdict_reasons(observation, mode, min_coverage, measure_seconds):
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
        and measure_seconds != float("inf")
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


