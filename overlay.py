"""Annotated overlay rendering shared by the window and debug-stream sinks."""

import time

import cv2
import numpy as np

import marker_tracking

PREDICTED_DISPLAY_SECONDS = 0.3

configure_aruco_params = marker_tracking.configure_aruco_params
merge_marker_ids = marker_tracking.merge_marker_ids


def limit_rect_pixels(marker_area, working_area, output_size):
    """Convert the limit area from mm to corrected-view pixels."""
    marker_width, marker_height = float(marker_area[0]), float(marker_area[1])
    output_width, output_height = int(output_size[0]), int(output_size[1])
    xmin, ymin, xmax, ymax = working_area.bounds

    def to_pixels(x_mm, y_mm):
        return (
            int(round(x_mm / marker_width * (output_width - 1))),
            int(round(y_mm / marker_height * (output_height - 1))),
        )

    return to_pixels(xmin, ymin), to_pixels(xmax, ymax)


def draw_tracking_status(
    frame, result, homography=None, marker_area=None, working_area=None
):
    def transform_points(points):
        points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        if homography is not None:
            points = cv2.perspectiveTransform(points, homography)
        return points.reshape(-1, 2)

    tracked_ids = tuple(getattr(result, "tracked_ids", ()))
    visible_live = {
        marker_id: center
        for marker_id, center in result.live.items()
        if not tracked_ids or marker_id in tracked_ids
    }
    if visible_live:
        live_ids = np.asarray(sorted(visible_live), dtype=np.int32).reshape(-1, 1)
        live_corners = [
            transform_points(result.live_corners[marker_id]).reshape(1, -1, 2)
            for marker_id in sorted(visible_live)
        ]
        cv2.aruco.drawDetectedMarkers(frame, live_corners, live_ids)
        for marker_id, center in visible_live.items():
            point = tuple(np.round(transform_points([center])[0]).astype(int))
            cv2.putText(
                frame,
                f"ID {marker_id} live",
                (point[0] + 8, point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

    for marker_id, memory in result.remembered.items():
        if tracked_ids and marker_id not in tracked_ids:
            continue
        center = tuple(np.round(transform_points([memory.center])[0]).astype(int))
        cv2.circle(frame, center, 8, (0, 165, 255), 2)
        age = max(0.0, time.monotonic() - memory.last_seen)
        cv2.putText(
            frame,
            f"ID {marker_id} remembered {age:.1f}s",
            (center[0] + 8, center[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 165, 255),
            2,
        )

    tracks = getattr(result, "tracks", {}) or {}
    predicted = {
        marker_id: track
        for marker_id, track in tracks.items()
        if (not tracked_ids or marker_id in tracked_ids)
        and not getattr(track, "is_live", True)
        and 0.0 <= float(getattr(track, "age", 0.0)) <= PREDICTED_DISPLAY_SECONDS
    }
    for marker_id, track in predicted.items():
        center = tuple(np.round(transform_points([track.center])[0]).astype(int))
        cv2.circle(frame, center, 6, (255, 0, 255), 1)
        cv2.putText(
            frame,
            f"ID {marker_id} predicted {track.age:.1f}s",
            (center[0] + 10, center[1] + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 255),
            2,
        )

    if homography is not None and marker_area is not None:
        output_width, output_height = int(result.output_size[0]), int(result.output_size[1])
        cv2.rectangle(
            frame,
            (0, 0),
            (output_width - 1, output_height - 1),
            (255, 255, 0),
            2,
        )
        if working_area is not None:
            top_left, bottom_right = limit_rect_pixels(
                marker_area, working_area, result.output_size
            )
            cv2.rectangle(frame, top_left, bottom_right, (0, 200, 255), 2)

    lines = [
        "Detected: " + (", ".join(map(str, sorted(result.live))) or "none"),
        "Missing: " + (", ".join(map(str, result.missing)) or "none"),
        "Remembered: " + (", ".join(map(str, sorted(result.remembered))) or "none"),
        "Predicted: "
        + (
            ", ".join(
                f"{marker_id}:{track.age:.1f}s"
                for marker_id, track in sorted(predicted.items())
            )
            or "none"
        ),
        f"Rejected ArUco candidates: {result.rejected_count}",
        "Detection reliability: "
        + " ".join(
            f"{marker_id}:{result.reliability[marker_id] * 100:.0f}%"
            for marker_id in sorted(result.reliability)
        ),
        (
            "Calibration: LOCKED (S save, L load, R recalibrate)"
            if getattr(result, "calibration_confirmed", False)
            else "Calibration: PROVISIONAL - C confirm, S save"
            if result.calibrated
            else "Calibration observations: "
            + " ".join(
                f"{marker_id}:{result.calibration_observations[marker_id]}/"
                f"{marker_tracking.MINIMUM_OBSERVATIONS}"
                for marker_id in sorted(result.calibration_observations)
            )
        ),
    ]
    if getattr(result, "calibration_confirmed", False):
        lines.append("Tracking: carriage marker only")
    for line_index, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (20, 30 + line_index * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )


def draw_pose_status(frame, estimate, working_area=None):
    if estimate is None:
        return
    if estimate.valid:
        if estimate.refined:
            corner_source = f"subpixel edges ({estimate.fit_error_px:.2f} px fit)"
        else:
            corner_source = f"raw ArUco corners ({estimate.refinement_reason})"
        lines = [
            (
                f"Carriage: X={estimate.x_mm:.2f} mm  Y={estimate.y_mm:.2f} mm  "
                f"angle={estimate.angle_deg:+.2f} deg"
            ),
            (
                f"Carriage pixels: ({estimate.x_px:.1f}, {estimate.y_px:.1f})  "
                f"reliability={estimate.reliability * 100:.0f}%"
            ),
            f"Corner source: {corner_source}",
        ]
        if getattr(estimate, "predicted", False):
            lines.append(
                "PREDICTED pose "
                f"({getattr(estimate, 'prediction_age_seconds', 0.0):.2f}s since detection)"
            )
        if not estimate.inside_marker_area:
            lines.append("Warning: carriage is outside the marker area")
        if working_area is not None and not working_area.contains(
            estimate.x_mm, estimate.y_mm
        ):
            lines.append("Warning: carriage is outside the machine limit area")
        colour = (0, 255, 0) if not getattr(estimate, "predicted", False) else (0, 165, 255)
    else:
        lines = [f"Carriage pose unavailable: {estimate.reason}"]
        colour = (0, 0, 255)

    for line_index, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (20, 255 + line_index * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            colour,
            2,
            cv2.LINE_AA,
        )


def prepare_display_frame(
    frame, result, show_full_frame, pose=None, marker_area=None, working_area=None
):
    homography = None
    if not show_full_frame and result.calibration is not None:
        homography = result.calibration
        display_frame = cv2.warpPerspective(
            frame,
            homography,
            result.output_size,
        )
    else:
        display_frame = frame.copy()
    draw_tracking_status(display_frame, result, homography, marker_area, working_area)
    draw_pose_status(display_frame, pose, working_area)
    return display_frame
