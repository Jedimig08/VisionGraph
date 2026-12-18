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


ROI_ID_COLOURS = {
    0: (0, 0, 255),
    1: (0, 255, 0),
    2: (255, 255, 0),
    3: (255, 0, 0),
    4: (255, 0, 255),
}


def _roi_text(frame, text, origin, colour, scale=0.5, thickness=1):
    x, y = (int(round(float(value))) for value in origin)
    cv2.putText(
        frame,
        str(text),
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        colour,
        thickness,
        cv2.LINE_AA,
    )


def _roi_polygon(frame, corners, colour, thickness=2):
    points = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    if points.shape[0] < 3:
        return
    points = np.round(points).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [points], True, colour, thickness, cv2.LINE_AA)


def _roi_corner_array(value):
    if value is None:
        return None
    points = np.asarray(value, dtype=np.float32)
    if points.size != 8 or not np.isfinite(points).all():
        return None
    return points.reshape(4, 2)


def _roi_point(value, default_point):
    points = np.asarray(value, dtype=np.float32).reshape(-1)
    if points.size < 2 or not np.isfinite(points[:2]).all():
        return np.asarray(default_point, dtype=np.float32)
    return points[:2]


def draw_roi_debug(frame, debug):
    if not debug:
        return frame
    candidates = debug.get("candidates") or []
    for candidate in candidates:
        corners = _roi_corner_array(candidate.get("corners"))
        if corners is None:
            continue
        marker_id = candidate.get("assigned_id")
        confirmed = bool(candidate.get("confirmed", True))
        area_ok = bool(candidate.get("area_ok", True))
        if not confirmed:
            colour = (0, 0, 255)
        elif marker_id is None:
            colour = (0, 255, 255) if area_ok else (0, 165, 255)
        else:
            colour = ROI_ID_COLOURS.get(int(marker_id), (0, 255, 255))
            if not area_ok:
                colour = (0, 165, 255)
        _roi_polygon(frame, corners, colour, 2 if area_ok and confirmed else 1)
        center = _roi_point(candidate.get("center"), corners.mean(axis=0))
        label = (
            f"{marker_id if marker_id is not None else '?'} "
            f"A={candidate.get('area', 0):.0f} "
            f"{'BW' if confirmed else 'NW'}{'' if area_ok else '!S'}"
        )
        _roi_text(frame, label, (center[0] + 4, center[1] - 4), colour, 0.45)
        if not confirmed:
            reason = str(candidate.get("reason") or "")
            if reason:
                _roi_text(
                    frame,
                    reason,
                    (center[0] + 4, center[1] + 8),
                    colour,
                    0.4,
                )

    seed = debug.get("carriage_seed")
    if seed:
        seed_corners = _roi_corner_array(seed.get("corners"))
        if seed_corners is not None:
            centre = seed_corners.mean(axis=0)
            _roi_polygon(frame, seed_corners, (0, 255, 128), 3)
            _roi_text(
                frame,
                "4 ArUco seed",
                (centre[0] + 4, centre[1] - 18),
                (0, 255, 128),
                0.5,
                1,
            )

    boxes = debug.get("boxes") or {}
    for marker_id, box in sorted(boxes.items(), key=lambda item: int(item[0])):
        x, y, width, height = (int(round(float(value))) for value in box)
        colour = ROI_ID_COLOURS.get(int(marker_id), (0, 255, 0))
        cv2.rectangle(
            frame, (x, y), (x + width, y + height), colour, 1, cv2.LINE_AA
        )
        _roi_text(frame, f"ROI {marker_id}", (x, y - 4), colour, 0.45)

    refinements = debug.get("refinements") or {}
    for marker_id, item in sorted(refinements.items(), key=lambda entry: int(entry[0])):
        colour = ROI_ID_COLOURS.get(int(marker_id), (0, 255, 0))
        corners = _roi_corner_array(item.get("corners"))
        if corners is not None:
            _roi_polygon(frame, corners, colour, 2)
            for corner in corners:
                cv2.circle(
                    frame,
                    (int(round(corner[0])), int(round(corner[1]))),
                    3,
                    colour,
                    -1,
                    cv2.LINE_AA,
                )
            anchor = corners.mean(axis=0)
        else:
            anchor = np.asarray([12.0, 80.0], dtype=np.float32)
        success = bool(item.get("success"))
        reason = str(item.get("reason") or "")
        label = f"{marker_id} {'OK' if success else 'FAIL'}"
        if reason and not success:
            label += f" {reason}"
        _roi_text(frame, label, (anchor[0] + 4, anchor[1] + 16), colour, 0.5, 1)

    status = debug.get("status")
    if status:
        reference_area = debug.get("reference_area")
        if reference_area:
            status += f" | ref A={float(reference_area):.0f}"
        discovered = debug.get("calibration_candidates") or {}
        if discovered:
            stable = sum(
                1 for item in discovered.values() if bool(item.get("stable"))
            )
            status += f" | discovered {stable}/{len(discovered)}"
        _roi_text(
            frame,
            f"ROI DEBUG [{debug.get('mode', 'roi')}]: {status}",
            (12, frame.shape[0] - 12),
            (255, 255, 255),
            0.55,
            2,
        )
    return frame


def prepare_display_frame(
    frame,
    result,
    show_full_frame,
    pose=None,
    marker_area=None,
    working_area=None,
    roi_debug=None,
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
    draw_roi_debug(display_frame, roi_debug)
    return display_frame
