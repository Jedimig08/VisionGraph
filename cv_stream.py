"""Run live ArUco tracking and multi-frame surface calibration."""

import os
import math
import time
from collections import deque

os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np
import calibration_store
import camera_select
import limit_area
import marker_tracking
import pose_estimator
import setup_config

os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts"


FPS_WINDOW_SECONDS = 3.0
FPS_LEVELS = (15, 12, 10, 8, 5)
CALIBRATION_RETRY_SECONDS = 15.0
STREAM_RETRY_SECONDS = 3.0
PREDICTED_DISPLAY_SECONDS = 0.3

configure_aruco_params = marker_tracking.configure_aruco_params
merge_marker_ids = marker_tracking.merge_marker_ids


def choose_starting_resolution(resolutions):
    print("Available starting resolutions (largest first):")
    for option, (option_width, option_height) in enumerate(resolutions, start=1):
        print(f"  {option}. {option_width}x{option_height}")

    while True:
        try:
            choice = input(
                f"Choose starting resolution [1-{len(resolutions)}, Enter for largest]: "
            ).strip()
        except EOFError:
            return 0

        if not choice:
            return 0
        try:
            index = int(choice) - 1
        except ValueError:
            index = -1
        if 0 <= index < len(resolutions):
            return index
        print(f"Enter a number from 1 to {len(resolutions)}, or press Enter for the largest.")


def choose_marker_area_dimensions():
    """Ask for the physical size of the area bounded by the corner markers."""
    dimensions = []
    for label in ("width", "height"):
        while True:
            try:
                value = float(input(f"Marker-area {label} (mm): ").strip())
            except EOFError as exc:
                raise RuntimeError("Marker-area dimensions are required for calibration") from exc
            except ValueError:
                print("Enter a positive number.")
                continue
            try:
                setup_config.validate_dimensions(value, value)
            except ValueError:
                print("Enter a finite positive number.")
                continue
            dimensions.append(value)
            break

    return tuple(dimensions)


choose_drawing_dimensions = choose_marker_area_dimensions


def prompt_number(label, default_value):
    """Ask for one finite number, accepting an empty answer as the default."""
    while True:
        try:
            answer = input(f"{label} [Enter for {default_value:g}]: ").strip()
        except EOFError:
            answer = ""
        if not answer:
            return default_value
        answer = answer.replace(",", ".")
        try:
            value = float(answer)
        except ValueError:
            print("Enter a finite number.")
            continue
        if not math.isfinite(value):
            print("Enter a finite number.")
            continue
        return value


def choose_limit_area_absolute(marker_width, marker_height):
    """Ask for raw limit bounds and warning margins in millimetres."""
    default = limit_area.default_for(marker_width, marker_height)
    fields = (
        ("xmin_mm", "Limit-area minimum X (mm)", default.xmin_mm),
        ("ymin_mm", "Limit-area minimum Y (mm)", default.ymin_mm),
        ("xmax_mm", "Limit-area maximum X (mm)", default.xmax_mm),
        ("ymax_mm", "Limit-area maximum Y (mm)", default.ymax_mm),
        ("margin_mm", "Limit-area warning margin (mm)", default.margin_mm),
    )
    while True:
        values = {
            key: prompt_number(label, default_value)
            for key, label, default_value in fields
        }
        try:
            return limit_area.LimitArea(**values)
        except ValueError as exc:
            print(f"Invalid limit area: {exc}; try again.")


def choose_limit_area(marker_width, marker_height):
    """Ask for scale factors, with raw millimetre entry as an advanced option."""
    while True:
        try:
            answer = input(
                "Limit-area scale vs marker area "
                "[Enter for 2, 'a' for advanced]: "
            ).strip()
        except EOFError:
            answer = ""
        if answer.lower() in ("a", "advanced"):
            return choose_limit_area_absolute(marker_width, marker_height)
        if not answer:
            limit_scale = 2.0
        else:
            try:
                limit_scale = float(answer.replace(",", "."))
            except ValueError:
                print("Enter a finite number or 'a' for advanced entry.")
                continue
            if not math.isfinite(limit_scale):
                print("Enter a finite number.")
                continue
        while True:
            warning_scale = prompt_number("Warning scale vs marker area", 1.8)
            try:
                return limit_area.from_scales(
                    marker_width, marker_height, limit_scale, warning_scale
                )
            except ValueError as exc:
                print(f"Invalid warning scale: {exc}; try again.")


def make_tracker(output_size, calibration=None):
    tracker = marker_tracking.MarkerTracker(output_size=output_size)
    if calibration is not None:
        tracker.import_calibration(calibration)
    return tracker


def make_pose_estimator(area_width, area_height, output_size):
    return pose_estimator.PoseEstimator(
        pose_estimator.PoseEstimatorConfig(
            drawing_width_mm=area_width,
            drawing_height_mm=area_height,
            output_size=output_size,
        )
    )


def calibration_detail(payload):
    """Describe a saved payload for the selection menu, or mark it unusable."""
    try:
        normalized = marker_tracking.normalize_calibration(payload)
    except (ValueError, TypeError):
        return " (unusable)"
    width, height = normalized["marker_area"]
    details = [
        f"marker area {width:g}x{height:g} mm",
        f"cutout {normalized['output_size'][0]}x{normalized['output_size'][1]}",
    ]
    if normalized.get("camera_id"):
        details.append(f"camera {normalized['camera_id']}")
    if normalized.get("resolution"):
        resolution = normalized["resolution"]
        details.append(f"{resolution[0]}x{resolution[1]}")
    return " (" + ", ".join(details) + ")"


def prompt_calibration_name(names, default_name=None, none_label="Cancel"):
    """Show a numbered catalog and return the chosen name, or None for ``none``."""
    print("Saved calibrations:")
    for index, name in enumerate(names, start=1):
        print(f"  {index}. {name}{calibration_detail(calibration_store.load(name))}")
    print(f"  0. {none_label}")

    default_index = (
        names.index(default_name) + 1 if default_name in names else 1 if names else 0
    )
    while True:
        try:
            choice = input(
                f"Choose calibration [0-{len(names)}, Enter for "
                f"{default_index}]: "
            ).strip()
        except EOFError:
            choice = ""
        if not choice:
            return names[default_index - 1] if default_index else None
        if choice in ("0", "n", "no"):
            return None
        try:
            index = int(choice)
        except ValueError:
            index = -1
        if 1 <= index <= len(names):
            return names[index - 1]
        print(f"Enter a number from 0 to {len(names)}.")


def find_matching_calibrations(camera_id, resolution, path=None):
    """Return usable saved calibrations for this camera and resolution."""
    if resolution is None:
        return []
    resolution = tuple(int(value) for value in resolution)
    camera_id = str(camera_id) if camera_id is not None else ""
    try:
        names = calibration_store.names(path)
    except (OSError, ValueError) as exc:
        print(f"Could not read saved calibrations: {exc}")
        return []
    matches = []
    for name in names:
        try:
            payload = calibration_store.load(name, path)
            if payload is None:
                continue
            normalized = marker_tracking.normalize_calibration(payload)
        except (OSError, ValueError, TypeError):
            continue
        if str(normalized.get("camera_id") or "") != camera_id:
            continue
        if normalized.get("resolution") != resolution:
            continue
        matches.append((name, normalized))
    return matches


def resolve_startup_calibration(camera, resolutions):
    """Choose a resolution and load a matching calibration without prompting.

    Returns ``(name, calibration, resolution_index, marker_area, output_size)``.
    A fresh calibration is started when no saved profile matches the camera and
    resolution. Marker area belongs to calibration; the machine limit area is
    handled separately.
    """
    resolution_index = choose_starting_resolution(resolutions)
    width, height = resolutions[resolution_index]
    camera_id = str(camera.get("id", ""))
    matches = find_matching_calibrations(camera_id, (width, height))
    if matches:
        try:
            last = calibration_store.last_name()
        except (OSError, ValueError):
            last = None
        matches.sort(key=lambda item: (item[0] != last, item[0]))
        name, calibration = matches[0]
        try:
            calibration_store.mark_used(name)
        except OSError:
            pass
        print(
            f"Auto-loaded calibration '{name}' for camera {camera_id} "
            f"at {width}x{height}"
        )
        return (
            name,
            calibration,
            resolution_index,
            calibration["marker_area"],
            calibration["output_size"],
        )
    print(
        f"No saved calibration matches camera {camera_id} at {width}x{height}; "
        "starting a new one"
    )
    marker_width, marker_height = choose_marker_area_dimensions()
    return (
        None,
        None,
        resolution_index,
        (marker_width, marker_height),
        setup_config.output_size_for_marker_area(marker_width, marker_height),
    )


def default_calibration_name(camera_id, resolution):
    """Generate the deterministic name used for a camera/resolution pair."""
    safe_id = "".join(
        char if char.isalnum() or char in "-_" else "_"
        for char in str(camera_id)
    )
    return f"cam-{safe_id}-{resolution[0]}x{resolution[1]}"


def prompt_new_calibration_name(default_name=None):
    suggestion = default_name or "calibration"
    try:
        answer = input(
            f"Save calibration as [Enter for '{suggestion}']: "
        ).strip()
    except EOFError:
        answer = ""
    return answer or suggestion


def save_calibration_key(
    tracker, area_width, area_height, width, height, name, camera_id=None
):
    """Persist the current homography, cutout, and capture settings by name."""
    payload = tracker.export_calibration()
    if payload is None:
        return "Calibration is not ready to save yet", None, None
    payload["marker_area"] = [area_width, area_height]
    payload["resolution"] = [width, height]
    payload["camera_id"] = str(camera_id) if camera_id is not None else None
    try:
        normalized = marker_tracking.normalize_calibration(payload)
        destination = calibration_store.save(name, payload)
    except (OSError, ValueError) as exc:
        return f"Could not save calibration: {exc}", None, None
    return (
        f"Calibration saved as '{name}' to {destination}",
        name,
        normalized,
    )


def load_calibration_key(tracker, resolution=None):
    """Pick a saved calibration from the catalog and restore it."""
    try:
        names = calibration_store.names()
    except (OSError, ValueError) as exc:
        return f"Could not read saved calibrations: {exc}", None, None
    if not names:
        return "No saved calibrations found", None, None
    try:
        last = calibration_store.last_name()
    except (OSError, ValueError):
        last = None
    name = prompt_calibration_name(
        names,
        default_name=last,
        none_label="Cancel",
    )
    if name is None:
        return "Load cancelled", None, None
    try:
        normalized = marker_tracking.normalize_calibration(
            calibration_store.load(name)
        )
    except (OSError, ValueError, TypeError) as exc:
        return f"Could not load saved calibration '{name}': {exc}", None, None
    saved_resolution = normalized["resolution"]
    if (
        resolution is not None
        and saved_resolution is not None
        and saved_resolution != tuple(resolution)
    ):
        return (
            "Saved calibration uses a different camera resolution; "
            "restart to apply it",
            None,
            None,
        )
    try:
        tracker.import_calibration(normalized)
    except (ValueError, TypeError) as exc:
        return f"Could not load saved calibration '{name}': {exc}", None, None
    try:
        calibration_store.mark_used(name)
    except OSError:
        pass
    return (
        f"Loaded saved calibration '{name}': homography and cutout locked; "
        "press R to recalibrate",
        name,
        normalized,
    )


def open_stream(stream_url):
    while True:
        stream = cv2.VideoCapture(stream_url)
        if stream.isOpened():
            break
        stream.release()
        print(
            f"Unable to open camera stream: {stream_url}. "
            f"Retrying in {STREAM_RETRY_SECONDS:g} seconds..."
        )
        time.sleep(STREAM_RETRY_SECONDS)

    if stream.set(cv2.CAP_PROP_BUFFERSIZE, 1):
        print("Capture backend accepted a one-frame buffer request")
    else:
        print("Capture backend does not support setting the buffer size")

    autofocus_property = getattr(cv2, "CAP_PROP_AUTOFOCUS", None)
    if autofocus_property is not None:
        if stream.set(autofocus_property, 0):
            print("Disabled camera autofocus to keep focus consistent")
        else:
            print("Capture backend does not support locking camera focus")

    exposure_property = getattr(cv2, "CAP_PROP_AUTO_EXPOSURE", None)
    if exposure_property is not None:
        if stream.set(exposure_property, 0.25):
            print("Requested manual exposure to keep brightness consistent")
        else:
            print("Capture backend does not support locking camera exposure")
    return stream


def confirm_calibration_key(tracker):
    """Lock a ready calibration and return the status message to print."""
    if tracker.confirm_calibration():
        return (
            "Calibration confirmed: homography locked, "
            "tracking carriage marker only"
        )
    if getattr(tracker, "calibration_confirmed", False):
        return "Calibration is already locked; press R to recalibrate"
    return "Calibration is not ready to confirm yet"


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


def main():
    cameras = camera_select.get_cameras()
    camera = camera_select.choose_starting_camera(
        cameras,
        default_camera=setup_config.select_camera(cameras),
    )
    camera_id = str(camera.get("id", ""))
    resolutions = camera_select.choose_resolution_steps(camera)
    (
        calibration_name,
        calibration,
        resolution_index,
        (marker_width, marker_height),
        output_size,
    ) = resolve_startup_calibration(camera, resolutions)
    width, height = resolutions[resolution_index]
    marker_area = (marker_width, marker_height)
    print(
        f"Marker-area aspect ratio: {marker_width:g}x{marker_height:g}; "
        f"corrected area size: {output_size[0]}x{output_size[1]} pixels "
        "(longest edge 1000 pixels)"
    )
    try:
        working_area = limit_area.load()
    except (OSError, ValueError) as exc:
        print(f"Could not read saved limit area: {exc}; asking for a new one")
        working_area = None
    if working_area is None:
        working_area = choose_limit_area(marker_width, marker_height)
        try:
            limit_area.save(working_area)
            print(f"Saved machine limit area: {working_area.to_dict()}")
        except OSError as exc:
            print(f"Could not save machine limit area: {exc}")
    print(f"Machine limit area: {working_area.to_dict()}")
    fps_index = 0
    requested_fps = FPS_LEVELS[fps_index]

    detector = marker_tracking.ArucoMarkerDetector()
    tracker = make_tracker(output_size, calibration)
    if calibration is not None:
        print("Loaded saved homography and cutout (locked); press R to recalibrate")
    pose = make_pose_estimator(marker_width, marker_height, output_size)
    stream_url = camera_select.stream_url(camera, width, height, requested_fps)
    print(
        f"Selected camera {camera['id']} "
        f"({camera.get('facing')} {camera.get('type')}) "
        f"at {width}x{height} @ {requested_fps} FPS"
    )
    print(f"Connecting to {stream_url}...")
    cap = open_stream(stream_url)

    cv2.namedWindow("Stream", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Stream", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    fullscreen = True
    show_full_frame = False
    frame_times = deque()
    slow_windows = 0
    last_fps_evaluation = time.monotonic()
    calibration_started = time.monotonic()
    last_resolution_retry = calibration_started

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Couldn't read stream; reconnecting...")
                cap.release()
                cap = open_stream(stream_url)
                reusable = (
                    calibration
                    if calibration is not None
                    and calibration.get("resolution") == (width, height)
                    else None
                )
                tracker = make_tracker(output_size, reusable)
                pose.reset()
                frame_times.clear()
                now = time.monotonic()
                last_fps_evaluation = now
                calibration_started = now
                last_resolution_retry = now
                slow_windows = 0
                continue

            frame_time = time.monotonic()
            frame_times.append(frame_time)
            while frame_times and frame_times[0] < frame_time - FPS_WINDOW_SECONDS:
                frame_times.popleft()
            stream_fps = None
            if len(frame_times) >= 2:
                elapsed = frame_times[-1] - frame_times[0]
                if elapsed >= FPS_WINDOW_SECONDS * 0.8:
                    stream_fps = (len(frame_times) - 1) / elapsed

            corners, ids, rejected_count = detector.detect(frame)
            result = tracker.update(
                corners,
                ids,
                rejected_count,
                frame.shape,
                now=frame_time,
            )
            pose_result = pose.update(result, frame=frame, now=frame_time)

            if not result.calibrated and frame_time - calibration_started >= CALIBRATION_RETRY_SECONDS:
                if resolution_index > 0 and frame_time - last_resolution_retry >= CALIBRATION_RETRY_SECONDS:
                    resolution_index -= 1
                    width, height = resolutions[resolution_index]
                    print(
                        f"Calibration is still incomplete; trying higher resolution "
                        f"{width}x{height} before reducing FPS"
                    )
                    cap.release()
                    stream_url = camera_select.stream_url(
                        camera, width, height, requested_fps
                    )
                    cap = open_stream(stream_url)
                    matches = [
                        (name, payload)
                        for name, payload in find_matching_calibrations(
                            camera_id, (width, height)
                        )
                        if payload["marker_area"] == (marker_width, marker_height)
                        and payload["output_size"] == output_size
                    ]
                    if matches:
                        calibration_name, calibration = matches[0]
                        print(
                            f"Auto-loaded calibration '{calibration_name}' "
                            f"for camera {camera_id} at {width}x{height}"
                        )
                        tracker = make_tracker(output_size, calibration)
                    else:
                        calibration_name = None
                        calibration = None
                        tracker = make_tracker(output_size)
                    pose.reset()
                    frame_times.clear()
                    last_fps_evaluation = time.monotonic()
                    calibration_started = time.monotonic()
                    last_resolution_retry = calibration_started
                    slow_windows = 0
                    continue
                calibration_started = frame_time

            if (
                stream_fps is not None
                and frame_time - last_fps_evaluation >= FPS_WINDOW_SECONDS
                and (result.calibrated or resolution_index == 0)
            ):
                if stream_fps < requested_fps * 0.75:
                    slow_windows += 1
                else:
                    slow_windows = 0
                last_fps_evaluation = frame_time

                if slow_windows >= 2:
                    if fps_index + 1 < len(FPS_LEVELS):
                        fps_index += 1
                        requested_fps = FPS_LEVELS[fps_index]
                        print(
                            f"Stream is slow; keeping {width}x{height} resolution "
                            f"and reducing requested FPS to {requested_fps}"
                        )
                        cap.release()
                        stream_url = camera_select.stream_url(
                            camera, width, height, requested_fps
                        )
                        cap = open_stream(stream_url)
                        frame_times.clear()
                        last_fps_evaluation = time.monotonic()
                    else:
                        print(
                            f"Stream remains slow at {requested_fps} requested FPS"
                        )
                    slow_windows = 0

            display_frame = prepare_display_frame(
                frame,
                result,
                show_full_frame,
                pose_result,
                marker_area,
                working_area,
            )
            if show_full_frame or result.calibration is None:
                view_label = "View: full camera frame"
            elif getattr(result, "calibration_confirmed", False):
                view_label = "View: calibrated area (locked"
                if calibration_name:
                    view_label += f": {calibration_name}"
                view_label += ")"
            else:
                view_label = "View: calibrated area"
            cv2.putText(
                display_frame,
                view_label,
                (20, 225),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            if stream_fps is not None:
                cv2.putText(
                    display_frame,
                    f"Live rate: {stream_fps:.1f} FPS",
                    (20, 195),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("Stream", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    "Stream",
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )
            if key == ord("v"):
                show_full_frame = not show_full_frame
            if key == ord("c"):
                print(confirm_calibration_key(tracker))
            if key == ord("s"):
                default_name = (
                    calibration_name
                    if calibration_name
                    else default_calibration_name(camera_id, (width, height))
                )
                name = prompt_new_calibration_name(default_name)
                message, saved_name, payload = save_calibration_key(
                    tracker,
                    marker_width,
                    marker_height,
                    width,
                    height,
                    name,
                    camera_id,
                )
                print(message)
                if payload is not None:
                    calibration_name = saved_name
                    calibration = payload
            if key == ord("l"):
                message, loaded_name, payload = load_calibration_key(
                    tracker, (width, height)
                )
                print(message)
                if payload is not None:
                    saved_area = payload["marker_area"]
                    if (
                        saved_area != marker_area
                        or payload["output_size"] != output_size
                    ):
                        marker_width, marker_height = saved_area
                        marker_area = saved_area
                        output_size = payload["output_size"]
                        pose = make_pose_estimator(
                            marker_width, marker_height, output_size
                        )
                    calibration_name = loaded_name
                    calibration = payload
                    pose.reset()
                    calibration_started = time.monotonic()
            if key == ord("r"):
                tracker = make_tracker(output_size)
                calibration_name = None
                calibration = None
                pose.reset()
                calibration_started = time.monotonic()
                print(
                    "Cleared calibration lock and marker history; "
                    "collecting observations again"
                )
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
