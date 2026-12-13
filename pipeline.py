"""Platform-independent detection, tracking, and pose pipeline."""

from dataclasses import dataclass
import time

import marker_tracking
import pose_estimator

configure_aruco_params = marker_tracking.configure_aruco_params
merge_marker_ids = marker_tracking.merge_marker_ids


@dataclass
class Step:
    """One processed frame: rich tracking and pose objects plus a sequence number."""

    result: object
    estimate: object
    seq: int
    now: float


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


class VisionPipeline:
    """Owns the detector, tracker, and pose estimator for a marker area."""

    def __init__(self, area_width, area_height, calibration=None):
        self.area_width = float(area_width)
        self.area_height = float(area_height)
        self.output_size = marker_tracking.output_size_for_area(
            self.area_width, self.area_height
        )
        self.detector = marker_tracking.ArucoMarkerDetector()
        self.tracker = make_tracker(self.output_size, calibration)
        self.pose = make_pose_estimator(
            self.area_width, self.area_height, self.output_size
        )
        self.seq = 0

    def step(self, frame, now=None):
        now = time.monotonic() if now is None else float(now)
        corners, ids, rejected_count = self.detector.detect(frame)
        result = self.tracker.update(
            corners, ids, rejected_count, frame.shape, now=now
        )
        estimate = self.pose.update(result, frame=frame, now=now)
        self.seq += 1
        return Step(result=result, estimate=estimate, seq=self.seq, now=now)

    def reset(self):
        self.tracker = make_tracker(self.output_size)
        self.pose.reset()

    def confirm_calibration(self):
        return self.tracker.confirm_calibration()

    @property
    def calibration_confirmed(self):
        return getattr(self.tracker, "calibration_confirmed", False)
