"""Compatibility facade for split ``vision`` detection, ROI, and tracking modules."""

import cv2

from vision.detection import subpixel as subpixel_refiner
from vision.detection.aruco import (
    ArucoMarkerDetector,
    configure_aruco_params,
    merge_marker_ids,
)
from vision.detection.geometric import (
    DetectionConfig,
    _candidate_area,
    _candidate_compactness,
    _cluster_by_area,
    _confirmed_candidates,
    _inside_quad,
    _odd,
    assign_corner_ids_by_position,
    assign_marker_ids_by_position,
    choose_detection_candidates,
    detection_scale,
    find_marker_squares,
    select_geometric_candidates,
)
from vision.roi import (
    RoiConfig,
    _box_for_points,
    box_for_points,
    carriage_prior_from_corner_priors,
    refine_box_for_corners,
)
from vision.tracking.calibration import (
    BASE_DETECTION_EDGE,
    CALIBRATION_CORNER_IDS,
    CALIBRATION_VERSION,
    EXPECTED_MARKER_IDS,
    MEMORY_SECONDS,
    MINIMUM_OBSERVATIONS,
    OBSERVATION_WINDOW,
    RELIABILITY_WINDOW,
    normalize_calibration,
    output_size_for_area,
)
from vision.tracking.tracker import (
    MarkerMemory,
    MarkerTrack,
    MarkerTracker,
    TrackerResult,
)

__all__ = [
    "ArucoMarkerDetector",
    "BASE_DETECTION_EDGE",
    "CALIBRATION_CORNER_IDS",
    "CALIBRATION_VERSION",
    "DetectionConfig",
    "EXPECTED_MARKER_IDS",
    "MEMORY_SECONDS",
    "MINIMUM_OBSERVATIONS",
    "MarkerMemory",
    "MarkerTrack",
    "MarkerTracker",
    "OBSERVATION_WINDOW",
    "RELIABILITY_WINDOW",
    "RoiConfig",
    "TrackerResult",
    "assign_corner_ids_by_position",
    "assign_marker_ids_by_position",
    "box_for_points",
    "carriage_prior_from_corner_priors",
    "choose_detection_candidates",
    "configure_aruco_params",
    "cv2",
    "detection_scale",
    "find_marker_squares",
    "merge_marker_ids",
    "normalize_calibration",
    "output_size_for_area",
    "refine_box_for_corners",
    "select_geometric_candidates",
    "subpixel_refiner",
]
