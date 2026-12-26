"""Calibration constants, normalization, and output sizing."""

import math

import numpy as np


EXPECTED_MARKER_IDS = (0, 1, 2, 3, 4)
CALIBRATION_CORNER_IDS = (0, 1, 3, 2)
CALIBRATION_VERSION = 1
OBSERVATION_WINDOW = 5
MINIMUM_OBSERVATIONS = 3
MEMORY_SECONDS = 2.0
RELIABILITY_WINDOW = 100
BASE_DETECTION_EDGE = 960



def output_size_for_area(width, height, long_edge=1000):
    """Scale area dimensions to pixels while preserving their aspect ratio."""
    if not math.isfinite(width) or not math.isfinite(height) or width <= 0 or height <= 0:
        raise ValueError("Drawing-area dimensions must be finite positive numbers")
    if long_edge <= 0:
        raise ValueError("Output long edge must be a positive number of pixels")
    longest_dimension = max(width, height)
    return (
        max(1, round(width / longest_dimension * long_edge)),
        max(1, round(height / longest_dimension * long_edge)),
    )


def normalize_calibration(payload):
    """Validate a saved calibration and return a normalized, safe copy."""
    if not isinstance(payload, dict):
        raise ValueError("Calibration must be a JSON object")
    try:
        version = int(payload.get("version", CALIBRATION_VERSION))
    except (TypeError, ValueError) as exc:
        raise ValueError("Calibration version is invalid") from exc
    if version != CALIBRATION_VERSION:
        raise ValueError(f"Unsupported calibration version: {version}")

    try:
        homography = np.asarray(payload["homography"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Calibration homography is missing or malformed") from exc
    if homography.shape != (3, 3) or not np.isfinite(homography).all():
        raise ValueError("Calibration homography must be a finite 3x3 matrix")
    if abs(float(np.linalg.det(homography))) < 1e-12:
        raise ValueError("Calibration homography is singular")

    raw_sources = payload.get("sources")
    if not isinstance(raw_sources, dict):
        raise ValueError("Calibration corner positions are missing")
    sources = {}
    for marker_id in CALIBRATION_CORNER_IDS:
        position_data = raw_sources.get(
            str(marker_id), raw_sources.get(marker_id)
        )
        try:
            position = np.asarray(position_data, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Calibration is missing corner marker {marker_id}"
            ) from exc
        if position.shape != (2,) or not np.isfinite(position).all():
            raise ValueError(
                f"Calibration corner marker {marker_id} position is invalid"
            )
        sources[marker_id] = position.tolist()

    try:
        output_size = tuple(int(value) for value in payload["output_size"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Calibration output size is missing or malformed") from exc
    if len(output_size) != 2 or min(output_size) < 2:
        raise ValueError("Calibration output size must be at least 2x2 pixels")

    raw_marker_area = payload.get("marker_area", payload.get("drawing_area"))
    try:
        marker_area = tuple(float(value) for value in raw_marker_area)
    except (TypeError, ValueError) as exc:
        raise ValueError("Calibration marker area is missing or malformed") from exc
    if len(marker_area) != 2 or any(
        not math.isfinite(value) or value <= 0 for value in marker_area
    ):
        raise ValueError("Calibration marker area must be finite positive numbers")

    resolution = payload.get("resolution")
    if resolution is not None:
        try:
            resolution = tuple(int(value) for value in resolution)
        except (TypeError, ValueError) as exc:
            raise ValueError("Calibration camera resolution is malformed") from exc
        if len(resolution) != 2 or min(resolution) < 1:
            raise ValueError("Calibration camera resolution must be positive")

    camera_id = payload.get("camera_id")
    if camera_id is not None:
        camera_id = str(camera_id)
        if not camera_id:
            raise ValueError("Calibration camera ID cannot be empty")

    return {
        "version": CALIBRATION_VERSION,
        "homography": homography.tolist(),
        "sources": sources,
        "output_size": output_size,
        "marker_area": marker_area,
        "drawing_area": marker_area,
        "resolution": resolution,
        "camera_id": camera_id,
    }


