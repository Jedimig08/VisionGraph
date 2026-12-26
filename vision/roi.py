"""ROI configuration and bounding-box geometry helpers."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class RoiConfig:
    enabled: bool = False
    previous_with_roi: bool = False
    geometric_detection: bool = False
    corner_box_px: int = 140
    carriage_box_px: int = 180
    search_radius_px: float = 3.0
    max_corner_shift_px: float = 4.0
    min_area_ratio: float = 0.5
    max_area_ratio: float = 2.0
    marker_size_ratio: float = 1.8

    def __post_init__(self):
        if int(self.corner_box_px) < 20 or int(self.carriage_box_px) < 20:
            raise ValueError("ROI box sizes must be at least 20 pixels")
        if float(self.min_area_ratio) <= 0 or float(self.max_area_ratio) < float(self.min_area_ratio):
            raise ValueError("ROI area ratio bounds are invalid")
        if (
            not math.isfinite(float(self.marker_size_ratio))
            or float(self.marker_size_ratio) <= 0
        ):
            raise ValueError("Marker size ratio must be positive and finite")
        if bool(self.previous_with_roi) and bool(self.geometric_detection):
            raise ValueError("Choose either previous-with-ROI or geometric detection")
        if bool(self.enabled) and not (
            bool(self.previous_with_roi) or bool(self.geometric_detection)
        ):
            object.__setattr__(self, "geometric_detection", True)



def _box_for_points(points, box_px, frame_shape):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    h, w = frame_shape[:2]
    centre = pts.mean(axis=0)
    half = float(box_px) / 2.0
    x0 = int(round(centre[0] - half))
    y0 = int(round(centre[1] - half))
    x1 = int(round(centre[0] + half))
    y1 = int(round(centre[1] + half))
    x0 = max(0, min(x0, w - 2))
    y0 = max(0, min(y0, h - 2))
    x1 = max(x0 + 2, min(x1, w))
    y1 = max(y0 + 2, min(y1, h))
    return (x0, y0, x1 - x0, y1 - y0)



box_for_points = _box_for_points


def refine_box_for_corners(corners, frame_shape, margin_px):
    """Return an integer (x, y, w, h) ROI around ``corners`` if it fits inside ``frame_shape``."""
    points = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    height, width = frame_shape[:2]
    minimums = points.min(axis=0)
    maximums = points.max(axis=0)
    x0 = int(math.floor(minimums[0] - float(margin_px)))
    y0 = int(math.floor(minimums[1] - float(margin_px)))
    x1 = int(math.ceil(maximums[0] + float(margin_px)))
    y1 = int(math.ceil(maximums[1] + float(margin_px)))
    if x0 >= 0 and y0 >= 0 and x1 <= width and y1 <= height:
        return (x0, y0, x1 - x0, y1 - y0)
    return None


def carriage_prior_from_corner_priors(priors, box_px=180):
    corners = []
    for marker_id in (0, 1, 3, 2):
        prior = np.asarray(priors.get(marker_id), dtype=np.float64).reshape(-1, 2)
        if prior.shape != (4, 2) or not np.isfinite(prior).all():
            return None
        corners.append(prior)
    center = np.concatenate(corners, axis=0).mean(axis=0)
    half = float(box_px) / 2.0
    return np.asarray(
        [
            [center[0] - half, center[1] - half],
            [center[0] + half, center[1] - half],
            [center[0] + half, center[1] + half],
            [center[0] - half, center[1] + half],
        ],
        dtype=np.float64,
    )


