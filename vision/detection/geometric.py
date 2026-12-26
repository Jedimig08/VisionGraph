"""Geometric marker candidate detection, filtering, and ID assignment."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from vision.detection import subpixel as subpixel_refiner

BASE_DETECTION_EDGE = 960


def _odd(value):
    result = int(round(float(value)))
    return result if result % 2 else result + 1


def detection_scale(frame_shape):
    """Scale factor for pixel-based detection settings at this resolution."""
    height, width = int(frame_shape[0]), int(frame_shape[1])
    return max(1.0, max(height, width) / float(BASE_DETECTION_EDGE))


@dataclass(frozen=True)
class DetectionConfig:
    """Rules for choosing one candidate per marker across processing variants."""

    max_area_ratio: float = 1.8
    min_compactness: float = 0.5

    def __post_init__(self):
        if (
            not math.isfinite(float(self.max_area_ratio))
            or float(self.max_area_ratio) < 1.0
        ):
            raise ValueError("Maximum area ratio must be at least one")
        if (
            not math.isfinite(float(self.min_compactness))
            or not 0.0 <= float(self.min_compactness) <= 1.0
        ):
            raise ValueError("Minimum compactness must be between 0 and 1")


def _candidate_area(corners, cv2_module):
    points = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    return abs(float(cv2_module.contourArea(points)))


def _candidate_compactness(corners, cv2_module):
    """Isoperimetric quotient: 1.0 for a circle, about 0.79 for a square."""
    points = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        return 0.0
    area = _candidate_area(points, cv2_module)
    perimeter = float(
        cv2_module.arcLength(points.reshape(-1, 1, 2), True)
    )
    if area <= 0.0 or perimeter <= 0.0:
        return 0.0
    return 4.0 * math.pi * area / (perimeter * perimeter)



def find_marker_squares(frame, min_area=400.0, max_area=None, confirm=True):
    """Find dark quadrilateral marker candidates in a full frame."""
    scale = detection_scale(frame.shape)
    min_area = float(min_area) * scale * scale
    if max_area is not None:
        max_area = float(max_area) * scale * scale
    kernel = max(3, _odd(5 * scale))
    gray = frame if len(np.asarray(frame).shape) == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = np.asarray(gray, dtype=np.uint8)
    blur = cv2.GaussianBlur(gray, (kernel, kernel), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = abs(float(cv2.contourArea(contour)))
        if area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0.0:
            continue
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        corners = subpixel_refiner._order_corners(approx.reshape(4, 2).astype(np.float64))
        compactness = _candidate_compactness(corners, cv2)
        if compactness < 0.45:
            continue
        candidate = {
            "corners": corners,
            "center": corners.mean(axis=0),
            "area": area,
            "compactness": compactness,
            "confirmed": True,
            "border_median": 0.0,
            "inner_median": 0.0,
            "contrast": 0.0,
            "reason": "",
        }
        if confirm:
            measured = subpixel_refiner.confirm_black_white_marker(gray, corners)
            candidate.update(
                {
                    "confirmed": bool(measured.confirmed),
                    "border_median": float(measured.border_median),
                    "inner_median": float(measured.inner_median),
                    "contrast": float(measured.contrast),
                    "reason": measured.reason,
                }
            )
        candidates.append(candidate)
    return candidates


def _confirmed_candidates(candidates):
    return [candidate for candidate in candidates if candidate.get("confirmed", True)]


def _cluster_by_area(candidates, ratio=1.8):
    candidates = _confirmed_candidates(candidates)
    if not candidates:
        return []
    areas = np.asarray([c["area"] for c in candidates], dtype=np.float64)
    median = float(np.median(areas))
    clustered = [c for c in candidates if c["area"] <= median * ratio and c["area"] >= median / ratio]
    if len(clustered) < 5 and len(candidates) >= 5:
        ordered = sorted(candidates, key=lambda c: abs(c["area"] - median))
        clustered = ordered[: max(5, len(clustered))]
    return clustered


def assign_corner_ids_by_position(candidates, frame_shape):
    if len(candidates) < 4:
        return {}
    h, w = frame_shape[:2]
    targets = {
        0: np.asarray([0.0, 0.0]),
        1: np.asarray([float(w), 0.0]),
        3: np.asarray([float(w), float(h)]),
        2: np.asarray([0.0, float(h)]),
    }
    remaining = list(candidates)
    assigned = {}
    for marker_id, target in targets.items():
        best_index = min(
            range(len(remaining)),
            key=lambda index: float(
                np.linalg.norm(remaining[index]["center"] - target)
            ),
        )
        assigned[marker_id] = remaining.pop(best_index)
    return assigned


def _inside_quad(point, candidates):
    polygon = np.asarray(
        [candidates[marker_id]["center"] for marker_id in (0, 1, 3, 2)],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0.0


def select_geometric_candidates(candidates, frame_shape, ratio=1.8):
    confirmed = _confirmed_candidates(candidates)
    corners = assign_corner_ids_by_position(confirmed, frame_shape)
    if not corners:
        return {}, None, []

    reference = max(
        corners.values(),
        key=lambda candidate: (
            float(candidate.get("compactness", 0.0)),
            float(candidate.get("contrast", 0.0)),
        ),
    )
    reference_area = float(reference["area"])
    accepted = {}
    rejected = set()
    for marker_id, candidate in corners.items():
        area = float(candidate["area"])
        if area <= reference_area * float(ratio) and area >= reference_area / float(ratio):
            accepted[marker_id] = candidate
        else:
            rejected.add(id(candidate))

    if len(accepted) == 4:
        quad_center = np.mean(
            [accepted[marker_id]["center"] for marker_id in (0, 1, 3, 2)],
            axis=0,
        )
        remaining = [
            candidate
            for candidate in confirmed
            if id(candidate) not in {id(item) for item in accepted.values()}
            and id(candidate) not in rejected
        ]
        inside = [
            candidate for candidate in remaining if _inside_quad(candidate["center"], accepted)
        ]
        pool = inside or remaining
        if pool:
            carriage = min(
                pool,
                key=lambda candidate: float(
                    np.linalg.norm(candidate["center"] - quad_center)
                ),
            )
            accepted[4] = carriage

    selected_ids = {id(item) for item in accepted.values()}
    for candidate in confirmed:
        if id(candidate) in selected_ids:
            continue
        area = float(candidate["area"])
        if area > reference_area * float(ratio) or area < reference_area / float(ratio):
            rejected.add(id(candidate))
    return accepted, reference_area, list(rejected)


def assign_marker_ids_by_position(candidates, frame_shape):
    """Assign corner/carriage IDs using relative image positions.

    Returns dict marker_id -> candidate.
    """
    if len(candidates) < 5:
        return {}
    assigned = assign_corner_ids_by_position(candidates, frame_shape)
    if not assigned:
        return {}
    quad_center = np.mean(
        [assigned[marker_id]["center"] for marker_id in (0, 1, 3, 2)],
        axis=0,
    )
    remaining = [
        candidate
        for candidate in candidates
        if id(candidate) not in {id(item) for item in assigned.values()}
    ]
    inside = [
        candidate for candidate in remaining if _inside_quad(candidate["center"], assigned)
    ]
    pool = inside or remaining
    if not pool:
        return {}
    assigned[4] = min(
        pool,
        key=lambda candidate: float(
            np.linalg.norm(candidate["center"] - quad_center)
        ),
    )
    return assigned



def choose_detection_candidates(candidates, cv2_module, config=None):
    """Pick the most plausible corners per ID instead of the largest contour.

    A threshold variant can fuse the marker border with the bright background
    and report an oversized quadrilateral.  Across variants the true marker
    size is the one that repeats, so candidates close to their ID's median area
    win; an oversized outlier is discarded.  Ties favour the tighter, more
    compact contour and the variant that appeared first (plain grayscale).
    """
    config = DetectionConfig() if config is None else config
    detections = {}
    for marker_id, options in candidates.items():
        if not options:
            continue
        areas = [
            _candidate_area(corner, cv2_module) for corner in options
        ]
        median_area = float(np.median(np.asarray(areas, dtype=np.float64)))
        scored = []
        for corner, area in zip(options, areas):
            compactness = _candidate_compactness(corner, cv2_module)
            if compactness < config.min_compactness:
                continue
            if area > median_area * config.max_area_ratio:
                continue
            scored.append(
                (abs(area - median_area), -compactness, float(area), corner)
            )
        if not scored:
            scored = [
                (
                    float("inf"),
                    -_candidate_compactness(corner, cv2_module),
                    float(area),
                    corner,
                )
                for corner, area in zip(options, areas)
            ]
        scored.sort(key=lambda item: item[:3])
        detections[marker_id] = scored[0][3]
    return detections


