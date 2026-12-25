"""ArUco detection, marker memory, and multi-frame surface calibration."""

from collections import deque
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

import subpixel_refiner


EXPECTED_MARKER_IDS = (0, 1, 2, 3, 4)
CALIBRATION_CORNER_IDS = (0, 1, 3, 2)
CALIBRATION_VERSION = 1
OBSERVATION_WINDOW = 5
MINIMUM_OBSERVATIONS = 3
MEMORY_SECONDS = 2.0
RELIABILITY_WINDOW = 100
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


def configure_aruco_params(cv2_module=cv2, scale=1.0):
    """Create detector parameters scaled to the frame resolution."""
    aruco = cv2_module.aruco
    params = (
        aruco.DetectorParameters()
        if hasattr(aruco, "DetectorParameters")
        else aruco.DetectorParameters_create()
    )
    scale = max(1.0, float(scale))
    # Maximum error correction is needed by the noisy corner marker 2 in the
    # recorded footage; lower values fail to decode it at several resolutions.
    settings = {
        "adaptiveThreshWinSizeMin": _odd(max(3, 3 * scale)),
        "adaptiveThreshWinSizeMax": _odd(41 * scale * scale),
        "adaptiveThreshWinSizeStep": max(
            10, int(round(10 * scale ** 1.5))
        ),
        "adaptiveThreshConstant": 5,
        "minMarkerPerimeterRate": 0.02,
        "maxMarkerPerimeterRate": 4.0,
        "polygonalApproxAccuracyRate": 0.03,
        "errorCorrectionRate": 1.0,
        "cornerRefinementMethod": aruco.CORNER_REFINE_SUBPIX,
        "cornerRefinementWinSize": _odd(5 * scale),
        "cornerRefinementMaxIterations": 30,
        "cornerRefinementMinAccuracy": 0.1,
    }
    for name, value in settings.items():
        if hasattr(params, name):
            setattr(params, name, value)
    return params


def merge_marker_ids(base_ids, additional_ids):
    """Append marker IDs while preserving the original ID dtype and shape."""
    base = np.asarray(base_ids)
    additional = np.asarray(additional_ids)
    if base.size == 0:
        return additional.astype(additional.dtype, copy=False).reshape(-1, 1)
    return np.concatenate(
        (base.reshape(-1), additional.reshape(-1).astype(base.dtype))
    ).reshape(-1, 1)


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


class ArucoMarkerDetector:
    """Try progressively enhanced images until all expected IDs are found."""

    def __init__(
        self,
        cv2_module=cv2,
        expected_ids=EXPECTED_MARKER_IDS,
        config=None,
        roi_config=None,
    ):
        self.cv2 = cv2_module
        self.expected_ids = set(expected_ids)
        self.config = DetectionConfig() if config is None else config
        self.roi_config = RoiConfig() if roi_config is None else roi_config
        self.last_roi_debug = None
        self.dictionary = cv2_module.aruco.getPredefinedDictionary(
            cv2_module.aruco.DICT_4X4_50
        )
        self._detector_scale = None
        self.clahe = None
        self._clahe_tiles = None
        self._adapt_to(frame_shape=(BASE_DETECTION_EDGE, BASE_DETECTION_EDGE))

    def _adapt_to(self, frame_shape, scale=None):
        if not hasattr(self, "dictionary"):
            return
        scale = round(
            detection_scale(frame_shape) if scale is None else float(scale), 2
        )
        if getattr(self, "_detector_scale", None) == scale:
            return
        self._detector_scale = scale
        self.parameters = configure_aruco_params(self.cv2, scale=scale)
        self.detector = (
            self.cv2.aruco.ArucoDetector(self.dictionary, self.parameters)
            if hasattr(self.cv2.aruco, "ArucoDetector")
            else None
        )
        tiles = max(8, int(round(8 * scale)))
        if self._clahe_tiles != tiles:
            self._clahe_tiles = tiles
            self.clahe = self.cv2.createCLAHE(
                clipLimit=2.0, tileGridSize=(tiles, tiles)
            )

    def _detect(self, image):
        if self.detector is not None:
            return self.detector.detectMarkers(image)
        return self.cv2.aruco.detectMarkers(
            image,
            self.dictionary,
            parameters=self.parameters,
        )

    def _processing_variants(self, frame, scale=None):
        scale = detection_scale(frame.shape) if scale is None else float(scale)
        self._adapt_to(frame.shape, scale=scale)
        gray = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2GRAY)
        yield gray
        yield self.clahe.apply(gray)
        block = max(15, _odd(31 * scale))
        for method in (self.cv2.ADAPTIVE_THRESH_MEAN_C, self.cv2.ADAPTIVE_THRESH_GAUSSIAN_C):
            yield self.cv2.adaptiveThreshold(
                gray,
                255,
                method,
                self.cv2.THRESH_BINARY,
                block,
                5,
            )

    def _candidate_area(self, corners):
        points = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
        return abs(float(self.cv2.contourArea(points)))

    def detect(self, frame, priors=None, corner_ids=None):
        roi_config = getattr(self, "roi_config", RoiConfig())
        self.last_roi_debug = None
        if roi_config.enabled:
            if not priors:
                self.last_roi_debug = {
                    "mode": "geometric-roi" if roi_config.geometric_detection else "previous-roi",
                    "status": "ROI waiting for priors",
                    "priors": {},
                    "boxes": {},
                    "refinements": {},
                    "confirmations": {},
                    "size_ok": {},
                    "candidates": [],
                }
                return [], None, 0
            if roi_config.previous_with_roi:
                detections, missing = self._detect_previous_in_priors(
                    frame, priors, roi_config
                )
            else:
                detections, missing = self._detect_with_priors(
                    frame, priors, roi_config, corner_ids=corner_ids
                )
            ids = np.asarray(sorted(detections), dtype=np.int32).reshape(-1, 1)
            corners = [detections[int(marker_id)] for marker_id in ids.reshape(-1)]
            return corners, ids if ids.size else None, len(missing)
        return self._detect_aruco(frame)

    def _detect_with_priors(self, frame, priors, roi_config=None, corner_ids=None):
        roi_config = self.roi_config if roi_config is None else roi_config
        if corner_ids is not None:
            allowed = set(int(marker_id) for marker_id in corner_ids) | {4}
            priors = {
                marker_id: corners
                for marker_id, corners in priors.items()
                if int(marker_id) in allowed
            }
        scale = detection_scale(frame.shape)
        gray = subpixel_refiner._to_grayscale(frame)
        detections = {}
        missing = []
        debug = {
            "mode": "geometric-roi",
            "status": "",
            "priors": {},
            "boxes": {},
            "refinements": {},
            "confirmations": {},
            "size_ok": {},
            "reference_area": None,
            "candidates": [],
        }
        refiner_cfg = subpixel_refiner.adaptive_config(
            frame.shape,
            search_radius_px=roi_config.search_radius_px,
            max_corner_shift_px=roi_config.max_corner_shift_px,
        )
        criteria = (
            self.cv2.TERM_CRITERIA_EPS | self.cv2.TERM_CRITERIA_MAX_ITER,
            10,
            0.02,
        )
        window = max(2, int(round(5 * scale)))
        max_shift = float(roi_config.max_corner_shift_px) * scale
        for marker_id, prior in priors.items():
            marker_id = int(marker_id)
            prior = np.asarray(prior, dtype=np.float64).reshape(-1, 2)
            debug["priors"][marker_id] = prior.copy()
            box_px = (
                roi_config.carriage_box_px
                if marker_id == 4
                else roi_config.corner_box_px
            ) * scale
            box = _box_for_points(prior, box_px, frame.shape)
            debug["boxes"][marker_id] = box
            points = np.asarray(prior, dtype=np.float32).reshape(-1, 1, 2)
            self.cv2.cornerSubPix(gray, points, (window, window), (0, 0), criteria)
            corners = points.reshape(4, 2).astype(np.float64)
            shift = float(np.linalg.norm(corners - prior, axis=1).max())
            if shift > max_shift:
                result = subpixel_refiner.locate_square_in_box(
                    gray, box, approx_corners=prior, config=refiner_cfg
                )
                refinement = {
                    "success": bool(result.success and result.corners is not None),
                    "reason": getattr(result, "reason", ""),
                    "corners": prior.copy(),
                }
                if result.corners is not None:
                    refinement["corners"] = np.asarray(result.corners, dtype=np.float64).reshape(-1, 2).copy()
                corners = refinement["corners"]
            else:
                refinement = {
                    "success": True,
                    "reason": "",
                    "corners": corners.copy(),
                }
            debug["refinements"][marker_id] = refinement
            if not refinement["success"]:
                missing.append(marker_id)
                continue
            if marker_id == 4 and roi_config.geometric_detection:
                debug["confirmations"][marker_id] = {
                    "confirmed": True,
                    "reason": "ArUco carriage seed",
                    "contrast": 0.0,
                    "border_median": 0.0,
                    "inner_median": 0.0,
                }
            else:
                measured = subpixel_refiner.confirm_black_white_marker(gray, corners)
                accepted = measured.confirmed or (
                    shift <= max_shift
                    and subpixel_refiner.confirm_dark_border(gray, corners)
                )
                debug["confirmations"][marker_id] = {
                    "confirmed": bool(accepted),
                    "reason": "" if accepted and not measured.confirmed else measured.reason,
                    "contrast": float(measured.contrast),
                    "border_median": float(measured.border_median),
                    "inner_median": float(measured.inner_median),
                }
                if not accepted:
                    refinement["success"] = False
                    refinement["reason"] = measured.reason
                    missing.append(marker_id)
                    continue
            area = abs(float(self.cv2.contourArea(corners.astype(np.float32))))
            prior_area = abs(float(self.cv2.contourArea(prior.astype(np.float32))))
            if prior_area > 0:
                ratio = area / prior_area
                if ratio < roi_config.min_area_ratio or ratio > roi_config.max_area_ratio:
                    refinement["success"] = False
                    refinement["reason"] = f"area ratio {ratio:.2f}"
                    missing.append(marker_id)
                    continue
            detections[marker_id] = corners.reshape(1, 4, 2).astype(np.float32)
            debug["candidates"].append(
                {
                    "corners": corners.copy(),
                    "center": corners.mean(axis=0),
                    "area": area,
                    "assigned_id": marker_id,
                    "confirmed": True,
                    "contrast": float(debug["confirmations"][marker_id]["contrast"]),
                    "border_median": float(
                        debug["confirmations"][marker_id]["border_median"]
                    ),
                    "inner_median": float(
                        debug["confirmations"][marker_id]["inner_median"]
                    ),
                    "reason": debug["confirmations"][marker_id]["reason"],
                    "area_ok": True,
                }
            )

        corner_detections = {
            marker_id: corners
            for marker_id, corners in detections.items()
            if marker_id in CALIBRATION_CORNER_IDS
        }
        if corner_detections:
            reference_area = max(
                abs(float(self.cv2.contourArea(corners.reshape(4, 2).astype(np.float32))))
                for corners in corner_detections.values()
            )
            debug["reference_area"] = reference_area
            for marker_id, corners in list(corner_detections.items()):
                area = abs(float(self.cv2.contourArea(corners.reshape(4, 2).astype(np.float32))))
                ratio_ok = (
                    area <= reference_area * float(roi_config.marker_size_ratio)
                    and area >= reference_area / float(roi_config.marker_size_ratio)
                )
                debug["size_ok"][marker_id] = ratio_ok
                entry = next(
                    (
                        item
                        for item in debug["candidates"]
                        if int(item.get("assigned_id", -1)) == marker_id
                    ),
                    None,
                )
                if entry is not None:
                    entry["area_ok"] = ratio_ok
                if not ratio_ok:
                    detections.pop(marker_id, None)
                    if marker_id not in missing:
                        missing.append(marker_id)
                    refinement = debug["refinements"].get(marker_id)
                    if refinement is not None:
                        refinement["success"] = False
                        refinement["reason"] = "reference size mismatch"

        debug["status"] = f"geometric ROI: {len(detections)}/{len(priors)} found"
        self.last_roi_debug = debug
        return detections, missing

    def _detect_previous_in_priors(self, frame, priors, roi_config=None):
        roi_config = self.roi_config if roi_config is None else roi_config
        frame_array = np.asarray(frame)
        detections = {}
        missing = []
        debug = {
            "mode": "previous-roi",
            "status": "",
            "priors": {},
            "boxes": {},
            "refinements": {},
            "confirmations": {},
            "size_ok": {},
            "candidates": [],
        }
        scale = detection_scale(frame.shape)
        slots = []
        for marker_id, prior in priors.items():
            marker_id = int(marker_id)
            prior = np.asarray(prior, dtype=np.float64).reshape(-1, 2)
            debug["priors"][marker_id] = prior.copy()
            box_px = (
                roi_config.carriage_box_px
                if marker_id == 4
                else roi_config.corner_box_px
            ) * scale
            box = _box_for_points(prior, box_px, frame.shape)
            debug["boxes"][marker_id] = box
            x, y, width, height = box
            crop = frame_array[y:y + height, x:x + width]
            slots.append((marker_id, prior, x, y, crop))
        valid = [slot for slot in slots if slot[4].size > 0]
        if valid:
            slot_width = max(slot[4].shape[1] for slot in valid)
            slot_height = max(slot[4].shape[0] for slot in valid)
            channels = 1 if frame_array.ndim == 2 else frame_array.shape[2]
            shape = (
                (slot_height, slot_width * len(valid))
                if channels == 1
                else (slot_height, slot_width * len(valid), channels)
            )
            montage = np.zeros(shape, dtype=frame_array.dtype)
            for index, (_mid, _prior, _x, _y, crop) in enumerate(valid):
                montage[: crop.shape[0], index * slot_width : index * slot_width + crop.shape[1]] = crop
            if frame_array.ndim == 2:
                montage = self.cv2.cvtColor(montage, self.cv2.COLOR_GRAY2BGR)
            montage_corners, montage_ids, _rejected = self._detect_aruco(
                montage, scale=scale
            )
            by_id = {}
            if montage_ids is not None:
                for corners, marker_id in zip(
                    montage_corners, np.asarray(montage_ids).reshape(-1)
                ):
                    by_id.setdefault(int(marker_id), []).append(
                        np.asarray(corners, dtype=np.float64).reshape(4, 2)
                    )
            for index, (marker_id, prior, x, y, crop) in enumerate(valid):
                refinement = {"success": False, "reason": "marker id not found", "corners": prior.copy()}
                offset = np.asarray([x - index * slot_width, y], dtype=np.float64)
                slot_left = index * slot_width
                slot_right = slot_left + crop.shape[1]
                best = None
                for candidate in by_id.get(marker_id, ()):
                    inside = (
                        np.all(candidate[:, 0] >= slot_left - 2.0)
                        and np.all(candidate[:, 0] <= slot_right + 2.0)
                        and np.all(candidate[:, 1] >= -2.0)
                        and np.all(candidate[:, 1] <= slot_height + 2.0)
                    )
                    if not inside:
                        continue
                    corners = candidate + offset
                    distance = float(
                        np.linalg.norm(corners.mean(axis=0) - prior.mean(axis=0))
                    )
                    if best is None or distance < best[0]:
                        best = (distance, corners)
                if best is not None:
                    corners = best[1]
                    area = abs(float(self.cv2.contourArea(corners.astype(np.float32))))
                    refinement = {"success": True, "reason": "", "corners": corners.copy()}
                    detections[marker_id] = corners.reshape(1, 4, 2).astype(np.float32)
                    debug["candidates"].append(
                        {
                            "corners": corners.copy(),
                            "center": corners.mean(axis=0),
                            "area": area,
                            "assigned_id": marker_id,
                            "confirmed": True,
                            "contrast": 0.0,
                            "border_median": 0.0,
                            "inner_median": 0.0,
                            "reason": "",
                            "area_ok": True,
                        }
                    )
                debug["refinements"][marker_id] = refinement
                if not refinement["success"]:
                    missing.append(marker_id)
        for marker_id, prior, _x, _y, crop in slots:
            if crop.size == 0:
                debug["refinements"][marker_id] = {
                    "success": False,
                    "reason": "invalid ROI crop",
                    "corners": prior.copy(),
                }
                missing.append(marker_id)
        debug["status"] = f"previous ROI: {len(detections)}/{len(priors)} found"
        self.last_roi_debug = debug
        return detections, missing

    def _detect_aruco(self, frame, scale=None):
        self._adapt_to(frame.shape, scale=scale)
        candidates = {}
        rejected = []
        seen_rejected = []
        for image in self._processing_variants(frame, scale=scale):
            corners, ids, rejected_candidates = self._detect(image)
            for corner in rejected_candidates:
                if not any(
                    self._same_region(corner, existing)
                    for existing in seen_rejected
                ):
                    seen_rejected.append(corner)
            rejected = seen_rejected

            if ids is not None:
                for corner, marker_id in zip(corners, np.asarray(ids).reshape(-1)):
                    marker_id = int(marker_id)
                    if marker_id not in self.expected_ids:
                        continue
                    candidates.setdefault(marker_id, []).append(
                        np.asarray(corner).copy()
                    )

            if self.expected_ids.issubset(candidates):
                break

        config = getattr(self, "config", None)
        detections = choose_detection_candidates(candidates, self.cv2, config)
        ids = np.asarray(sorted(detections), dtype=np.int32).reshape(-1, 1)
        detected_corners = [detections[int(marker_id)] for marker_id in ids.reshape(-1)]
        return detected_corners, ids if ids.size else None, len(rejected)

    def detect_seed_carriage(self, frame):
        corners, ids, _rejected = self._detect_aruco(frame)
        if ids is None:
            return None
        for candidate, marker_id in zip(
            corners, np.asarray(ids).reshape(-1)
        ):
            if int(marker_id) == 4:
                return np.asarray(candidate, dtype=np.float64).reshape(4, 2).copy()
        return None

    def _same_region(self, first, second):
        first_box = self.cv2.boundingRect(first)
        second_box = self.cv2.boundingRect(second)
        x1, y1, width1, height1 = first_box
        x2, y2, width2, height2 = second_box
        overlap_width = max(0, min(x1 + width1, x2 + width2) - max(x1, x2))
        overlap_height = max(0, min(y1 + height1, y2 + height2) - max(y1, y2))
        overlap = overlap_width * overlap_height
        smaller = min(width1 * height1, width2 * height2)
        return smaller > 0 and overlap / smaller > 0.5


@dataclass
class MarkerMemory:
    center: np.ndarray
    corners: np.ndarray
    last_seen: float


@dataclass
class MarkerTrack:
    """Continuous state for one of the fixed set of expected marker IDs."""

    marker_id: int
    center: np.ndarray
    corners: np.ndarray
    velocity: np.ndarray
    last_seen: float
    age: float = 0.0
    is_live: bool = True


@dataclass
class TrackerResult:
    live: dict
    live_corners: dict
    remembered: dict
    missing: tuple
    reliability: dict
    rejected_count: int
    calibrated: bool
    calibration_observations: dict
    calibration: np.ndarray | None
    calibration_confirmed: bool
    calibration_pending: bool
    tracked_ids: tuple
    tracks: dict
    output_size: tuple


class MarkerTracker:
    """Track live and remembered markers and calibrate from stable observations."""

    def __init__(
        self,
        output_size,
        cv2_module=cv2,
        expected_ids=EXPECTED_MARKER_IDS,
        corner_ids=CALIBRATION_CORNER_IDS,
        memory_seconds=MEMORY_SECONDS,
        observation_window=OBSERVATION_WINDOW,
        minimum_observations=MINIMUM_OBSERVATIONS,
        association_radius_rate=0.05,
        velocity_smoothing=0.5,
        max_velocity_rate=2.0,
        prediction_window_seconds=1.0,
        carriage_id=4,
        auto_confirm=True,
        auto_confirm_seconds=2.0,
    ):
        if not math.isfinite(float(association_radius_rate)) or association_radius_rate <= 0:
            raise ValueError("Association radius rate must be positive")
        if not 0.0 <= float(velocity_smoothing) <= 1.0:
            raise ValueError("Velocity smoothing must be between 0 and 1")
        if not math.isfinite(float(max_velocity_rate)) or max_velocity_rate <= 0:
            raise ValueError("Maximum velocity rate must be positive")
        if (
            not math.isfinite(float(prediction_window_seconds))
            or prediction_window_seconds < 0
        ):
            raise ValueError("Prediction window cannot be negative")
        if (
            not math.isfinite(float(auto_confirm_seconds))
            or auto_confirm_seconds < 0
        ):
            raise ValueError("Auto-confirm delay cannot be negative")
        self.cv2 = cv2_module
        self.expected_ids = tuple(expected_ids)
        self.corner_ids = tuple(corner_ids)
        self.calibration_ids = self.corner_ids
        self.carriage_id = int(carriage_id)
        self.output_size = output_size
        self.memory_seconds = memory_seconds
        self.observation_window = observation_window
        self.minimum_observations = minimum_observations
        self.association_radius_rate = float(association_radius_rate)
        self.velocity_smoothing = float(velocity_smoothing)
        self.max_velocity_rate = float(max_velocity_rate)
        self.prediction_window_seconds = float(prediction_window_seconds)
        self.memory = {}
        self.tracks = {marker_id: None for marker_id in self.expected_ids}
        self.observations = {
            marker_id: deque(maxlen=observation_window)
            for marker_id in self.expected_ids
        }
        self.corner_observations = {
            marker_id: deque(maxlen=observation_window)
            for marker_id in self.expected_ids
        }
        self.reliability_samples = {
            marker_id: deque(maxlen=RELIABILITY_WINDOW)
            for marker_id in self.expected_ids
        }
        self.movement_samples = {
            marker_id: deque(maxlen=observation_window)
            for marker_id in self.calibration_ids
        }
        self.calibration_candidates = {}
        self.calibration = None
        self.calibration_sources = None
        self.calibration_output_size = output_size
        self.calibration_confirmed = False
        self.auto_confirm = bool(auto_confirm)
        self.auto_confirm_seconds = float(auto_confirm_seconds)
        self._pending_since = None
        self._last_confirm_at = None

    @property
    def tracked_ids(self):
        """Only the carriage matters once the human has locked calibration."""
        if self.calibration_confirmed:
            return (self.carriage_id,)
        return self.expected_ids

    def confirm_calibration(self):
        """Lock the current homography.

        Returns False when no calibration exists yet.  Corner markers stay
        detected afterwards, but only to notice movement that unlocks again.
        """
        if self.calibration is None or self.calibration_sources is None:
            return False
        self.calibration_confirmed = True
        for marker_id in self.corner_ids:
            self.memory.pop(marker_id, None)
            self.tracks[marker_id] = None
        return True

    def _auto_confirm_if_ready(self, now):
        # Corner markers only need to establish the homography.  Once it exists,
        # latch it after the settle delay even if a corner is momentarily missing;
        # afterwards only the carriage is tracked and corners may fluctuate freely.
        if not self.auto_confirm:
            return
        if self.calibration is None or self.calibration_confirmed:
            self._pending_since = None
            return
        if self._pending_since is None:
            self._pending_since = now
            return
        if now - self._pending_since < self.auto_confirm_seconds:
            return
        if (
            self._last_confirm_at is not None
            and now - self._last_confirm_at < self.auto_confirm_seconds
        ):
            return
        if self.confirm_calibration():
            self._last_confirm_at = now
            self._pending_since = None

    def import_calibration(self, payload):
        """Restore a saved calibration as a locked homography and cutout."""
        normalized = normalize_calibration(payload)
        self.calibration = np.asarray(normalized["homography"], dtype=np.float64)
        self.calibration_sources = {
            marker_id: np.asarray(position, dtype=np.float32)
            for marker_id, position in normalized["sources"].items()
        }
        self.calibration_output_size = normalized["output_size"]
        self.output_size = normalized["output_size"]
        self.calibration_confirmed = True
        for marker_id in self.corner_ids:
            self.memory.pop(marker_id, None)
            self.tracks[marker_id] = None
        for samples in self.observations.values():
            samples.clear()
        for samples in self.corner_observations.values():
            samples.clear()
        for samples in self.movement_samples.values():
            samples.clear()
        for samples in self.reliability_samples.values():
            samples.clear()
        return True

    @staticmethod
    def _center(corners):
        return np.asarray(corners, dtype=np.float32).reshape(-1, 2).mean(axis=0)

    def _stable_position(self, marker_id, consistency_radius):
        samples = [
            sample for sample in self.observations[marker_id] if sample is not None
        ]
        if len(samples) < self.minimum_observations:
            return None
        positions = np.asarray(samples, dtype=np.float32)
        median = np.median(positions, axis=0)
        distances = np.linalg.norm(positions - median, axis=1)
        inliers = positions[distances <= consistency_radius]
        if len(inliers) < self.minimum_observations:
            return None
        return np.median(inliers, axis=0)

    def _stable_corners(self, marker_id, consistency_radius):
        samples = [
            (position, corners)
            for position, corners in zip(
                self.observations[marker_id],
                self.corner_observations[marker_id],
            )
            if position is not None and corners is not None
        ]
        if len(samples) < self.minimum_observations:
            return None
        positions = np.asarray([position for position, _ in samples], dtype=np.float32)
        median = np.median(positions, axis=0)
        inlier_indices = np.flatnonzero(
            np.linalg.norm(positions - median, axis=1) <= consistency_radius
        )
        if len(inlier_indices) < self.minimum_observations:
            return None
        inlier_corners = np.asarray(
            [samples[index][1] for index in inlier_indices],
            dtype=np.float32,
        )
        return np.median(inlier_corners, axis=0)

    def _reset_calibration_candidate(self, marker_id):
        self.calibration_candidates.pop(marker_id, None)
        self.observations[marker_id].clear()
        self.corner_observations[marker_id].clear()
        self.memory.pop(marker_id, None)
        self.tracks[marker_id] = None

    def calibration_candidate_summary(self):
        return {
            int(marker_id): {
                "stable": bool(candidate["stable"]),
                "center": np.asarray(candidate["center"], dtype=np.float32).copy(),
                "last_seen": float(candidate["last_seen"]),
            }
            for marker_id, candidate in self.calibration_candidates.items()
        }

    def _update_calibration_candidates(self, live, live_corners, frame_shape, now):
        diagonal = math.hypot(frame_shape[1], frame_shape[0])
        consistency_radius = max(6.0, diagonal * 0.005)
        movement_threshold = max(12.0, diagonal * 0.02)
        for marker_id in self.calibration_ids:
            if marker_id not in live or marker_id not in live_corners:
                continue
            center = np.asarray(live[marker_id], dtype=np.float32).reshape(2).copy()
            corners = (
                np.asarray(live_corners[marker_id], dtype=np.float32)
                .reshape(-1, 2)
                .copy()
            )
            candidate = self.calibration_candidates.get(marker_id)
            if candidate is not None:
                distance = float(
                    np.linalg.norm(
                        center - np.asarray(candidate["center"], dtype=np.float32)
                    )
                )
                if distance > movement_threshold:
                    self._reset_calibration_candidate(marker_id)
                    candidate = None
            if candidate is None:
                candidate = {
                    "center": center.copy(),
                    "corners": corners.copy(),
                    "samples": [],
                    "stable": False,
                    "last_seen": now,
                }
                self.calibration_candidates[marker_id] = candidate
            candidate["samples"].append((center, corners))
            if len(candidate["samples"]) > self.observation_window:
                candidate["samples"].pop(0)
            candidate["last_seen"] = now
            positions = np.asarray(
                [sample_center for sample_center, _ in candidate["samples"]],
                dtype=np.float32,
            )
            median = np.median(positions, axis=0)
            inlier_indices = np.flatnonzero(
                np.linalg.norm(positions - median, axis=1) <= consistency_radius
            )
            if len(inlier_indices) >= self.minimum_observations:
                inlier_centers = positions[inlier_indices]
                inlier_corners = np.asarray(
                    [candidate["samples"][index][1] for index in inlier_indices],
                    dtype=np.float32,
                )
                candidate["center"] = np.median(inlier_centers, axis=0).astype(np.float32)
                candidate["corners"] = np.median(inlier_corners, axis=0).astype(np.float32)
                candidate["samples"] = [
                    candidate["samples"][index] for index in inlier_indices
                ]
                candidate["stable"] = True

    def _make_calibration(self, frame_shape):
        if self.calibration_confirmed:
            return
        diagonal = math.hypot(frame_shape[1], frame_shape[0])
        consistency_radius = max(6.0, diagonal * 0.005)
        persistent = {
            marker_id: self.calibration_candidates.get(marker_id)
            for marker_id in self.corner_ids
        }
        if all(
            candidate is not None and candidate["stable"]
            for candidate in persistent.values()
        ):
            positions = {
                marker_id: candidate["center"]
                for marker_id, candidate in persistent.items()
            }
            marker_corners = {
                marker_id: candidate["corners"]
                for marker_id, candidate in persistent.items()
            }
        else:
            positions = {
                marker_id: self._stable_position(marker_id, consistency_radius)
                for marker_id in self.corner_ids
            }
            if any(position is None for position in positions.values()):
                return

            marker_corners = {
                marker_id: self._stable_corners(marker_id, consistency_radius)
                for marker_id in self.corner_ids
            }
            if any(corners is None for corners in marker_corners.values()):
                return

        surface_center = np.mean(
            [positions[marker_id] for marker_id in self.corner_ids],
            axis=0,
        )
        source = []
        for marker_id in self.corner_ids:
            marker_center = positions[marker_id]
            outward_direction = marker_center - surface_center
            vertices = np.asarray(
                marker_corners[marker_id],
                dtype=np.float32,
            ).reshape(-1, 2)
            outer_vertex = np.argmax(
                (vertices - marker_center) @ outward_direction
            )
            source.append(vertices[outer_vertex])
        source = np.asarray(source, dtype=np.float32)
        width, height = self.output_size
        destination_corners = [
            (0, 0),
            (width - 1, 0),
            (width - 1, height - 1),
            (0, height - 1),
        ]
        homography = self.cv2.getPerspectiveTransform(
            source,
            np.asarray(destination_corners, dtype=np.float32),
        )
        if (
            not np.isfinite(homography).all()
            or abs(float(np.linalg.det(homography))) < 1e-12
        ):
            return

        self.calibration = homography
        self.calibration_output_size = self.output_size
        self.calibration_sources = {
            marker_id: positions[marker_id].copy()
            for marker_id in self.calibration_ids
        }

    def _invalidate_if_moved(self, live, live_corners, frame_shape, checked_ids=None):
        diagonal = math.hypot(frame_shape[1], frame_shape[0])
        movement_threshold = max(12.0, diagonal * 0.02)
        moved_corners = 0
        checked = (
            set(self.calibration_ids)
            if checked_ids is None
            else set(int(marker_id) for marker_id in checked_ids)
            & set(self.calibration_ids)
        )
        for marker_id in self.calibration_ids:
            if marker_id not in checked:
                continue
            center = live.get(marker_id)
            if center is None:
                self.movement_samples[marker_id].append(False)
            else:
                distance = np.linalg.norm(
                    center - self.calibration_sources[marker_id]
                )
                moved_now = bool(distance > movement_threshold)
                if moved_now:
                    self._reset_calibration_candidate(marker_id)
                self.movement_samples[marker_id].append(moved_now)
            if (
                sum(self.movement_samples[marker_id])
                >= self.minimum_observations
            ):
                moved_corners += 1
        # A single corner may flicker or produce a stray detection; only a board
        # that actually moved displaces most of the calibration corners together.
        if moved_corners < max(2, len(self.corner_ids) - 1):
            return False
        self.calibration = None
        self.calibration_sources = None
        self.calibration_output_size = self.output_size
        self.calibration_confirmed = False
        for corner_id in self.corner_ids:
            self.memory.pop(corner_id, None)
            self.tracks[corner_id] = None
        for samples in self.observations.values():
            samples.clear()
        for samples in self.corner_observations.values():
            samples.clear()
        for samples in self.movement_samples.values():
            samples.clear()
        for observed_id, position in live.items():
            if observed_id in self.observations:
                self.observations[observed_id].append(position.copy())
                self.corner_observations[observed_id].append(
                    live_corners[observed_id].copy()
                )
        return True

    def _update_tracks(self, live, live_corners, frame_shape, now, tracked_ids=None):
        """Associate fresh detections by ID and coast tracks through misses.

        A detection is accepted only when it lands near the position predicted
        from the track's recent velocity, so a marker cannot teleport.  Missed
        detections leave the track at its predicted position with ``is_live``
        false, which consumers may only use for a short, flagged grace period.
        """
        tracked_ids = self.expected_ids if tracked_ids is None else tracked_ids
        diagonal = math.hypot(frame_shape[1], frame_shape[0])
        radius = max(20.0, diagonal * self.association_radius_rate)
        max_speed = diagonal * self.max_velocity_rate
        for marker_id in tracked_ids:
            track = self.tracks.get(marker_id)
            raw_center = live.get(marker_id)
            raw_corners = live_corners.get(marker_id)

            predicted_center = None
            dt = 0.0
            if track is not None:
                dt = now - track.last_seen
                if 0.0 < dt <= self.prediction_window_seconds:
                    predicted_center = track.center + track.velocity * dt
                else:
                    predicted_center = track.center.copy()

            accepted = raw_center is not None and (
                track is None
                or predicted_center is None
                or float(np.linalg.norm(raw_center - predicted_center)) <= radius
            )

            if accepted:
                center = np.asarray(raw_center, dtype=np.float32).copy()
                corners = np.asarray(raw_corners).copy()
                if track is not None and dt > 1e-3:
                    instantaneous = (center - predicted_center) / dt
                else:
                    instantaneous = np.zeros(2, dtype=np.float32)
                if track is not None:
                    velocity = (
                        self.velocity_smoothing * track.velocity
                        + (1.0 - self.velocity_smoothing) * instantaneous
                    )
                else:
                    velocity = np.zeros(2, dtype=np.float32)
                speed = float(np.linalg.norm(velocity))
                if speed > max_speed and speed > 0.0:
                    velocity = velocity * (max_speed / speed)
                self.tracks[marker_id] = MarkerTrack(
                    marker_id=marker_id,
                    center=center,
                    corners=corners,
                    velocity=velocity,
                    last_seen=now,
                    age=0.0,
                    is_live=True,
                )
            elif track is not None:
                center = predicted_center.copy()
                displacement = center - track.center
                self.tracks[marker_id] = MarkerTrack(
                    marker_id=marker_id,
                    center=center,
                    corners=track.corners + displacement,
                    velocity=track.velocity,
                    last_seen=track.last_seen,
                    age=max(0.0, now - track.last_seen),
                    is_live=False,
                )

    def update(self, corners, ids, rejected_count, frame_shape, now=None, checked_ids=None):
        now = time.monotonic() if now is None else now
        live = {}
        live_corners = {}
        if ids is not None:
            for marker_corners, marker_id in zip(
                corners, np.asarray(ids).reshape(-1)
            ):
                marker_id = int(marker_id)
                if marker_id not in self.observations:
                    continue
                center = self._center(marker_corners)
                live[marker_id] = center
                live_corners[marker_id] = np.asarray(marker_corners).copy()
                if marker_id in self.tracked_ids:
                    self.memory[marker_id] = MarkerMemory(
                        center=center.copy(),
                        corners=np.asarray(marker_corners).copy(),
                        last_seen=now,
                    )

        for marker_id in self.tracked_ids:
            self.reliability_samples[marker_id].append(marker_id in live)
            self.observations[marker_id].append(
                live[marker_id].copy() if marker_id in live else None
            )
            self.corner_observations[marker_id].append(
                live_corners[marker_id].copy() if marker_id in live else None
            )

        for marker_id, remembered in list(self.memory.items()):
            if now - remembered.last_seen > self.memory_seconds:
                del self.memory[marker_id]

        self._update_tracks(
            live,
            live_corners,
            frame_shape,
            now,
            tracked_ids=self.tracked_ids,
        )

        moved = False
        if self.calibration is not None:
            moved = self._invalidate_if_moved(
                live, live_corners, frame_shape, checked_ids=checked_ids
            )
        self._update_calibration_candidates(live, live_corners, frame_shape, now)
        if self.calibration is None and not moved:
            self._make_calibration(frame_shape)
        if moved:
            self._pending_since = None
        self._auto_confirm_if_ready(now)

        missing = tuple(
            marker_id for marker_id in self.tracked_ids if marker_id not in live
        )
        remembered = {
            marker_id: self.memory[marker_id]
            for marker_id in missing
            if marker_id in self.memory
        }
        reliability = {
            marker_id: (
                sum(self.reliability_samples[marker_id])
                / len(self.reliability_samples[marker_id])
                if self.reliability_samples[marker_id]
                else 0.0
            )
            for marker_id in self.tracked_ids
        }
        observation_counts = {
            marker_id: sum(
                sample is not None for sample in self.observations[marker_id]
            )
            for marker_id in self.tracked_ids
        }
        tracks = {
            marker_id: self.tracks[marker_id]
            for marker_id in self.tracked_ids
            if self.tracks.get(marker_id) is not None
        }
        return TrackerResult(
            live=live,
            live_corners=live_corners,
            remembered=remembered,
            tracks=tracks,
            missing=missing,
            reliability=reliability,
            rejected_count=rejected_count,
            calibrated=self.calibration is not None,
            calibration_observations=observation_counts,
            calibration=self.calibration,
            calibration_confirmed=self.calibration_confirmed,
            calibration_pending=(
                self.calibration is not None and not self.calibration_confirmed
            ),
            tracked_ids=self.tracked_ids,
            output_size=(
                self.calibration_output_size
                if self.calibration is not None
                else self.output_size
            ),
        )
