"""Subpixel edge-line refinement for a detected square marker.

ArUco already refines corner locations, but a marker corner is a single point
and is sensitive to noise.  This module samples the marker's four outer edges,
locates each black/white transition with subpixel gradient interpolation, fits
a straight line to each edge, and intersects adjacent lines to recover refined
corners.  The refined corners are intended for measurements such as centre and
inclination; a failed refinement simply falls back to the ArUco corners.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class SubpixelRefinerConfig:
    """Sampling and acceptance settings for edge-line refinement."""

    enabled: bool = True
    samples_per_edge: int = 24
    search_radius_px: float = 2.5
    scan_step_px: float = 0.25
    min_gradient: float = 15.0
    min_inliers_per_edge: int = 6
    max_fit_error_px: float = 1.5
    max_corner_shift_px: float = 3.0
    edge_margin: float = 0.12
    min_edge_length_px: float = 8.0

    def __post_init__(self):
        if int(self.samples_per_edge) < 4:
            raise ValueError("At least four samples per edge are required")
        if not math.isfinite(self.search_radius_px) or self.search_radius_px <= 0:
            raise ValueError("Search radius must be a finite positive number")
        if not math.isfinite(self.scan_step_px) or self.scan_step_px <= 0:
            raise ValueError("Scan step must be a finite positive number")
        if not math.isfinite(self.min_gradient) or self.min_gradient < 0:
            raise ValueError("Minimum gradient cannot be negative")
        if not 2 <= int(self.min_inliers_per_edge) <= int(self.samples_per_edge):
            raise ValueError("Minimum inliers must be between 2 and samples_per_edge")
        if not math.isfinite(self.max_fit_error_px) or self.max_fit_error_px <= 0:
            raise ValueError("Maximum fit error must be a finite positive number")
        if not math.isfinite(self.max_corner_shift_px) or self.max_corner_shift_px <= 0:
            raise ValueError("Maximum corner shift must be a finite positive number")
        if not 0.0 <= float(self.edge_margin) < 0.5:
            raise ValueError("Edge margin must be in [0, 0.5)")
        if not math.isfinite(self.min_edge_length_px) or self.min_edge_length_px <= 0:
            raise ValueError("Minimum edge length must be a finite positive number")


@dataclass(frozen=True)
class SubpixelRefinement:
    success: bool
    corners: np.ndarray | None = None
    rms_error_px: float | None = None
    edge_rms_px: tuple = ()
    max_corner_shift_px: float | None = None
    reason: str = ""


@dataclass(frozen=True)
class _FittedLine:
    point: np.ndarray
    direction: np.ndarray
    rms_error_px: float
    inlier_fraction: float


@dataclass(frozen=True)
class MarkerContrast:
    confirmed: bool
    border_median: float
    inner_median: float
    contrast: float
    reason: str = ""


def confirm_black_white_marker(
    gray,
    corners,
    size=64,
    border_fraction=0.18,
    inner_fraction=0.55,
    min_contrast=40.0,
    max_border_median=150.0,
    min_inner_median=110.0,
):
    try:
        image = _to_grayscale(gray)
    except (TypeError, ValueError):
        return MarkerContrast(False, 0.0, 0.0, 0.0, "invalid frame")

    points = np.asarray(corners, dtype=np.float64)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        return MarkerContrast(False, 0.0, 0.0, 0.0, "invalid corners")

    ordered = order_corners_by_position(points).astype(np.float32)
    destination = np.asarray(
        [[0.0, 0.0], [size - 1, 0.0], [size - 1, size - 1], [0.0, size - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(ordered, destination)
    if transform is None:
        return MarkerContrast(False, 0.0, 0.0, 0.0, "invalid transform")

    warped = cv2.warpPerspective(
        image,
        transform,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255.0,
    )
    axis = np.linspace(0.0, 1.0, size, dtype=np.float64)
    xx, yy = np.meshgrid(axis, axis)
    border = (
        (xx < border_fraction)
        | (xx > 1.0 - border_fraction)
        | (yy < border_fraction)
        | (yy > 1.0 - border_fraction)
    )
    inner_half = inner_fraction / 2.0
    inner = (
        (xx >= 0.5 - inner_half)
        & (xx <= 0.5 + inner_half)
        & (yy >= 0.5 - inner_half)
        & (yy <= 0.5 + inner_half)
    )
    if not np.any(border) or not np.any(inner):
        return MarkerContrast(False, 0.0, 0.0, 0.0, "invalid sample masks")

    border_median = float(np.median(warped[border]))
    inner_median = float(np.median(warped[inner]))
    contrast = inner_median - border_median
    if border_median > max_border_median:
        return MarkerContrast(False, border_median, inner_median, contrast, "border not dark")
    if inner_median < min_inner_median:
        return MarkerContrast(False, border_median, inner_median, contrast, "inner not light")
    if contrast < min_contrast:
        return MarkerContrast(False, border_median, inner_median, contrast, "low contrast")
    return MarkerContrast(True, border_median, inner_median, contrast, "")


def _failure(reason):
    return SubpixelRefinement(success=False, reason=reason)


def _to_grayscale(frame):
    image = np.asarray(frame)
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("Frame must be grayscale, BGR, or BGRA")
    return np.asarray(gray, dtype=np.float32)


def _bilinear(image, x, y):
    height, width = image.shape
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= 0.0)
        & (y >= 0.0)
        & (x <= width - 1.0)
        & (y <= height - 1.0)
    )
    clipped_x = np.clip(x, 0.0, width - 1.0)
    clipped_y = np.clip(y, 0.0, height - 1.0)
    x0 = np.floor(clipped_x).astype(np.int32)
    y0 = np.floor(clipped_y).astype(np.int32)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = clipped_x - x0
    fy = clipped_y - y0
    top = image[y0, x0] * (1.0 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1.0 - fx) + image[y1, x1] * fx
    return top * (1.0 - fy) + bottom * fy, valid


def _scan_offsets(config):
    reach = max(1, int(math.ceil(config.search_radius_px / config.scan_step_px)))
    return np.linspace(
        -config.search_radius_px,
        config.search_radius_px,
        2 * reach + 1,
    )


def _edge_points(gray, p0, p1, config):
    edge = p1 - p0
    length = float(np.linalg.norm(edge))
    if length < config.min_edge_length_px:
        return None, "marker edge too short"

    tangent = edge / length
    normal = np.asarray([-tangent[1], tangent[0]], dtype=np.float64)
    fractions = np.linspace(
        config.edge_margin,
        1.0 - config.edge_margin,
        config.samples_per_edge,
    )
    base = p0[None, :] + fractions[:, None] * edge[None, :]
    offsets = _scan_offsets(config)
    spacing = float(offsets[1] - offsets[0])
    xs = base[:, 0, None] + offsets[None, :] * normal[0]
    ys = base[:, 1, None] + offsets[None, :] * normal[1]
    intensities, valid = _bilinear(gray, xs, ys)

    points = []
    for sample_index in range(base.shape[0]):
        if not np.all(valid[sample_index]):
            continue
        gradient = np.gradient(intensities[sample_index], offsets)
        magnitude = np.abs(gradient)
        candidates = []
        for peak_index in range(1, len(offsets) - 1):
            value = magnitude[peak_index]
            if value < config.min_gradient:
                continue
            if value >= magnitude[peak_index - 1] and value >= magnitude[peak_index + 1]:
                candidates.append(peak_index)
        if not candidates:
            continue
        peak_index = min(candidates, key=lambda index: abs(offsets[index]))
        delta = 0.0
        if 0 < peak_index < len(offsets) - 1:
            left = magnitude[peak_index - 1]
            centre = magnitude[peak_index]
            right = magnitude[peak_index + 1]
            denominator = left - 2.0 * centre + right
            if abs(denominator) > 1e-9:
                delta = 0.5 * (left - right) / denominator
                delta = float(np.clip(delta, -0.5, 0.5))
        offset = offsets[peak_index] + delta * spacing
        points.append(base[sample_index] + offset * normal)

    if not points:
        return None, "no sharp edge transitions found"
    return np.asarray(points, dtype=np.float64), ""


def _fit_line(points, config):
    if len(points) < config.min_inliers_per_edge:
        return None
    centroid = points.mean(axis=0)
    centred = points - centroid
    if float(np.linalg.norm(centred)) < 1e-9:
        return None
    _, _, right_vectors = np.linalg.svd(centred, full_matrices=False)
    direction = right_vectors[0]
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)

    residuals = np.abs(centred @ normal)
    median = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - median)))
    sigma = 1.4826 * mad
    cutoff = max(0.5, min(config.max_fit_error_px, median + 3.0 * sigma))
    inlier_mask = residuals <= cutoff
    inliers = points[inlier_mask]
    if len(inliers) < config.min_inliers_per_edge:
        return None

    centroid = inliers.mean(axis=0)
    centred = inliers - centroid
    _, _, right_vectors = np.linalg.svd(centred, full_matrices=False)
    direction = right_vectors[0]
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    residuals = np.abs(centred @ normal)
    rms_error = float(np.sqrt(np.mean(residuals**2)))
    if rms_error > config.max_fit_error_px:
        return None

    return _FittedLine(
        point=centroid,
        direction=direction,
        rms_error_px=rms_error,
        inlier_fraction=len(inliers) / len(points),
    )


def _cross2d(first, second):
    return float(first[0] * second[1] - first[1] * second[0])


def _intersect(first, second):
    denominator = _cross2d(first.direction, second.direction)
    if abs(denominator) < 1e-6:
        return None
    offset = second.point - first.point
    distance = _cross2d(offset, second.direction) / denominator
    point = first.point + distance * first.direction
    if not np.isfinite(point).all():
        return None
    return point


def _is_convex(points):
    if not np.isfinite(points).all():
        return False
    signs = []
    for index in range(4):
        previous = points[index] - points[(index - 1) % 4]
        following = points[(index + 1) % 4] - points[index]
        signs.append(_cross2d(previous, following))
    return all(value > 1e-9 for value in signs) or all(
        value < -1e-9 for value in signs
    )


def _order_corners(points):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    order = np.argsort(angles)
    ordered = pts[order]
    # Ensure positive orientation and stable start (smallest y+x).
    if _signed_area(ordered) < 0:
        ordered = ordered[[0, 3, 2, 1]]
    start = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    return np.roll(ordered, -start, axis=0)


def _signed_area(points):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    area = 0.0
    for index in range(len(pts)):
        x1, y1 = pts[index]
        x2, y2 = pts[(index + 1) % len(pts)]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def _close_square(points):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape == (4, 2):
        return _order_corners(pts)
    if pts.shape[0] < 3:
        return None
    # Parallelogram closure from any 3 points: p4 = p1 + p3 - p2.
    ordered = _order_corners(pts[:3])
    fourth = ordered[0] + ordered[2] - ordered[1]
    return _order_corners(np.vstack((ordered, fourth[None, :])))


def _largest_quadrilateral(gray):
    image = np.asarray(gray)
    if image.ndim != 2:
        image = _to_grayscale(image)
    else:
        image = np.asarray(image, dtype=np.uint8)
    blur = cv2.GaussianBlur(image, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = image.shape
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0.0
    for contour in contours:
        area = abs(float(cv2.contourArea(contour)))
        if area < 64.0 or area <= best_area:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0.0:
            continue
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            corners = _order_corners(approx.reshape(4, 2).astype(np.float64))
            # Ignore degenerate quads that are basically the whole crop.
            if (corners[:, 0].max() - corners[:, 0].min()) > w - 4 and (
                corners[:, 1].max() - corners[:, 1].min()
            ) > h - 4:
                continue
            best = corners
            best_area = area
            continue
        rect = cv2.minAreaRect(contour)
        corners = _order_corners(cv2.boxPoints(rect).astype(np.float64))
        if (corners[:, 0].max() - corners[:, 0].min()) < 8 or (
            corners[:, 1].max() - corners[:, 1].min()
        ) < 8:
            continue
        best = corners
        best_area = area
    if best is not None:
        # Inset slightly so edge samples lie inside the crop when contour touches border.
        centre = best.mean(axis=0)
        best = centre + (best - centre) * 0.96
        best[:, 0] = np.clip(best[:, 0], 1.0, w - 2.0)
        best[:, 1] = np.clip(best[:, 1], 1.0, h - 2.0)
        return best
    margin_x = max(4, int(w * 0.15))
    margin_y = max(4, int(h * 0.15))
    if w - 2 * margin_x < 8 or h - 2 * margin_y < 8:
        return None
    return np.asarray(
        [
            [margin_x, margin_y],
            [w - margin_x - 1, margin_y],
            [w - margin_x - 1, h - margin_y - 1],
            [margin_x, h - margin_y - 1],
        ],
        dtype=np.float64,
    )


def scaled_config(
    search_radius_px=2.5,
    max_corner_shift_px=3.0,
    base_resolution=960,
    target_resolution=1440,
    **overrides,
):
    scale = float(target_resolution) / float(base_resolution)
    values = {
        "search_radius_px": float(search_radius_px) * scale,
        "max_corner_shift_px": float(max_corner_shift_px) * scale,
    }
    values.update(overrides)
    return SubpixelRefinerConfig(**values)


def adaptive_config(
    frame_shape,
    search_radius_px=2.5,
    max_corner_shift_px=3.0,
    base_resolution=960,
    **overrides,
):
    """Scale every pixel-based refinement setting to the frame resolution."""
    scale = max(
        1.0,
        max(int(frame_shape[0]), int(frame_shape[1])) / float(base_resolution),
    )
    values = {
        "samples_per_edge": max(24, int(round(24 * scale))),
        "search_radius_px": float(search_radius_px) * scale,
        "scan_step_px": 0.25 * scale,
        "min_gradient": 15.0 / scale,
        "min_inliers_per_edge": max(6, int(round(6 * scale))),
        "max_fit_error_px": 1.5 * scale,
        "max_corner_shift_px": float(max_corner_shift_px) * scale,
        "min_edge_length_px": 8.0 * scale,
    }
    values.update(overrides)
    return SubpixelRefinerConfig(**values)


def refine_marker_corners(frame, corners, config=None):
    """Refine four marker corners from subpixel edge lines.

    Returns a :class:`SubpixelRefinement`.  On any failure the caller should
    keep using the original ArUco corners.
    """
    config = SubpixelRefinerConfig() if config is None else config
    if not isinstance(config, SubpixelRefinerConfig):
        raise TypeError("config must be a SubpixelRefinerConfig")
    if not config.enabled:
        return _failure("subpixel refinement disabled")

    points = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        return _failure("invalid marker corners")
    try:
        gray = _to_grayscale(frame)
    except (TypeError, ValueError):
        return _failure("invalid frame")

    lines = []
    edge_errors = []
    for index in range(4):
        edge_points, reason = _edge_points(
            gray,
            points[index],
            points[(index + 1) % 4],
            config,
        )
        if edge_points is None:
            return _failure(reason)
        line = _fit_line(edge_points, config)
        if line is None:
            return _failure("edge line fit failed")
        lines.append(line)
        edge_errors.append(line.rms_error_px)

    refined = np.empty((4, 2), dtype=np.float64)
    for index in range(4):
        corner = _intersect(lines[(index - 1) % 4], lines[index])
        if corner is None:
            return _failure("adjacent edge lines are parallel")
        refined[index] = corner

    if not _is_convex(refined):
        return _failure("refined corners are not convex")

    shifts = np.linalg.norm(refined - points, axis=1)
    max_shift = float(shifts.max())
    if max_shift > config.max_corner_shift_px:
        return _failure("refined corners moved too far")

    return SubpixelRefinement(
        success=True,
        corners=refined,
        rms_error_px=float(np.sqrt(np.mean(np.square(edge_errors)))),
        edge_rms_px=tuple(float(value) for value in edge_errors),
        max_corner_shift_px=max_shift,
    )


def locate_square_in_box(gray, box, approx_corners=None, config=None):
    """Locate a marker's outer black-square corners inside a frame box.

    `box` is (x, y, width, height) in frame coordinates. `approx_corners`, when
    provided, are 4 frame coordinates used as the initial edge locations. The
    returned corners are in frame coordinates.
    """
    config = SubpixelRefinerConfig() if config is None else config
    if not isinstance(config, SubpixelRefinerConfig):
        raise TypeError("config must be a SubpixelRefinerConfig")
    try:
        image = _to_grayscale(gray)
    except (TypeError, ValueError):
        return _failure("invalid frame")

    if box is None or len(box) != 4:
        return _failure("invalid box")
    x, y, width, height = (int(round(value)) for value in box)
    h, w = image.shape
    x0 = max(0, min(x, w - 1))
    y0 = max(0, min(y, h - 1))
    x1 = max(x0 + 2, min(x + width, w))
    y1 = max(y0 + 2, min(y + height, h))
    crop = image[y0:y1, x0:x1]
    if crop.shape[0] < 8 or crop.shape[1] < 8:
        return _failure("box too small")

    configs = [config]
    wider = SubpixelRefinerConfig(
        enabled=config.enabled,
        samples_per_edge=max(config.samples_per_edge, 32),
        search_radius_px=max(config.search_radius_px, 5.0),
        scan_step_px=config.scan_step_px,
        min_gradient=max(5.0, config.min_gradient * 0.7),
        min_inliers_per_edge=min(4, config.min_inliers_per_edge),
        max_fit_error_px=max(config.max_fit_error_px, 2.0),
        max_corner_shift_px=max(config.max_corner_shift_px, 8.0),
        edge_margin=config.edge_margin,
        min_edge_length_px=config.min_edge_length_px,
    )
    if wider != config:
        configs.append(wider)

    candidates = []
    if approx_corners is None:
        base = _largest_quadrilateral(crop)
        if base is None:
            return _failure("no quadrilateral found")
        centre = base.mean(axis=0)
        for scale in (0.96, 1.0, 0.92, 0.88, 1.04):
            cand = centre + (base - centre) * scale
            cand[:, 0] = np.clip(cand[:, 0], 2.0, crop.shape[1] - 3.0)
            cand[:, 1] = np.clip(cand[:, 1], 2.0, crop.shape[0] - 3.0)
            candidates.append(cand)
    else:
        approx = np.asarray(approx_corners, dtype=np.float64).reshape(-1, 2)
        approx = approx - np.asarray([x0, y0], dtype=np.float64)
        if approx.shape[0] != 4:
            approx = _close_square(approx)
        if approx is None or approx.shape != (4, 2):
            return _failure("invalid approx corners")
        approx = _order_corners(approx)
        approx[:, 0] = np.clip(approx[:, 0], 2.0, crop.shape[1] - 3.0)
        approx[:, 1] = np.clip(approx[:, 1], 2.0, crop.shape[0] - 3.0)
        candidates.append(approx)

    best = None
    for cfg in configs:
        for approx in candidates:
            current = approx
            result = None
            for _ in range(4):
                result = refine_marker_corners(crop, current, cfg)
                if not result.success or result.corners is None:
                    break
                next_corners = np.asarray(result.corners, dtype=np.float64)
                if np.linalg.norm(next_corners - current) < 0.05:
                    current = next_corners
                    break
                current = next_corners
            if result is not None and result.success and result.corners is not None:
                return SubpixelRefinement(
                    success=True,
                    corners=np.asarray(current, dtype=np.float64) + np.asarray([x0, y0], dtype=np.float64),
                    rms_error_px=result.rms_error_px,
                    edge_rms_px=result.edge_rms_px,
                    max_corner_shift_px=result.max_corner_shift_px,
                    reason="",
                )
            if result is not None:
                best = result

    return best if best is not None else _failure("no quadrilateral found")


def order_corners_by_position(corners):
    """Order 4 corners statelessly by image position.

    Returns corners in order: TL, TR, BR, BL.
    """
    pts = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        raise ValueError("corners must be a finite (4, 2) array")
    sums = pts[:, 0] + pts[:, 1]
    diffs = pts[:, 1] - pts[:, 0]
    tl = pts[int(np.argmin(sums))]
    br = pts[int(np.argmax(sums))]
    tr = pts[int(np.argmin(diffs))]
    bl = pts[int(np.argmax(diffs))]
    ordered = np.asarray([tl, tr, br, bl], dtype=np.float64)
    # Guard against degenerate duplicate picks by falling back to geometric order.
    if len(np.unique(np.round(ordered, 6), axis=0)) != 4:
        ordered = _order_corners(pts)
    return ordered
