"""ArUco and ROI-assisted marker detection."""

from dataclasses import replace

import cv2
import numpy as np

from vision.detection import subpixel as subpixel_refiner
from vision.detection.geometric import (
    DetectionConfig,
    _candidate_area,
    _candidate_compactness,
    _confirmed_candidates,
    _odd,
    assign_corner_ids_by_position,
    choose_detection_candidates,
    detection_scale,
    find_marker_squares,
    select_geometric_candidates,
)
from vision.roi import RoiConfig, _box_for_points
from vision.tracking.calibration import (
    BASE_DETECTION_EDGE,
    CALIBRATION_CORNER_IDS,
    EXPECTED_MARKER_IDS,
)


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
    # recorded footage; 0.5 fails to decode a single corrupted data cell
    # (test_noisy_marker_2_needs_full_error_correction).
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
        # (gray_crop, box) for marker 4 from the latest geometric detect,
        # so pose refinement can reuse it instead of grayscaling again.
        self.last_carriage_gray = None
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
        gray = frame if len(np.asarray(frame).shape) == 2 else self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2GRAY)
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
        self.last_carriage_gray = None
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
        frame_array = np.asarray(frame)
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
            # Grayscale only the ROI crop, not the whole frame.
            bx, by, bw, bh = box
            gray = subpixel_refiner._to_grayscale(
                frame_array[by:by + bh, bx:bx + bw]
            )
            if marker_id == 4:
                self.last_carriage_gray = (gray, box)
            offset = np.asarray([bx, by], dtype=np.float64)
            points = np.asarray(prior - offset, dtype=np.float32).reshape(-1, 1, 2)
            self.cv2.cornerSubPix(gray, points, (window, window), (0, 0), criteria)
            corners = points.reshape(4, 2).astype(np.float64) + offset
            shift = float(np.linalg.norm(corners - prior, axis=1).max())
            prior_confirmed = False
            if shift > max_shift and marker_id != 4:
                # cornerSubPix can walk onto the marker's inner pattern even
                # when the prior corners are already correct (measured on
                # real footage: the expensive fallback then moves the
                # corners a median of 0.0px, on 62% of frames). Corner
                # markers only watch for board movement, so prior corners
                # whose edges still sit on the dark-to-light transition
                # (confirm_marker_edges vouches for them within a few
                # pixels) are good enough; a marker that really moved
                # fails that check and still gets the full fallback below.
                # The carriage keeps the fallback because its corners feed
                # pose refinement.
                if subpixel_refiner.confirm_marker_edges(gray, prior - offset):
                    prior_confirmed = True
                    corners = prior.copy()
                    refinement = {
                        "success": True,
                        "reason": "prior edges confirmed; cornerSubPix diverged",
                        "corners": corners.copy(),
                    }
            if shift > max_shift and not prior_confirmed:
                result = subpixel_refiner.locate_square_in_box(
                    gray, (0, 0, bw, bh), approx_corners=prior - offset,
                    config=refiner_cfg,
                )
                if result.corners is not None:
                    result = replace(
                        result,
                        corners=np.asarray(result.corners, dtype=np.float64) + offset,
                    )
                refinement = {
                    "success": bool(result.success and result.corners is not None),
                    "reason": getattr(result, "reason", ""),
                    "corners": prior.copy(),
                }
                if result.corners is not None:
                    refinement["corners"] = np.asarray(result.corners, dtype=np.float64).reshape(-1, 2).copy()
                corners = refinement["corners"]
            elif not prior_confirmed:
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
                measured = subpixel_refiner.confirm_black_white_marker(
                    gray, corners - offset
                )
                accepted = measured.confirmed or subpixel_refiner.confirm_dark_border(
                    gray, corners - offset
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
            slot_bounds = {
                marker_id: (
                    index * slot_width,
                    index * slot_width + crop.shape[1],
                    slot_height,
                )
                for index, (marker_id, _prior, _x, _y, crop) in enumerate(valid)
            }

            def inside_slot(candidate, marker_id):
                bounds = slot_bounds.get(marker_id)
                if bounds is None:
                    return False
                left, right, height = bounds
                points = np.asarray(candidate, dtype=np.float64).reshape(4, 2)
                return bool(
                    np.all(points[:, 0] >= left)
                    and np.all(points[:, 0] <= right)
                    and np.all(points[:, 1] >= 0.0)
                    and np.all(points[:, 1] <= height)
                )

            montage_corners, montage_ids, _rejected = self._detect_aruco(
                montage,
                scale=scale,
                candidate_filter=inside_slot,
                keep_all_candidates=True,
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
                best = None
                for candidate in by_id.get(marker_id, ()):
                    if not inside_slot(candidate, marker_id):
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

    def _detect_aruco(
        self, frame, scale=None, candidate_filter=None, keep_all_candidates=False
    ):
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
                    candidate = np.asarray(corner).copy()
                    if candidate_filter is not None and not candidate_filter(
                        candidate, marker_id
                    ):
                        continue
                    candidates.setdefault(marker_id, []).append(candidate)

            if self.expected_ids.issubset(candidates):
                break

        if keep_all_candidates:
            entries = [
                (corner, marker_id)
                for marker_id, options in sorted(candidates.items())
                for corner in options
            ]
            ids = np.asarray(
                [marker_id for _corner, marker_id in entries], dtype=np.int32
            ).reshape(-1, 1)
            return [corner for corner, _mid in entries], ids if ids.size else None, len(rejected)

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

