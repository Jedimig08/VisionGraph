"""Platform-independent detection, tracking, and pose pipeline."""

from dataclasses import dataclass
import math
import time

import numpy as np

from vision.detection import subpixel as subpixel_refiner
from vision.detection.aruco import (
    ArucoMarkerDetector,
    configure_aruco_params,
    merge_marker_ids,
)
from vision.detection.geometric import (
    _cluster_by_area,
    detection_scale,
    find_marker_squares,
    select_geometric_candidates,
)
from vision.roi import RoiConfig, _box_for_points, carriage_prior_from_corner_priors
from vision.tracking.calibration import CALIBRATION_CORNER_IDS, output_size_for_area
from vision.tracking.pose import PoseEstimator, PoseEstimatorConfig
from vision.tracking.tracker import MarkerTracker

SENTINEL_ORDER = (0, 1, 3, 2)
# Check one sentinel corner every this many frames, rotating the corner
# each check. The board does not move frame to frame, so checking every
# frame only burns detection time; at 30fps this still notices movement
# within about half a second and cycles all four corners in ~2 seconds.
SENTINEL_CHECK_INTERVAL_FRAMES = 15
SENTINEL_FULL_CHECK_FRAMES = 3
PRIOR_MISS_LIMIT = 5


@dataclass
class Step:
    """One processed frame: rich tracking and pose objects plus a sequence number."""

    result: object
    estimate: object
    seq: int
    now: float


def make_tracker(output_size, calibration=None):
    tracker = MarkerTracker(output_size=output_size)
    if calibration is not None:
        tracker.import_calibration(calibration)
    return tracker


def make_pose_estimator(area_width, area_height, output_size):
    return PoseEstimator(
        PoseEstimatorConfig(
            drawing_width_mm=area_width,
            drawing_height_mm=area_height,
            output_size=output_size,
        )
    )


def _roi_debug_candidates(candidates, clustered=None, assigned=None):
    clustered_ids = {id(candidate) for candidate in (clustered or [])}
    assigned_by_candidate = {
        id(candidate): int(marker_id)
        for marker_id, candidate in (assigned or {}).items()
    }
    entries = []
    by_candidate = {}
    for candidate in candidates:
        entry = {
            "corners": np.asarray(candidate["corners"], dtype=np.float64).reshape(-1, 2).copy(),
            "center": np.asarray(candidate["center"], dtype=np.float64).reshape(-1, 2).copy(),
            "area": float(candidate["area"]),
            "compactness": float(candidate.get("compactness", 0.0)),
            "confirmed": bool(candidate.get("confirmed", True)),
            "contrast": float(candidate.get("contrast", 0.0)),
            "border_median": float(candidate.get("border_median", 0.0)),
            "inner_median": float(candidate.get("inner_median", 0.0)),
            "reason": str(candidate.get("reason", "")),
            "area_ok": id(candidate) in clustered_ids,
            "assigned_id": assigned_by_candidate.get(id(candidate)),
            "refined": False,
        }
        entries.append(entry)
        by_candidate[id(candidate)] = entry
    return entries, by_candidate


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

    def __init__(
        self,
        area_width,
        area_height,
        calibration=None,
        roi_detection=False,
        previous_with_roi=False,
        geometric_detection=False,
        marker_size_ratio=1.8,
        sentinel_enabled=True,
    ):
        self.area_width = float(area_width)
        self.area_height = float(area_height)
        self.output_size = output_size_for_area(
            self.area_width, self.area_height
        )
        roi_config = RoiConfig(
            enabled=bool(roi_detection),
            previous_with_roi=bool(previous_with_roi),
            geometric_detection=bool(geometric_detection),
            marker_size_ratio=marker_size_ratio,
        )
        self.detector = ArucoMarkerDetector(roi_config=roi_config)
        self.tracker = make_tracker(self.output_size, calibration)
        self.pose = make_pose_estimator(
            self.area_width, self.area_height, self.output_size
        )
        self.seq = 0
        self.roi_detection = bool(roi_detection)
        self.previous_with_roi = bool(previous_with_roi)
        self.geometric_detection = bool(geometric_detection)
        self.marker_size_ratio = float(marker_size_ratio)
        # False = assume the board/phone never moves after calibration:
        # track the carriage only, never sentinel-check the corners.
        self.sentinel_enabled = bool(sentinel_enabled)
        self.bootstrap_priors = None
        self.bootstrap_ready = False
        self.carriage_seed = None
        self.priors = None
        self.roi_debug = None
        self._full_check_remaining = 0
        self._prior_misses = {}

    def _build_priors(self, result):
        priors = {}
        for marker_id, corners in getattr(result, "live_corners", {}).items():
            priors[int(marker_id)] = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
        return priors or None

    def bootstrap_step(self, frame, now=None):
        """Run full-frame bootstrap detection; ArUco fills missing markers."""
        now = time.monotonic() if now is None else float(now)
        detections = {}
        seed_candidate = None
        aruco_corners, aruco_ids, _aruco_rejected = self.detector._detect_aruco(frame)
        aruco_by_id = {}
        if aruco_ids is not None:
            for corners, marker_id in zip(aruco_corners, aruco_ids.flatten()):
                aruco_by_id[int(marker_id)] = (
                    np.asarray(corners, dtype=np.float64).reshape(4, 2).copy()
                )

        if self.geometric_detection:
            seed = aruco_by_id.get(4)
            if seed is not None:
                self.carriage_seed = seed
            elif self.carriage_seed is None:
                # Fallback for detectors that only expose detect_seed_carriage.
                seed = self.detector.detect_seed_carriage(frame)
                if seed is not None:
                    self.carriage_seed = seed
            if self.carriage_seed is not None:
                seed_candidate = {
                    "corners": self.carriage_seed.copy(),
                    "center": self.carriage_seed.mean(axis=0),
                    "area": abs(
                        float(
                            self.detector.cv2.contourArea(
                                self.carriage_seed.astype(np.float32)
                            )
                        )
                    ),
                    "compactness": 1.0,
                    "confirmed": True,
                    "reason": "ArUco carriage seed",
                    "contrast": 0.0,
                    "border_median": 0.0,
                    "inner_median": 0.0,
                    "source": "aruco",
                }
        candidates = find_marker_squares(frame)
        assigned, reference_area, rejected = select_geometric_candidates(
            candidates, frame.shape, self.marker_size_ratio
        )
        if seed_candidate is not None:
            candidates.append(seed_candidate)
            assigned = dict(assigned)
            assigned[4] = seed_candidate

        missing_ids = [
            marker_id
            for marker_id in (0, 1, 3, 2, 4)
            if marker_id not in assigned and marker_id in aruco_by_id
        ]
        for marker_id in missing_ids:
            corners = aruco_by_id[marker_id]
            candidate = {
                "corners": corners.copy(),
                "center": corners.mean(axis=0),
                "area": abs(
                    float(self.detector.cv2.contourArea(corners.astype(np.float32)))
                ),
                "compactness": 1.0,
                "confirmed": True,
                "reason": "ArUco bootstrap fallback",
                "contrast": 0.0,
                "border_median": 0.0,
                "inner_median": 0.0,
                "source": "aruco",
            }
            candidates.append(candidate)
            assigned = dict(assigned)
            assigned[marker_id] = candidate
            if marker_id == 4 and self.carriage_seed is None:
                self.carriage_seed = corners.copy()
                seed_candidate = candidate
        entries, entries_by_candidate = _roi_debug_candidates(
            candidates, list(assigned.values()), assigned
        )
        boxes = {}
        refinements = {}
        self.roi_debug = {
            "mode": "bootstrap",
            "status": "",
            "candidates": entries,
            "boxes": boxes,
            "refinements": refinements,
            "priors": {},
            "confirmations": {},
            "size_ok": {},
            "reference_area": reference_area,
            "carriage_seed": None,
        }
        if seed_candidate is not None:
            self.roi_debug["carriage_seed"] = {
                "corners": self.carriage_seed.copy(),
                "reason": "ArUco carriage seed",
            }
        scale = detection_scale(frame.shape)
        gray = subpixel_refiner._to_grayscale(frame)
        refiner_cfg = subpixel_refiner.adaptive_config(
            frame.shape,
            search_radius_px=self.detector.roi_config.search_radius_px,
            max_corner_shift_px=self.detector.roi_config.max_corner_shift_px,
        )
        for marker_id, candidate in assigned.items():
            marker_id = int(marker_id)
            approx = candidate["corners"]
            box = _box_for_points(
                approx,
                (
                    self.detector.roi_config.carriage_box_px
                    if marker_id == 4
                    else self.detector.roi_config.corner_box_px
                )
                * scale,
                frame.shape,
            )
            boxes[marker_id] = box
            located = subpixel_refiner.locate_square_in_box(
                gray, box, approx_corners=approx, config=refiner_cfg
            )
            refined = bool(located.success and located.corners is not None)
            corners = (
                np.asarray(located.corners, dtype=np.float64).reshape(-1, 2)
                if refined
                else np.asarray(approx, dtype=np.float64).reshape(-1, 2)
            )
            source = candidate.get("source")
            success = refined or source == "aruco"
            reason = "" if refined else getattr(located, "reason", "")
            if success and self.geometric_detection and marker_id == 4:
                self.roi_debug["confirmations"][marker_id] = {
                    "confirmed": True,
                    "reason": "ArUco carriage seed",
                    "contrast": 0.0,
                    "border_median": 0.0,
                    "inner_median": 0.0,
                }
            elif success and source == "aruco":
                self.roi_debug["confirmations"][marker_id] = {
                    "confirmed": True,
                    "reason": str(candidate.get("reason") or "ArUco bootstrap fallback"),
                    "contrast": float(candidate.get("contrast", 0.0)),
                    "border_median": float(candidate.get("border_median", 0.0)),
                    "inner_median": float(candidate.get("inner_median", 0.0)),
                }
            elif success:
                measured = subpixel_refiner.confirm_black_white_marker(
                    gray, corners
                )
                success = bool(measured.confirmed)
                reason = measured.reason
                self.roi_debug["confirmations"][marker_id] = {
                    "confirmed": success,
                    "reason": measured.reason,
                    "contrast": float(measured.contrast),
                    "border_median": float(measured.border_median),
                    "inner_median": float(measured.inner_median),
                }
            refinements[marker_id] = {
                "success": success,
                "reason": reason,
                "corners": corners.copy(),
            }
            self.roi_debug["size_ok"][marker_id] = id(candidate) not in {
                id(item) for item in rejected
            }
            entry = entries_by_candidate.get(id(candidate))
            if entry is not None:
                entry["refined"] = success
            if success:
                detections[marker_id] = corners.astype(np.float32).reshape(1, 4, 2)
        refined_count = sum(1 for item in refinements.values() if item["success"])
        seed_status = (
            "carriage confirmed by ArUco"
            if self.carriage_seed is not None
            else "waiting for ArUco carriage"
        )
        self.roi_debug["status"] = (
            f"bootstrap: {len(detections)}/5 IDs from {len(candidates)} candidates "
            f"({refined_count} refined; {seed_status})"
        )
        if detections:
            ids = np.asarray(sorted(detections), dtype=np.int32).reshape(-1, 1)
            corners = [detections[int(marker_id)] for marker_id in ids.reshape(-1)]
            rejected_count = len(rejected)
        else:
            corners, ids, rejected_count = [], None, len(rejected)
        result = self.tracker.update(corners, ids, rejected_count, frame.shape, now=now)
        self.roi_debug["calibration_candidates"] = (
            self.tracker.calibration_candidate_summary()
        )
        estimate = self.pose.update(result, frame=frame, now=now)
        self.seq += 1
        seed_ready = not self.geometric_detection or self.carriage_seed is not None
        if result.calibrated and seed_ready:
            priors = self._build_priors(result)
            if set(CALIBRATION_CORNER_IDS).issubset(priors):
                self.bootstrap_priors = priors
                self.bootstrap_ready = True
            else:
                self.roi_debug["status"] += "; waiting for all corner priors"
        elif result.calibrated and not seed_ready:
            self.roi_debug["status"] += "; corners ready, waiting for carriage seed"
        return Step(result=result, estimate=estimate, seq=self.seq, now=now)

    def finish_bootstrap(self):
        status = "bootstrap failed: no refined priors"
        if self.bootstrap_priors:
            self.priors = dict(self.bootstrap_priors)
            status = "ROI priors ready"
            if self.geometric_detection:
                if self.carriage_seed is not None:
                    self.priors[4] = self.carriage_seed.copy()
                    status = "ROI priors ready; carriage confirmed by ArUco"
                else:
                    status = "ROI priors ready; waiting for ArUco carriage seed"
            elif 4 not in self.priors:
                seeded = carriage_prior_from_corner_priors(
                    self.priors, self.detector.roi_config.carriage_box_px
                )
                if seeded is not None:
                    self.priors[4] = seeded
                    status = "ROI priors ready; carriage seeded geometrically"
        if self.roi_debug is not None:
            self.roi_debug["status"] = status
        return self.priors

    def debug_full_frame(self, frame):
        candidates = find_marker_squares(frame)
        assigned, reference_area, _rejected = select_geometric_candidates(
            candidates, frame.shape, self.marker_size_ratio
        )
        if assigned:
            selected = list(assigned.values())
        else:
            selected = _cluster_by_area(candidates)
        entries, _ = _roi_debug_candidates(candidates, selected, assigned)
        self.roi_debug = {
            "mode": "full",
            "status": (
                f"full-frame: {len(assigned)}/{len(candidates)} confirmed candidates "
                "selected geometrically"
            ),
            "candidates": entries,
            "boxes": {},
            "refinements": {},
            "priors": {},
            "confirmations": {},
            "size_ok": {},
            "reference_area": reference_area,
        }
        return self.roi_debug

    def step(self, frame, now=None):
        now = time.monotonic() if now is None else now
        corner_ids = None
        checked_ids = None
        sentinel = None
        if (
            self.geometric_detection
            and not self.sentinel_enabled
            and self.priors
            and getattr(self.tracker, "calibration_sources", None)
        ):
            corner_ids = ()
            checked_ids = (4,)
        elif (
            self.geometric_detection
            and self.priors
            and getattr(self.tracker, "calibration_sources", None)
        ):
            sentinel = SENTINEL_ORDER[
                (self.seq // SENTINEL_CHECK_INTERVAL_FRAMES)
                % len(SENTINEL_ORDER)
            ]
            sources = getattr(self.tracker, "calibration_sources", None)
            diagonal = math.hypot(frame.shape[1], frame.shape[0])
            threshold = max(12.0, diagonal * 0.02)
            sentinel_moved = (
                sources is not None
                and sentinel in sources
                and sentinel in self.priors
                and float(
                    np.linalg.norm(
                        np.asarray(self.priors[sentinel], dtype=np.float64).reshape(-1, 2).mean(axis=0)
                        - sources[sentinel]
                    )
                )
                > threshold
            )
            if self._full_check_remaining > 0:
                self._full_check_remaining -= 1
            elif sentinel_moved:
                self._full_check_remaining = SENTINEL_FULL_CHECK_FRAMES
            if self._full_check_remaining > 0:
                corner_ids = None
                checked_ids = None
            elif self.seq % SENTINEL_CHECK_INTERVAL_FRAMES == 0:
                corner_ids = (sentinel,)
                checked_ids = (4, sentinel)
            else:
                # Between sentinel checks only the carriage is tracked.
                corner_ids = ()
                checked_ids = (4,)
                sentinel = None
        detect_kwargs = {"priors": self.priors}
        if corner_ids is not None:
            detect_kwargs["corner_ids"] = corner_ids
        corners, ids, rejected_count = self.detector.detect(frame, **detect_kwargs)
        if (
            corner_ids is not None
            and sentinel is not None
            and (ids is None or sentinel not in set(np.asarray(ids).reshape(-1).tolist()))
        ):
            self._full_check_remaining = 2
        if self.roi_detection:
            detector_debug = getattr(self.detector, "last_roi_debug", None)
            if detector_debug is not None:
                self.roi_debug = detector_debug
            else:
                self.roi_debug = {
                    "mode": "roi",
                    "status": "ROI waiting for priors",
                    "candidates": [],
                    "boxes": {},
                    "refinements": {},
                    "priors": {},
                }
        update_kwargs = {"now": now}
        if checked_ids is not None:
            update_kwargs["checked_ids"] = checked_ids
        result = self.tracker.update(
            corners, ids, rejected_count, frame.shape, **update_kwargs
        )
        if self.roi_detection and result.calibrated:
            fresh = self._build_priors(result) or {}
            if self.priors is None:
                self.priors = fresh
            else:
                merged = {**self.priors, **fresh}
                expired = False
                # Only markers checked this frame can miss. In sentinel
                # mode most corners are deliberately unchecked on most
                # frames; counting those frames as misses expired their
                # priors, so only one corner was ever sentinel-checked.
                checked = (
                    set(int(marker_id) for marker_id in checked_ids)
                    if checked_ids is not None
                    else set(self.priors)
                )
                for marker_id in list(self.priors):
                    if marker_id in fresh:
                        self._prior_misses.pop(marker_id, None)
                        continue
                    if marker_id not in checked:
                        continue
                    misses = self._prior_misses.get(marker_id, 0) + 1
                    self._prior_misses[marker_id] = misses
                    if misses >= PRIOR_MISS_LIMIT:
                        merged.pop(marker_id, None)
                        expired = True
                self.priors = merged
                if expired:
                    self._full_check_remaining = SENTINEL_FULL_CHECK_FRAMES
        estimate = self.pose.update(
            result,
            frame=frame,
            now=now,
            gray_roi=getattr(self.detector, "last_carriage_gray", None),
        )
        self.seq += 1
        return Step(result=result, estimate=estimate, seq=self.seq, now=now)

    def reset(self):
        self.tracker = make_tracker(self.output_size)
        self.pose.reset()
        self.priors = None
        self.bootstrap_priors = None
        self.bootstrap_ready = False
        self.carriage_seed = None
        self.roi_debug = None
        self._full_check_remaining = 0
        self._prior_misses = {}

    def confirm_calibration(self):
        return self.tracker.confirm_calibration()

    @property
    def calibration_confirmed(self):
        return getattr(self.tracker, "calibration_confirmed", False)
