"""Multi-frame marker tracking, memory, and surface homography calibration."""

from collections import deque
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

from vision.tracking.calibration import (
    CALIBRATION_CORNER_IDS,
    EXPECTED_MARKER_IDS,
    MEMORY_SECONDS,
    MINIMUM_OBSERVATIONS,
    OBSERVATION_WINDOW,
    RELIABILITY_WINDOW,
    normalize_calibration,
)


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
                self.movement_samples[marker_id].clear()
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
