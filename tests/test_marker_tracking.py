import copy
import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from vision import roi
from vision.detection import aruco, geometric, subpixel as subpixel_refiner
from vision.tracking import calibration
from vision.tracking.tracker import MarkerTracker


class MarkerTrackerTests(unittest.TestCase):
    frame_shape = (1000, 2000, 3)
    centers = {
        0: (100, 100),
        1: (1900, 100),
        3: (1900, 900),
        2: (100, 900),
        4: (1750, 500),
    }

    @staticmethod
    def marker_corners(center):
        x, y = center
        return np.asarray(
            [[[x - 10, y - 10], [x + 10, y - 10], [x + 10, y + 10], [x - 10, y + 10]]],
            dtype=np.float32,
        )

    @classmethod
    def outer_marker_corners(cls, centers, marker_ids=(0, 1, 3, 2)):
        surface_center = np.mean(
            [centers[marker_id] for marker_id in marker_ids],
            axis=0,
        )
        outer_corners = []
        for marker_id in marker_ids:
            marker_center = np.asarray(centers[marker_id], dtype=np.float32)
            vertices = cls.marker_corners(centers[marker_id]).reshape(-1, 2)
            outward_direction = marker_center - surface_center
            outer_index = np.argmax((vertices - marker_center) @ outward_direction)
            outer_corners.append(vertices[outer_index])
        return np.asarray(outer_corners, dtype=np.float32).reshape(-1, 1, 2)

    def frame_detections(self, marker_ids, centers=None):
        centers = centers or self.centers
        ids = np.asarray(marker_ids, dtype=np.int32).reshape(-1, 1)
        corners = [self.marker_corners(centers[marker_id]) for marker_id in marker_ids]
        return corners, ids

    def shifted_centers(self, dx=200, dy=200):
        return {mid: (x + dx, y + dy) for mid, (x, y) in self.centers.items()}

    def test_calibrates_from_consistent_observations_across_frames(self):
        output_size = calibration.output_size_for_area(600, 400)
        tracker = MarkerTracker(output_size=output_size)
        result = None
        observations = (
            (0, 1, 2),
            (0, 1, 3),
            (0, 2, 3, 4),
            (1, 2, 3, 4),
            (1, 2, 3, 4),
        )

        for frame_index, marker_ids in enumerate(observations):
            corners, ids = self.frame_detections(marker_ids)
            result = tracker.update(
                corners,
                ids,
                0,
                self.frame_shape,
                now=frame_index / 10,
            )

        self.assertTrue(result.calibrated)
        self.assertEqual(
            result.calibration_observations,
            {0: 3, 1: 4, 2: 4, 3: 4, 4: 3},
        )
        self.assertNotIn(4, tracker.calibration_sources)
        self.assertEqual(result.output_size, output_size)

        mapped = cv2.perspectiveTransform(
            self.outer_marker_corners(self.centers),
            result.calibration,
        ).reshape(-1, 2)
        np.testing.assert_allclose(
            mapped,
            [
                [0, 0],
                [output_size[0] - 1, 0],
                [output_size[0] - 1, output_size[1] - 1],
                [0, output_size[1] - 1],
            ],
            atol=1,
        )
        source_corners = np.asarray(
            [
                self.marker_corners(self.centers[marker_id]).reshape(-1, 2)
                for marker_id in (0, 1, 3, 2)
            ],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        mapped_corners = cv2.perspectiveTransform(
            source_corners,
            result.calibration,
        ).reshape(-1, 2)
        self.assertTrue(np.all(mapped_corners[:, 0] >= -1e-4))
        self.assertTrue(np.all(mapped_corners[:, 0] <= result.output_size[0] - 1 + 1e-4))
        self.assertTrue(np.all(mapped_corners[:, 1] >= -1e-4))
        self.assertTrue(np.all(mapped_corners[:, 1] <= result.output_size[1] - 1 + 1e-4))

    def test_calibrates_when_corners_are_seen_at_different_times(self):
        output_size = calibration.output_size_for_area(600, 400)
        tracker = MarkerTracker(output_size=output_size)
        schedule = (
            (0,), (0,), (0,),
            (1,), (1,), (1,),
            (3,), (3,), (3,),
            (2,), (2,), (2,),
        )
        result = None
        for frame_index, marker_ids in enumerate(schedule):
            corners, ids = self.frame_detections(marker_ids)
            result = tracker.update(
                corners,
                ids,
                0,
                self.frame_shape,
                now=frame_index / 10,
            )

        self.assertTrue(result.calibrated)
        self.assertEqual(
            set(calibration.CALIBRATION_CORNER_IDS),
            set(tracker.calibration_candidates),
        )
        self.assertTrue(
            all(
                candidate["stable"]
                for candidate in tracker.calibration_candidates.values()
            )
        )

    def test_moved_corner_restarts_its_black_box_discovery(self):
        tracker = MarkerTracker(
            output_size=calibration.output_size_for_area(600, 400)
        )
        for frame_index in range(3):
            corners, ids = self.frame_detections((0,))
            tracker.update(corners, ids, 0, self.frame_shape, now=frame_index / 10)
        original = tracker.calibration_candidates[0]["center"].copy()
        self.assertTrue(tracker.calibration_candidates[0]["stable"])

        moved = dict(self.centers)
        moved[0] = (self.centers[0][0] + 80, self.centers[0][1] + 80)
        for frame_index in range(3, 6):
            corners, ids = self.frame_detections((0,), moved)
            result = tracker.update(
                corners, ids, 0, self.frame_shape, now=frame_index / 10
            )

        updated = tracker.calibration_candidates[0]["center"]
        self.assertTrue(tracker.calibration_candidates[0]["stable"])
        self.assertFalse(np.allclose(updated, original, atol=6))
        self.assertTrue(np.allclose(updated, moved[0], atol=6))
        self.assertFalse(result.calibrated)

    def test_output_size_scales_to_long_edge_and_preserves_aspect_ratio(self):
        self.assertEqual(calibration.output_size_for_area(600, 400), (1000, 667))
        with self.assertRaises(ValueError):
            calibration.output_size_for_area(0, 400)
        with self.assertRaises(ValueError):
            calibration.output_size_for_area(600, 400, 0)

    def test_remembered_markers_are_not_live_and_expire(self):
        tracker = MarkerTracker(
            output_size=calibration.output_size_for_area(2, 1)
        )
        corners, ids = self.frame_detections([0])
        first = tracker.update(corners, ids, 2, self.frame_shape, now=0)

        self.assertEqual(set(first.live), {0})
        self.assertEqual(len(first.missing), 4)
        self.assertNotIn(0, first.remembered)
        self.assertFalse(first.calibrated)

        absent = tracker.update([], None, 1, self.frame_shape, now=1)
        self.assertNotIn(0, absent.live)
        self.assertIn(0, absent.remembered)
        self.assertFalse(absent.calibrated)
        self.assertEqual(absent.reliability[0], 0.5)

        expired = tracker.update([], None, 0, self.frame_shape, now=2.1)
        self.assertNotIn(0, expired.remembered)

    def test_track_follows_motion_and_coasts_through_a_brief_dropout(self):
        tracker = MarkerTracker(
            output_size=calibration.output_size_for_area(2, 1)
        )
        corners, ids = self.frame_detections([4])
        first = tracker.update(corners, ids, 0, self.frame_shape, now=0.0)
        self.assertTrue(first.tracks[4].is_live)
        self.assertEqual(first.tracks[4].age, 0.0)

        moved = dict(self.centers)
        moved[4] = (self.centers[4][0] + 10, self.centers[4][1])
        corners, ids = self.frame_detections([4], moved)
        second = tracker.update(corners, ids, 0, self.frame_shape, now=0.1)
        self.assertTrue(second.tracks[4].is_live)
        self.assertGreater(second.tracks[4].velocity[0], 0.0)

        missing = tracker.update([], None, 0, self.frame_shape, now=0.2)
        track = missing.tracks[4]
        self.assertFalse(track.is_live)
        self.assertAlmostEqual(track.age, 0.1)
        self.assertGreater(track.center[0], moved[4][0])
        self.assertLess(track.center[0], moved[4][0] + 20)
        self.assertEqual(track.corners.shape, corners[0].shape)

        later = tracker.update([], None, 0, self.frame_shape, now=0.3)
        self.assertGreater(later.tracks[4].center[0], track.center[0])

    def test_track_rejects_a_teleporting_detection(self):
        tracker = MarkerTracker(
            output_size=calibration.output_size_for_area(2, 1)
        )
        corners, ids = self.frame_detections([4])
        tracker.update(corners, ids, 0, self.frame_shape, now=0.0)

        jumped = dict(self.centers)
        jumped[4] = (200, 200)
        corners, ids = self.frame_detections([4], jumped)
        result = tracker.update(corners, ids, 0, self.frame_shape, now=0.1)

        self.assertIn(4, result.live)
        track = result.tracks[4]
        self.assertFalse(track.is_live)
        self.assertAlmostEqual(track.center[0], self.centers[4][0])
        self.assertAlmostEqual(track.center[1], self.centers[4][1])

    def test_tracks_are_only_created_for_expected_ids(self):
        tracker = MarkerTracker(
            output_size=calibration.output_size_for_area(2, 1)
        )
        unexpected = np.asarray([[9]], dtype=np.int32)
        result = tracker.update(
            self.marker_corners((100, 100)),
            unexpected,
            0,
            self.frame_shape,
            now=0.0,
        )
        self.assertEqual(result.tracks, {})

    def make_calibrated_tracker(self):
        tracker = MarkerTracker(
            output_size=calibration.output_size_for_area(600, 400)
        )
        for frame_index in range(3):
            corners, ids = self.frame_detections(calibration.EXPECTED_MARKER_IDS)
            result = tracker.update(
                corners,
                ids,
                0,
                self.frame_shape,
                now=frame_index / 10,
            )
        return tracker, result

    def test_confirmation_requires_a_ready_calibration(self):
        tracker = MarkerTracker(
            output_size=calibration.output_size_for_area(600, 400)
        )
        self.assertFalse(tracker.confirm_calibration())

        tracker, result = self.make_calibrated_tracker()
        self.assertTrue(result.calibration_pending)
        self.assertFalse(result.calibration_confirmed)
        self.assertTrue(tracker.confirm_calibration())

    def test_confirming_locks_homography_and_limits_tracking_to_carriage(self):
        tracker, result = self.make_calibrated_tracker()
        locked = result.calibration.copy()
        self.assertTrue(tracker.confirm_calibration())

        moved = dict(self.centers)
        moved[4] = (1600, 500)
        moved[0] = (150, 150)
        corners, ids = self.frame_detections(calibration.EXPECTED_MARKER_IDS, moved)
        after = tracker.update(corners, ids, 0, self.frame_shape, now=0.4)

        self.assertTrue(after.calibration_confirmed)
        self.assertFalse(after.calibration_pending)
        np.testing.assert_allclose(after.calibration, locked)
        self.assertEqual(after.tracked_ids, (4,))
        self.assertEqual(set(after.reliability), {4})
        self.assertEqual(set(after.tracks), {4})
        self.assertEqual(set(after.calibration_observations), {4})
        self.assertEqual(after.missing, ())

    def test_board_movement_unlocks_and_requires_a_new_confirmation(self):
        tracker, _result = self.make_calibrated_tracker()
        self.assertTrue(tracker.confirm_calibration())

        moved = self.shifted_centers()
        for frame_index in range(3, 9):
            corners, ids = self.frame_detections(
                calibration.EXPECTED_MARKER_IDS,
                moved,
            )
            result = tracker.update(
                corners,
                ids,
                0,
                self.frame_shape,
                now=frame_index / 10,
            )

        self.assertFalse(result.calibration_confirmed)
        self.assertTrue(result.calibration_pending)
        self.assertIsNotNone(result.calibration)
        self.assertEqual(set(result.tracked_ids), set(calibration.EXPECTED_MARKER_IDS))
        self.assertTrue(tracker.confirm_calibration())

    def test_calibration_is_invalidated_when_the_board_moves(self):
        tracker = MarkerTracker(
            output_size=calibration.output_size_for_area(2, 1)
        )
        for frame_index in range(3):
            corners, ids = self.frame_detections(calibration.EXPECTED_MARKER_IDS)
            result = tracker.update(
                corners,
                ids,
                0,
                self.frame_shape,
                now=frame_index / 10,
            )
        self.assertTrue(result.calibrated)

        moved_centers = self.shifted_centers()
        for frame_index in range(3, 6):
            corners, ids = self.frame_detections(
                calibration.EXPECTED_MARKER_IDS,
                moved_centers,
            )
            result = tracker.update(
                corners,
                ids,
                0,
                self.frame_shape,
                now=frame_index / 10,
            )

        self.assertFalse(result.calibrated)

    def test_single_stray_corner_detection_does_not_invalidate(self):
        tracker = MarkerTracker(
            output_size=calibration.output_size_for_area(2, 1)
        )
        for frame_index in range(3):
            corners, ids = self.frame_detections(calibration.EXPECTED_MARKER_IDS)
            result = tracker.update(
                corners,
                ids,
                0,
                self.frame_shape,
                now=frame_index / 10,
            )
        self.assertTrue(result.calibrated)

        stray_centers = dict(self.centers)
        stray_centers[0] = (250, 250)
        for frame_index in range(3, 9):
            corners, ids = self.frame_detections(
                calibration.EXPECTED_MARKER_IDS,
                stray_centers,
            )
            result = tracker.update(
                corners,
                ids,
                0,
                self.frame_shape,
                now=frame_index / 10,
            )

        self.assertTrue(result.calibrated)

    def test_id_four_is_not_used_to_calibrate_or_invalidate(self):
        tracker = MarkerTracker(
            output_size=calibration.output_size_for_area(2, 1)
        )
        for frame_index in range(3):
            corners, ids = self.frame_detections(calibration.EXPECTED_MARKER_IDS)
            result = tracker.update(
                corners,
                ids,
                0,
                self.frame_shape,
                now=frame_index / 10,
            )
        self.assertTrue(result.calibrated)

        moved_centers = dict(self.centers)
        moved_centers[4] = (1200, 650)
        for frame_index in range(3, 6):
            corners, ids = self.frame_detections(
                calibration.EXPECTED_MARKER_IDS,
                moved_centers,
            )
            result = tracker.update(
                corners,
                ids,
                0,
                self.frame_shape,
                now=frame_index / 10,
            )

        self.assertTrue(result.calibrated)

    def test_four_corner_markers_calibrate_without_id_four(self):
        tracker = MarkerTracker(
            output_size=calibration.output_size_for_area(600, 400)
        )
        for frame_index in range(3):
            corners, ids = self.frame_detections((0, 1, 3, 2))
            result = tracker.update(
                corners,
                ids,
                0,
                self.frame_shape,
                now=frame_index / 10,
            )

        self.assertTrue(result.calibrated)

    def test_perspective_skew_is_rectified_from_four_corner_centers(self):
        skewed_centers = {
            0: (300, 100),
            1: (1700, 220),
            3: (1550, 850),
            2: (200, 900),
            4: (1800, 500),
        }
        output_size = calibration.output_size_for_area(600, 400)
        tracker = MarkerTracker(output_size=output_size)
        for frame_index in range(3):
            corners, ids = self.frame_detections((0, 1, 3, 2), skewed_centers)
            result = tracker.update(
                corners,
                ids,
                0,
                self.frame_shape,
                now=frame_index / 10,
            )

        self.assertTrue(result.calibrated)
        source_corners = self.outer_marker_corners(skewed_centers)
        mapped = cv2.perspectiveTransform(
            source_corners,
            result.calibration,
        ).reshape(-1, 2)
        np.testing.assert_allclose(
            mapped,
            [
                [0, 0],
                [output_size[0] - 1, 0],
                [output_size[0] - 1, output_size[1] - 1],
                [0, output_size[1] - 1],
            ],
            atol=1,
        )


class CalibrationPersistenceTests(MarkerTrackerTests):
    def saved_payload(self):
        tracker, result = self.make_calibrated_tracker()
        payload = {
            "version": calibration.CALIBRATION_VERSION,
            "homography": tracker.calibration.tolist(),
            "sources": {
                str(marker_id): position.tolist()
                for marker_id, position in tracker.calibration_sources.items()
            },
            "output_size": list(tracker.calibration_output_size),
            "drawing_area": [600.0, 400.0],
            "resolution": [2000, 1000],
        }
        return tracker, result, payload

    def test_normalize_prefers_marker_area_over_legacy_drawing_area(self):
        _tracker, _result, payload = self.saved_payload()
        payload["marker_area"] = [800.0, 500.0]

        normalized = calibration.normalize_calibration(payload)

        self.assertEqual(normalized["marker_area"], (800.0, 500.0))
        self.assertEqual(normalized["drawing_area"], (800.0, 500.0))

    def test_import_restores_a_locked_calibration_without_observations(self):
        _tracker, result, payload = self.saved_payload()
        restored = MarkerTracker(output_size=(10, 10))

        self.assertTrue(restored.import_calibration(payload))
        after = restored.update([], None, 0, self.frame_shape, now=0.0)

        self.assertTrue(after.calibrated)
        self.assertTrue(after.calibration_confirmed)
        self.assertFalse(after.calibration_pending)
        np.testing.assert_allclose(after.calibration, result.calibration)
        self.assertEqual(after.output_size, result.output_size)
        self.assertEqual(after.tracked_ids, (4,))

    def test_imported_calibration_still_invalidates_when_the_board_moves(self):
        restored = MarkerTracker(output_size=(1000, 667))
        _tracker, _result, payload = self.saved_payload()
        restored.import_calibration(payload)

        moved = self.shifted_centers()
        after = None
        for frame_index in range(3):
            corners, ids = self.frame_detections(
                calibration.EXPECTED_MARKER_IDS, moved
            )
            after = restored.update(
                corners, ids, 0, self.frame_shape, now=frame_index / 10
            )

        self.assertFalse(after.calibrated)
        self.assertFalse(after.calibration_confirmed)

    def test_malformed_calibration_payloads_are_rejected(self):
        _tracker, _result, payload = self.saved_payload()

        wrong_shape = copy.deepcopy(payload)
        wrong_shape["homography"] = [[1, 0, 0], [0, 1, 0]]
        with self.assertRaises(ValueError):
            calibration.normalize_calibration(wrong_shape)

        non_finite = copy.deepcopy(payload)
        non_finite["homography"][0][0] = float("nan")
        with self.assertRaises(ValueError):
            calibration.normalize_calibration(non_finite)

        singular = copy.deepcopy(payload)
        singular["homography"] = np.zeros((3, 3)).tolist()
        with self.assertRaises(ValueError):
            calibration.normalize_calibration(singular)

        missing_corner = copy.deepcopy(payload)
        del missing_corner["sources"]["0"]
        with self.assertRaises(ValueError):
            calibration.normalize_calibration(missing_corner)

        bad_area = copy.deepcopy(payload)
        bad_area["drawing_area"] = [0, 400]
        with self.assertRaises(ValueError):
            calibration.normalize_calibration(bad_area)

        unsupported_version = copy.deepcopy(payload)
        unsupported_version["version"] = 99
        with self.assertRaises(ValueError):
            calibration.normalize_calibration(unsupported_version)

    def test_sentinel_checks_do_not_accumulate_stale_movement_samples(self):
        tracker, _result = self.make_calibrated_tracker()
        moved = self.shifted_centers()
        clock = [0.5]

        def check(marker_id, centers):
            corners, ids = self.frame_detections(
                calibration.EXPECTED_MARKER_IDS, centers
            )
            clock[0] += 0.1
            return tracker.update(
                corners,
                ids,
                0,
                self.frame_shape,
                now=clock[0],
                checked_ids=(marker_id,),
            )

        for corner_id in tracker.corner_ids:
            check(corner_id, moved)
        for corner_id in tracker.corner_ids:
            check(corner_id, self.centers)
        for corner_id in tracker.corner_ids:
            check(corner_id, moved)
            check(corner_id, moved)

        self.assertIsNotNone(tracker.calibration)
        self.assertTrue(
            all(
                sum(samples) < tracker.minimum_observations
                for samples in tracker.movement_samples.values()
            )
        )


class AutoConfirmTests(MarkerTrackerTests):
    def update_at(self, tracker, now, marker_ids=None, centers=None):
        if marker_ids is None:
            marker_ids = calibration.EXPECTED_MARKER_IDS
        corners, ids = self.frame_detections(marker_ids, centers)
        return tracker.update(corners, ids, 0, self.frame_shape, now=now)

    def pending_tracker(self, **kwargs):
        tracker = MarkerTracker(
            output_size=calibration.output_size_for_area(600, 400),
            **kwargs,
        )
        for frame_index in range(3):
            result = self.update_at(tracker, frame_index / 10)
        self.assertTrue(result.calibration_pending)
        return tracker, result

    def test_pending_calibration_confirms_after_two_seconds(self):
        tracker, _result = self.pending_tracker()
        result = self.update_at(tracker, 1.9)
        self.assertTrue(result.calibration_pending)
        self.assertFalse(result.calibration_confirmed)

        result = self.update_at(tracker, 2.2)
        self.assertFalse(result.calibration_pending)
        self.assertTrue(result.calibration_confirmed)
        self.assertEqual(set(result.tracked_ids), {tracker.carriage_id})

    def test_missing_corner_does_not_block_confirmation(self):
        tracker, _result = self.pending_tracker()
        result = self.update_at(tracker, 2.1, marker_ids=(1, 2, 3, 4))
        self.assertTrue(result.calibration_pending)
        result = self.update_at(tracker, 2.5, marker_ids=(1, 2, 3, 4))
        self.assertFalse(result.calibration_pending)
        self.assertTrue(result.calibration_confirmed)
        self.assertEqual(set(result.tracked_ids), {tracker.carriage_id})

    def test_invalidation_reconfirms_only_after_a_new_stable_window(self):
        tracker, _result = self.pending_tracker()
        self.update_at(tracker, 2.2)
        self.assertTrue(tracker.calibration_confirmed)

        moved = self.shifted_centers()
        for now in (2.3, 2.4, 2.5, 2.6, 2.7):
            result = self.update_at(tracker, now, centers=moved)
        self.assertFalse(result.calibration_confirmed)
        self.assertTrue(result.calibration_pending)

        result = self.update_at(tracker, 4.7, centers=moved)
        self.assertTrue(result.calibration_confirmed)

    def test_auto_confirm_can_be_disabled(self):
        tracker, _result = self.pending_tracker(auto_confirm=False)
        result = self.update_at(tracker, 20.0)
        self.assertTrue(result.calibration_pending)
        self.assertTrue(tracker.confirm_calibration())
        self.assertTrue(tracker.calibration_confirmed)

    def test_auto_confirm_delay_is_validated(self):
        with self.assertRaises(ValueError):
            MarkerTracker(
                output_size=calibration.output_size_for_area(600, 400),
                auto_confirm_seconds=-1,
            )


class GeometricDetectionTests(unittest.TestCase):
    frame_shape = (720, 1280, 3)

    @staticmethod
    def draw_marker(frame, center, size=60, angle=0.0, marker_id=None):
        corners = np.asarray([
            [-size/2, -size/2],
            [ size/2, -size/2],
            [ size/2,  size/2],
            [-size/2,  size/2],
        ], dtype=np.float32)
        rad = np.deg2rad(angle)
        rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]], dtype=np.float32)
        pts = (corners @ rot.T) + np.asarray(center, dtype=np.float32)
        cv2.fillConvexPoly(frame, pts.astype(np.int32), (20, 20, 20))
        inner = (corners * 0.65 @ rot.T) + np.asarray(center, dtype=np.float32)
        cv2.fillConvexPoly(frame, inner.astype(np.int32), (235, 235, 235))
        if marker_id is not None:
            cv2.putText(frame, str(marker_id), (int(center[0]-10), int(center[1])+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        return pts.astype(np.float64)

    def make_frame(self):
        frame = np.full(self.frame_shape, 245, dtype=np.uint8)
        centers = {
            0: (120, 100),
            1: (1160, 100),
            3: (1160, 620),
            2: (120, 620),
            4: (640, 360),
        }
        truth = {}
        for marker_id, center in centers.items():
            truth[marker_id] = self.draw_marker(frame, center, size=70, angle=5.0 if marker_id == 4 else 0.0, marker_id=marker_id)
        return frame, truth

    def test_find_marker_squares_and_assign_ids_by_position(self):
        frame, truth = self.make_frame()
        candidates = geometric.find_marker_squares(frame)
        candidates = geometric._cluster_by_area(candidates)
        assigned = geometric.assign_marker_ids_by_position(candidates, frame.shape)
        self.assertEqual(set(assigned), {0, 1, 2, 3, 4})
        for marker_id, cand in assigned.items():
            err = np.linalg.norm(cand["center"] - truth[marker_id].mean(axis=0))
            self.assertLess(err, 20.0)

    def test_detect_with_priors_uses_roi_geometry(self):
        frame, truth = self.make_frame()
        detector = aruco.ArucoMarkerDetector(
            roi_config=roi.RoiConfig(enabled=True, corner_box_px=120, carriage_box_px=140)
        )
        priors = {mid: pts + np.array([[2.0, -1.0], [-1.0, 2.0], [1.0, 1.0], [-2.0, -1.0]]) for mid, pts in truth.items()}
        corners, ids, rejected = detector.detect(frame, priors=priors)
        self.assertIsNotNone(ids)
        found = set(int(i) for i in np.asarray(ids).reshape(-1))
        self.assertEqual(found, {0, 1, 2, 3, 4})
        by_id = {int(mid): c.reshape(4, 2) for c, mid in zip(corners, np.asarray(ids).reshape(-1))}
        for marker_id, pts in truth.items():
            err = float(np.mean(np.linalg.norm(by_id[marker_id] - pts, axis=1)))
            self.assertLess(err, 3.0)

    def test_geometric_roi_carriage_uses_aruco_confirmation_not_black_white(self):
        frame, truth = self.make_frame()
        detector = aruco.ArucoMarkerDetector(
            roi_config=roi.RoiConfig(
                enabled=True, geometric_detection=True
            )
        )
        prior = truth[4] + np.asarray(
            [[1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [-1.0, -1.0]]
        )
        with mock.patch.object(
            subpixel_refiner,
            "confirm_black_white_marker",
            side_effect=AssertionError("carriage should not use black/white confirmation"),
        ):
            corners, ids, _ = detector.detect(frame, priors={4: prior})

        self.assertIsNotNone(ids)
        self.assertEqual(set(np.asarray(ids).reshape(-1).tolist()), {4})
        self.assertIn(
            "ArUco", detector.last_roi_debug["confirmations"][4]["reason"]
        )

    def test_geometric_roi_uses_corner_subpix_fast_path(self):
        frame, truth = self.make_frame()
        detector = aruco.ArucoMarkerDetector(
            roi_config=roi.RoiConfig(
                enabled=True, geometric_detection=True
            )
        )
        priors = {
            marker_id: corners.copy() for marker_id, corners in truth.items()
        }
        with mock.patch.object(
            subpixel_refiner,
            "locate_square_in_box",
            side_effect=AssertionError("cornerSubPix should avoid line-fit fallback"),
        ):
            corners, ids, _rejected = detector.detect(frame, priors=priors)
        self.assertEqual(set(np.asarray(ids).reshape(-1).tolist()), {0, 1, 2, 3, 4})
        self.assertEqual(len(corners), 5)

    def test_geometric_roi_confirmed_corner_prior_skips_box_fallback(self):
        # cornerSubPix can diverge onto the inner pattern while the prior
        # corners are already correct; a corner prior that still confirms
        # must not pay for full line-fit refinement.
        frame, truth = self.make_frame()
        detector = aruco.ArucoMarkerDetector(
            roi_config=roi.RoiConfig(
                enabled=True, geometric_detection=True
            )
        )
        with mock.patch.object(
            detector.cv2,
            "cornerSubPix",
            side_effect=lambda _gray, points, *_args, **_kwargs: points.__iadd__(20.0),
        ), mock.patch.object(
            subpixel_refiner,
            "locate_square_in_box",
            side_effect=AssertionError(
                "confirmed corner prior should skip line-fit fallback"
            ),
        ):
            corners, ids, _rejected = detector.detect(
                frame, priors={0: truth[0].copy()}
            )
        self.assertEqual(set(np.asarray(ids).reshape(-1).tolist()), {0})
        np.testing.assert_allclose(
            corners[0].reshape(4, 2), truth[0], atol=1e-6
        )

    def test_geometric_roi_unconfirmed_corner_prior_still_falls_back(self):
        frame, truth = self.make_frame()
        detector = aruco.ArucoMarkerDetector(
            roi_config=roi.RoiConfig(
                enabled=True, geometric_detection=True
            )
        )
        def fallback_locate(_gray, _box, approx_corners=None, config=None):
            return subpixel_refiner.SubpixelRefinement(
                success=True,
                corners=np.asarray(approx_corners, dtype=np.float64),
            )

        with mock.patch.object(
            detector.cv2,
            "cornerSubPix",
            side_effect=lambda _gray, points, *_args, **_kwargs: points.__iadd__(20.0),
        ), mock.patch.object(
            subpixel_refiner,
            "confirm_marker_edges",
            return_value=False,
        ), mock.patch.object(
            subpixel_refiner,
            "locate_square_in_box",
            side_effect=fallback_locate,
        ) as locate:
            corners, ids, _rejected = detector.detect(
                frame, priors={0: truth[0].copy()}
            )
        self.assertEqual(locate.call_count, 1)
        self.assertEqual(set(np.asarray(ids).reshape(-1).tolist()), {0})
        self.assertEqual(len(corners), 1)

    def test_geometric_roi_accepts_dark_centered_markers(self):
        frame, truth = self.make_frame()
        detector = aruco.ArucoMarkerDetector(
            roi_config=roi.RoiConfig(
                enabled=True, geometric_detection=True
            )
        )
        dark_centre = subpixel_refiner.MarkerContrast(
            confirmed=False,
            border_median=20.0,
            inner_median=15.0,
            contrast=-5.0,
            reason="inner not light",
        )
        with mock.patch.object(
            subpixel_refiner,
            "confirm_black_white_marker",
            return_value=dark_centre,
        ):
            corners, ids, _rejected = detector.detect(
                frame, priors={mid: c.copy() for mid, c in truth.items()}
            )
        self.assertEqual(set(np.asarray(ids).reshape(-1).tolist()), {0, 1, 2, 3, 4})
        self.assertEqual(len(corners), 5)

    def test_geometric_roi_accepts_dark_centered_marker_after_box_fallback(self):
        frame, truth = self.make_frame()
        detector = aruco.ArucoMarkerDetector(
            roi_config=roi.RoiConfig(
                enabled=True, geometric_detection=True
            )
        )
        shifted = {
            marker_id: pts + np.asarray([9.0, -9.0])
            for marker_id, pts in truth.items()
        }
        dark_centre = subpixel_refiner.MarkerContrast(
            confirmed=False,
            border_median=20.0,
            inner_median=15.0,
            contrast=-5.0,
            reason="inner not light",
        )

        def fallback_locate(gray, box, approx_corners=None, config=None):
            # approx_corners are local to the ROI crop; recover the crop
            # offset by matching against the shifted priors' boxes.
            approx = np.asarray(approx_corners, dtype=np.float64).reshape(-1, 2)
            for marker_id, prior in shifted.items():
                box_px = (180 if marker_id == 4 else 140) * geometric.detection_scale(frame.shape)
                bx, by, _bw, _bh = roi._box_for_points(prior, box_px, frame.shape)
                if np.allclose(approx, prior - np.asarray([bx, by])):
                    return subpixel_refiner.SubpixelRefinement(
                        success=True,
                        corners=truth[marker_id] - np.asarray([bx, by]),
                    )
            raise AssertionError("approx corners match no shifted prior")

        with mock.patch.object(
            detector.cv2,
            "cornerSubPix",
            side_effect=lambda _gray, points, *_args, **_kwargs: points.__iadd__(20.0),
        ), mock.patch.object(
            subpixel_refiner,
            "locate_square_in_box",
            side_effect=fallback_locate,
        ), mock.patch.object(
            subpixel_refiner,
            "confirm_black_white_marker",
            return_value=dark_centre,
        ), mock.patch.object(
            subpixel_refiner,
            "confirm_dark_border",
            wraps=subpixel_refiner.confirm_dark_border,
        ) as dark_border:
            corners, ids, _rejected = detector.detect(frame, priors=shifted)
        self.assertEqual(set(np.asarray(ids).reshape(-1).tolist()), {0, 1, 2, 3, 4})
        self.assertEqual(dark_border.call_count, 4)
        by_id = {int(mid): c.reshape(4, 2) for c, mid in zip(corners, np.asarray(ids).reshape(-1))}
        for marker_id, pts in truth.items():
            np.testing.assert_allclose(by_id[marker_id], pts, atol=1e-6)

    def test_detect_seed_carriage_returns_only_id_four(self):
        detector = aruco.ArucoMarkerDetector.__new__(
            aruco.ArucoMarkerDetector
        )
        corner_zero = MarkerTrackerTests.marker_corners((20, 20))
        carriage = MarkerTrackerTests.marker_corners((80, 80))
        detector._detect_aruco = mock.Mock(
            return_value=(
                [corner_zero, carriage],
                np.asarray([[0], [4]], dtype=np.int32),
                0,
            )
        )

        seed = detector.detect_seed_carriage(np.zeros((100, 100, 3), dtype=np.uint8))

        np.testing.assert_allclose(seed, carriage.reshape(4, 2))

    @staticmethod
    def sized_candidate(center, area):
        center = np.asarray(center, dtype=np.float64)
        half = np.sqrt(float(area)) / 2.0
        corners = center + np.asarray(
            [[-half, -half], [half, -half], [half, half], [-half, half]],
            dtype=np.float64,
        )
        return {
            "corners": corners,
            "center": center,
            "area": float(area),
            "compactness": 0.79,
            "contrast": 200.0,
            "confirmed": True,
        }

    def test_select_geometric_candidates_rejects_size_outlier_and_exempts_carriage(self):
        candidates = [
            self.sized_candidate((100, 100), 4900),
            self.sized_candidate((1100, 100), 4900),
            self.sized_candidate((1100, 700), 4900),
            self.sized_candidate((100, 700), 4900),
            self.sized_candidate((600, 400), 90000),
            self.sized_candidate((160, 160), 40000),
        ]

        assigned, reference_area, rejected = geometric.select_geometric_candidates(
            candidates, (720, 1280), ratio=1.8
        )

        self.assertEqual(reference_area, 4900.0)
        self.assertEqual(set(assigned), {0, 1, 2, 3, 4})
        self.assertEqual(len(rejected), 1)
        self.assertLess(
            float(np.linalg.norm(assigned[4]["center"] - np.asarray([600.0, 400.0]))),
            1.0,
        )

    def test_roi_mode_never_calls_full_frame_detector(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        detector = aruco.ArucoMarkerDetector(
            roi_config=roi.RoiConfig(
                enabled=True, geometric_detection=True
            )
        )
        prior = np.asarray([[20, 20], [60, 20], [60, 60], [20, 60]], dtype=np.float64)

        with mock.patch.object(
            detector, "_detect_aruco", side_effect=AssertionError("full-frame scan")
        ):
            empty_corners, empty_ids, _ = detector.detect(frame, priors=None)
            missed_corners, missed_ids, _ = detector.detect(frame, priors={0: prior})

        self.assertEqual(empty_corners, [])
        self.assertIsNone(empty_ids)
        self.assertEqual(missed_corners, [])
        self.assertIsNone(missed_ids)

    def test_previous_with_roi_detects_inside_crop_and_maps_coordinates(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        config = roi.RoiConfig(
            enabled=True,
            previous_with_roi=True,
            carriage_box_px=40,
        )
        detector = aruco.ArucoMarkerDetector(roi_config=config)
        prior = np.asarray([[20, 20], [60, 20], [60, 60], [20, 60]], dtype=np.float64)
        crop_corners = np.asarray(
            [[[5, 5], [15, 5], [15, 15], [5, 15]]], dtype=np.float32
        )

        with mock.patch.object(
            detector,
            "_detect_aruco",
            return_value=(crop_corners, np.asarray([[4]]), 0),
        ) as detect:
            corners, ids, _rejected = detector.detect(frame, priors={4: prior})

        self.assertEqual(detect.call_count, 1)
        self.assertEqual(detect.call_args.args[0].shape, (40, 40, 3))
        np.testing.assert_array_equal(ids, np.asarray([[4]]))
        np.testing.assert_allclose(
            corners[0].reshape(4, 2),
            crop_corners.reshape(4, 2) + np.asarray([20.0, 20.0]),
        )

    def test_previous_with_roi_batches_multiple_boxes_in_one_detection(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        config = roi.RoiConfig(
            enabled=True, previous_with_roi=True, corner_box_px=40
        )
        detector = aruco.ArucoMarkerDetector(roi_config=config)
        priors = {
            0: np.asarray([[20, 20], [60, 20], [60, 60], [20, 60]], dtype=np.float64),
            1: np.asarray([[200, 100], [240, 100], [240, 140], [200, 140]], dtype=np.float64),
        }
        montage_corners = [
            np.asarray([[[5, 5], [15, 5], [15, 15], [5, 15]]], dtype=np.float32),
            np.asarray([[[48, 6], [58, 6], [58, 16], [48, 16]]], dtype=np.float32),
        ]
        montage_ids = np.asarray([[0], [1]], dtype=np.int32)

        with mock.patch.object(
            detector,
            "_detect_aruco",
            return_value=(montage_corners, montage_ids, 0),
        ) as detect:
            corners, ids, _rejected = detector.detect(frame, priors=priors)

        self.assertEqual(detect.call_count, 1)
        self.assertEqual(detect.call_args.args[0].shape, (40, 80, 3))
        self.assertEqual(set(np.asarray(ids).reshape(-1)), {0, 1})
        by_id = {int(mid): np.asarray(c).reshape(4, 2) for c, mid in zip(corners, np.asarray(ids).reshape(-1))}
        np.testing.assert_allclose(
            by_id[0], montage_corners[0].reshape(4, 2) + np.asarray([20.0, 20.0])
        )
        np.testing.assert_allclose(
            by_id[1],
            montage_corners[1].reshape(4, 2)
            + np.asarray([200.0 - 40.0, 100.0]),
        )

    def test_previous_with_roi_prefers_nearest_candidate_and_rejects_seam_crossers(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        config = roi.RoiConfig(
            enabled=True, previous_with_roi=True, corner_box_px=40
        )
        detector = aruco.ArucoMarkerDetector(roi_config=config)
        priors = {
            0: np.asarray([[20, 20], [60, 20], [60, 60], [20, 60]], dtype=np.float64),
            1: np.asarray([[200, 100], [240, 100], [240, 140], [200, 140]], dtype=np.float64),
        }
        def corners_at(x, y, size=10):
            return np.asarray(
                [[[x, y], [x + size, y], [x + size, y + size], [x, y + size]]],
                dtype=np.float32,
            )
        raw_corners = [
            corners_at(36, 6, 8),
            corners_at(38, 6, 8),
            corners_at(5, 5),
            corners_at(15, 15),
            corners_at(2, 6),
            corners_at(48, 6),
        ]
        raw_ids = np.asarray([[0], [0], [0], [0], [1], [1]], dtype=np.int32)
        with mock.patch.object(
            detector, "_processing_variants", return_value=[frame]
        ), mock.patch.object(
            detector, "_detect", return_value=(raw_corners, raw_ids, [])
        ):
            corners, ids, _rejected = detector.detect(frame, priors=priors)
        by_id = {int(mid): np.asarray(c).reshape(4, 2) for c, mid in zip(corners, np.asarray(ids).reshape(-1))}
        self.assertEqual(set(by_id), {0, 1})
        np.testing.assert_allclose(
            by_id[0], raw_corners[3].reshape(4, 2) + np.asarray([20.0, 20.0])
        )
        np.testing.assert_allclose(
            by_id[1],
            raw_corners[5].reshape(4, 2)
            + np.asarray([200.0 - 40.0, 100.0]),
        )

    def test_roi_config_requires_one_detector_mode(self):
        self.assertTrue(
            roi.RoiConfig(enabled=True).geometric_detection
        )
        with self.assertRaises(ValueError):
            roi.RoiConfig(
                enabled=True,
                previous_with_roi=True,
                geometric_detection=True,
            )


class DetectorTests(unittest.TestCase):
    def test_merges_ids_across_processing_methods_without_duplicates(self):
        detector = aruco.ArucoMarkerDetector.__new__(
            aruco.ArucoMarkerDetector
        )
        detector.cv2 = cv2
        detector.expected_ids = {0, 1}
        detector._processing_variants = lambda _frame, scale=None: [0, 1, 2]
        marker0 = MarkerTrackerTests.marker_corners((20, 20))
        larger_marker0 = MarkerTrackerTests.marker_corners((20, 20)) * 2
        marker1 = MarkerTrackerTests.marker_corners((80, 80))
        detector._detect = mock.Mock(
            side_effect=[
                ([marker0], np.asarray([[0]]), []),
                (
                    [larger_marker0, marker1],
                    np.asarray([[0], [1]]),
                    [],
                ),
            ]
        )

        corners, ids, rejected_count = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))

        np.testing.assert_array_equal(ids, [[0], [1]])
        self.assertEqual(len(corners), 2)
        self.assertEqual(rejected_count, 0)
        self.assertEqual(detector._detect.call_count, 2)

    def test_inflated_threshold_candidate_is_rejected(self):
        detector = aruco.ArucoMarkerDetector.__new__(
            aruco.ArucoMarkerDetector
        )
        detector.cv2 = cv2
        detector.expected_ids = {0, 1}
        detector._processing_variants = lambda _frame, scale=None: [0, 1]
        compact = MarkerTrackerTests.marker_corners((20, 20))
        inflated = MarkerTrackerTests.marker_corners((20, 20)) * 4
        marker1 = MarkerTrackerTests.marker_corners((80, 80))
        detector._detect = mock.Mock(
            side_effect=[
                ([compact], np.asarray([[0]]), []),
                ([inflated, marker1], np.asarray([[0], [1]]), []),
            ]
        )

        corners, ids, _rejected = detector.detect(
            np.zeros((100, 100, 3), dtype=np.uint8)
        )

        np.testing.assert_array_equal(ids, [[0], [1]])
        np.testing.assert_allclose(corners[0], compact)

    def test_detection_config_validates_limits(self):
        with self.assertRaises(ValueError):
            geometric.DetectionConfig(max_area_ratio=0.9)
        with self.assertRaises(ValueError):
            geometric.DetectionConfig(min_compactness=1.2)

    def test_subpixel_refinement_and_threshold_tuning_are_set(self):
        params = aruco.configure_aruco_params()

        self.assertEqual(
            params.cornerRefinementMethod,
            cv2.aruco.CORNER_REFINE_SUBPIX,
        )
        self.assertEqual(params.adaptiveThreshWinSizeMin, 3)
        self.assertEqual(params.adaptiveThreshWinSizeMax, 41)
        self.assertEqual(params.adaptiveThreshWinSizeStep, 10)
        self.assertEqual(params.errorCorrectionRate, 1.0)

    def test_detector_parameters_are_configured_with_legacy_opencv_api(self):
        parameters = SimpleNamespace(
            adaptiveThreshWinSizeMin=0,
            adaptiveThreshWinSizeMax=0,
            adaptiveThreshWinSizeStep=0,
            adaptiveThreshConstant=0,
            minMarkerPerimeterRate=0.0,
            maxMarkerPerimeterRate=0.0,
            polygonalApproxAccuracyRate=0.0,
            errorCorrectionRate=0.0,
            cornerRefinementMethod=0,
            cornerRefinementWinSize=0,
            cornerRefinementMaxIterations=0,
            cornerRefinementMinAccuracy=0.0,
        )
        legacy_aruco = SimpleNamespace(
            DetectorParameters_create=lambda: parameters,
            CORNER_REFINE_SUBPIX=1,
        )
        legacy_cv2 = SimpleNamespace(aruco=legacy_aruco)

        configured = aruco.configure_aruco_params(legacy_cv2)

        self.assertIs(configured, parameters)
        self.assertEqual(configured.cornerRefinementMethod, 1)
        self.assertEqual(configured.adaptiveThreshWinSizeMax, 41)
        self.assertEqual(configured.errorCorrectionRate, 1.0)

    def test_detects_required_markers_under_normal_and_dim_lighting(self):
        cv2_aruco = cv2.aruco
        dictionary = cv2_aruco.getPredefinedDictionary(cv2_aruco.DICT_4X4_50)
        canvas = np.full((800, 800), 210, dtype=np.uint8)
        generate_marker = getattr(cv2_aruco, "generateImageMarker", None)
        if generate_marker is None:
            generate_marker = cv2_aruco.drawMarker

        positions = {
            0: (100, 100),
            1: (700, 100),
            3: (700, 700),
            2: (100, 700),
            4: (400, 400),
        }
        marker_size = 100
        half_size = marker_size // 2
        for marker_id, (center_x, center_y) in positions.items():
            marker = generate_marker(dictionary, marker_id, marker_size)
            canvas[
                center_y - half_size:center_y + half_size,
                center_x - half_size:center_x + half_size,
            ] = marker

        detector = aruco.ArucoMarkerDetector()
        lighting_frames = (
            cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(
                np.clip(canvas.astype(np.float32) * 0.65 + 30, 0, 255).astype(
                    np.uint8
                ),
                cv2.COLOR_GRAY2BGR,
            ),
        )
        for frame in lighting_frames:
            _corners, ids, _rejected = detector.detect(frame)
            self.assertEqual(set(np.asarray(ids).reshape(-1)), set(positions))


class AdaptiveDetectionTests(unittest.TestCase):
    def test_detection_scale_grows_with_resolution(self):
        self.assertEqual(geometric.detection_scale((480, 640)), 1.0)
        self.assertAlmostEqual(
            geometric.detection_scale((3000, 4000)), 4000.0 / 960.0
        )

    def test_aruco_params_scale_windows_with_resolution(self):
        small = aruco.configure_aruco_params(scale=1.0)
        large = aruco.configure_aruco_params(scale=4.0)
        self.assertGreater(large.adaptiveThreshWinSizeMax, small.adaptiveThreshWinSizeMax)
        self.assertGreater(large.adaptiveThreshWinSizeStep, small.adaptiveThreshWinSizeStep)
        self.assertGreater(large.cornerRefinementWinSize, small.cornerRefinementWinSize)
        self.assertEqual(large.errorCorrectionRate, 1.0)

    def test_aruco_params_scale_smoothly_without_a_cliff(self):
        base = aruco.configure_aruco_params(scale=1.0)
        just_above = aruco.configure_aruco_params(scale=1.01)
        self.assertLess(
            just_above.adaptiveThreshWinSizeMax - base.adaptiveThreshWinSizeMax,
            10,
        )
        self.assertGreater(
            just_above.adaptiveThreshWinSizeMax, base.adaptiveThreshWinSizeMax
        )
        large = aruco.configure_aruco_params(scale=4.0)
        self.assertGreater(large.adaptiveThreshWinSizeMax, just_above.adaptiveThreshWinSizeMax)
        ultra_hd = aruco.configure_aruco_params(scale=4000.0 / 960.0)
        self.assertLess(
            ultra_hd.adaptiveThreshWinSizeMax - large.adaptiveThreshWinSizeMax,
            0.15 * large.adaptiveThreshWinSizeMax,
        )
        self.assertGreater(
            ultra_hd.adaptiveThreshWinSizeMax, large.adaptiveThreshWinSizeMax
        )

    def test_noisy_marker_2_needs_full_error_correction(self):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        marker = cv2.aruco.generateImageMarker(dictionary, 2, 120)
        cell = 120 // 6
        marker[cell:2 * cell, cell:2 * cell] = (
            255 - marker[cell:2 * cell, cell:2 * cell]
        )
        canvas = np.full((320, 320), 220, dtype=np.uint8)
        canvas[100:220, 100:220] = marker

        def detect_with_rate(rate):
            params = aruco.configure_aruco_params(scale=1.0)
            params.errorCorrectionRate = rate
            detector = cv2.aruco.ArucoDetector(dictionary, params)
            _corners, ids, _rejected = detector.detectMarkers(canvas)
            if ids is None:
                return set()
            return set(np.asarray(ids).reshape(-1).tolist())

        self.assertNotIn(2, detect_with_rate(0.5))
        self.assertEqual(detect_with_rate(1.0), {2})

    def test_processing_variants_scale_threshold_block(self):
        detector = aruco.ArucoMarkerDetector()
        frame = np.zeros((3000, 4000, 3), dtype=np.uint8)
        variants = list(detector._processing_variants(frame))
        self.assertEqual(len(variants), 4)
        self.assertEqual(variants[0].shape, (3000, 4000))
        self.assertEqual(detector._detector_scale, round(4000.0 / 960.0, 2))
        self.assertGreater(detector.clahe.getTilesGridSize()[0], 8)

    def test_detect_aruco_uses_full_resolution_frame_and_corners(self):
        detector = aruco.ArucoMarkerDetector()
        approx = np.asarray([[[10, 10], [50, 10], [50, 50], [10, 50]]], dtype=np.float32)
        frame = np.zeros((3000, 4000, 3), dtype=np.uint8)
        seen = []
        with mock.patch.object(
            detector, "_processing_variants", return_value=[frame]
        ), mock.patch.object(
            detector,
            "_detect",
            side_effect=lambda image: (
                seen.append(image.shape),
                ([approx], np.asarray([[4]], dtype=np.int32), []),
            )[1],
        ):
            corners, ids, _ = detector._detect_aruco(frame)
        self.assertEqual(seen, [frame.shape])
        self.assertEqual(ids.flatten().tolist(), [4])
        np.testing.assert_allclose(
            np.asarray(corners[0]).reshape(4, 2), approx.reshape(4, 2)
        )


if __name__ == "__main__":
    unittest.main()
