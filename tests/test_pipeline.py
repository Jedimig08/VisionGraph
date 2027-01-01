import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from vision import pipeline


class VisionPipelineTests(unittest.TestCase):
    def make_pipeline(self):
        pipe = pipeline.VisionPipeline(600, 400)
        pipe.detector = mock.Mock()
        pipe.tracker = mock.Mock()
        pipe.pose = mock.Mock()
        pipe.detector.detect.return_value = ("corners", "ids", 2)
        pipe.detector.last_carriage_gray = None
        pipe.tracker.update.return_value = "tracker-result"
        pipe.pose.update.return_value = "pose-estimate"
        return pipe

    def test_step_runs_detection_tracking_pose_and_counts_sequences(self):
        pipe = self.make_pipeline()
        frame = np.zeros((10, 10, 3), dtype=np.uint8)

        first = pipe.step(frame, now=1.0)
        second = pipe.step(frame, now=2.0)

        pipe.detector.detect.assert_called_with(frame, priors=None)
        pipe.tracker.update.assert_any_call(
            "corners", "ids", 2, frame.shape, now=1.0
        )
        pipe.pose.update.assert_any_call(
            "tracker-result", frame=frame, now=1.0, gray_roi=None
        )
        self.assertEqual(first.result, "tracker-result")
        self.assertEqual(first.estimate, "pose-estimate")
        self.assertEqual((first.seq, second.seq), (1, 2))

    def test_debug_off_builds_no_debug_dict(self):
        pipe = pipeline.VisionPipeline(600, 400, debug_enabled=False)
        pipe.detector = mock.Mock()
        pipe.tracker = mock.Mock()
        pipe.pose = mock.Mock()
        pipe.detector.detect.return_value = ("corners", "ids", 0)
        pipe.detector.last_carriage_gray = None
        pipe.tracker.update.return_value = mock.Mock(calibrated=False)
        pipe.step(np.zeros((10, 10, 3), dtype=np.uint8), now=1.0)
        self.assertIsNone(pipe.debug)

    def test_output_size_uses_marker_area_aspect(self):
        pipe = pipeline.VisionPipeline(600, 400)

        width, height = pipe.output_size

        self.assertEqual(max(width, height), 1000)
        self.assertEqual(round(width / height), 1)

    def test_reset_rebuilds_tracker_and_resets_pose(self):
        pipe = self.make_pipeline()
        old_tracker = pipe.tracker
        pipe.priors = {0: np.zeros((4, 2))}
        pipe.bootstrap_priors = {0: np.zeros((4, 2))}
        pipe.debug = {"status": "stale"}

        pipe.reset()

        self.assertIsNot(pipe.tracker, old_tracker)
        pipe.pose.reset.assert_called_once_with()
        self.assertIsNone(pipe.priors)
        self.assertIsNone(pipe.bootstrap_priors)
        self.assertIsNone(pipe.debug)

    def test_confirm_calibration_delegates_to_tracker(self):
        pipe = self.make_pipeline()
        pipe.tracker.confirm_calibration.return_value = True

        self.assertTrue(pipe.confirm_calibration())
        pipe.tracker.confirm_calibration.assert_called_once_with()

    def test_confirm_calibration_key_reports_state(self):
        tracker = mock.Mock()
        tracker.confirm_calibration.return_value = True
        self.assertIn("locked", pipeline.confirm_calibration_key(tracker))

        tracker.confirm_calibration.return_value = False
        tracker.calibration_confirmed = True
        self.assertIn("already locked", pipeline.confirm_calibration_key(tracker))

        tracker.calibration_confirmed = False
        self.assertIn("not ready", pipeline.confirm_calibration_key(tracker))


    def test_bootstrap_step_builds_priors_from_geometric_candidates(self):
        pipe = pipeline.VisionPipeline(600, 400)
        frame = np.full((720, 1280, 3), 245, dtype=np.uint8)
        centers = {0:(120,100),1:(1160,100),3:(1160,620),2:(120,620),4:(640,360)}
        def draw(center, size=70):
            pts = np.asarray([[-size/2,-size/2],[size/2,-size/2],[size/2,size/2],[-size/2,size/2]], dtype=np.float32)
            p = (pts + np.asarray(center, dtype=np.float32)).astype(np.int32)
            cv2 = __import__('cv2')
            cv2.fillConvexPoly(frame, p, (20, 20, 20))
            inner = ((pts*0.65) + np.asarray(center, dtype=np.float32)).astype(np.int32)
            cv2.fillConvexPoly(frame, inner, (235, 235, 235))
        for c in centers.values():
            draw(c)
        # Run a few times to satisfy tracker stability.
        seed = np.asarray(
            [[605, 325], [675, 325], [675, 395], [605, 395]], dtype=np.float64
        )
        step = None
        with mock.patch.object(
            pipe.detector, "_detect_aruco", return_value=([], None, 0)
        ), mock.patch.object(
            pipe.detector, "detect_seed_carriage", return_value=seed
        ):
            for i in range(4):
                step = pipe.bootstrap_step(frame, now=i * 0.1)
        self.assertIsNotNone(step)
        self.assertTrue(step.result.calibrated)
        self.assertEqual(pipe.debug["mode"], "bootstrap")
        self.assertTrue(pipe.debug["candidates"])
        self.assertTrue(pipe.debug["boxes"])
        self.assertIn("bootstrap:", pipe.debug["status"])
        priors = pipe.finish_bootstrap()
        self.assertIsNotNone(priors)
        self.assertEqual(set(priors), {0,1,2,3,4})

    def test_finish_bootstrap_seeds_carriage_from_corner_priors(self):
        pipe = pipeline.VisionPipeline(
            600, 400
        )

        def square(center):
            x, y = center
            return np.asarray(
                [[x - 10, y - 10], [x + 10, y - 10], [x + 10, y + 10], [x - 10, y + 10]],
                dtype=np.float64,
            )

        pipe.bootstrap_priors = {
            0: square((100, 100)),
            1: square((1100, 100)),
            3: square((1100, 700)),
            2: square((100, 700)),
        }
        pipe.carriage_seed = square((600, 400))
        priors = pipe.finish_bootstrap()

        self.assertEqual(set(priors), {0, 1, 2, 3, 4})
        np.testing.assert_allclose(
            priors[4].mean(axis=0), np.asarray([600.0, 400.0])
        )

    def test_geometric_bootstrap_waits_for_aruco_carriage_seed(self):
        pipe = pipeline.VisionPipeline(
            600, 400
        )
        result = mock.Mock()
        result.calibrated = True
        result.live_corners = {
            0: np.asarray([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float64),
            1: np.asarray([[90, 0], [100, 0], [100, 10], [90, 10]], dtype=np.float64),
            3: np.asarray([[90, 70], [100, 70], [100, 80], [90, 80]], dtype=np.float64),
            2: np.asarray([[0, 70], [10, 70], [10, 80], [0, 80]], dtype=np.float64),
        }
        frame = np.zeros((80, 100, 3), dtype=np.uint8)
        with (
            mock.patch.object(pipe.detector, "detect_seed_carriage", return_value=None),
            mock.patch.object(pipe.detector, "_detect_aruco", return_value=([], None, 0)),
            mock.patch.object(
                pipeline, "find_marker_squares", return_value=[]
            ),
            mock.patch.object(pipe.tracker, "update", return_value=result),
            mock.patch.object(pipe.pose, "update", return_value="pose-estimate"),
        ):
            step = pipe.bootstrap_step(frame, now=1.0)

        self.assertTrue(step.result.calibrated)
        self.assertFalse(pipe.bootstrap_ready)
        self.assertIn("waiting for ArUco carriage", pipe.debug["status"])
        self.assertIsNone(pipe.finish_bootstrap())

    def test_bootstrap_falls_back_to_aruco_when_geometry_finds_nothing(self):
        pipe = pipeline.VisionPipeline(600, 400)
        frame = np.zeros((80, 100, 3), dtype=np.uint8)
        aruco_corners = [
            np.asarray([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float64),
            np.asarray([[90, 0], [100, 0], [100, 10], [90, 10]], dtype=np.float64),
            np.asarray([[90, 70], [100, 70], [100, 80], [90, 80]], dtype=np.float64),
            np.asarray([[0, 70], [10, 70], [10, 80], [0, 80]], dtype=np.float64),
            np.asarray([[45, 35], [55, 35], [55, 45], [45, 45]], dtype=np.float64),
        ]
        aruco_ids = np.asarray([[0], [1], [3], [2], [4]], dtype=np.int32)
        result = mock.Mock()
        result.calibrated = True
        result.live_corners = {i: c for i, c in zip([0, 1, 3, 2, 4], aruco_corners)}
        with (
            mock.patch.object(pipe.detector, "_detect_aruco", return_value=(aruco_corners, aruco_ids, 0)),
            mock.patch.object(pipeline, "find_marker_squares", return_value=[]),
            mock.patch.object(pipe.tracker, "update", return_value=result),
            mock.patch.object(pipe.pose, "update", return_value="pose-estimate"),
        ):
            step = pipe.bootstrap_step(frame, now=1.0)
        self.assertTrue(step.result.calibrated)
        priors = pipe.finish_bootstrap()
        self.assertEqual(set(priors), {0, 1, 2, 3, 4})

    def test_geometric_bootstrap_seeds_carriage_from_aruco(self):
        pipe = pipeline.VisionPipeline(
            600, 400
        )
        carriage_seed = np.asarray(
            [[30, 20], [60, 20], [60, 50], [30, 50]], dtype=np.float64
        )
        result = mock.Mock()
        result.calibrated = True
        result.live_corners = {
            0: np.asarray([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float64),
            1: np.asarray([[90, 0], [100, 0], [100, 10], [90, 10]], dtype=np.float64),
            3: np.asarray([[90, 70], [100, 70], [100, 80], [90, 80]], dtype=np.float64),
            2: np.asarray([[0, 70], [10, 70], [10, 80], [0, 80]], dtype=np.float64),
        }
        frame = np.zeros((80, 100, 3), dtype=np.uint8)
        with (
            mock.patch.object(
                pipe.detector, "detect_seed_carriage", return_value=carriage_seed
            ),
            mock.patch.object(
                pipeline, "find_marker_squares", return_value=[]
            ),
            mock.patch.object(pipe.tracker, "update", return_value=result),
            mock.patch.object(pipe.pose, "update", return_value="pose-estimate"),
        ):
            pipe.bootstrap_step(frame, now=1.0)

        self.assertTrue(pipe.bootstrap_ready)
        self.assertIn("carriage confirmed by ArUco", pipe.debug["status"])
        self.assertIsNotNone(pipe.debug["carriage_seed"])
        priors = pipe.finish_bootstrap()
        np.testing.assert_allclose(priors[4], carriage_seed)

    def _sentinel_setup(self):
        import cv2

        frame = np.full((480, 640, 3), 245, dtype=np.uint8)
        centers = {0: (80, 80), 1: (560, 80), 3: (560, 400), 2: (80, 400), 4: (320, 240)}
        truth = {}
        for marker_id, (cx, cy) in centers.items():
            size = 36
            outer = np.asarray(
                [[cx - size, cy - size], [cx + size, cy - size],
                 [cx + size, cy + size], [cx - size, cy + size]],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(frame, outer, (20, 20, 20))
            inner = (outer - np.asarray([cx, cy])) * 0.65 + np.asarray([cx, cy])
            cv2.fillConvexPoly(frame, inner.astype(np.int32), (235, 235, 235))
            truth[marker_id] = outer.astype(np.float64)
        pipe = pipeline.VisionPipeline(
            600, 400
        )
        pipe.priors = {mid: pts.copy() for mid, pts in truth.items()}
        pipe.tracker.calibration_sources = {
            mid: truth[mid].mean(axis=0) for mid in (0, 1, 3, 2)
        }
        pipe.tracker.calibration = np.eye(3)
        return pipe, frame, truth

    def test_geometric_sentinel_checks_only_carriage_and_one_corner(self):
        pipe, frame, _truth = self._sentinel_setup()
        pipe.step(frame, now=1.0)
        self.assertEqual(set(pipe.debug["refinements"]), {4, 0})
        self.assertEqual(set(pipe.priors), {0, 1, 2, 3, 4})

    def test_geometric_sentinel_movement_triggers_full_corner_check(self):
        pipe, frame, _truth = self._sentinel_setup()
        pipe.priors[0] = pipe.priors[0] + 100.0
        pipe.step(frame, now=1.0)
        self.assertEqual(set(pipe.debug["refinements"]), {0, 1, 2, 3, 4})

    def test_geometric_rotates_sentinel_over_frames(self):
        pipe, frame, _truth = self._sentinel_setup()
        pipe.seq = pipeline.SENTINEL_CHECK_INTERVAL_FRAMES
        pipe.step(frame, now=1.0)
        self.assertEqual(set(pipe.debug["refinements"]), {4, 1})

    def test_geometric_skips_sentinel_between_checks(self):
        pipe, frame, _truth = self._sentinel_setup()
        pipe.seq = 1
        pipe.step(frame, now=1.0)
        self.assertEqual(set(pipe.debug["refinements"]), {4})
        self.assertEqual(set(pipe.priors), {0, 1, 2, 3, 4})

    def test_roi_modes_are_configured_on_the_detector(self):
        pipe = pipeline.VisionPipeline(
            600,
            400,
            marker_size_ratio=2.0,
        )

        self.assertEqual(pipe.detector.prior_config.marker_size_ratio, 2.0)

    def test_step_without_priors_does_not_scan_the_full_frame(self):
        pipe = pipeline.VisionPipeline(
            600, 400
        )
        frame = np.zeros((60, 80, 3), dtype=np.uint8)

        with mock.patch.object(
            pipe.detector, "_detect_aruco", side_effect=AssertionError("full-frame scan")
        ):
            step = pipe.step(frame, now=1.0)

        self.assertEqual(pipe.debug["mode"], "geometric")
        self.assertIsNotNone(step)

    def test_debug_full_frame_reports_black_square_candidates(self):
        pipe = self.make_pipeline()
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        candidate = {
            "corners": np.asarray([[2, 2], [10, 2], [10, 10], [2, 10]], dtype=np.float64),
            "center": np.asarray([6, 6], dtype=np.float64),
            "area": 64.0,
            "compactness": 0.8,
        }
        with (
            mock.patch.object(
                pipeline, "find_marker_squares", return_value=[candidate]
            ),
            mock.patch.object(
                pipeline, "_cluster_by_area", side_effect=lambda items: items
            ),
        ):
            debug = pipe.debug_full_frame(frame)

        self.assertEqual(debug["mode"], "full")
        self.assertEqual(len(debug["candidates"]), 1)
        self.assertTrue(debug["candidates"][0]["area_ok"])


    def test_geometric_bootstrap_uses_aruco_corners_when_refinement_fails(self):
        pipe = pipeline.VisionPipeline(
            600, 400
        )
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        corners = np.asarray(
            [[[100, 100], [130, 100], [130, 130], [100, 130]]], dtype=np.float32
        )
        ids = np.asarray([[0]], dtype=np.int32)
        failure = SimpleNamespace(success=False, corners=None, reason="no sharp edge transitions found")
        with (
            mock.patch.object(
                pipe.detector, "_detect_aruco", return_value=([corners], ids, 0)
            ),
            mock.patch.object(
                pipeline, "find_marker_squares", return_value=[]
            ),
            mock.patch.object(
                pipeline,
                "select_geometric_candidates",
                return_value=({}, 0.0, []),
            ),
            mock.patch.object(
                pipeline.subpixel_refiner,
                "locate_square_in_box",
                return_value=failure,
            ),
        ):
            pipe.bootstrap_step(frame, now=1.0)
        self.assertIn(0, pipe.debug["confirmations"])
        self.assertTrue(pipe.debug["confirmations"][0]["confirmed"])

    def test_stale_roi_priors_expire_after_repeated_misses(self):
        pipe = pipeline.VisionPipeline(
            600, 400
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        priors = {
            marker_id: np.full((4, 2), float(marker_id), dtype=np.float64)
            for marker_id in range(5)
        }
        pipe.priors = dict(priors)
        pipe.detector = mock.Mock()
        pipe.detector.detect.return_value = ([], None, 0)
        pipe.detector.last_debug = None
        pipe.tracker.calibration_sources = {
            marker_id: np.asarray([100.0, 100.0]) for marker_id in range(4)
        }
        with mock.patch.object(
            pipe.tracker,
            "update",
            return_value=SimpleNamespace(
                calibrated=True, live_corners={4: priors[4]}
            ),
        ):
            for _ in range(pipeline.PRIOR_MISS_LIMIT - 1):
                pipe.step(frame, now=1.0)
                self.assertEqual(set(pipe.priors), set(priors))
            # Corners only miss on frames where they are actually
            # checked (sentinel or full check), so expiry takes longer
            # than PRIOR_MISS_LIMIT frames, but repeated misses still
            # expire every stale corner prior.
            for _ in range(60):
                if set(pipe.priors) == {4}:
                    break
                pipe.step(frame, now=1.0)

        self.assertEqual(set(pipe.priors), {4})
        self.assertEqual(
            pipe._full_check_remaining, pipeline.SENTINEL_FULL_CHECK_FRAMES
        )

    def test_sentinel_rotation_keeps_all_corner_priors(self):
        pipe, frame, _truth = self._sentinel_setup()
        checked = set()
        for index in range(pipeline.SENTINEL_CHECK_INTERVAL_FRAMES * 4):
            pipe.step(frame, now=1.0 + index / 30.0)
            checked.update(pipe.debug["refinements"])
        self.assertEqual(set(pipe.priors), {0, 1, 2, 3, 4})
        self.assertEqual(checked, {0, 1, 2, 3, 4})


if __name__ == "__main__":
    unittest.main()
