import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

import limit_area
import overlay
from vision import pipeline
from vision.detection.aruco import merge_marker_ids


class MarkerIdMergeTests(unittest.TestCase):
    def test_merge_normalizes_mixed_id_shapes(self):
        base_ids = np.array([[3], [8]], dtype=np.int32)
        additional_ids = np.array([13], dtype=np.int64)

        merged = merge_marker_ids(base_ids, additional_ids)

        self.assertEqual(merged.shape, (3, 1))
        self.assertEqual(merged.dtype, np.int32)
        np.testing.assert_array_equal(merged, [[3], [8], [13]])

    def test_full_frame_display_skips_calibration_warp(self):
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        result = SimpleNamespace(calibration=np.eye(3), output_size=(4, 2))
        with (
            mock.patch.object(overlay, "draw_tracking_status"),
            mock.patch.object(cv2, "warpPerspective") as warp,
        ):
            display_frame = overlay.prepare_display_frame(
                frame,
                result,
                show_full_frame=True,
            )

        warp.assert_not_called()
        self.assertEqual(display_frame.shape, frame.shape)
        self.assertIsNot(display_frame, frame)

    def test_corrected_display_keeps_calibration_warp(self):
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        result = SimpleNamespace(calibration=np.eye(3), output_size=(4, 2))
        corrected = np.zeros((2, 4, 3), dtype=np.uint8)
        with (
            mock.patch.object(overlay, "draw_tracking_status"),
            mock.patch.object(
                cv2,
                "warpPerspective",
                return_value=corrected,
            ) as warp,
        ):
            display_frame = overlay.prepare_display_frame(
                frame,
                result,
                show_full_frame=False,
            )

        warp.assert_called_once()
        self.assertIs(display_frame, corrected)

    def test_corrected_frame_is_warped_before_tracking_overlays(self):
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        result = SimpleNamespace(calibration=np.eye(3), output_size=(8, 6))
        corrected = np.zeros((6, 8, 3), dtype=np.uint8)
        with (
            mock.patch.object(
                cv2,
                "warpPerspective",
                return_value=corrected,
            ) as warp,
            mock.patch.object(overlay, "draw_tracking_status") as draw,
        ):
            display_frame = overlay.prepare_display_frame(
                frame,
                result,
                show_full_frame=False,
            )

        self.assertIs(display_frame, corrected)
        warp.assert_called_once_with(frame, result.calibration, result.output_size)
        draw.assert_called_once_with(
            corrected, result, result.calibration, None, None
        )

    def test_warp_perspective_changes_source_image_coordinates(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        frame[2, 3] = (255, 255, 255)
        homography = np.asarray(
            [[1, 0, 2], [0, 1, 1], [0, 0, 1]],
            dtype=np.float32,
        )
        result = SimpleNamespace(
            calibration=homography,
            output_size=(12, 12),
        )
        with mock.patch.object(overlay, "draw_tracking_status"):
            corrected = overlay.prepare_display_frame(
                frame,
                result,
                show_full_frame=False,
            )

        np.testing.assert_array_equal(corrected[3, 5], (255, 255, 255))
        self.assertEqual(corrected.shape, (12, 12, 3))

    def test_confirm_key_reports_tracker_state(self):
        tracker = mock.Mock()
        tracker.confirm_calibration.return_value = True
        self.assertIn("locked", pipeline.confirm_calibration_key(tracker))

        tracker.confirm_calibration.return_value = False
        tracker.calibration_confirmed = True
        self.assertIn("already locked", pipeline.confirm_calibration_key(tracker))

        tracker.calibration_confirmed = False
        self.assertIn("not ready", pipeline.confirm_calibration_key(tracker))

    def test_locked_display_draws_only_the_carriage_marker(self):
        corners = np.zeros((1, 4, 2), dtype=np.float32)
        result = SimpleNamespace(
            live={0: np.array([10.0, 10.0]), 4: np.array([100.0, 100.0])},
            live_corners={0: corners, 4: corners},
            remembered={},
            tracks={},
            missing=(),
            reliability={4: 1.0},
            rejected_count=0,
            calibrated=True,
            calibration_observations={4: 3},
            calibration_confirmed=True,
            calibration_pending=False,
            tracked_ids=(4,),
        )
        frame = np.zeros((800, 1200, 3), dtype=np.uint8)

        with mock.patch.object(cv2.aruco, "drawDetectedMarkers") as draw:
            overlay.draw_tracking_status(frame, result)

        np.testing.assert_array_equal(
            np.asarray(draw.call_args[0][2]).reshape(-1),
            [4],
        )

    def test_pose_status_is_drawn_when_a_pose_is_supplied(self):
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        result = SimpleNamespace(calibration=None, output_size=(4, 2))
        pose = SimpleNamespace(valid=False, reason="marker not detected live")
        with (
            mock.patch.object(overlay, "draw_tracking_status"),
            mock.patch.object(overlay, "draw_pose_status") as draw_pose,
        ):
            display_frame = overlay.prepare_display_frame(
                frame,
                result,
                show_full_frame=True,
                pose=pose,
            )

        draw_pose.assert_called_once_with(display_frame, pose, None)


class LimitAreaDisplayTests(unittest.TestCase):
    def test_limit_rect_pixels_uses_marker_area_scale(self):
        working_area = limit_area.LimitArea(-600, -400, 1200, 800)

        top_left, bottom_right = overlay.limit_rect_pixels(
            (600, 400), working_area, (1000, 667)
        )

        self.assertEqual(top_left, (-999, -666))
        self.assertEqual(bottom_right, (1998, 1332))


class RoiDebugOverlayTests(unittest.TestCase):
    def test_draw_roi_debug_marks_candidates_boxes_and_refinements(self):
        frame = np.zeros((160, 200, 3), dtype=np.uint8)
        corners = np.asarray([[20, 20], [60, 20], [60, 60], [20, 60]], dtype=np.float64)
        debug = {
            "mode": "bootstrap",
            "status": "bootstrap: 1/5 IDs",
            "candidates": [
                {
                    "corners": corners,
                    "center": np.asarray([40, 40]),
                    "area": 1600.0,
                    "compactness": 0.8,
                    "area_ok": True,
                    "assigned_id": 0,
                    "refined": True,
                }
            ],
            "boxes": {0: (10, 10, 60, 60)},
            "refinements": {
                0: {"success": True, "reason": "", "corners": corners}
            },
        }

        result = overlay.draw_roi_debug(frame, debug)

        self.assertIs(result, frame)
        self.assertGreater(int(np.count_nonzero(frame)), 0)

    def test_draw_roi_debug_labels_aruco_carriage_seed(self):
        frame = np.zeros((160, 200, 3), dtype=np.uint8)
        corners = np.asarray([[80, 60], [120, 60], [120, 100], [80, 100]], dtype=np.float64)
        debug = {
            "mode": "bootstrap",
            "status": "carriage confirmed by ArUco",
            "carriage_seed": {"corners": corners, "reason": "ArUco carriage seed"},
        }

        with mock.patch.object(overlay, "_roi_text") as text:
            overlay.draw_roi_debug(frame, debug)

        labels = [str(call.args[1]) for call in text.call_args_list]
        self.assertIn("4 ArUco seed", labels)

    def test_draw_roi_debug_tolerates_missing_geometry(self):
        frame = np.zeros((160, 200, 3), dtype=np.uint8)
        debug = {
            "mode": "roi",
            "status": "ROI tracking: 0/5 found",
            "candidates": [
                {
                    "corners": None,
                    "center": None,
                    "area": 0.0,
                    "area_ok": False,
                    "assigned_id": None,
                }
            ],
            "boxes": {4: (10, 10, 40, 40)},
            "refinements": {
                4: {"success": False, "reason": "no square", "corners": None}
            },
        }

        result = overlay.draw_roi_debug(frame, debug)

        self.assertIs(result, frame)
        self.assertGreater(int(np.count_nonzero(frame)), 0)

    def test_draw_roi_debug_labels_confirmation_failure(self):
        frame = np.zeros((160, 200, 3), dtype=np.uint8)
        corners = np.asarray([[20, 20], [60, 20], [60, 60], [20, 60]], dtype=np.float64)
        debug = {
            "mode": "geometric-roi",
            "status": "geometric ROI: 0/1 found",
            "candidates": [
                {
                    "corners": corners,
                    "center": corners.mean(axis=0),
                    "area": 1600.0,
                    "confirmed": False,
                    "reason": "inner not light",
                    "area_ok": True,
                    "assigned_id": 0,
                }
            ],
            "boxes": {},
            "refinements": {},
        }

        with mock.patch.object(overlay, "_roi_text") as text:
            overlay.draw_roi_debug(frame, debug)

        labels = [str(call.args[1]) for call in text.call_args_list]
        self.assertTrue(any("NW" in label for label in labels))
        self.assertIn("inner not light", labels)
