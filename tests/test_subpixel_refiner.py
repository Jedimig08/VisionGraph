import math
import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from vision.detection import subpixel as subpixel_refiner
from vision.tracking import pose as pose_estimator


def rotated_square(center=(0.0, 0.0), half_size=20.0, angle_degrees=0.0):
    radians = math.radians(angle_degrees)
    cosine = math.cos(radians)
    sine = math.sin(radians)
    local = np.asarray(
        [
            [-half_size, -half_size],
            [half_size, -half_size],
            [half_size, half_size],
            [-half_size, half_size],
        ],
        dtype=np.float64,
    )
    rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    return local @ rotation.T + np.asarray(center, dtype=np.float64)


def render_filled_square(
    shape,
    center,
    half_size,
    angle_degrees,
    supersample=8,
    border_padding=255,
):
    height, width = shape
    high_resolution = np.full(
        (height * supersample, width * supersample),
        border_padding,
        dtype=np.uint8,
    )
    corners = rotated_square(center, half_size, angle_degrees)
    high_resolution_corners = (
        corners * supersample + (supersample - 1) / 2.0
    )
    cv2.fillPoly(
        high_resolution,
        [np.round(high_resolution_corners).astype(np.int32)],
        0,
    )
    return cv2.resize(
        high_resolution,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )


def corner_errors(measured, truth):
    return np.linalg.norm(np.asarray(measured) - np.asarray(truth), axis=1)


class SubpixelRefinerTests(unittest.TestCase):
    def test_refines_corners_angle_and_centre_beyond_corner_jitter(self):
        centre = (200.3, 190.7)
        angle = 7.3
        truth = rotated_square(centre, 55.2, angle)
        frame = render_filled_square((400, 400), centre, 55.2, angle)
        jitter = np.asarray(
            [[0.6, -0.4], [-0.7, 0.5], [0.4, 0.7], [-0.5, -0.6]],
            dtype=np.float64,
        )
        initial = truth + jitter

        result = subpixel_refiner.refine_marker_corners(frame, initial)

        self.assertTrue(result.success, result.reason)
        self.assertLess(result.rms_error_px, 0.6)
        initial_error = float(np.sqrt(np.mean(np.square(corner_errors(initial, truth)))))
        refined_error = float(
            np.sqrt(np.mean(np.square(corner_errors(result.corners, truth))))
        )
        self.assertLess(refined_error, initial_error * 0.6)
        self.assertAlmostEqual(
            pose_estimator.marker_axis_angle_degrees(result.corners, 180),
            angle,
            delta=0.3,
        )
        centre_error = np.linalg.norm(result.corners.mean(axis=0) - np.asarray(centre))
        self.assertLess(centre_error, 0.35)

    def test_fractional_centre_shift_is_preserved(self):
        first_centre = (200.0, 200.0)
        second_centre = (200.5, 199.5)
        first = subpixel_refiner.refine_marker_corners(
            render_filled_square((400, 400), first_centre, 55.2, 7.3),
            rotated_square(first_centre, 55.2, 7.3),
        )
        second = subpixel_refiner.refine_marker_corners(
            render_filled_square((400, 400), second_centre, 55.2, 7.3),
            rotated_square(second_centre, 55.2, 7.3),
        )

        self.assertTrue(first.success, first.reason)
        self.assertTrue(second.success, second.reason)
        measured_shift = second.corners.mean(axis=0) - first.corners.mean(axis=0)
        np.testing.assert_allclose(measured_shift, [0.5, -0.5], atol=0.1)

    def test_bgr_frames_are_supported(self):
        centre = (200.0, 200.0)
        truth = rotated_square(centre, 55.2, 0.0)
        gray = render_filled_square((400, 400), centre, 55.2, 0.0)
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        result = subpixel_refiner.refine_marker_corners(bgr, truth)

        self.assertTrue(result.success, result.reason)

    def test_featureless_frame_falls_back_with_a_reason(self):
        centre = (100.0, 100.0)
        result = subpixel_refiner.refine_marker_corners(
            np.full((200, 200), 255, dtype=np.uint8),
            rotated_square(centre, 40.0, 0.0),
        )

        self.assertFalse(result.success)
        self.assertTrue(result.reason)

    def test_disabled_and_invalid_inputs_are_rejected(self):
        frame = np.full((200, 200), 255, dtype=np.uint8)
        corners = rotated_square((100.0, 100.0), 40.0, 0.0)

        disabled = subpixel_refiner.refine_marker_corners(
            frame,
            corners,
            subpixel_refiner.SubpixelRefinerConfig(enabled=False),
        )
        invalid = subpixel_refiner.refine_marker_corners(
            frame,
            np.zeros((3, 2)),
        )

        self.assertFalse(disabled.success)
        self.assertIn("disabled", disabled.reason)
        self.assertFalse(invalid.success)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            subpixel_refiner.SubpixelRefinerConfig(samples_per_edge=2)
        with self.assertRaises(ValueError):
            subpixel_refiner.SubpixelRefinerConfig(search_radius_px=0)
        with self.assertRaises(ValueError):
            subpixel_refiner.SubpixelRefinerConfig(min_inliers_per_edge=30)
        with self.assertRaises(ValueError):
            subpixel_refiner.SubpixelRefinerConfig(edge_margin=0.5)


class PoseEstimatorRefinementIntegrationTests(unittest.TestCase):
    def make_estimator(self):
        return pose_estimator.PoseEstimator(
            pose_estimator.PoseEstimatorConfig(
                drawing_width_mm=400.0,
                drawing_height_mm=400.0,
                output_size=(401, 401),
                angle_smoothing_window=1,
                min_marker_area_px=100.0,
            )
        )

    def tracker_result(self, corners):
        return SimpleNamespace(
            calibrated=True,
            calibration=np.eye(3),
            live={4: np.asarray(corners, dtype=np.float64).mean(axis=0)},
            live_corners={4: np.asarray(corners, dtype=np.float64)},
            reliability={4: 1.0},
            output_size=(401, 401),
        )

    def test_pose_estimator_uses_refined_corners_when_frame_is_supplied(self):
        centre = (200.3, 190.7)
        angle = 7.3
        truth = rotated_square(centre, 55.2, angle)
        frame = render_filled_square((400, 400), centre, 55.2, angle)
        initial = truth + np.asarray(
            [[0.6, -0.4], [-0.7, 0.5], [0.4, 0.7], [-0.5, -0.6]],
            dtype=np.float64,
        )
        result = self.tracker_result(initial)

        raw = self.make_estimator().update(result, frame=None, now=0.0)
        refined = self.make_estimator().update(result, frame=frame, now=0.0)

        self.assertTrue(raw.valid)
        self.assertFalse(raw.refined)
        self.assertEqual(raw.refinement_reason, "no frame supplied")
        self.assertTrue(refined.valid)
        self.assertTrue(refined.refined)
        self.assertIsNotNone(refined.fit_error_px)
        self.assertLess(refined.fit_error_px, 0.6)
        self.assertLess(
            abs(refined.angle_deg - angle),
            abs(raw.angle_deg - angle),
        )
        self.assertAlmostEqual(refined.angle_deg, angle, delta=0.3)
        self.assertAlmostEqual(refined.x_mm, centre[0], delta=0.35)
        self.assertAlmostEqual(refined.y_mm, centre[1], delta=0.35)

    def test_refinement_failure_falls_back_to_aruco_corners(self):
        truth = rotated_square((200.0, 200.0), 55.2, 4.0)
        result = self.tracker_result(truth)

        pose = self.make_estimator().update(
            result,
            frame=np.full((400, 400), 255, dtype=np.uint8),
            now=0.0,
        )

        self.assertTrue(pose.valid)
        self.assertFalse(pose.refined)
        self.assertTrue(pose.refinement_reason)
        self.assertAlmostEqual(pose.angle_deg, 4.0, delta=0.01)


def render_marker_with_border(size, centre, outer, inner, angle):
    frame = np.full(size, 245, dtype=np.uint8)
    outer_corners = rotated_square(centre, outer, angle)
    inner_corners = rotated_square(centre, inner, angle)
    cv2.fillConvexPoly(frame, outer_corners.astype(np.int32), 20)
    cv2.fillConvexPoly(frame, inner_corners.astype(np.int32), 235)
    return frame


class LocateSquareTests(unittest.TestCase):
    def test_locate_square_in_box_without_approx(self):
        centre = (220.4, 200.6)
        angle = 9.0
        truth = rotated_square(centre, 60.0, angle)
        frame = render_marker_with_border((420, 420), centre, 60.0, 40.0, angle)
        box = (140, 120, 170, 170)

        result = subpixel_refiner.locate_square_in_box(frame, box)

        self.assertTrue(result.success, result.reason)
        self.assertLess(float(np.mean(corner_errors(result.corners, truth))), 1.5)

    def test_locate_square_in_box_with_approx_and_offset(self):
        centre = (300.2, 250.8)
        angle = -6.0
        truth = rotated_square(centre, 54.0, angle)
        frame = render_marker_with_border((500, 500), centre, 54.0, 36.0, angle)
        approx = truth + np.asarray([[1.5, -1.0], [-1.0, 1.0], [1.0, 1.5], [-1.2, -1.2]])
        box = (230, 180, 150, 150)

        result = subpixel_refiner.locate_square_in_box(frame, box, approx_corners=approx)

        self.assertTrue(result.success, result.reason)
        self.assertLess(float(np.max(corner_errors(result.corners, truth))), 2.5)

    def test_locate_square_in_box_survives_cord_overlay(self):
        centre = (220.0, 210.0)
        angle = 4.0
        truth = rotated_square(centre, 60.0, angle)
        frame = render_marker_with_border((440, 440), centre, 60.0, 40.0, angle)
        # Thin dark cord crossing one edge; should not break edge-line fit.
        cv2.line(frame, (140, 214), (320, 198), 30, 2)
        box = (140, 130, 170, 170)

        result = subpixel_refiner.locate_square_in_box(frame, box, approx_corners=truth)

        self.assertTrue(result.success, result.reason)
        self.assertLess(float(np.max(corner_errors(result.corners, truth))), 2.5)

    def test_locate_square_in_box_recovers_corner_under_cord(self):
        centre = (220.0, 210.0)
        angle = 0.0
        truth = rotated_square(centre, 60.0, angle)
        frame = render_marker_with_border((440, 440), centre, 60.0, 40.0, angle)
        corner = tuple(np.round(truth[0]).astype(int))
        cv2.line(frame, (corner[0] - 25, corner[1] - 5), (corner[0] + 25, corner[1] + 5), 30, 3)
        box = (140, 130, 170, 170)

        result = subpixel_refiner.locate_square_in_box(frame, box, approx_corners=truth)

        self.assertTrue(result.success, result.reason)
        self.assertLess(float(np.max(corner_errors(result.corners, truth))), 3.0)

    def test_scaled_config_scales_search_and_shift(self):
        config = subpixel_refiner.scaled_config(4.0, 5.0, base_resolution=960, target_resolution=1440)

        self.assertAlmostEqual(config.search_radius_px, 6.0)
        self.assertAlmostEqual(config.max_corner_shift_px, 7.5)

    def test_adaptive_config_scales_all_pixel_settings(self):
        base = subpixel_refiner.adaptive_config((480, 640))
        large = subpixel_refiner.adaptive_config((3000, 4000))
        scale = 4000.0 / 960.0

        self.assertAlmostEqual(base.search_radius_px, 1.5)
        self.assertAlmostEqual(large.search_radius_px, 1.5 * scale)
        self.assertAlmostEqual(large.scan_step_px, 0.25 * scale)
        self.assertAlmostEqual(large.min_gradient, 15.0 / scale)
        self.assertAlmostEqual(large.max_fit_error_px, 1.5 * scale)
        self.assertAlmostEqual(large.max_corner_shift_px, 3.0 * scale)
        self.assertAlmostEqual(large.min_edge_length_px, 8.0 * scale)
        self.assertEqual(large.samples_per_edge, max(12, round(12 * scale)))
        self.assertEqual(large.min_inliers_per_edge, max(4, round(4 * scale)))


class ConfirmBlackWhiteMarkerTests(unittest.TestCase):
    @staticmethod
    def render(outer, inner):
        frame = np.full((200, 200), 245, dtype=np.uint8)
        corners = rotated_square((100.0, 100.0), 45.0, 0.0)
        cv2.fillConvexPoly(frame, corners.astype(np.int32), outer)
        inner_corners = (corners - np.asarray([100.0, 100.0])) * 0.65 + np.asarray([100.0, 100.0])
        cv2.fillConvexPoly(frame, inner_corners.astype(np.int32), inner)
        return frame, corners

    def test_confirms_dark_border_with_light_inner_square(self):
        frame, corners = self.render(20, 235)

        measured = subpixel_refiner.confirm_black_white_marker(frame, corners)

        self.assertTrue(measured.confirmed, measured.reason)
        self.assertGreater(measured.contrast, 150.0)

    def test_rejects_inverted_and_all_dark_squares(self):
        inverted, inverted_corners = self.render(235, 20)
        dark, dark_corners = self.render(20, 20)

        self.assertFalse(
            subpixel_refiner.confirm_black_white_marker(inverted, inverted_corners).confirmed
        )
        self.assertFalse(
            subpixel_refiner.confirm_black_white_marker(dark, dark_corners).confirmed
        )


class ConfirmMarkerEdgesTests(unittest.TestCase):
    def test_confirms_edges_at_true_corners(self):
        frame, corners = ConfirmBlackWhiteMarkerTests.render(20, 235)
        self.assertTrue(
            subpixel_refiner.confirm_marker_edges(frame, corners)
        )

    def test_rejects_corners_shifted_off_the_marker(self):
        frame, corners = ConfirmBlackWhiteMarkerTests.render(20, 235)
        shifted = corners + np.asarray([10.0, 0.0])
        self.assertFalse(
            subpixel_refiner.confirm_marker_edges(frame, shifted)
        )

    def test_rejects_dark_background(self):
        frame, corners = ConfirmBlackWhiteMarkerTests.render(20, 235)
        frame[frame == 245] = 25
        self.assertFalse(
            subpixel_refiner.confirm_marker_edges(frame, corners)
        )


class OrderCornersByPositionTests(unittest.TestCase):
    def test_orders_rotated_square_statelessly(self):
        corners = rotated_square((200.0, 200.0), 50.0, 12.0)
        shuffled = corners[[2, 0, 3, 1]]
        ordered = subpixel_refiner.order_corners_by_position(shuffled)
        np.testing.assert_allclose(ordered[0], corners[0], atol=1e-6)
        np.testing.assert_allclose(ordered[1], corners[1], atol=1e-6)
        np.testing.assert_allclose(ordered[2], corners[2], atol=1e-6)
        np.testing.assert_allclose(ordered[3], corners[3], atol=1e-6)


class RoiPoseRefinementTests(unittest.TestCase):
    def test_padded_crop_refinement_matches_full_frame_across_resolutions(self):
        config = subpixel_refiner.SubpixelRefinerConfig()
        margin = config.search_radius_px + config.max_corner_shift_px + 4.0
        cases = (
            ((480, 640), 8),
            ((720, 1280), 4),
            ((1080, 1920), 2),
            ((1800, 4000), 2),
        )
        for shape, supersample in cases:
            height, width = shape
            center = (width * 0.5 + 0.37, height * 0.5 - 0.29)
            half_size = max(24.0, min(shape) * 0.06)
            truth = rotated_square(center, half_size, 7.3)
            frame = cv2.GaussianBlur(
                render_filled_square(shape, center, half_size, 7.3, supersample),
                (3, 3),
                0,
            )
            initial = truth + np.asarray(
                [[0.6, -0.4], [-0.7, 0.5], [0.4, 0.7], [-0.5, -0.6]]
            )
            box = (
                int(math.floor(truth[:, 0].min() - margin)),
                int(math.floor(truth[:, 1].min() - margin)),
                int(math.ceil(truth[:, 0].max() + margin))
                - int(math.floor(truth[:, 0].min() - margin)),
                int(math.ceil(truth[:, 1].max() + margin))
                - int(math.floor(truth[:, 1].min() - margin)),
            )
            full = subpixel_refiner.refine_marker_corners(frame, initial, config)
            cropped = subpixel_refiner.refine_marker_corners_in_box(
                frame, initial, box, config
            )
            self.assertTrue(full.success, f"{shape}: {full.reason}")
            self.assertTrue(cropped.success, f"{shape}: {cropped.reason}")
            np.testing.assert_allclose(cropped.corners, full.corners, atol=0.15)
            self.assertAlmostEqual(cropped.rms_error_px, full.rms_error_px, delta=0.03)
            self.assertEqual(len(cropped.edge_rms_px), len(full.edge_rms_px))

    def test_pose_estimator_refines_inside_padded_roi_and_matches_full_frame(self):
        center = (320.37, 239.71)
        half_size = 55.2
        angle = 7.3
        truth = rotated_square(center, half_size, angle)
        initial = truth + np.asarray(
            [[0.6, -0.4], [-0.7, 0.5], [0.4, 0.7], [-0.5, -0.6]]
        )
        frame = render_filled_square((480, 640), center, half_size, angle)
        expected = subpixel_refiner.refine_marker_corners(frame, initial)
        self.assertTrue(expected.success, expected.reason)

        from tests.test_pose_estimator import tracker_result

        estimator = pose_estimator.PoseEstimator(
            pose_estimator.PoseEstimatorConfig(
                drawing_width_mm=600,
                drawing_height_mm=400,
                output_size=(1001, 501),
            )
        )
        with mock.patch.object(
            subpixel_refiner,
            "_to_grayscale",
            wraps=subpixel_refiner._to_grayscale,
        ) as grayscale, mock.patch.object(
            subpixel_refiner,
            "refine_marker_corners_in_box",
            wraps=subpixel_refiner.refine_marker_corners_in_box,
        ) as roi_refine:
            estimate = estimator.update(tracker_result(initial), frame=frame, now=1.0)

        self.assertTrue(estimate.valid)
        self.assertTrue(estimate.refined)
        self.assertEqual(roi_refine.call_count, 1)
        self.assertEqual(grayscale.call_count, 1)
        self.assertLess(grayscale.call_args.args[0].shape[0], frame.shape[0])
        self.assertLess(grayscale.call_args.args[0].shape[1], frame.shape[1])
        np.testing.assert_allclose(estimate.corners_px, expected.corners, atol=0.35)
        self.assertAlmostEqual(estimate.fit_error_px, expected.rms_error_px, delta=0.1)
        self.assertAlmostEqual(estimate.angle_deg, angle, delta=0.3)

    def test_pose_estimator_falls_back_to_full_frame_near_border(self):
        center = (12.0, 12.0)
        truth = rotated_square(center, 8.0, 0.0)
        frame = render_filled_square((100, 100), center, 8.0, 0.0)

        from tests.test_pose_estimator import tracker_result

        estimator = pose_estimator.PoseEstimator(
            pose_estimator.PoseEstimatorConfig(
                drawing_width_mm=600,
                drawing_height_mm=400,
                output_size=(1001, 501),
            )
        )
        with mock.patch.object(
            pose_estimator.subpixel_refiner,
            "refine_marker_corners",
            wraps=subpixel_refiner.refine_marker_corners,
        ) as full_refine, mock.patch.object(
            pose_estimator.subpixel_refiner,
            "refine_marker_corners_in_box",
            side_effect=AssertionError("border ROI must not be used"),
        ):
            estimator.update(tracker_result(truth), frame=frame, now=1.0)
        self.assertEqual(full_refine.call_count, 1)

    def test_padded_crop_rejects_invalid_box_and_outside_corners(self):
        corners = rotated_square((50.0, 50.0), 20.0, 0.0)
        frame = render_filled_square((100, 100), (50.0, 50.0), 20.0, 0.0)
        config = subpixel_refiner.SubpixelRefinerConfig()

        outside = subpixel_refiner.refine_marker_corners_in_box(
            frame, corners, (35, 35, 20, 20), config
        )
        self.assertFalse(outside.success)
        self.assertEqual(outside.reason, "marker outside refinement ROI")

        invalid = subpixel_refiner.refine_marker_corners_in_box(
            frame, corners, (-1, 10, 80, 80), config
        )
        self.assertFalse(invalid.success)
        self.assertEqual(invalid.reason, "invalid refinement ROI")


if __name__ == "__main__":
    unittest.main()
