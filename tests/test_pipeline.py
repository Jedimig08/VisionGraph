import unittest
from unittest import mock

import numpy as np

import pipeline


class VisionPipelineTests(unittest.TestCase):
    def make_pipeline(self):
        pipe = pipeline.VisionPipeline(600, 400)
        pipe.detector = mock.Mock()
        pipe.tracker = mock.Mock()
        pipe.pose = mock.Mock()
        pipe.detector.detect.return_value = ("corners", "ids", 2)
        pipe.tracker.update.return_value = "tracker-result"
        pipe.pose.update.return_value = "pose-estimate"
        return pipe

    def test_step_runs_detection_tracking_pose_and_counts_sequences(self):
        pipe = self.make_pipeline()
        frame = np.zeros((10, 10, 3), dtype=np.uint8)

        first = pipe.step(frame, now=1.0)
        second = pipe.step(frame, now=2.0)

        pipe.detector.detect.assert_called_with(frame)
        pipe.tracker.update.assert_any_call(
            "corners", "ids", 2, frame.shape, now=1.0
        )
        pipe.pose.update.assert_any_call(
            "tracker-result", frame=frame, now=1.0
        )
        self.assertEqual(first.result, "tracker-result")
        self.assertEqual(first.estimate, "pose-estimate")
        self.assertEqual((first.seq, second.seq), (1, 2))

    def test_output_size_uses_marker_area_aspect(self):
        pipe = pipeline.VisionPipeline(600, 400)

        width, height = pipe.output_size

        self.assertEqual(max(width, height), 1000)
        self.assertEqual(round(width / height), 1)

    def test_reset_rebuilds_tracker_and_resets_pose(self):
        pipe = self.make_pipeline()
        old_tracker = pipe.tracker

        pipe.reset()

        self.assertIsNot(pipe.tracker, old_tracker)
        pipe.pose.reset.assert_called_once_with()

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


if __name__ == "__main__":
    unittest.main()
