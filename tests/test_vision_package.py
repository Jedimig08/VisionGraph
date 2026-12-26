import unittest

import marker_tracking
import pipeline
import pose_estimator
import subpixel_refiner
from vision import pipeline as vision_pipeline
from vision.detection import aruco, geometric, subpixel
from vision.tracking import calibration, pose, tracker


class VisionPackageTests(unittest.TestCase):
    def test_package_modules_are_the_implementation(self):
        self.assertIs(pipeline, vision_pipeline)
        self.assertIs(pose_estimator, pose)
        self.assertIs(subpixel_refiner, subpixel)
        self.assertIs(marker_tracking.ArucoMarkerDetector, aruco.ArucoMarkerDetector)
        self.assertIs(marker_tracking.MarkerTracker, tracker.MarkerTracker)
        self.assertEqual(
            marker_tracking.CALIBRATION_CORNER_IDS,
            calibration.CALIBRATION_CORNER_IDS,
        )
        self.assertTrue(callable(geometric.find_marker_squares))


if __name__ == "__main__":
    unittest.main()
