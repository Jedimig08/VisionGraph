import unittest

from vision import pipeline, roi
from vision.detection import aruco, geometric, subpixel
from vision.tracking import calibration, pose, tracker


class VisionPackageTests(unittest.TestCase):
    def test_package_modules_share_the_same_implementations(self):
        self.assertIs(pipeline.ArucoMarkerDetector, aruco.ArucoMarkerDetector)
        self.assertIs(pipeline.MarkerTracker, tracker.MarkerTracker)
        self.assertIs(pipeline.PoseEstimator, pose.PoseEstimator)
        self.assertIs(pipeline.subpixel_refiner, subpixel)
        self.assertIs(aruco.subpixel_refiner, subpixel)
        self.assertIs(pose.subpixel_refiner, subpixel)
        self.assertIs(aruco.RoiConfig, roi.RoiConfig)
        self.assertIs(pipeline.CALIBRATION_CORNER_IDS, calibration.CALIBRATION_CORNER_IDS)
        self.assertTrue(callable(geometric.find_marker_squares))


if __name__ == "__main__":
    unittest.main()
