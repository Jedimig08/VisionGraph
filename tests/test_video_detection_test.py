import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

import video_detection_test
import video_fixtures


def write_clip(path, size=(64, 48), fps=15.0, frames=5):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        float(fps),
        size,
    )
    if not writer.isOpened():
        raise RuntimeError("could not open MJPG test writer")
    try:
        for index in range(frames):
            writer.write(
                np.full((size[1], size[0], 3), index * 20, dtype=np.uint8)
            )
    finally:
        writer.release()


def make_step(calibrated=True, confirmed=True, valid=True, live_marker=True):
    return SimpleNamespace(
        result=SimpleNamespace(
            calibrated=calibrated,
            calibration_confirmed=confirmed,
            live={4: object()} if live_marker else {},
        ),
        estimate=SimpleNamespace(valid=valid),
    )


class FakeDetector:
    def __init__(self):
        self._detect_aruco = self._aruco

    def _aruco(self, frame):
        return [], [], 0


class FakePipeline:
    def __init__(
        self,
        marker_width,
        marker_height,
        marker_size_ratio=1.8,
        roi_detection=False,
        previous_with_roi=False,
        geometric_detection=False,
    ):
        self.marker_width = marker_width
        self.marker_height = marker_height
        self.marker_size_ratio = marker_size_ratio
        self.roi_detection = roi_detection
        self.previous_with_roi = previous_with_roi
        self.geometric_detection = geometric_detection
        self.detector = FakeDetector()
        self.priors = {}
        self.roi_debug = None
        self.bootstrap_ready = False

    def bootstrap_step(self, frame, now=None):
        self.roi_debug = {"mode": "bootstrap"}
        self.bootstrap_ready = True
        return make_step()

    def finish_bootstrap(self):
        self.priors = {index: object() for index in range(5)}

    def step(self, frame, now=None):
        if not self.roi_detection:
            self.detector._detect_aruco(frame)
            self.roi_debug = {"mode": "previous"}
        elif self.geometric_detection:
            self.roi_debug = {"mode": "geometric-roi"}
        else:
            self.roi_debug = {"mode": "previous-roi"}
        return make_step()


class NeverCalibratedPipeline(FakePipeline):
    def bootstrap_step(self, frame, now=None):
        return make_step(calibrated=False, confirmed=False, live_marker=False)

    def step(self, frame, now=None):
        if not self.roi_detection:
            self.detector._detect_aruco(frame)
        return make_step(calibrated=False, confirmed=False, live_marker=False)


class ParserAndModeTests(unittest.TestCase):
    def test_parse_marker_area_and_res_filter(self):
        self.assertEqual(
            video_detection_test._parse_marker_area("600x400"),
            (600.0, 400.0),
        )
        assert video_detection_test._parse_res_filter(["640x480"]) == {
            (640, 480)
        }
        self.assertIsNone(video_detection_test._parse_res_filter(None))

    def test_invalid_values_raise_detection_error(self):
        with self.assertRaises(video_detection_test.DetectionTestError):
            video_detection_test._parse_marker_area("bad")
        with self.assertRaises(video_detection_test.DetectionTestError):
            video_detection_test._parse_res_filter(["bad"])

    def test_mode_kwargs(self):
        self.assertFalse(
            video_detection_test._mode_kwargs("previous")["roi_detection"]
        )
        previous_roi = video_detection_test._mode_kwargs("previous-with-ROI")
        self.assertTrue(previous_roi["roi_detection"])
        self.assertTrue(previous_roi["previous_with_roi"])
        self.assertFalse(previous_roi["geometric_detection"])
        geometric = video_detection_test._mode_kwargs("geometric")
        self.assertTrue(geometric["roi_detection"])
        self.assertFalse(geometric["previous_with_roi"])
        self.assertTrue(geometric["geometric_detection"])


class RunCaseTests(unittest.TestCase):
    def test_fake_pipeline_satisfies_each_mode(self):
        self.assertEqual(
            set(video_detection_test.DEFAULT_MODES),
            {name for name, _ in video_detection_test.MODES},
        )
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            write_clip(video)
            for mode in video_detection_test.DEFAULT_MODES:
                with self.subTest(mode=mode), mock.patch.object(
                    video_detection_test.pipeline,
                    "VisionPipeline",
                    new=FakePipeline,
                ):
                    row = video_detection_test.run_case(
                        video, (64, 48), mode, (600.0, 400.0)
                    )
                self.assertTrue(row["passed"], row["reasons"])
                self.assertEqual(row["mode"], mode)
                self.assertEqual(row["target"], "64x48")
                self.assertGreater(row["live_frames"], 0)
                self.assertEqual(row["marker4_ratio"], 1.0)
                self.assertEqual(row["valid_ratio"], 1.0)
                self.assertEqual(row["full_scan_calls"], 0)
                if mode == "previous":
                    self.assertGreater(row["aruco_full_calls"], 0)
                elif mode == "previous-with-ROI":
                    self.assertEqual(row["modes_seen"], ["previous-roi"])
                    self.assertEqual(row["aruco_full_calls"], 0)
                else:
                    self.assertEqual(row["modes_seen"], ["geometric-roi"])
                    self.assertEqual(row["aruco_calls"], 0)
                    self.assertEqual(row["aruco_full_calls"], 0)

    def test_uncalibrated_clip_fails_with_reasons(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            write_clip(video, frames=3)
            with mock.patch.object(
                video_detection_test.pipeline,
                "VisionPipeline",
                new=NeverCalibratedPipeline,
            ):
                row = video_detection_test.run_case(
                    video, (64, 48), "previous", (600.0, 400.0)
                )
        self.assertFalse(row["passed"])
        self.assertTrue(
            any("calibration never became active" in reason for reason in row["reasons"]),
            row["reasons"],
        )
        self.assertEqual(row["calibrated_frames"], 0)

    def test_roi_bootstrap_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            write_clip(video, frames=2)
            with mock.patch.object(
                video_detection_test.pipeline,
                "VisionPipeline",
                new=NeverCalibratedPipeline,
            ):
                row = video_detection_test.run_case(
                    video, (64, 48), "geometric", (600.0, 400.0)
                )
        self.assertFalse(row["passed"])
        self.assertIn(
            "calibration not reached during bootstrap",
            row["reasons"],
        )


class RunAllTests(unittest.TestCase):
    def make_fixture(self, directory):
        video = Path(directory) / "clip.avi"
        write_clip(video, size=(640, 480), frames=3)
        video_fixtures.save_metadata(
            video,
            {
                "camera_id": "2",
                "requested_fps": 15.0,
                "marker_area": {"width": 600, "height": 400},
                "supported_resolutions": ["320x240", "640x480"],
            },
        )
        return video

    def test_run_all_runs_each_target_and_reports_exit_code(self):
        with tempfile.TemporaryDirectory() as directory:
            self.make_fixture(directory)
            args = SimpleNamespace(
                video_dir=directory,
                marker_area=None,
                res=None,
                modes=("previous",),
                fit="crop",
                max_frames=None,
                min_coverage=0.8,
            )
            buffer = io.StringIO()
            with mock.patch.object(
                video_detection_test.pipeline,
                "VisionPipeline",
                new=FakePipeline,
            ), redirect_stdout(buffer):
                code = video_detection_test.run_all(args)
        self.assertEqual(code, 0)
        output = buffer.getvalue()
        self.assertIn("640x480", output)
        self.assertNotIn("320x240", output)
        self.assertIn("marker area 600x400 mm", output)
        self.assertIn("1 passed, 0 failed", output)

    def test_run_all_res_filter_and_no_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            self.make_fixture(directory)
            args = SimpleNamespace(
                video_dir=directory,
                marker_area="600x400",
                res=["320x240"],
                modes=("previous",),
                fit="crop",
                max_frames=None,
                min_coverage=0.8,
            )
            with self.assertRaises(video_fixtures.VideoFixtureError):
                video_detection_test.run_all(args)

    def test_run_all_fails_without_marker_area_anywhere(self):
        with tempfile.TemporaryDirectory() as directory:
            video = self.make_fixture(directory)
            video_fixtures.save_metadata(
                video,
                {
                    "camera_id": "2",
                    "requested_fps": 15.0,
                    "supported_resolutions": ["640x480"],
                },
            )
            args = SimpleNamespace(
                video_dir=directory,
                marker_area=None,
                res=None,
                modes=("previous",),
                fit="crop",
                max_frames=None,
                min_coverage=0.8,
            )
            with self.assertRaisesRegex(
                video_fixtures.VideoFixtureError, "marker_area"
            ):
                video_detection_test.run_all(args)
            args.marker_area = "210x297"
            with mock.patch.object(
                video_detection_test.pipeline,
                "VisionPipeline",
                new=FakePipeline,
            ), redirect_stdout(io.StringIO()):
                code = video_detection_test.run_all(args)
            self.assertEqual(code, 0)

    def test_main_errors_return_two_and_invalid_coverage_exits(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(
                video_detection_test.main(
                    [
                        "--video-dir",
                        str(Path(directory) / "missing"),
                        "--marker-area",
                        "600x400",
                    ]
                ),
                2,
            )
            dummy = Path(directory) / "dummy.avi"
            dummy.write_bytes(b"not-a-video")
            self.assertEqual(
                video_detection_test.main(
                    [
                        "--video-dir",
                        directory,
                        "--marker-area",
                        "600x400",
                        "--res",
                        "bad",
                    ]
                ),
                2,
            )
            with self.assertRaises(SystemExit):
                video_detection_test.main(
                    [
                        "--video-dir",
                        directory,
                        "--marker-area",
                        "600x400",
                        "--min-coverage",
                        "2",
                    ]
                )


if __name__ == "__main__":
    unittest.main()
