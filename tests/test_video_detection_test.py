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
                np.full((size[1], size[0], 3), (index * 20) % 256, dtype=np.uint8)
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

    def test_modes_only_defaults_to_all_cached(self):
        with self.assertRaises(SystemExit):
            video_detection_test.build_parser().parse_args([])
        with self.assertRaises(SystemExit):
            video_detection_test.build_parser().parse_args(["--all-cached"])
        with self.assertRaises(SystemExit):
            video_detection_test.build_parser().parse_args(
                ["--res", "640x480"]
            )
        args = video_detection_test.build_parser().parse_args(
            ["--modes", "previous"]
        )
        self.assertFalse(args.all_cached)
        self.assertIsNone(args.res)
        self.assertEqual(args.modes, ["previous"])
        args = video_detection_test.build_parser().parse_args(
            ["--all-cached", "--modes", "previous"]
        )
        self.assertTrue(args.all_cached)
        self.assertIsNone(args.res)
        args = video_detection_test.build_parser().parse_args(
            ["--res", "640x480", "--all-cached", "--modes", "previous"]
        )
        self.assertTrue(args.all_cached)
        self.assertFalse(args.all_resolutions)
        self.assertEqual(args.res, ["640x480"])
        args = video_detection_test.build_parser().parse_args(
            ["--all-resolutions", "--modes", "previous"]
        )
        self.assertTrue(args.all_resolutions)
        self.assertFalse(args.all_cached)
        with self.assertRaises(SystemExit):
            video_detection_test.build_parser().parse_args(
                [
                    "--all-cached",
                    "--all-resolutions",
                    "--modes",
                    "previous",
                ]
            )

    def test_modes_all_expands_to_every_mode(self):
        args = video_detection_test.build_parser().parse_args(
            ["--res", "640x480", "--modes", "all"]
        )
        self.assertEqual(
            video_detection_test._resolve_modes(args.modes),
            video_detection_test.DEFAULT_MODES,
        )
        with self.assertRaises(video_detection_test.DetectionTestError):
            video_detection_test._resolve_modes(["all", "previous"])

    def test_measure_video_seconds_default_and_validation(self):
        args = video_detection_test.build_parser().parse_args(
            ["--res", "640x480", "--modes", "previous"]
        )
        self.assertEqual(args.measure_video_seconds, 5.0)
        self.assertEqual(
            video_detection_test._validate_measure_seconds("2.5"), 2.5
        )
        for value in ("0", "-1", "nan", "inf", "bad"):
            with self.subTest(value=value), self.assertRaises(
                video_detection_test.DetectionTestError
            ):
                video_detection_test._validate_measure_seconds(value)
        with self.assertRaises(SystemExit):
            video_detection_test.build_parser().parse_args(
                [
                    "--res",
                    "640x480",
                    "--modes",
                    "previous",
                    "--measure-video-seconds",
                    "0",
                ]
            )


class FlushBuffer(io.StringIO):
    def __init__(self):
        super().__init__()
        self.flushes = 0

    def flush(self):
        self.flushes += 1
        super().flush()


class TTYBuffer(FlushBuffer):
    def isatty(self):
        return True


class DetectionUITests(unittest.TestCase):
    def make_row(self, passed, reasons=()):
        return {
            "passed": passed,
            "reasons": list(reasons),
            "mode": "previous",
            "target": "640x480",
            "live_frames": 4,
            "calibrated_ratio": 1.0,
            "marker4_ratio": 1.0 if passed else 0.5,
            "valid_ratio": 1.0 if passed else 0.75,
            "measured_video_seconds": 8.0,
            "wall_seconds": 0.5,
        }

    def make_case(self):
        return {"mode": "previous", "target": "640x480"}

    def test_plain_stream_prints_progress_results_and_reasons(self):
        stream = FlushBuffer()
        ui = video_detection_test.DetectionUI(
            stream=stream, measure_seconds=8.0, plain_interval=0.0
        )
        ui.announce(2)
        ui.begin_case(1, 2, self.make_case())
        ui.tick(
            video_detection_test.CaseProgress(
                phase="measuring", elapsed_video=3.2
            )
        )
        pass_row = self.make_row(True)
        fail_row = self.make_row(False, ["valid pose missing"])
        ui.finish_case(1, 2, pass_row)
        ui.begin_case(2, 2, self.make_case())
        ui.finish_case(2, 2, fail_row)
        ui.summary([pass_row, fail_row])
        output = stream.getvalue()
        self.assertIn("VisionGraph Realtime Video Detection", output)
        self.assertIn(
            "collected 2 cases, measuring 8s after calibration", output
        )
        self.assertIn("measuring 03.2/8.0s", output)
        self.assertIn("PASS [1/2] previous 640x480", output)
        self.assertIn("FAIL [2/2] previous 640x480", output)
        self.assertIn("- valid pose missing", output)
        self.assertIn("1 passed, 1 failed", output)
        self.assertIn("Average detection: 8.0 fps", output)
        self.assertGreater(stream.flushes, 0)

    def test_tty_redraws_and_clears_live_block(self):
        stream = TTYBuffer()
        ui = video_detection_test.DetectionUI(
            stream=stream, measure_seconds=8.0, tty_interval=0.0
        )
        ui.announce(1)
        ui.begin_case(1, 1, self.make_case())
        ui.tick(
            video_detection_test.CaseProgress(
                phase="measuring", elapsed_video=4.0
            )
        )
        row = self.make_row(True)
        ui.finish_case(1, 1, row)
        ui.summary([row])
        output = stream.getvalue()
        self.assertIn("\x1b[2K", output)
        self.assertIn("\x1b[2A", output)
        self.assertIn("measuring 04.0/8.0s", output)
        self.assertIn("PASS [1/1]", output)
        self.assertIn("1 passed, 0 failed", output)
        self.assertGreater(stream.flushes, 0)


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
                        video,
                        (64, 48),
                        mode,
                        (600.0, 400.0),
                        measure_seconds=0.2,
                    )
                self.assertTrue(row["passed"], row["reasons"])
                self.assertEqual(row["mode"], mode)
                self.assertEqual(row["target"], "64x48")
                self.assertGreater(row["live_frames"], 0)
                self.assertGreater(row["wall_seconds"], 0)
                self.assertAlmostEqual(
                    row["detection_fps"],
                    row["live_frames"] / row["wall_seconds"],
                )
                self.assertAlmostEqual(
                    row["realtime_factor"],
                    row["measured_video_seconds"] / row["wall_seconds"],
                )
                self.assertEqual(row["marker4_ratio"], 1.0)
                self.assertEqual(row["valid_ratio"], 1.0)
                self.assertEqual(row["full_scan_calls"], 0)
                self.assertEqual(row["stop_reason"], "measured")
                self.assertAlmostEqual(
                    row["measured_video_seconds"], 0.2, places=3
                )
                if mode == "previous":
                    self.assertGreater(row["aruco_full_calls"], 0)
                elif mode == "previous-with-ROI":
                    self.assertEqual(row["modes_seen"], ["previous-roi"])
                    self.assertEqual(row["aruco_full_calls"], 0)
                else:
                    self.assertEqual(row["modes_seen"], ["geometric-roi"])
                    self.assertEqual(row["aruco_calls"], 0)
                    self.assertEqual(row["aruco_full_calls"], 0)

    def test_replays_cached_variant_without_runtime_resizing(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            write_clip(video, frames=20)
            with mock.patch.object(
                video_detection_test.pipeline, "VisionPipeline", new=FakePipeline
            ), mock.patch.object(
                video_detection_test.sources, "DownscaleSource"
            ) as downscale:
                row = video_detection_test.run_case(
                    video,
                    (32, 24),
                    "previous",
                    (600.0, 400.0),
                    measure_seconds=0.2,
                )
            downscale.assert_not_called()
            variant = video_fixtures.variant_path(video, (32, 24))
            self.assertTrue(variant.is_file())
            self.assertTrue(video_fixtures.load_timestamps(variant))
            self.assertTrue(row["passed"], row["reasons"])

    def test_measurement_window_stops_before_end_of_long_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            write_clip(video, frames=60)
            with mock.patch.object(
                video_detection_test.pipeline,
                "VisionPipeline",
                new=FakePipeline,
            ):
                row = video_detection_test.run_case(
                    video,
                    (64, 48),
                    "previous",
                    (600.0, 400.0),
                    measure_seconds=0.2,
                )
        self.assertTrue(row["passed"], row["reasons"])
        self.assertEqual(row["stop_reason"], "measured")
        self.assertLess(row["live_frames"], 60)
        self.assertAlmostEqual(row["measured_video_seconds"], 0.2, places=3)

    def test_short_clip_fails_measurement_window(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            write_clip(video, frames=3)
            with mock.patch.object(
                video_detection_test.pipeline,
                "VisionPipeline",
                new=FakePipeline,
            ):
                row = video_detection_test.run_case(
                    video,
                    (64, 48),
                    "previous",
                    (600.0, 400.0),
                    measure_seconds=1.0,
                )
        self.assertFalse(row["passed"])
        self.assertEqual(row["stop_reason"], "video ended")
        self.assertTrue(
            any("video ended after" in reason for reason in row["reasons"]),
            row["reasons"],
        )

    def test_progress_callback_reports_bootstrap_and_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            write_clip(video, frames=10)
            phases = []
            with mock.patch.object(
                video_detection_test.pipeline,
                "VisionPipeline",
                new=FakePipeline,
            ):
                row = video_detection_test.run_case(
                    video,
                    (64, 48),
                    "previous-with-ROI",
                    (600.0, 400.0),
                    measure_seconds=0.2,
                    on_progress=lambda state: phases.append(
                        (state.phase, state.elapsed_video)
                    ),
                )
        self.assertTrue(row["passed"], row["reasons"])
        self.assertIn("bootstrap", [phase for phase, _ in phases])
        measuring = [elapsed for phase, elapsed in phases if phase == "measuring"]
        self.assertTrue(measuring)
        self.assertGreaterEqual(max(measuring), 0.2)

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
                    video,
                    (64, 48),
                    "previous",
                    (600.0, 400.0),
                    measure_seconds=0.2,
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
                    video,
                    (64, 48),
                    "geometric",
                    (600.0, 400.0),
                    measure_seconds=0.2,
                )
        self.assertFalse(row["passed"])
        self.assertIn(
            "calibration not reached during bootstrap",
            row["reasons"],
        )
        self.assertNotIn("no live frames were processed", row["reasons"])
        self.assertFalse(
            any("during live frames" in reason for reason in row["reasons"]),
            row["reasons"],
        )

    def test_calibration_deadline_stops_long_uncalibrated_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            write_clip(video, frames=300)
            with mock.patch.object(
                video_detection_test.pipeline,
                "VisionPipeline",
                new=NeverCalibratedPipeline,
            ):
                row = video_detection_test.run_case(
                    video,
                    (64, 48),
                    "previous",
                    (600.0, 400.0),
                    measure_seconds=8.0,
                )
        self.assertFalse(row["passed"])
        self.assertEqual(row["stop_reason"], "calibration deadline")
        self.assertLess(row["live_frames"], 300)
        self.assertAlmostEqual(
            row["measured_video_seconds"], 0.0, places=3
        )
        self.assertTrue(
            any("stopped after" in reason for reason in row["reasons"]),
            row["reasons"],
        )

    def test_calibration_frame_cap_scales_with_high_fps(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            write_clip(video, fps=60.0, frames=2000)
            with mock.patch.object(
                video_detection_test, "MAX_CALIBRATION_VIDEO_SECONDS", 1000.0
            ), mock.patch.object(
                video_detection_test.pipeline,
                "VisionPipeline",
                new=NeverCalibratedPipeline,
            ):
                row = video_detection_test.run_case(
                    video,
                    (64, 48),
                    "previous",
                    (600.0, 400.0),
                    measure_seconds=8.0,
                )
        self.assertFalse(row["passed"])
        self.assertEqual(row["stop_reason"], "calibration deadline")
        self.assertEqual(row["live_frames"], 1800)

    def test_roi_bootstrap_deadline_stops_long_uncalibrated_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            write_clip(video, frames=300)
            with mock.patch.object(
                video_detection_test.pipeline,
                "VisionPipeline",
                new=NeverCalibratedPipeline,
            ):
                row = video_detection_test.run_case(
                    video,
                    (64, 48),
                    "geometric",
                    (600.0, 400.0),
                    measure_seconds=8.0,
                )
        self.assertFalse(row["passed"])
        self.assertLess(row["bootstrap_frames"], 300)
        self.assertTrue(
            any(
                "calibration not reached during bootstrap" in reason
                and "stopped after" in reason
                for reason in row["reasons"]
            ),
            row["reasons"],
        )


class RunAllTests(unittest.TestCase):
    def make_fixture(self, directory):
        video = Path(directory) / "clip.avi"
        write_clip(video, size=(640, 480), frames=6)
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
                res=["640x480"],
                modes=("previous",),
                fit="crop",
                max_frames=None,
                min_coverage=0.8,
                measure_video_seconds=0.2,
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
        self.assertIn("collected 1 cases", output)
        self.assertIn("measuring 0.2s after calibration", output)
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
                measure_video_seconds=0.2,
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
                res=["640x480"],
                modes=("previous",),
                fit="crop",
                max_frames=None,
                min_coverage=0.8,
                measure_video_seconds=0.2,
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

    def test_run_all_modes_only_defaults_to_all_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            video = self.make_fixture(directory)
            variant = video_fixtures.ensure_downscaled_variant(
                video, (320, 240), fit="pad", printer=None
            )
            args = SimpleNamespace(
                video_dir=directory,
                marker_area=None,
                res=None,
                all_cached=False,
                modes=("all",),
                fit="pad",
                max_frames=None,
                min_coverage=0.8,
                measure_video_seconds=0.2,
            )
            calls = []

            def fake_run_case(
                video, target, mode, marker_area, fit="pad", replay=None, **kwargs
            ):
                calls.append(
                    {
                        "video": video,
                        "target": target,
                        "mode": mode,
                        "fit": fit,
                        "replay": replay,
                    }
                )
                return {
                    "passed": True,
                    "reasons": [],
                    "mode": mode,
                    "target": video_fixtures.format_resolution(target),
                    "live_frames": 1,
                    "calibrated_ratio": 1.0,
                    "marker4_ratio": 1.0,
                    "valid_ratio": 1.0,
                    "measured_video_seconds": 0.2,
                    "wall_seconds": 0.1,
                }

            with mock.patch.object(
                video_detection_test, "run_case", side_effect=fake_run_case
            ), mock.patch.object(
                video_fixtures,
                "ensure_downscaled_variant",
                side_effect=AssertionError("must not regenerate"),
            ), redirect_stdout(io.StringIO()) as output:
                code = video_detection_test.run_all(args)

        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 6)
        self.assertIn("Coverage: cached variants only", output.getvalue())
        self.assertIn("--all-resolutions", output.getvalue())
        self.assertIn("collected 6 cases", output.getvalue())
        native_calls = [call for call in calls if call["target"] == (640, 480)]
        cached_calls = [call for call in calls if call["target"] == (320, 240)]
        self.assertEqual(len(native_calls), 3)
        self.assertEqual(len(cached_calls), 3)
        self.assertTrue(all(call["replay"] == video for call in native_calls))
        self.assertTrue(all(call["replay"] == variant for call in cached_calls))
        self.assertTrue(all(call["fit"] == "pad" for call in cached_calls))
        self.assertEqual(
            {call["mode"] for call in calls}, set(video_detection_test.DEFAULT_MODES)
        )

    def test_run_all_all_cached_filters_targets_by_res_and_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            video = self.make_fixture(directory)
            video_fixtures.ensure_downscaled_variant(
                video, (320, 240), fit="crop", printer=None
            )
            pad_variant = video_fixtures.ensure_downscaled_variant(
                video, (320, 240), fit="pad", printer=None
            )
            args = SimpleNamespace(
                video_dir=directory,
                marker_area=None,
                res=["320x240"],
                all_cached=True,
                modes=("previous",),
                fit="pad",
                max_frames=None,
                min_coverage=0.8,
                measure_video_seconds=0.2,
            )
            calls = []

            def fake_run_case(
                video, target, mode, marker_area, fit="pad", replay=None, **kwargs
            ):
                calls.append((target, replay, fit))
                return {
                    "passed": True,
                    "reasons": [],
                    "mode": mode,
                    "target": video_fixtures.format_resolution(target),
                    "live_frames": 1,
                    "calibrated_ratio": 1.0,
                    "marker4_ratio": 1.0,
                    "valid_ratio": 1.0,
                    "measured_video_seconds": 0.2,
                    "wall_seconds": 0.1,
                }

            with mock.patch.object(
                video_detection_test, "run_case", side_effect=fake_run_case
            ), redirect_stdout(io.StringIO()):
                code = video_detection_test.run_all(args)

        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], (320, 240))
        self.assertEqual(calls[0][1], pad_variant)
        self.assertEqual(calls[0][2], "pad")

    def test_run_all_all_resolutions_uses_advertised_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            self.make_fixture(directory)
            args = SimpleNamespace(
                video_dir=directory,
                marker_area=None,
                res=None,
                all_cached=False,
                all_resolutions=True,
                modes=("previous",),
                fit="pad",
                max_frames=None,
                min_coverage=0.8,
                measure_video_seconds=0.2,
            )
            calls = []

            def fake_run_case(
                video, target, mode, marker_area, fit="pad", replay=None, **kwargs
            ):
                calls.append((target, replay))
                return {
                    "passed": True,
                    "reasons": [],
                    "mode": mode,
                    "target": video_fixtures.format_resolution(target),
                    "live_frames": 1,
                    "calibrated_ratio": 1.0,
                    "marker4_ratio": 1.0,
                    "valid_ratio": 1.0,
                    "measured_video_seconds": 0.2,
                    "wall_seconds": 0.1,
                }

            with mock.patch.object(
                video_detection_test, "run_case", side_effect=fake_run_case
            ), redirect_stdout(io.StringIO()) as output:
                code = video_detection_test.run_all(args)

        self.assertEqual(code, 0)
        self.assertTrue(calls)
        self.assertTrue(all(replay is None for _, replay in calls))
        self.assertNotIn("Coverage: cached variants only", output.getvalue())

    def test_run_all_all_cached_rejects_invalid_cache_before_running_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            video = self.make_fixture(directory)
            variant = video_fixtures.ensure_downscaled_variant(
                video, (320, 240), fit="pad", printer=None
            )
            video_fixtures.timestamps_path(variant).unlink()
            args = SimpleNamespace(
                video_dir=directory,
                marker_area=None,
                res=None,
                all_cached=True,
                modes=("previous",),
                fit="pad",
                max_frames=None,
                min_coverage=0.8,
                measure_video_seconds=0.2,
            )
            with mock.patch.object(video_detection_test, "run_case") as run_mock:
                with self.assertRaises(video_fixtures.VideoFixtureError):
                    video_detection_test.run_all(args)
            run_mock.assert_not_called()

    def test_main_errors_return_two_and_invalid_coverage_exits(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(
                video_detection_test.main(
                    [
                        "--video-dir",
                        str(Path(directory) / "missing"),
                        "--marker-area",
                        "600x400",
                        "--res",
                        "640x480",
                        "--modes",
                        "previous",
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
                        "--modes",
                        "previous",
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
                        "--res",
                        "640x480",
                        "--modes",
                        "previous",
                        "--min-coverage",
                        "2",
                    ]
                )


if __name__ == "__main__":
    unittest.main()
