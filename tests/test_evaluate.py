import csv
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

import evaluate as benchmark


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def make_run(mode="previous", resolution="640x480", fps=30):
    flags = dict(benchmark.MODES)[mode]
    return benchmark.RunSpec(mode, resolution, fps, flags)


class ParserTests(unittest.TestCase):
    def test_video_mode_does_not_require_camera_id(self):
        args = benchmark.build_parser().parse_args(
            ["--video-dir", "/tmp/videos", "--marker-area", "210x297"]
        )
        self.assertFalse(args.live)
        self.assertEqual(args.video_dir, "/tmp/videos")
        self.assertEqual(args.fit, "pad")

    def test_default_output_falls_back_to_local_file_off_phone(self):
        with mock.patch.object(
            benchmark.Path, "is_dir", return_value=False
        ):
            self.assertEqual(
                benchmark.default_output(), benchmark.LOCAL_OUTPUT
            )
        with mock.patch.object(benchmark.Path, "is_dir", return_value=True):
            self.assertEqual(
                benchmark.default_output(), benchmark.DEFAULT_OUTPUT
            )

    def test_mode_defaults_to_all_and_accepts_geometric(self):
        parser = benchmark.build_parser()
        self.assertIsNone(parser.parse_args([]).mode)
        args = parser.parse_args(["--mode", "geometric"])
        self.assertEqual(args.mode, ["geometric"])

    def test_marker_area_is_optional_at_parser_level(self):
        args = benchmark.build_parser().parse_args(["--camera-id", "2"])
        self.assertIsNone(args.marker_area)

    def test_marker_area_uses_shared_parser(self):
        parser = benchmark.build_parser()
        with mock.patch.object(
            benchmark.argv_config,
            "parse_marker_area",
            return_value=(210.0, 297.0),
        ) as parse:
            args = parser.parse_args(
                ["--camera-id", "2", "--marker-area", "210x297"]
            )
        parse.assert_called_once_with("210x297")
        self.assertEqual(args.marker_area, (210.0, 297.0))

    def test_res_filter_parses_for_video_mode(self):
        args = benchmark.build_parser().parse_args(
            ["--res", "640x480", "960x720"]
        )
        self.assertEqual(args.res, ["640x480", "960x720"])

    def test_defaults(self):
        args = benchmark.build_parser().parse_args(
            ["--camera-id", "2", "--marker-area", "210x297"]
        )
        self.assertIsNone(args.output)
        self.assertEqual(
            args.calibration_timeout, benchmark.CALIBRATION_TIMEOUT_SECONDS
        )
        self.assertEqual(
            args.measure_video_seconds, benchmark.MEASURE_VIDEO_SECONDS
        )


class ResolutionDiscoveryTests(unittest.TestCase):
    def test_dedupes_and_sorts_deterministically(self):
        camera = {
            "supportedResolutions": [
                {"width": 1280, "height": 720},
                {"width": 640, "height": 480},
                {"width": 1280, "height": 720},
                {"width": 800, "height": 600},
            ]
        }
        self.assertEqual(
            benchmark.discover_resolutions(camera),
            ["640x480", "800x600", "1280x720"],
        )

    def test_skips_resolutions_below_minimum(self):
        camera = {
            "supportedResolutions": [
                {"width": 176, "height": 144},
                {"width": 639, "height": 480},
                {"width": 640, "height": 479},
                {"width": 640, "height": 480},
                {"width": 720, "height": 480},
            ]
        }
        self.assertEqual(
            benchmark.discover_resolutions(camera),
            ["640x480", "720x480"],
        )

    def test_ignores_invalid_entries(self):
        camera = {
            "supportedResolutions": [
                {"width": 0, "height": 480},
                {"width": "x", "height": 2},
                {"width": 640, "height": 480},
            ]
        }
        self.assertEqual(benchmark.discover_resolutions(camera), ["640x480"])

    def test_empty_advertised_list(self):
        self.assertEqual(
            benchmark.discover_resolutions({"supportedResolutions": []}), []
        )

    def test_only_selected_camera_resolutions_are_used(self):
        cameras = [
            {"id": "2", "supportedResolutions": [{"width": 640, "height": 480}]},
            {"id": "3", "supportedResolutions": [{"width": 1920, "height": 1080}]},
        ]
        with mock.patch.object(
            benchmark.camera_select, "get_cameras", return_value=cameras
        ):
            camera, resolutions = benchmark.select_target_camera(
                SimpleNamespace(camera_id="2")
            )
        self.assertEqual(camera["id"], "2")
        self.assertEqual(resolutions, ["640x480"])

    def test_missing_camera_fails_clearly(self):
        cameras = [
            {"id": "3", "supportedResolutions": [{"width": 640, "height": 480}]}
        ]
        with mock.patch.object(
            benchmark.camera_select, "get_cameras", return_value=cameras
        ):
            with self.assertRaises(benchmark.BenchmarkError):
                benchmark.select_target_camera(SimpleNamespace(camera_id="2"))

    def test_camera_without_resolutions_fails_clearly(self):
        cameras = [{"id": "2", "supportedResolutions": []}]
        with mock.patch.object(
            benchmark.camera_select, "get_cameras", return_value=cameras
        ):
            with self.assertRaises(benchmark.BenchmarkError):
                benchmark.select_target_camera(SimpleNamespace(camera_id="2"))

    def test_resolution_list_is_not_hardcoded(self):
        cameras = [
            {"id": "2", "supportedResolutions": [{"width": 640, "height": 777}]}
        ]
        with mock.patch.object(
            benchmark.camera_select, "get_cameras", return_value=cameras
        ):
            _, resolutions = benchmark.select_target_camera(
                SimpleNamespace(camera_id="2")
            )
        self.assertEqual(resolutions, ["640x777"])
        for name in ("RESOLUTIONS", "DEFAULT_RESOLUTIONS", "SUPPORTED_RESOLUTIONS"):
            self.assertFalse(hasattr(benchmark, name))

    def test_low_resolution_camera_fails_clearly(self):
        cameras = [
            {"id": "2", "supportedResolutions": [{"width": 320, "height": 240}]}
        ]
        with mock.patch.object(
            benchmark.camera_select, "get_cameras", return_value=cameras
        ):
            with self.assertRaises(benchmark.BenchmarkError) as exc:
                benchmark.select_target_camera(SimpleNamespace(camera_id="2"))
        self.assertIn(">= 640x480", str(exc.exception))


class ArgvMappingTests(unittest.TestCase):
    def argv(self, mode):
        return benchmark.build_argv(
            make_run(mode), "2", (210.0, 297.0), "/tmp/state.json"
        )

    def test_previous_has_no_roi_flags(self):
        argv = self.argv("previous")
        self.assertNotIn("--roi-detection", argv)
        self.assertNotIn("--previous-with-roi", argv)
        self.assertNotIn("--geometric-detection", argv)
        self.assertNotIn("--debug-frames", argv)

    def test_previous_with_roi_flags(self):
        argv = self.argv("previous-with-ROI")
        self.assertIn("--roi-detection", argv)
        self.assertIn("--previous-with-roi", argv)
        self.assertNotIn("--geometric-detection", argv)

    def test_geometric_flags(self):
        argv = self.argv("geometric")
        self.assertIn("--roi-detection", argv)
        self.assertIn("--geometric-detection", argv)
        self.assertNotIn("--previous-with-roi", argv)

    def test_required_values_are_passed(self):
        argv = self.argv("previous")
        self.assertEqual(argv[argv.index("--sink") + 1], "json")
        self.assertEqual(argv[argv.index("--output") + 1], "/tmp/state.json")
        self.assertEqual(argv[argv.index("--camera-id") + 1], "2")
        self.assertEqual(argv[argv.index("--source") + 1], "h264")
        self.assertEqual(argv[argv.index("--res") + 1], "640x480")
        self.assertEqual(argv[argv.index("--fps") + 1], "30")
        self.assertEqual(argv[argv.index("--marker-area") + 1], "210x297")
        self.assertEqual(argv[argv.index("--bitrate") + 1], "8000000")

    def test_mjpeg_source_omits_bitrate(self):
        argv = benchmark.build_argv(
            make_run("previous"),
            "2",
            (210.0, 297.0),
            "/tmp/state.json",
            source="mjpeg",
        )
        self.assertEqual(argv[argv.index("--source") + 1], "mjpeg")
        self.assertNotIn("--bitrate", argv)

    def test_h264_source_forwards_custom_bitrate(self):
        argv = benchmark.build_argv(
            make_run("previous"),
            "2",
            (210.0, 297.0),
            "/tmp/state.json",
            source="h264",
            bitrate=12000000,
        )
        self.assertEqual(argv[argv.index("--source") + 1], "h264")
        self.assertEqual(argv[argv.index("--bitrate") + 1], "12000000")


class MatrixTests(unittest.TestCase):
    def test_covers_all_modes_and_fps(self):
        runs = benchmark.build_run_matrix(["640x480"])
        self.assertEqual({run.mode for run in runs}, {"geometric"})
        self.assertEqual({run.fps for run in runs}, {30})
        self.assertEqual(len(runs), 1)

    def test_modes_rotate_per_resolution_fps_pair(self):
        runs = benchmark.build_run_matrix(
            ["640x480", "800x600"], modes=benchmark.MODES
        )
        self.assertEqual(runs[0].mode, "previous")
        self.assertEqual(runs[3].mode, "previous-with-ROI")


class CalibrationStartTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.recorder = benchmark.Recorder(
            "2", measure_seconds=10, calibration_timeout=60, clock=self.clock
        )

    def test_previous_starts_on_first_calibrated_step(self):
        self.recorder.reset(make_run("previous"))
        not_calibrated = lambda: SimpleNamespace(  # noqa: E731
            result=SimpleNamespace(calibrated=False)
        )
        calibrated = lambda: SimpleNamespace(  # noqa: E731
            result=SimpleNamespace(calibrated=True)
        )
        self.recorder.step_call(not_calibrated)
        self.assertFalse(self.recorder.state.measuring)
        self.clock.advance(2.0)
        self.recorder.step_call(calibrated)
        self.assertTrue(self.recorder.state.measuring)
        self.assertEqual(self.recorder.state.measured_start, 2.0)
        self.assertEqual(len(self.recorder.state.step_ms), 1)

    def test_previous_does_not_start_while_uncalibrated(self):
        self.recorder.reset(make_run("previous"))
        self.recorder.step_call(
            lambda: SimpleNamespace(result=SimpleNamespace(calibrated=False))
        )
        self.assertFalse(self.recorder.state.measuring)

    def test_roi_starts_after_finish_bootstrap_with_priors(self):
        self.recorder.reset(make_run("previous-with-ROI"))
        self.clock.advance(3.0)
        self.recorder.finish_bootstrap_call(lambda: {1: "corners"})
        self.assertTrue(self.recorder.state.measuring)
        self.assertEqual(self.recorder.state.measured_start, 3.0)
        self.assertEqual(self.recorder.state.calibration_started, 0.0)

    def test_roi_does_not_start_without_priors(self):
        self.recorder.reset(make_run("geometric"))
        self.recorder.finish_bootstrap_call(lambda: None)
        self.assertFalse(self.recorder.state.measuring)


class DeadlineTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.recorder = benchmark.Recorder(
            "2", measure_seconds=10, calibration_timeout=60, clock=self.clock
        )

    def test_frames_pass_before_deadline(self):
        self.recorder.reset(make_run("previous"))
        self.recorder.state.begin(0.0)
        self.clock.advance(9.9)
        self.assertEqual(self.recorder.read_call(lambda: "frame"), "frame")
        self.assertFalse(self.recorder.state.stopped)

    def test_read_returns_none_at_deadline(self):
        self.recorder.reset(make_run("previous"))
        self.recorder.state.begin(0.0)
        self.clock.advance(10.0)
        self.assertIsNone(self.recorder.read_call(lambda: "frame"))
        self.assertTrue(self.recorder.state.stopped)
        self.assertEqual(self.recorder.state.stop_reason, "measured")
        self.assertEqual(self.recorder.state.measured_end, 10.0)

    def test_calibration_timeout_stops_the_run(self):
        self.recorder.reset(make_run("previous"))
        self.clock.advance(60.0)
        self.assertIsNone(self.recorder.read_call(lambda: "frame"))
        self.assertEqual(self.recorder.state.stop_reason, "calibration timeout")
        self.assertEqual(self.recorder.state.failure_reason, "calibration timeout")


class ArUcoAttributionTests(unittest.TestCase):
    def test_aruco_calls_are_counted_on_the_current_step(self):
        clock = FakeClock()
        recorder = benchmark.Recorder("2", clock=clock)
        recorder.reset(make_run("previous"))
        state = recorder.state
        state.begin(0.0)
        state.in_step = True
        recorder.aruco_call(lambda: "detected")
        recorder.aruco_call(lambda: "detected")
        state.record_step(0.0, 0.010)
        state.in_step = False
        recorder.aruco_call(lambda: "outside")
        self.assertEqual(state.step_aruco, [2])
        self.assertEqual(len(state.aruco_ms), 2)


class FinalizeTests(unittest.TestCase):
    def make_recorder(self):
        clock = FakeClock()
        return clock, benchmark.Recorder(
            "2", measure_seconds=10, calibration_timeout=60, clock=clock
        )

    def test_pass_row_contains_metrics(self):
        clock, recorder = self.make_recorder()
        run = make_run("previous")
        state = recorder.reset(run)
        state.begin(0.0)
        state.record_step(0.0, 0.010)
        state.read_times.extend([0.0, 0.5, 1.0])
        state.measured_end = 10.0
        state.stop_reason = "measured"
        state.stopped = True
        row = recorder.finalize(run)
        self.assertEqual(row["status"], "PASS")
        self.assertEqual(row["frame_count"], 1)
        self.assertAlmostEqual(row["step_median_ms"], 10.0)
        self.assertGreater(row["achieved_fps"], 0.0)
        self.assertEqual(row["failure_reason"], "")
        self.assertEqual(row["source"], "camera")
        self.assertEqual(row["stream_source"], "h264")

    def test_fail_when_calibration_never_completes(self):
        _, recorder = self.make_recorder()
        run = make_run("previous")
        recorder.reset(run)
        row = recorder.finalize(run)
        self.assertEqual(row["status"], "FAIL")
        self.assertEqual(row["failure_reason"], "calibration timeout")


class CsvTests(unittest.TestCase):
    def test_writes_header_and_incremental_row(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.csv"
            writer = benchmark.CsvWriter(path)
            writer.write(
                {
                    "status": "PASS",
                    "mode": "previous",
                    "camera_id": "2",
                    "resolution": "640x480",
                    "fps_target": 30,
                    "failure_reason": "",
                }
            )
            writer.close()
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
                self.assertEqual(reader.fieldnames, list(benchmark.CSV_FIELDS))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "PASS")
            self.assertEqual(rows[0]["mode"], "previous")
            self.assertEqual(rows[0]["camera_id"], "2")


class TableTests(unittest.TestCase):
    def _rows(self):
        return [
            {
                "mode": "geometric",
                "resolution": "4000x3000",
                "step_median_ms": 14.68,
                "step_p95_ms": 19.36,
                "achieved_fps": 30.8,
                "valid_pose_ratio": 1.0,
                "lost_frames": 0,
                "loss_events": 0,
                "longest_loss_frames": 0,
                "full_checks": 0,
                "status": "PASS",
            }
        ]

    def test_both_table_fits_terminal(self):
        ui = benchmark.BenchmarkUI(
            stream=io.StringIO(), terminal_width=80
        )
        table = ui._table(self._rows())
        self.assertTrue(
            all(len(line) <= 80 for line in table.splitlines())
        )
        self.assertIn("step", table)
        self.assertIn("cov", table)

    def test_wide_terminal_keeps_one_table(self):
        ui = benchmark.BenchmarkUI(
            stream=io.StringIO(), terminal_width=200
        )
        table = ui._table(self._rows())
        self.assertEqual(table.count("geometric"), 1)


class RunMatrixTests(unittest.TestCase):
    def test_failures_are_recorded_and_matrix_continues(self):
        clock = FakeClock()
        recorder = benchmark.Recorder(
            "2", measure_seconds=10, calibration_timeout=60, clock=clock
        )
        runs = [
            make_run("previous"),
            make_run("previous-with-ROI"),
            make_run("geometric"),
        ]
        calls = []

        def fake_main(argv):
            calls.append(argv)
            state = recorder.state
            if state.run.mode == "previous-with-ROI":
                raise SystemExit(1)
            state.begin(0.0)
            state.record_step(0.0, 0.010)
            state.read_times.extend([0.0, 0.5])
            state.measured_end = 10.0
            state.stop_reason = "measured"
            state.stopped = True

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.csv"
            writer = benchmark.CsvWriter(path)
            ui = benchmark.BenchmarkUI(
                stream=io.StringIO(),
                measure_seconds=10,
                calibration_timeout=60,
            )
            ui.announce(len(runs))
            rows = benchmark.run_matrix(
                runs,
                camera_id="2",
                marker_area=(210.0, 297.0),
                writer=writer,
                recorder=recorder,
                ui=ui,
                workdir=Path(directory),
                main_func=fake_main,
            )
            writer.close()
            self.assertEqual(
                [row["status"] for row in rows], ["PASS", "FAIL", "PASS"]
            )
            self.assertEqual(
                [row["stream_source"] for row in rows],
                ["h264", "h264", "h264"],
            )
            self.assertEqual(len(calls), 3)
            self.assertEqual(calls[0][calls[0].index("--source") + 1], "h264")
            self.assertEqual(calls[0][calls[0].index("--bitrate") + 1], "8000000")
            with path.open(newline="", encoding="utf-8") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 3)

    def test_stream_source_and_bitrate_are_forwarded(self):
        clock = FakeClock()
        recorder = benchmark.Recorder(
            "2", measure_seconds=10, calibration_timeout=60, clock=clock
        )
        run = make_run("previous")
        calls = []

        def fake_main(argv):
            calls.append(argv)
            state = recorder.state
            state.begin(0.0)
            state.read_times.extend([0.0, 0.5])
            state.measured_end = 10.0
            state.stop_reason = "measured"
            state.stopped = True

        with tempfile.TemporaryDirectory() as directory:
            writer = benchmark.CsvWriter(Path(directory) / "out.csv")
            ui = benchmark.BenchmarkUI(
                stream=io.StringIO(),
                measure_seconds=10,
                calibration_timeout=60,
            )
            ui.announce(1)
            rows = benchmark.run_matrix(
                [run],
                camera_id="2",
                marker_area=(210.0, 297.0),
                writer=writer,
                recorder=recorder,
                ui=ui,
                workdir=Path(directory),
                source="mjpeg",
                main_func=fake_main,
            )
            writer.close()
        self.assertEqual(calls[0][calls[0].index("--source") + 1], "mjpeg")
        self.assertNotIn("--bitrate", calls[0])
        self.assertEqual(rows[0]["stream_source"], "mjpeg")


class VideoMatrixTests(unittest.TestCase):
    def test_build_video_matrix_uses_sidecar_resolutions_and_fps(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            writer = cv2.VideoWriter(
                str(video),
                cv2.VideoWriter_fourcc(*"MJPG"),
                15.0,
                (64, 48),
            )
            try:
                writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            finally:
                writer.release()
            metadata = {
                "camera_id": "2",
                "requested_fps": 15.0,
                "marker_area": {"width": 600, "height": 400},
                "supported_resolutions": [
                    "320x240",
                    "640x480",
                    "1280x720",
                ],
            }
            with mock.patch.object(
                benchmark.video_fixtures, "load_metadata", return_value=metadata
            ), mock.patch.object(
                benchmark.video_fixtures,
                "probe_video",
                return_value={"resolution": (1280, 720), "fps": 15.0},
            ), mock.patch.object(
                benchmark.video_fixtures,
                "ensure_downscaled_variant",
                side_effect=lambda video, target, fit=None, grayscale=True: video,
            ):
                runs = benchmark.build_video_run_matrix(
                    [video], fit="stretch", all_resolutions=True
                )
        self.assertEqual(len(runs), 2 * 1)
        self.assertEqual(
            {run.resolution for run in runs}, {"640x480", "1280x720"}
        )
        self.assertEqual({run.mode for run in runs}, {"geometric"})
        self.assertTrue(all(run.video == str(video) for run in runs))
        self.assertTrue(all(run.video_fps == 15.0 for run in runs))
        self.assertTrue(
            all(run.source_resolution == run.resolution for run in runs)
        )
        self.assertTrue(all(run.camera_id == "2" for run in runs))
        self.assertTrue(all(run.fit == "stretch" for run in runs))
        self.assertTrue(all(run.marker_area == (600.0, 400.0) for run in runs))

    def test_video_matrix_filters_camera_and_rejects_no_runs(self):
        with mock.patch.object(
            benchmark.video_fixtures,
            "load_metadata",
            return_value={
                "camera_id": "3",
                "marker_area": {"width": 600, "height": 400},
                "supported_resolutions": ["640x480"],
            },
        ), mock.patch.object(
            benchmark.video_fixtures,
            "probe_video",
            return_value={"resolution": (640, 480), "fps": 15.0},
        ):
            with self.assertRaisesRegex(benchmark.BenchmarkError, "no eligible"):
                benchmark.build_video_run_matrix(
                    ["clip.avi"], camera_id="2"
                )
        with mock.patch.object(
            benchmark.video_fixtures,
            "load_metadata",
            return_value={
                "camera_id": "2",
                "marker_area": {"width": 600, "height": 400},
                "supported_resolutions": ["320x240"],
            },
        ), mock.patch.object(
            benchmark.video_fixtures,
            "probe_video",
            return_value={"resolution": (640, 480), "fps": 15.0},
        ):
            with self.assertRaisesRegex(benchmark.BenchmarkError, "no eligible"):
                benchmark.build_video_run_matrix(["clip.avi"], all_resolutions=True)

    def test_video_matrix_uses_sidecar_marker_area_or_override(self):
        metadata = {
            "camera_id": "2",
            "marker_area": {"width": 600, "height": 400},
            "supported_resolutions": ["640x480"],
        }
        with mock.patch.object(
            benchmark.video_fixtures, "load_metadata", return_value=metadata
        ), mock.patch.object(
            benchmark.video_fixtures,
            "probe_video",
            return_value={"resolution": (640, 480), "fps": 15.0},
        ):
            runs = benchmark.build_video_run_matrix(["clip.avi"])
            self.assertTrue(
                all(run.marker_area == (600.0, 400.0) for run in runs)
            )
            overridden = benchmark.build_video_run_matrix(
                ["clip.avi"], marker_area=(210.0, 297.0)
            )
            self.assertTrue(
                all(run.marker_area == (210.0, 297.0) for run in overridden)
            )
            metadata.pop("marker_area")
            with self.assertRaises(benchmark.video_fixtures.VideoFixtureError):
                benchmark.build_video_run_matrix(["clip.avi"])

    def test_build_argv_video_mode(self):
        run = benchmark.RunSpec(
            "previous",
            "640x480",
            15.0,
            dict(benchmark.MODES)["previous"],
            video="/tmp/clip.avi",
            video_fps=15.0,
            source_resolution="1280x720",
            camera_id="2",
            fit="crop",
            marker_area=(600.0, 400.0),
        )
        argv = benchmark.build_argv(run, "2", (210.0, 297.0), "/tmp/state.json")
        self.assertEqual(argv[argv.index("--source") + 1], "video")
        self.assertEqual(argv[argv.index("--video") + 1], "/tmp/clip.avi")
        self.assertEqual(argv[argv.index("--res") + 1], "640x480")
        self.assertEqual(argv[argv.index("--fit") + 1], "crop")
        self.assertEqual(argv[argv.index("--marker-area") + 1], "600x400")
        self.assertNotIn("--camera-id", argv)
        self.assertNotIn("--fps", argv)
        self.assertNotIn("--roi-detection", argv)


class VideoRecorderTests(unittest.TestCase):
    def make_recorder(self):
        clock = FakeClock()
        recorder = benchmark.Recorder(
            "2",
            measure_seconds=10,
            calibration_timeout=60,
            clock=clock,
            measure_video_seconds=5,
        )
        return clock, recorder

    def video_run(self, mode="previous"):
        return benchmark.RunSpec(
            mode,
            "640x480",
            15.0,
            dict(benchmark.MODES)[mode],
            video="/tmp/clip.avi",
            video_fps=15.0,
            source_resolution="640x480",
            camera_id="2",
        )

    def test_video_measurement_stops_on_video_time_not_wall_time(self):
        clock, recorder = self.make_recorder()
        run = self.video_run()
        state = recorder.reset(run)
        state.begin(0.0, video_time=2.0)
        source = SimpleNamespace(time=2.5)
        self.assertEqual(
            recorder.read_call(lambda item: "frame", source), "frame"
        )
        self.assertEqual(state.current_video_time, 2.5)
        source.time = 7.0
        self.assertEqual(
            recorder.read_call(lambda item: "frame", source), "frame"
        )
        clock.advance(0.01)
        self.assertIsNone(recorder.read_call(lambda item: "frame", source))
        self.assertEqual(state.stop_reason, "measured")
        self.assertEqual(state.measured_end_video, 7.0)
        row = recorder.finalize(run)
        self.assertEqual(row["measured_video_seconds"], 5.0)
        self.assertEqual(row["source"], "video")
        self.assertEqual(row["stream_source"], "video")
        self.assertEqual(row["video"], "clip.avi")
        self.assertEqual(row["source_resolution"], "640x480")
        self.assertEqual(row["camera_id"], "2")

    def test_video_ending_before_calibration_fails(self):
        _, recorder = self.make_recorder()
        run = self.video_run("previous-with-ROI")
        state = recorder.reset(run)
        source = SimpleNamespace(time=0.0)
        self.assertIsNone(recorder.read_call(lambda item: None, source))
        self.assertEqual(state.stop_reason, "video ended")
        row = recorder.finalize(run)
        self.assertEqual(row["status"], "FAIL")
        self.assertIn("before calibration", row["failure_reason"])

    def test_roi_bootstrap_starts_video_measurement(self):
        _, recorder = self.make_recorder()
        run = self.video_run("previous-with-ROI")
        state = recorder.reset(run)
        state.current_video_time = 4.0
        recorder.finish_bootstrap_call(lambda: {1: "corners"})
        self.assertEqual(state.measured_start_video, 4.0)
        self.assertEqual(state.measured_start, 0.0)

    def test_main_builds_matrix_from_discovered_resolutions(self):
        camera = {
            "id": "2",
            "supportedResolutions": [
                {"width": 640, "height": 480},
                {"width": 1280, "height": 720},
            ],
        }
        captured = {}

        def fake_run_matrix(runs, **kwargs):
            captured["runs"] = runs
            captured.update(kwargs)
            return []

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out.csv"
            with (
                mock.patch.object(
                    benchmark,
                    "select_target_camera",
                    return_value=(camera, ["640x480", "1280x720"]),
                ),
                mock.patch.object(
                    benchmark, "run_matrix", side_effect=fake_run_matrix
                ),
                mock.patch.object(benchmark.BenchmarkUI, "announce"),
                mock.patch.object(benchmark, "install_instrumentation"),
                mock.patch.object(benchmark, "uninstall_instrumentation"),
            ):
                result = benchmark.main(
                    [
                        "--live",
                        "--camera-id",
                        "2",
                        "--marker-area",
                        "210x297",
                        "--output",
                        str(output),
                    ]
                )

        self.assertEqual(result, 0)
        self.assertEqual(len(captured["runs"]), 2 * 1 * 1)
        self.assertEqual(captured["camera_id"], "2")
        self.assertEqual(captured["marker_area"], (210.0, 297.0))

    def test_hub_url_pins_discovery_before_camera_lookup(self):
        camera = {
            "id": "2",
            "supportedResolutions": [{"width": 640, "height": 480}],
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out.csv"
            with (
                mock.patch.object(benchmark.discovery, "use_static_url") as use,
                mock.patch.object(
                    benchmark,
                    "select_target_camera",
                    return_value=(camera, ["640x480"]),
                ) as select,
                mock.patch.object(benchmark, "run_matrix", return_value=[]),
                mock.patch.object(benchmark.BenchmarkUI, "announce"),
                mock.patch.object(benchmark, "install_instrumentation"),
                mock.patch.object(benchmark, "uninstall_instrumentation"),
            ):
                benchmark.main(
                    [
                        "--live",
                        "--camera-id",
                        "2",
                        "--marker-area",
                        "210x297",
                        "--hub-url",
                        "http://127.0.0.1:8080",
                        "--output",
                        str(output),
                    ]
                )
        use.assert_called_once_with("http://127.0.0.1:8080")
        select.assert_called_once()


    def test_main_video_mode_uses_folder_and_builds_video_matrix(self):
        captured = {}

        def fake_run_matrix(runs, **kwargs):
            captured["runs"] = runs
            captured.update(kwargs)
            return []

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out.csv"
            video = Path(directory) / "clip.avi"
            video.write_bytes(b"x")
            with (
                mock.patch.object(
                    benchmark.video_fixtures,
                    "find_videos",
                    return_value=[video],
                ) as find_videos,
                mock.patch.object(
                    benchmark,
                    "build_video_run_matrix",
                    return_value=[object()],
                ) as build_matrix,
                mock.patch.object(
                    benchmark, "run_matrix", side_effect=fake_run_matrix
                ),
                mock.patch.object(benchmark.BenchmarkUI, "announce"),
                mock.patch.object(benchmark, "install_instrumentation"),
                mock.patch.object(benchmark, "uninstall_instrumentation"),
            ):
                result = benchmark.main(
                    [
                        "--video-dir",
                        directory,
                        "--camera-id",
                        "2",
                        "--fit",
                        "stretch",
                        "--marker-area",
                        "210x297",
                        "--output",
                        str(output),
                    ]
                )

        self.assertEqual(result, 0)
        find_videos.assert_called_once_with(directory)
        build_matrix.assert_called_once_with(
            [video],
            fit="stretch",
            camera_id="2",
            marker_area=(210.0, 297.0),
            modes=None,
            resolutions=None,
            all_resolutions=False,
            grayscale=True,
        )
        self.assertEqual(captured["camera_id"], "2")
        self.assertEqual(len(captured["runs"]), 1)
        self.assertEqual(captured["hub_url"], None)
        self.assertEqual(captured["recorder"].measure_video_seconds, benchmark.MEASURE_VIDEO_SECONDS)

    def test_main_live_requires_marker_area(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(SystemExit):
                benchmark.main(
                    [
                        "--live",
                        "--camera-id",
                        "2",
                        "--output",
                        str(Path(directory) / "out.csv"),
                    ]
                )

    def test_main_video_passes_none_marker_area_to_use_sidecars(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out.csv"
            video = Path(directory) / "clip.avi"
            video.write_bytes(b"x")
            with (
                mock.patch.object(
                    benchmark.video_fixtures,
                    "find_videos",
                    return_value=[video],
                ),
                mock.patch.object(
                    benchmark,
                    "build_video_run_matrix",
                    return_value=[],
                ) as build_matrix,
                mock.patch.object(benchmark, "run_matrix", return_value=[]),
                mock.patch.object(benchmark.BenchmarkUI, "announce"),
                mock.patch.object(benchmark, "install_instrumentation"),
                mock.patch.object(benchmark, "uninstall_instrumentation"),
            ):
                result = benchmark.main(
                    [
                        "--video-dir",
                        directory,
                        "--output",
                        str(output),
                    ]
                )
        self.assertEqual(result, 0)
        build_matrix.assert_called_once_with(
            [video], fit="pad", camera_id=None, marker_area=None, modes=None, resolutions=None, all_resolutions=False, grayscale=True
        )

    def test_main_live_requires_camera_id(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(SystemExit):
                benchmark.main(
                    [
                        "--live",
                        "--marker-area",
                        "210x297",
                        "--output",
                        str(Path(directory) / "out.csv"),
                    ]
                )

    def test_main_video_reports_missing_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(
                benchmark.video_fixtures,
                "find_videos",
                side_effect=benchmark.video_fixtures.VideoFixtureError(
                    "video folder does not exist"
                ),
            ), self.assertRaises(SystemExit):
                benchmark.main(
                    [
                        "--video-dir",
                        directory,
                        "--marker-area",
                        "210x297",
                        "--output",
                        str(Path(directory) / "out.csv"),
                    ]
                )



class InstrumentationTests(unittest.TestCase):
    def test_install_is_idempotent_and_uninstall_restores(self):
        recorder = benchmark.Recorder("2")
        original = benchmark.pipeline.VisionPipeline.step
        benchmark.install_instrumentation(recorder)
        try:
            wrapped = benchmark.pipeline.VisionPipeline.step
            self.assertIsNot(wrapped, original)
            self.assertTrue(getattr(wrapped, "_benchmark_wrapped", False))
            benchmark.install_instrumentation(recorder)
            self.assertIs(benchmark.pipeline.VisionPipeline.step, wrapped)
        finally:
            benchmark.uninstall_instrumentation()
        self.assertIs(benchmark.pipeline.VisionPipeline.step, original)

    def test_h264_read_is_instrumented(self):
        recorder = mock.Mock()
        original = benchmark.sources.H264WebSocketSource.read
        benchmark.install_instrumentation(recorder)
        try:
            wrapped = benchmark.sources.H264WebSocketSource.read
            self.assertIsNot(wrapped, original)
            self.assertTrue(getattr(wrapped, "_benchmark_wrapped", False))
            recorder.read_call.return_value = "frame"
            self.assertEqual(wrapped(object()), "frame")
            recorder.read_call.assert_called_once()
        finally:
            benchmark.uninstall_instrumentation()
        self.assertIs(benchmark.sources.H264WebSocketSource.read, original)


if __name__ == "__main__":
    unittest.main()


class BackgroundLoadTests(unittest.TestCase):
    def _fake_source(self, frames):
        class Fake:
            def __init__(self):
                self.frames = list(frames)
            def read(self):
                return self.frames.pop(0) if self.frames else None
            def close(self):
                pass
        return Fake()

    def test_gl_load_verified_by_spread(self):
        import numpy as np
        gray = np.full((10, 10, 3), 100, np.uint8)
        load = benchmark.BackgroundLoad(
            "gl", "http://127.0.0.1:8080", "2",
            source_factory=lambda url: self._fake_source([gray] * 40),
        ).start()
        import time as _time
        _time.sleep(0.2)
        summary = load.stop()
        self.assertTrue(summary["valid"])
        self.assertEqual(summary["kind"], "gl")
        self.assertEqual(summary["spread_mean"], 0.0)
        self.assertGreaterEqual(summary["frames"], 30)

    def test_color_frames_invalidate_mono_load(self):
        import numpy as np
        color = np.zeros((10, 10, 3), np.uint8)
        color[:, :, 0] = 200
        load = benchmark.BackgroundLoad(
            "mono", "http://127.0.0.1:8080", "2",
            source_factory=lambda url: self._fake_source([color] * 40),
        ).start()
        import time as _time
        _time.sleep(0.2)
        summary = load.stop()
        self.assertFalse(summary["valid"])
        self.assertIn("mono load not gray", summary["invalid_reasons"][0])

    def test_gray_alias_removed(self):
        with self.assertRaisesRegex(ValueError, "mono/gl, not gray"):
            benchmark.BackgroundLoad("gray", "http://h:8080", "2")
        import contextlib
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                benchmark.build_parser().parse_args(
                    ["--background-load", "gray"])

    def test_none_load_is_valid_and_idle(self):
        load = benchmark.BackgroundLoad("none", None, "2").start()
        summary = load.stop()
        self.assertTrue(summary["valid"])
        self.assertEqual(summary["frames"], 0)

    def test_load_urls(self):
        gl = benchmark.BackgroundLoad("gl", "http://h:8080", "2")
        self.assertIn("grayscale=gl", gl.url())
        mono = benchmark.BackgroundLoad("mono", "http://h:8080", "2")
        self.assertIn("grayscale=mono", mono.url())
        self.assertNotIn("grayscale=true", mono.url())
        self.assertNotIn("grayscale=true", gl.url())
        color = benchmark.BackgroundLoad("color", "http://h:8080", "2")
        self.assertNotIn("grayscale", color.url())
        raw = benchmark.BackgroundLoad("raw", "http://h:8080", "2")
        self.assertIn("/gray-ws/2", raw.url())
