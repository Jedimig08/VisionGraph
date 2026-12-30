import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import visiongraph


def make_config():
    camera = {
        "id": "2",
        "facing": "Back",
        "type": "UltraWide",
        "supportedResolutions": [{"width": 640, "height": 480}],
    }
    return {
        "camera": camera,
        "cameras": [camera],
        "camera_id": "2",
        "resolution": (640, 480),
        "fps": 2.0,
        "grayscale_mode": "gl",
        "marker_width": 600.0,
        "marker_height": 400.0,
        "area": None,
    }


class FakeSource:
    def __init__(self, url, grayscale=True):
        self.url = url
        self.grayscale = grayscale
        self.frames = [np.zeros((48, 64, 3), dtype=np.uint8)]

    def read(self):
        return self.frames.pop() if self.frames else None

    def close(self):
        pass

    def reopen(self, url=None):
        pass


class JsonSinkMainTests(unittest.TestCase):
    def run_json(self, argv):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "vision_state.json"
            argv = argv + ["--output", str(output)]
            with (
                mock.patch.object(
                    visiongraph.argv_config, "resolve", return_value=make_config()
                ),
                mock.patch.object(
                    visiongraph.camera_select,
                    "h264_url",
                    return_value="ws://hub/h264-ws/2",
                ),
                mock.patch.object(
                    visiongraph.camera_select,
                    "stream_url",
                    return_value="http://hub/stream/2",
                ),
                mock.patch.object(
                    visiongraph.camera_select,
                    "fetch_camera_stats",
                    return_value={
                        "h264Pipeline": "camera2-surface",
                        "grayscaleMode": "gl",
                    },
                ),
                mock.patch.object(
                    visiongraph.sources, "require_h264_dependencies"
                ),
                mock.patch.object(
                    visiongraph.sources, "H264WebSocketSource", FakeSource
                ),
                mock.patch.object(visiongraph.sources, "MjpegSource", FakeSource),
            ):
                visiongraph.main(argv)
            return json.loads(output.read_text(encoding="utf-8"))

    def test_json_mode_runs_the_pipeline_and_writes_state(self):
        data = self.run_json(
            [
                "--sink",
                "json",
                "--marker-area",
                "600x400",
            ]
        )

        self.assertIn("pose", data)
        self.assertIn("detected_ids", data["pose"])
        self.assertFalse(data["pose"]["valid"])

    def test_main_without_argv_uses_sys_argv_after_program_name(self):
        sys_argv = [
            "visiongraph.py",
            "--sink",
            "json",
            "--marker-area",
            "600x400",
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "vision_state.json"
            argv = sys_argv + ["--output", str(output)]
            with (
                mock.patch.object(visiongraph.sys, "argv", argv),
                mock.patch.object(
                    visiongraph.argv_config, "resolve", return_value=make_config()
                ),
                mock.patch.object(
                    visiongraph.camera_select,
                    "h264_url",
                    return_value="ws://hub/h264-ws/2",
                ),
                mock.patch.object(
                    visiongraph.camera_select,
                    "stream_url",
                    return_value="http://hub/stream/2",
                ),
                mock.patch.object(
                    visiongraph.camera_select,
                    "fetch_camera_stats",
                    return_value={
                        "h264Pipeline": "camera2-surface",
                        "grayscaleMode": "gl",
                    },
                ),
                mock.patch.object(
                    visiongraph.sources, "require_h264_dependencies"
                ),
                mock.patch.object(
                    visiongraph.sources, "H264WebSocketSource", FakeSource
                ),
                mock.patch.object(visiongraph.sources, "MjpegSource", FakeSource),
            ):
                visiongraph.main()
            self.assertTrue(output.exists())

    def test_json_sink_requires_an_output_path(self):
        with self.assertRaises(SystemExit):
            visiongraph.main(["--sink", "json"])


class LiveSourceSelectionTests(unittest.TestCase):
    def run_main(self, argv, config=None):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "vision_state.json"
            with (
                mock.patch.object(
                    visiongraph.argv_config,
                    "resolve",
                    return_value=config or make_config(),
                ),
                mock.patch.object(
                    visiongraph.camera_select,
                    "h264_url",
                    return_value="ws://hub/h264-ws/2?res=640x480&fps=2&bitrate=8000000",
                ) as h264_url,
                mock.patch.object(
                    visiongraph.camera_select,
                    "stream_url",
                    return_value="http://hub/stream/2",
                ) as stream_url,
                mock.patch.object(
                    visiongraph.camera_select,
                    "fetch_camera_stats",
                    return_value={
                        "h264Pipeline": "camera2-surface",
                        "grayscaleMode": "gl",
                    },
                ),
                mock.patch.object(
                    visiongraph.sources, "require_h264_dependencies"
                ) as require,
                mock.patch.object(
                    visiongraph.sources,
                    "H264WebSocketSource",
                    return_value=FakeSource("ws://hub/h264-ws/2"),
                ) as h264_source,
                mock.patch.object(
                    visiongraph.sources,
                    "MjpegSource",
                    return_value=FakeSource("http://hub/stream/2"),
                ) as mjpeg_source,
            ):
                visiongraph.main(
                    argv + ["--sink", "json", "--output", str(output)]
                )
            return h264_url, stream_url, require, h264_source, mjpeg_source

    def test_default_source_is_h264_with_bitrate(self):
        h264_url, stream_url, require, h264_source, mjpeg_source = self.run_main(
            ["--marker-area", "600x400", "--bitrate", "12000000"]
        )
        camera, width, height, fps, bitrate = h264_url.call_args.args
        self.assertEqual(camera["id"], "2")
        self.assertEqual((width, height, fps, bitrate), (640, 480, 2.0, 12000000))
        self.assertEqual(h264_url.call_args.kwargs["grayscale_mode"], "gl")
        require.assert_called_once_with()
        h264_source.assert_called_once()
        stream_url.assert_not_called()
        mjpeg_source.assert_not_called()

    def test_mjpeg_is_an_explicit_fallback(self):
        h264_url, stream_url, require, h264_source, mjpeg_source = self.run_main(
            ["--source", "mjpeg", "--marker-area", "600x400"]
        )
        stream_url.assert_called_once_with(
            mock.ANY, 640, 480, 2.0, grayscale=True
        )
        mjpeg_source.assert_called_once_with("http://hub/stream/2", grayscale=True)
        h264_url.assert_not_called()
        require.assert_not_called()
        h264_source.assert_not_called()

    def test_non_integer_h264_fps_is_rejected(self):
        config = make_config()
        config["fps"] = 15.5
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "state.json"
            with (
                mock.patch.object(
                    visiongraph.argv_config, "resolve", return_value=config
                ),
                mock.patch.object(visiongraph.camera_select.discovery, "app_url", return_value="http://hub"),
                contextlib.redirect_stderr(io.StringIO()) as stderr,
                self.assertRaises(SystemExit),
            ):
                visiongraph.main(
                    [
                        "--marker-area",
                        "600x400",
                        "--output",
                        str(output),
                    ]
                )
        self.assertIn("H.264 FPS must be a positive integer", stderr.getvalue())


class SinkArgumentTests(unittest.TestCase):
    def test_requested_sink_reads_equals_and_space_forms(self):
        self.assertEqual(visiongraph._requested_sink(["--sink", "json"]), "json")
        self.assertEqual(visiongraph._requested_sink(["--sink=json"]), "json")
        self.assertEqual(visiongraph._requested_sink([]), "render")


class AdaptiveFpsTests(unittest.TestCase):
    def test_ladder_steps_below_the_requested_rate(self):
        levels = visiongraph._fps_levels(5)

        self.assertEqual(levels[0], 5.0)
        self.assertLess(min(levels), 5.0)
        self.assertEqual(list(levels), sorted(levels, reverse=True))

    def test_lowest_rung_is_not_repeated(self):
        self.assertEqual(visiongraph._fps_levels(1), (1.0,))


class StatsWarningTests(unittest.TestCase):
    def test_warn_commandhub_stats_prints_fallback_to_stderr(self):
        with (
            mock.patch.object(
                visiongraph.camera_select,
                "fetch_camera_stats",
                return_value={
                    "h264Pipeline": "camerax",
                    "grayscaleMode": "off",
                },
            ),
            contextlib.redirect_stderr(io.StringIO()) as stderr,
        ):
            visiongraph._warn_commandhub_stats("gl")

        output = stderr.getvalue()
        self.assertIn("Warning: CommandHub fell back to CameraX", output)
        self.assertIn("requested gl", output)


class RoiBootstrapTests(unittest.TestCase):
    def test_debug_roi_flags_are_available(self):
        args = visiongraph.build_parser().parse_args(
            [
                "--roi-detection",
                "--geometric-detection",
                "--marker-size-ratio",
                "2.0",
                "--debug-roi",
            ]
        )

        self.assertTrue(args.roi_detection)
        self.assertTrue(args.geometric_detection)
        self.assertEqual(args.marker_size_ratio, 2.0)
        self.assertTrue(args.debug_roi)

    def test_mode_validation_requires_a_detector_with_roi(self):
        class FailingParser:
            def error(self, message):
                raise ValueError(message)

        parser = FailingParser()
        with self.assertRaises(ValueError):
            visiongraph._validate_detection_modes(
                parser,
                SimpleNamespace(
                    roi_detection=False,
                    previous_with_roi=True,
                    geometric_detection=False,
                    marker_size_ratio=1.8,
                ),
            )
        with self.assertRaises(ValueError):
            visiongraph._validate_detection_modes(
                parser,
                SimpleNamespace(
                    roi_detection=True,
                    previous_with_roi=True,
                    geometric_detection=True,
                    marker_size_ratio=1.8,
                ),
            )
        with self.assertRaises(ValueError):
            visiongraph._validate_detection_modes(
                parser,
                SimpleNamespace(
                    roi_detection=True,
                    previous_with_roi=False,
                    geometric_detection=True,
                    marker_size_ratio=0,
                ),
            )

    def test_bootstrap_quits_on_timeout_without_aruco_retry(self):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        source = FakeSource("http://hub/stream/2")
        source.frames = [frame, frame.copy()]
        source.reopen = mock.Mock()
        pipe = mock.Mock()
        pipe.roi_debug = {"status": "bootstrap: 0/5 IDs"}
        args = SimpleNamespace(debug_roi=False)

        with (
            mock.patch.object(visiongraph, "ROI_BOOTSTRAP_SECONDS", 0),
            mock.patch.object(
                visiongraph, "_publish_vision_step", return_value=True
            ) as publish,
        ):
            status = visiongraph._run_roi_bootstrap(
                args,
                source,
                pipe,
                None,
                None,
                (600, 400),
                None,
                {"requested": False},
            )

        self.assertIs(status, False)
        publish.assert_not_called()
        source.reopen.assert_not_called()
        pipe.reset.assert_not_called()
        pipe.step.assert_not_called()
        pipe.finish_bootstrap.assert_not_called()

    def test_bootstrap_finishes_without_retry_when_calibrated(self):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        source = FakeSource("http://hub/stream/2")
        source.frames = [frame]
        source.reopen = mock.Mock()
        pipe = mock.Mock()
        pipe.roi_debug = {"status": "bootstrap: 5/5 IDs"}
        pipe.bootstrap_step.return_value = SimpleNamespace(
            result=SimpleNamespace(calibrated=True)
        )
        args = SimpleNamespace(debug_roi=False)

        with mock.patch.object(
            visiongraph, "_publish_vision_step", return_value=True
        ):
            status = visiongraph._run_roi_bootstrap(
                args,
                source,
                pipe,
                None,
                None,
                (600, 400),
                None,
                {"requested": False},
            )

        self.assertIs(status, True)
        pipe.bootstrap_step.assert_called_once()
        source.reopen.assert_not_called()
        pipe.step.assert_not_called()
        pipe.finish_bootstrap.assert_called_once()


if __name__ == "__main__":
    unittest.main()


class VideoSourceMainTests(unittest.TestCase):
    def make_clip(self, directory, size=(64, 48), fps=15.0, frames=3):
        import cv2

        path = Path(directory) / "clip.avi"
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            float(fps),
            size,
        )
        try:
            for index in range(frames):
                writer.write(
                    np.full((size[1], size[0], 3), index * 20, dtype=np.uint8)
                )
        finally:
            writer.release()
        return path

    def test_video_source_uses_local_clip_and_deterministic_time(self):
        with tempfile.TemporaryDirectory() as directory:
            video = self.make_clip(directory)
            output = Path(directory) / "state.json"
            seen_now = []
            original_step = visiongraph.pipeline.VisionPipeline.step

            def record_now(pipe, frame, now=None):
                seen_now.append(now)
                return original_step(pipe, frame, now=now)

            with (
                mock.patch.object(
                    visiongraph.camera_select,
                    "get_cameras",
                    side_effect=AssertionError("video mode must not query hub"),
                ),
                mock.patch.object(
                    visiongraph.pipeline.VisionPipeline,
                    "step",
                    new=record_now,
                ),
            ):
                visiongraph.main(
                    [
                        "--sink",
                        "json",
                        "--source",
                        "video",
                        "--video",
                        str(video),
                        "--res",
                        "32x24",
                        "--fit",
                        "crop",
                        "--marker-area",
                        "600x400",
                        "--output",
                        str(output),
                    ]
                )
            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertIn("pose", data)
            self.assertEqual(len(seen_now), 3)
            self.assertEqual(seen_now[0], 0.0)
            self.assertAlmostEqual(seen_now[1], 1.0 / 15.0, places=5)
            self.assertAlmostEqual(seen_now[2], 2.0 / 15.0, places=5)

    def test_video_source_uses_marker_area_from_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            video = self.make_clip(directory)
            visiongraph.video_fixtures.save_metadata(
                video,
                {
                    "marker_area": {"width": 600, "height": 400},
                    "supported_resolutions": ["64x48"],
                },
            )
            output = Path(directory) / "state.json"
            seen = {}
            original_init = visiongraph.pipeline.VisionPipeline.__init__

            def record_init(pipe, marker_width, marker_height, *args, **kwargs):
                seen["marker_width"] = marker_width
                seen["marker_height"] = marker_height
                return original_init(
                    pipe, marker_width, marker_height, *args, **kwargs
                )

            with mock.patch.object(
                visiongraph.pipeline.VisionPipeline,
                "__init__",
                new=record_init,
            ):
                visiongraph.main(
                    [
                        "--sink",
                        "json",
                        "--source",
                        "video",
                        "--video",
                        str(video),
                        "--res",
                        "32x24",
                        "--output",
                        str(output),
                    ]
                )
            self.assertTrue(output.exists())
            self.assertEqual(
                seen, {"marker_width": 600.0, "marker_height": 400.0}
            )

    def test_video_source_rejects_missing_and_oversized_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "state.json"
            with self.assertRaises(SystemExit):
                visiongraph.main(
                    [
                        "--sink",
                        "json",
                        "--source",
                        "video",
                        "--marker-area",
                        "600x400",
                        "--output",
                        str(output),
                    ]
                )
            with self.assertRaises(SystemExit):
                visiongraph.main(
                    [
                        "--sink",
                        "json",
                        "--source",
                        "video",
                        "--video",
                        str(Path(directory) / "missing.avi"),
                        "--marker-area",
                        "600x400",
                        "--output",
                        str(output),
                    ]
                )
            video = self.make_clip(directory)
            with self.assertRaises(SystemExit):
                visiongraph.main(
                    [
                        "--sink",
                        "json",
                        "--source",
                        "video",
                        "--video",
                        str(video),
                        "--res",
                        "32x24",
                        "--output",
                        str(output),
                    ]
                )
            with self.assertRaises(SystemExit):
                visiongraph.main(
                    [
                        "--sink",
                        "json",
                        "--source",
                        "video",
                        "--video",
                        str(video),
                        "--res",
                        "1280x720",
                        "--marker-area",
                        "600x400",
                        "--output",
                        str(output),
                    ]
                )


class SourceNowTests(unittest.TestCase):
    def test_uses_video_time_when_present(self):
        self.assertEqual(visiongraph._source_now(SimpleNamespace(time=2.5)), 2.5)

    def test_falls_back_to_monotonic_clock(self):
        with mock.patch.object(visiongraph.time, "monotonic", return_value=7.0):
            self.assertEqual(visiongraph._source_now(SimpleNamespace()), 7.0)
