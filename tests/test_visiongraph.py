import json
import tempfile
import unittest
from pathlib import Path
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
        "marker_width": 600.0,
        "marker_height": 400.0,
        "area": None,
    }


class FakeSource:
    def __init__(self, url):
        self.url = url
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
                    "stream_url",
                    return_value="http://hub/stream/2",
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
                "--marker-width",
                "600",
                "--marker-height",
                "400",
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
            "--marker-width",
            "600",
            "--marker-height",
            "400",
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
                    "stream_url",
                    return_value="http://hub/stream/2",
                ),
                mock.patch.object(visiongraph.sources, "MjpegSource", FakeSource),
            ):
                visiongraph.main()
            self.assertTrue(output.exists())

    def test_json_sink_requires_an_output_path(self):
        with self.assertRaises(SystemExit):
            visiongraph.main(["--sink", "json"])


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


if __name__ == "__main__":
    unittest.main()
