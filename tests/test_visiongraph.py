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


class JsonSinkMainTests(unittest.TestCase):
    def test_json_mode_runs_the_pipeline_and_writes_state(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "vision_state.json"
            frame = np.zeros((48, 64, 3), dtype=np.uint8)

            class FakeSource:
                def __init__(self, url):
                    self.url = url
                    self.frames = [frame]

                def read(self):
                    return self.frames.pop() if self.frames else None

                def close(self):
                    pass

                def reopen(self, url=None):
                    pass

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
                visiongraph.main(
                    [
                        "--sink",
                        "json",
                        "--output",
                        str(output),
                        "--marker-width",
                        "600",
                        "--marker-height",
                        "400",
                    ]
                )

            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertIn("pose", data)
            self.assertIn("detected_ids", data["pose"])
            self.assertFalse(data["pose"]["valid"])

    def test_json_sink_requires_an_output_path(self):
        with self.assertRaises(SystemExit):
            visiongraph.main(["--sink", "json"])


class SinkArgumentTests(unittest.TestCase):
    def test_requested_sink_reads_equals_and_space_forms(self):
        self.assertEqual(visiongraph._requested_sink(["--sink", "json"]), "json")
        self.assertEqual(visiongraph._requested_sink(["--sink=json"]), "json")
        self.assertEqual(visiongraph._requested_sink([]), "render")


if __name__ == "__main__":
    unittest.main()
