import importlib
import threading
import unittest
from unittest import mock

import discovery
import window_sink


class ImportSafetyTests(unittest.TestCase):
    def test_discovery_import_does_not_prompt_or_wait(self):
        with (
            mock.patch("builtins.input", side_effect=AssertionError("prompted")),
            mock.patch.object(
                threading.Event,
                "wait",
                side_effect=AssertionError("waited for discovery"),
            ),
        ):
            importlib.reload(discovery)

    def test_sink_import_does_not_open_a_window(self):
        with mock.patch.object(
            window_sink.cv2, "namedWindow", side_effect=AssertionError
        ):
            importlib.reload(window_sink)


if __name__ == "__main__":
    unittest.main()