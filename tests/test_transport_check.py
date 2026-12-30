import unittest

import numpy as np

import transport_check as tc


class FakeSource:
    def __init__(self, frame, count=100):
        self.frame = frame
        self.count = count

    def read(self):
        if self.count <= 0:
            return None
        self.count -= 1
        return self.frame

    def close(self):
        pass


class ModeUrlTests(unittest.TestCase):
    def test_urls(self):
        base = "http://hub:8080"
        self.assertIn("grayscale=mono", tc.mode_url(base, "2", "mono", "960x720"))
        self.assertIn("grayscale=gl", tc.mode_url(base, "2", "gl", "960x720"))
        self.assertNotIn("grayscale", tc.mode_url(base, "2", "colour", "960x720"))
        self.assertIn("/gray-ws/2", tc.mode_url(base, "2", "raw", "960x720"))


class CheckModeTests(unittest.TestCase):
    def test_gray_verdict_and_spread(self):
        frame = np.full((8, 8, 3), 100, dtype=np.uint8)
        ticks = iter([0.0] + [0.1 * i for i in range(1, 200)])
        row = tc.check_mode(
            "mono", "ws://x", seconds=5.0,
            source_factory=lambda u: FakeSource(frame),
            stats={"grayscaleMode": "mono"},
            clock=lambda: next(ticks),
        )
        self.assertEqual(row["spread"], 0.0)
        self.assertEqual(row["verdict"], "gray ok")
        self.assertGreater(row["fps"], 0)

    def test_fake_gray_flagged(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        frame[:, :, 0] = 200
        row = tc.check_mode(
            "mono", "ws://x", seconds=0.05,
            source_factory=lambda u: FakeSource(frame),
            stats={"grayscaleMode": "mono"},
        )
        self.assertIn("NOT GRAY", row["verdict"])

    def test_mode_mismatch_flagged(self):
        self.assertIn(
            "mismatch",
            tc.verdict_for("gl", 0.0, {"grayscaleMode": "off"}),
        )

    def test_camerax_fallback_flagged_for_h264_modes(self):
        stats = {"h264Pipeline": "camerax", "grayscaleMode": "gl"}
        self.assertEqual(
            tc.verdict_for("gl", 0.0, stats),
            "gray ok; CameraX fallback",
        )
        self.assertEqual(
            tc.verdict_for(
                "colour",
                12.0,
                {"h264Pipeline": "camerax", "grayscaleMode": "off"},
            ),
            "colour ok; CameraX fallback",
        )

    def test_raw_camerax_pipeline_is_not_fallback_warning(self):
        self.assertEqual(
            tc.verdict_for("raw", 0.0, {"h264Pipeline": "camerax"}),
            "raw ok",
        )
