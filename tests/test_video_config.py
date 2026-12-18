import unittest
from types import SimpleNamespace
from unittest import mock

import argv_config


def video_args(**overrides):
    values = {
        "video": "clip.avi",
        "marker_area": "600x400",
        "marker_width": None,
        "marker_height": None,
        "limit_scale": None,
        "warning_scale": None,
    }
    for flag in argv_config.RAW_LIMIT_FLAGS:
        values[flag.replace("-", "_")] = None
    values.update(overrides)
    return SimpleNamespace(**values)


class VideoConfigTests(unittest.TestCase):
    def test_resolve_video_parses_marker_area_without_calling_cameras(self):
        with mock.patch.object(
            argv_config.camera_select, "get_cameras"
        ) as get_cameras:
            config = argv_config.resolve_video(
                ["visiongraph.py", "--source", "video", "--video", "clip.avi"],
                video_args(),
                require_marker_area=True,
            )
        get_cameras.assert_not_called()
        self.assertEqual(config["source"], "video")
        self.assertEqual(config["video"], "clip.avi")
        self.assertEqual(
            (config["marker_width"], config["marker_height"]), (600.0, 400.0)
        )
        self.assertIsNone(config["camera"])
        self.assertIsNone(config["resolution"])
        self.assertIsNone(config["fps"])

    def test_resolve_video_accepts_legacy_marker_dimensions(self):
        config = argv_config.resolve_video(
            ["visiongraph.py", "--source", "video", "--video", "clip.avi"],
            video_args(marker_area=None, marker_width="600", marker_height="400"),
            require_marker_area=True,
        )
        self.assertEqual(
            (config["marker_width"], config["marker_height"]), (600.0, 400.0)
        )

    def test_resolve_video_uses_default_marker_area_when_scorecard_absent(self):
        config = argv_config.resolve_video(
            ["visiongraph.py", "--source", "video", "--video", "clip.avi"],
            video_args(marker_area=None),
            require_marker_area=True,
            default_marker_area=(600.0, 400.0),
        )
        self.assertEqual(
            (config["marker_width"], config["marker_height"]), (600.0, 400.0)
        )

    def test_resolve_video_rejects_missing_or_invalid_marker_area(self):
        with self.assertRaisesRegex(argv_config.ConfigError, "marker-area"):
            argv_config.resolve_video(
                ["visiongraph.py", "--source", "video", "--video", "clip.avi"],
                video_args(marker_area=None),
                require_marker_area=True,
            )
        with self.assertRaisesRegex(argv_config.ConfigError, "marker-area"):
            argv_config.resolve_video(
                ["visiongraph.py", "--source", "video", "--video", "clip.avi"],
                video_args(marker_area="bad"),
                require_marker_area=True,
            )

    def test_resolve_video_optional_limit_area(self):
        args = video_args(
            xmin_mm="0",
            ymin_mm="0",
            xmax_mm="200",
            ymax_mm="150",
            margin_mm="5",
        )
        config = argv_config.resolve_video(
            ["visiongraph.py", "--source", "video", "--video", "clip.avi"],
            args,
            require_marker_area=True,
            require_limit=True,
            limit_path="/tmp/does-not-matter.json",
        )
        self.assertIsNotNone(config["area"])
        self.assertEqual(config["area"].xmax_mm, 200.0)


if __name__ == "__main__":
    unittest.main()
