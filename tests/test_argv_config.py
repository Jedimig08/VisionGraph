import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import argv_config
import limit_area
import machine_config

CAMERAS = [
    {
        "id": "0",
        "facing": "Back",
        "type": "Wide",
        "supportedResolutions": [{"width": 640, "height": 480}, {"width": 1280, "height": 720}],
    },
    {
        "id": "2",
        "facing": "Back",
        "type": "UltraWide",
        "supportedResolutions": [{"width": 1920, "height": 1440}],
    },
]


class ArgvConfigTests(unittest.TestCase):
    def setUp(self):
        self.argv = ["prog", "--camera-id", "2", "--res", "1920x1440", "--fps", "2"]
        self._machine_dir = TemporaryDirectory()
        self.addCleanup(self._machine_dir.cleanup)
        patcher = mock.patch.object(
            machine_config,
            "CONFIG_PATH",
            Path(self._machine_dir.name) / "machine.json",
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def args(self, **overrides):
        values = {
            "camera_id": "2",
            "res": "1920x1440",
            "fps": 2.0,
            "grayscale_mode": None,
            "marker_width": None,
            "marker_height": None,
            "limit_scale": None,
            "warning_scale": None,
        }
        for flag in argv_config.RAW_LIMIT_FLAGS:
            values[flag.replace("-", "_")] = None
        values.update(overrides)
        return argv_config.namespace(**values)

    def resolve(self, args, **kwargs):
        with mock.patch.object(argv_config.camera_select, "get_cameras", return_value=CAMERAS):
            return argv_config.resolve(self.argv, args, **kwargs)

    def test_error_names_argv_index_and_available_options(self):
        message = argv_config.format_error(self.argv, "res", "missing", ["640x480"])
        self.assertIn("argv[3]", message)
        self.assertIn("--res", message)
        self.assertIn("640x480", message)

    def test_resolve_valid_camera_resolution_and_fps(self):
        config = self.resolve(self.args())
        self.assertEqual(config["camera_id"], "2")
        self.assertEqual(config["resolution"], (1920, 1440))
        self.assertEqual(config["fps"], 2.0)

    def test_missing_camera_id_is_fatal_with_options(self):
        with self.assertRaises(argv_config.ConfigError) as caught:
            self.resolve(self.args(camera_id=""))
        self.assertIn("argv[", str(caught.exception))
        self.assertIn("0 Back Wide", str(caught.exception))

    def test_unsupported_resolution_is_fatal_with_options(self):
        with self.assertRaises(argv_config.ConfigError) as caught:
            self.resolve(self.args(res="640x480"))
        self.assertIn("unsupported", str(caught.exception))
        self.assertIn("1920x1440", str(caught.exception))

    def test_invalid_fps_is_fatal(self):
        with self.assertRaises(argv_config.ConfigError) as caught:
            self.resolve(self.args(fps=0))
        self.assertIn("--fps", str(caught.exception))

    def test_marker_area_flags_are_required_when_requested(self):
        with self.assertRaises(argv_config.ConfigError) as caught:
            self.resolve(self.args(), require_marker_area=True)
        self.assertIn("--marker-area", str(caught.exception))
        config = self.resolve(
            self.args(marker_area="600x400"), require_marker_area=True
        )
        self.assertEqual((config["marker_width"], config["marker_height"]), (600.0, 400.0))

    def test_legacy_marker_width_height_flags_still_work(self):
        config = self.resolve(
            self.args(marker_width=600, marker_height=400), require_marker_area=True
        )
        self.assertEqual((config["marker_width"], config["marker_height"]), (600.0, 400.0))

    def test_limit_scales_and_raw_bounds(self):
        config = self.resolve(
            self.args(marker_area="600x400", limit_scale=2, warning_scale=1.8),
            require_marker_area=True,
            require_limit=True,
            limit_path=Path("/does/not/exist.json"),
        )
        self.assertEqual(config["area"].bounds, (-300.0, -200.0, 900.0, 600.0))

        raw = self.args(
            marker_area="600x400",
            xmin_mm=0,
            ymin_mm=0,
            xmax_mm=600,
            ymax_mm=400,
            margin_mm=10,
        )
        with TemporaryDirectory() as directory:
            config = self.resolve(
                raw,
                require_marker_area=True,
                require_limit=True,
                limit_path=Path(directory) / "none.json",
            )
        self.assertEqual(config["area"].bounds, (0.0, 0.0, 600.0, 400.0))

    def test_saved_limit_area_is_used_when_no_flags(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "limit_area.json"
            area = limit_area.LimitArea(0, 0, 600, 400, 10)
            limit_area.save(area, path)
            config = self.resolve(
                self.args(marker_area="600x400"),
                require_marker_area=True,
                require_limit=True,
                limit_path=path,
            )
            self.assertEqual(config["area"].bounds, area.bounds)

    def test_missing_limit_config_is_fatal(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(argv_config.ConfigError) as caught:
                self.resolve(
                    self.args(marker_area="600x400"),
                    require_marker_area=True,
                    require_limit=True,
                    limit_path=Path(directory) / "none.json",
                )
        self.assertIn("--limit-scale", str(caught.exception))


    def test_saved_marker_area_is_used_when_no_flags(self):
        machine_config.save_marker_area(210, 297)
        config = self.resolve(self.args(), require_marker_area=True)
        self.assertEqual((config["marker_width"], config["marker_height"]), (210.0, 297.0))

    def test_saved_stream_setup_and_mode_table_used_when_no_flags(self):
        machine_config.save_stream_config(
            "1920x1440", 30, {"1920x1440": "gl", "640x480": "mono"}
        )
        config = self.resolve(
            self.args(res=None, fps=None, grayscale_mode=None)
        )
        self.assertEqual(config["resolution"], (1920, 1440))
        self.assertEqual(config["fps"], 30.0)
        self.assertEqual(config["grayscale_mode"], "gl")

    def test_res_lookup_uses_mode_for_that_resolution(self):
        machine_config.save_stream_config(
            "1920x1440", 30, {"640x480": "mono"}
        )
        config = self.resolve(
            self.args(camera_id="0", res="640x480", fps=None, grayscale_mode=None)
        )
        self.assertEqual(config["resolution"], (640, 480))
        self.assertEqual(config["grayscale_mode"], "mono")

    def test_res_unknown_to_mode_table_falls_back_to_color(self):
        machine_config.save_stream_config(
            "1920x1440", 30, {"640x480": "mono"}
        )
        config = self.resolve(self.args(res=None, fps=None, grayscale_mode=None))
        self.assertEqual(config["grayscale_mode"], "color")

    def test_forced_grayscale_mode_is_one_run_only(self):
        machine_config.save_stream_config("1920x1440", 30, {"1920x1440": "gl"})
        config = self.resolve(self.args(grayscale_mode="mono"))
        self.assertEqual(config["grayscale_mode"], "mono")
        self.assertEqual(
            machine_config.load_stream_setup(),
            {"resolution": "1920x1440", "fps": 30},
        )
        self.assertEqual(
            machine_config.load_stream_modes_by_resolution(),
            {"1920x1440": "gl"},
        )
        again = self.resolve(
            self.args(res=None, fps=None, grayscale_mode=None)
        )
        self.assertEqual(again["grayscale_mode"], "gl")

    def test_res_and_fps_flags_are_one_run_only(self):
        machine_config.save_stream_config(
            "1920x1440", 30, {"1920x1440": "gl", "640x480": "mono"}
        )
        config = self.resolve(
            self.args(camera_id="0", res="640x480", fps=15, grayscale_mode=None)
        )
        self.assertEqual(config["resolution"], (640, 480))
        self.assertEqual(config["fps"], 15.0)
        self.assertEqual(config["grayscale_mode"], "mono")
        self.assertEqual(
            machine_config.load_stream_setup(),
            {"resolution": "1920x1440", "fps": 30},
        )
        self.assertEqual(
            machine_config.load_stream_modes_by_resolution(),
            {"1920x1440": "gl", "640x480": "mono"},
        )
        again = self.resolve(
            self.args(camera_id="2", res=None, fps=None, grayscale_mode=None)
        )
        self.assertEqual(again["resolution"], (1920, 1440))
        self.assertEqual(again["fps"], 30.0)
        self.assertEqual(again["grayscale_mode"], "gl")

    def test_legacy_stream_setup_still_resolves_for_old_resolution_only(self):
        machine_config.save_stream_setup("1920x1440", 30)
        path = machine_config.CONFIG_PATH
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["stream_setup"]["grayscale_mode"] = "gl"
        path.write_text(json.dumps(payload), encoding="utf-8")
        config = self.resolve(
            self.args(res=None, fps=None, grayscale_mode=None)
        )
        self.assertEqual(config["grayscale_mode"], "gl")
        other = self.resolve(
            self.args(camera_id="0", res="640x480", fps=None, grayscale_mode=None)
        )
        self.assertEqual(other["grayscale_mode"], "color")

    def test_invalid_saved_config_raises_config_error(self):
        path = machine_config.CONFIG_PATH
        path.write_text(
            json.dumps({
                "stream_setup": {"resolution": "1920x1440", "fps": 30},
                "stream_modes_by_resolution": "gl",
            }),
            encoding="utf-8",
        )
        with self.assertRaises(argv_config.ConfigError) as caught:
            self.resolve(self.args(res=None, fps=None, grayscale_mode=None))
        self.assertIn("stream_modes_by_resolution", str(caught.exception))

    def test_marker_area_flag_overrides_and_updates_saved(self):
        machine_config.save_marker_area(210, 297)
        config = self.resolve(
            self.args(marker_area="600x400"), require_marker_area=True
        )
        self.assertEqual((config["marker_width"], config["marker_height"]), (600.0, 400.0))
        self.assertEqual(machine_config.load_marker_area(), (600.0, 400.0))


if __name__ == "__main__":
    unittest.main()
