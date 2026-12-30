import unittest
import urllib.error
from unittest import mock

import camera_select


class CameraSelectTests(unittest.TestCase):
    def test_get_cameras_selects_hub_before_requesting_cameras(self):
        with (
            mock.patch.object(
                camera_select.discovery,
                "choose_hub",
            ) as choose_hub,
            mock.patch.object(
                camera_select.discovery,
                "app_url",
                side_effect=lambda: (
                    "http://hub.local"
                    if choose_hub.called
                    else "no url"
                ),
            ),
            mock.patch.object(
                camera_select.urllib.request,
                "urlopen",
                return_value=mock.mock_open(read_data="[]").return_value,
            ) as urlopen,
            mock.patch.object(camera_select.discovery, "remember_hub_url"),
        ):
            self.assertEqual(camera_select.get_cameras(), [])

        choose_hub.assert_called_once_with()
        urlopen.assert_called_once_with(
            "http://hub.local/api/cameras",
            timeout=camera_select.HUB_HTTP_TIMEOUT_SECONDS,
        )

    def test_unreachable_saved_hub_rediscovery_retries_until_reachable(self):
        unreachable = urllib.error.URLError(OSError(113, "No route to host"))
        response = mock.mock_open(read_data="[]").return_value
        with (
            mock.patch.object(camera_select.discovery, "choose_hub"),
            mock.patch.object(camera_select.discovery, "app_url", return_value="http://hub.local"),
            mock.patch.object(
                camera_select.discovery,
                "saved_url_selected",
                True,
            ),
            mock.patch.object(
                camera_select.urllib.request,
                "urlopen",
                side_effect=[unreachable, unreachable, response],
            ) as urlopen,
            mock.patch.object(camera_select.discovery, "discover") as discover,
            mock.patch.object(camera_select.discovery, "remember_hub_url"),
            mock.patch.object(camera_select.time, "sleep") as sleep,
        ):
            self.assertEqual(camera_select.get_cameras(), [])

        self.assertEqual(urlopen.call_count, 3)
        self.assertEqual(discover.call_count, 2)
        sleep.assert_called_once_with(camera_select.HUB_RETRY_SECONDS)

    def test_unreachable_discovered_hub_is_retried(self):
        unreachable = urllib.error.URLError(OSError(113, "No route to host"))
        response = mock.mock_open(read_data="[]").return_value
        with (
            mock.patch.object(camera_select.discovery, "choose_hub"),
            mock.patch.object(camera_select.discovery, "app_url", return_value="http://hub.local"),
            mock.patch.object(
                camera_select.discovery,
                "saved_url_selected",
                False,
            ),
            mock.patch.object(
                camera_select.urllib.request,
                "urlopen",
                side_effect=[unreachable, response],
            ) as urlopen,
            mock.patch.object(camera_select.discovery, "discover") as discover,
            mock.patch.object(camera_select.discovery, "remember_hub_url"),
            mock.patch.object(camera_select.time, "sleep") as sleep,
        ):
            self.assertEqual(camera_select.get_cameras(), [])

        self.assertEqual(urlopen.call_count, 2)
        discover.assert_called_once_with()
        sleep.assert_not_called()

    def test_select_camera_prefers_back_wide_camera(self):
        cameras = [
            {"id": "front", "facing": "Front", "type": "Wide"},
            {"id": "rear", "facing": "Back", "type": "Wide"},
        ]

        self.assertEqual(camera_select.select_camera(cameras)["id"], "rear")

    def test_resolution_steps_are_unique_and_largest_first(self):
        camera = {
            "supportedResolutions": [
                {"width": 640, "height": 480},
                {"width": 1280, "height": 720},
                {"width": 640, "height": 480},
            ]
        }

        self.assertEqual(
            camera_select.choose_resolution_steps(camera),
            [(1280, 720), (640, 480)],
        )


class H264UrlTests(unittest.TestCase):
    def test_http_hub_becomes_ws_with_required_query(self):
        with mock.patch.object(
            camera_select.discovery,
            "app_url",
            return_value="http://hub.local:8080",
        ):
            url = camera_select.h264_url(
                {"id": "2"}, 4000, 3000, 15, 8_000_000
            )
        self.assertEqual(
            url,
            "ws://hub.local:8080/h264-ws/2"
            "?res=4000x3000&fps=15&bitrate=8000000",
        )

    def test_https_hub_becomes_wss_and_preserves_base_path(self):
        with mock.patch.object(
            camera_select.discovery,
            "app_url",
            return_value="https://hub.local/base/",
        ):
            url = camera_select.h264_url(
                {"id": "2"}, 640, 480, 30, 12_000_000
            )
        self.assertEqual(
            url,
            "wss://hub.local/base/h264-ws/2"
            "?res=640x480&fps=30&bitrate=12000000",
        )

    def test_integer_valued_float_fps_is_accepted(self):
        self.assertEqual(camera_select.validate_h264_fps(15.0), 15)
        self.assertEqual(camera_select.validate_h264_fps("30"), 30)

    def test_non_integer_fps_is_rejected(self):
        for value in (15.5, 29.97, 0, -1, float("nan"), "bad"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    camera_select.validate_h264_fps(value)

    def test_bitrate_must_be_a_positive_integer(self):
        self.assertEqual(camera_select.validate_bitrate(8_000_000), 8_000_000)
        for value in (0, -1, 8.5, "bad"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    camera_select.validate_bitrate(value)

    def test_default_bitrate_is_8_mbps(self):
        self.assertEqual(camera_select.DEFAULT_H264_BITRATE, 8_000_000)
        with mock.patch.object(
            camera_select.discovery,
            "app_url",
            return_value="http://hub",
        ):
            url = camera_select.h264_url({"id": "2"}, 640, 480, 30)
        self.assertIn("bitrate=8000000", url)

    def test_grayscale_mode_query_is_explicit(self):
        with mock.patch.object(
            camera_select.discovery, "app_url", return_value="http://hub"
        ):
            mono = camera_select.h264_url(
                {"id": "2"}, 640, 480, 30, grayscale_mode="mono"
            )
            gl = camera_select.h264_url(
                {"id": "2"}, 640, 480, 30, grayscale_mode="gl"
            )
            color = camera_select.h264_url(
                {"id": "2"}, 640, 480, 30, grayscale_mode="colour"
            )
        self.assertIn("grayscale=mono", mono)
        self.assertIn("grayscale=gl", gl)
        self.assertNotIn("grayscale=", color)
        with self.assertRaises(ValueError):
            camera_select.h264_url(
                {"id": "2"}, 640, 480, 30, grayscale_mode="gray"
            )

    def test_bitrate_scales_with_pixels(self):
        self.assertEqual(camera_select.scaled_bitrate(960, 720, 30), 8_000_000)
        self.assertEqual(camera_select.scaled_bitrate(4000, 3000, 30), 32_400_000)
        self.assertEqual(camera_select.scaled_bitrate(4000, 3000, 60), 50_000_000)
        with mock.patch.object(
            camera_select.discovery, "app_url", return_value="http://hub"
        ):
            url = camera_select.h264_url({"id": "2"}, 4000, 3000, 30)
        self.assertIn("bitrate=32400000", url)


class StatsWarningTests(unittest.TestCase):
    def test_camera2_matching_mode_has_no_warnings(self):
        self.assertEqual(
            camera_select.stats_warnings(
                {"h264Pipeline": "camera2-surface", "grayscaleMode": "gl"},
                "gl",
            ),
            [],
        )

    def test_camerax_fallback_and_mode_mismatch_warn(self):
        warnings = camera_select.stats_warnings(
            {"h264Pipeline": "camerax", "grayscaleMode": "off"},
            "mono",
        )
        self.assertEqual(len(warnings), 2)
        self.assertIn("CameraX", warnings[0])
        self.assertIn("requested mono", warnings[1])
        self.assertIn("stats report off", warnings[1])

    def test_colour_expects_stats_off(self):
        self.assertEqual(
            camera_select.stats_warnings(
                {"h264Pipeline": "camera2-surface", "grayscaleMode": "off"},
                "colour",
            ),
            [],
        )

    def test_unavailable_stats_warns_unless_suppressed(self):
        self.assertIn("unavailable", camera_select.stats_warnings({}, "gl")[0])
        self.assertEqual(
            camera_select.stats_warnings({}, "gl", warn_unavailable=False),
            [],
        )

    def test_fetch_camera_stats_failure_returns_empty(self):
        with (
            mock.patch.object(
                camera_select.discovery,
                "app_url",
                return_value="http://hub.local:8080",
            ),
            mock.patch.object(
                camera_select.urllib.request,
                "urlopen",
                side_effect=urllib.error.URLError("down"),
            ),
        ):
            self.assertEqual(camera_select.fetch_camera_stats(), {})


if __name__ == "__main__":
    unittest.main()