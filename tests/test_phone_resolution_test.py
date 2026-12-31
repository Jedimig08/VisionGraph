import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import phone_record
import termux.phone_resolution_test as throughput

CAMERAS = [
    {
        "id": "2",
        "supportedResolutions": [
            {"width": 640, "height": 480},
            {"width": 4000, "height": 3000},
        ],
    }
]


class FakeClock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now


def completed(stdout=""):
    return SimpleNamespace(stdout=stdout, stderr="", returncode=0)


class ProbeResolutionTests(unittest.TestCase):
    def probe(self, stats, *, brightness=80.0, fps=10.0, directory=None):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        capture = mock.Mock(return_value=stats)
        remux = mock.Mock()
        probe = mock.Mock(return_value={"frames": 45, "width": 640, "height": 480})
        brightness_fn = mock.Mock(return_value=brightness)
        result = throughput.probe_resolution(
            "http://hub",
            "2",
            (640, 480),
            fps,
            8_000_000,
            5.0,
            directory or temporary.name,
            capture=capture,
            remux=remux,
            probe=probe,
            brightness=brightness_fn,
            clock=FakeClock(),
            printer=lambda *args, **kwargs: None,
        )
        return result, capture, remux, probe, brightness_fn

    def test_reports_arrival_and_decoded_throughput(self):
        stats = phone_record.CaptureStats(
            messages=3,
            bytes_written=1234,
            frame_times=[100.0, 100.5, 101.0],
            elapsed=5.0,
        )
        result, capture, remux, probe, brightness = self.probe(stats)
        self.assertEqual(capture.call_args.args[0], "ws://hub/h264-ws/2?res=640x480&fps=10&bitrate=8000000")
        self.assertEqual(result["status"], "realtime")
        self.assertEqual(result["frames_arrived"], 3)
        self.assertEqual(result["frames_decoded"], 45)
        self.assertEqual(result["elapsed_seconds"], 5.0)
        self.assertEqual(result["delivery_fps"], 0.6)
        self.assertEqual(result["arrival_fps"], 2.0)
        self.assertEqual(result["effective_fps"], 9.0)
        self.assertEqual(result["realtime_seconds"], 1.5)
        self.assertEqual(result["brightness"], 80.0)
        self.assertEqual(result["bytes"], 1234)
        remux.assert_called_once()
        probe.assert_called_once()
        brightness.assert_called_once()

    def test_black_frames_are_reported(self):
        stats = phone_record.CaptureStats(
            frame_times=[100.0, 100.5, 101.0], elapsed=5.0
        )
        result, _, remux, probe, _ = self.probe(stats, brightness=0.01)
        self.assertEqual(result["status"], "black")
        self.assertEqual(result["effective_fps"], 9.0)
        remux.assert_called_once()
        probe.assert_called_once()

    def test_no_vcl_frames_skips_remuxing(self):
        stats = phone_record.CaptureStats(frame_times=[100.0], elapsed=5.0)
        result, _, remux, probe, brightness = self.probe(stats)
        self.assertEqual(result["status"], "no-data")
        self.assertEqual(result["frames_arrived"], 1)
        self.assertEqual(result["frames_decoded"], 0)
        remux.assert_not_called()
        probe.assert_not_called()
        brightness.assert_not_called()

    def test_brightness_check_can_be_disabled(self):
        stats = phone_record.CaptureStats(
            frame_times=[100.0, 100.5, 101.0], elapsed=5.0
        )
        with tempfile.TemporaryDirectory() as directory:
            brightness = mock.Mock(return_value=0.01)
            result = throughput.probe_resolution(
                "http://hub",
                "2",
                (640, 480),
                10.0,
                8_000_000,
                5.0,
                directory,
                capture=mock.Mock(return_value=stats),
                remux=mock.Mock(),
                probe=mock.Mock(return_value={"frames": 45}),
                brightness=brightness,
                check_brightness=False,
                clock=FakeClock(),
                printer=lambda *args, **kwargs: None,
            )
        self.assertEqual(result["status"], "realtime")
        self.assertIsNone(result["brightness"])
        brightness.assert_not_called()


class RunProbeTests(unittest.TestCase):
    def run_probe(self, status="viewer is running", results=None):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        output = Path(temporary.name) / "report.json"
        args = throughput.build_parser().parse_args(
            [
                "--camera-id",
                "2",
                "--res",
                "640x480",
                "--res",
                "4000x3000",
                "--fps",
                "10",
                "--seconds",
                "1",
                "--output",
                str(output),
            ]
        )
        runner = mock.Mock(
            side_effect=lambda command, **kwargs: completed(
                status if command[1] == "status" else ""
            )
        )
        def result(label, status):
            return {
                "resolution": label,
                "requested_fps": 10.0,
                "status": status,
                "frames_arrived": 10,
                "frames_decoded": 10,
                "elapsed_seconds": 1.0,
                "delivery_fps": 10.0,
                "arrival_fps": 10.0,
                "effective_fps": 10.0,
                "realtime_seconds": 1.0,
                "brightness": 80.0,
                "bytes": 1000,
                "error": None,
            }
        results = results or [
            result("640x480", "realtime"),
            result("4000x3000", "slow"),
        ]
        with mock.patch.object(
            throughput.h264_utils, "_fetch_cameras", return_value=CAMERAS
        ), mock.patch.object(
            throughput, "probe_resolution", side_effect=results
        ) as probe:
            report = throughput.run_probe(
                args,
                printer=lambda *args, **kwargs: None,
                runner=runner,
                clock=FakeClock(),
            )
        return report, output, runner, probe

    def test_runs_selected_resolutions_and_saves_report(self):
        report, output, runner, probe = self.run_probe()
        self.assertEqual(
            [call.args[2] for call in probe.call_args_list],
            [(640, 480), (4000, 3000)],
        )
        commands = [call.args[0] for call in runner.call_args_list]
        self.assertEqual(
            commands,
            [
                ["visiongraph-service", "status"],
                ["visiongraph-service", "stop"],
                ["visiongraph-service", "start"],
            ],
        )
        self.assertEqual(json.loads(output.read_text()), report)
        self.assertEqual(report["camera_id"], "2")
        self.assertEqual(report["requested_fps"], 10.0)

    def test_does_not_touch_viewer_when_not_running(self):
        _, _, runner, _ = self.run_probe(status="viewer is not running")
        commands = [call.args[0] for call in runner.call_args_list]
        self.assertEqual(commands, [["visiongraph-service", "status"]])

    def test_select_resolutions_filters_and_deduplicates(self):
        selected = throughput.select_resolutions(CAMERAS[0], [], 1000, 1000)
        self.assertEqual(selected, [(4000, 3000)])


if __name__ == "__main__":
    unittest.main()
