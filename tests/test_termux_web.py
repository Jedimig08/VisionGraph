import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import sources
import state_store
import termux_web


class FakeProcessor:
    def __init__(self):
        self.stopped = False
        self.refreshed = False
        self.cameras = [
            {
                "id": "0",
                "facing": "Back",
                "type": "Wide",
                "resolutions": [[640, 480], [1280, 720]],
            },
            {
                "id": "2",
                "facing": "Back",
                "type": "UltraWide",
                "resolutions": [[1920, 1440]],
            },
        ]

    def state_json(self):
        return {
            "running": False,
            "camera_id": "2",
            "resolution": [1920, 1440],
            "fps": 2.0,
            "area": [600.0, 400.0],
            "cameras": self.cameras,
            "pose": termux_web.empty_pose(),
            "error": None,
            "updated_at": 123.0,
        }

    def refresh_cameras(self):
        self.refreshed = True
        return {"refreshed": True, "message": "found 2 cameras"}

    def request_start(self):
        return {"started": True, "message": "started"}

    def stop(self):
        self.stopped = True
        return {"stopped": True, "message": "stopped"}


class WebTests(unittest.TestCase):
    def setUp(self):
        self.processor = FakeProcessor()
        self.client = termux_web.create_app(self.processor).test_client()

    def test_page_is_text_only(self):
        body = self.client.get("/").get_data(as_text=True)
        self.assertIn("<h1>VisionGraph</h1>", body)
        self.assertIn("static/styles.css", body)
        self.assertIn("static/app.js", body)
        for needle in ("Start", "Stop", "Calibration", "Position", "command-line arguments"):
            self.assertIn(needle, body)
        self.assertNotIn("<select", body)
        self.assertNotIn('id="fps"', body)
        self.assertNotIn("<img", body.lower())
        self.assertNotIn("frame.jpg", body)
        self.assertNotIn("calibration/save", body)
        self.assertNotIn("api/pose", body)

    def test_static_files_are_served(self):
        css = self.client.get("/static/styles.css")
        self.assertEqual(css.status_code, 200)
        self.assertIn("text/css", css.content_type)
        script = self.client.get("/static/app.js")
        self.assertEqual(script.status_code, 200)
        self.assertIn("javascript", script.content_type)
        self.assertIn("api/state", script.get_data(as_text=True))

    def test_state_api(self):
        data = self.client.get("/api/state").get_json()
        self.assertFalse(data["running"])
        self.assertEqual(data["area"], [600.0, 400.0])
        self.assertEqual(len(data["cameras"]), 2)
        self.assertIn("calibration_confirmed", data["pose"])
        self.assertNotIn("jpeg", data)

    def test_status_is_a_lightweight_health_check(self):
        data = self.client.get("/api/status").get_json()
        self.assertEqual(set(data), {"running", "updated_at"})

    def test_start_and_stop_routes(self):
        result = self.client.post("/api/start")
        self.assertEqual(result.status_code, 200)
        self.assertTrue(result.get_json()["started"])
        stopped = self.client.post("/api/stop")
        self.assertEqual(stopped.get_json()["stopped"], True)
        self.assertTrue(self.processor.stopped)

    def test_camera_refresh_route(self):
        result = self.client.post("/api/cameras/refresh").get_json()
        self.assertTrue(result["refreshed"])
        self.assertTrue(self.processor.refreshed)

    def test_no_cache_headers(self):
        for path in ("/", "/api/state", "/api/status", "/static/app.js"):
            response = self.client.get(path)
            self.assertIn("no-store", response.headers["Cache-Control"])
            self.assertEqual(response.headers["Pragma"], "no-cache")


class ProcessorTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.state_path = Path(self.directory.name) / "vision_state.json"
        self.processor = termux_web.VisionProcessor(
            600, 400, state_path=self.state_path
        )

    def test_initial_state_is_stopped_and_empty(self):
        state = self.processor.state_json()
        self.assertFalse(state["running"])
        self.assertEqual(state["area"], [600.0, 400.0])
        self.assertIsNone(state["updated_at"])
        self.assertEqual(state["pose"]["reason"], "not started")

    def test_request_start_requires_argv_configuration(self):
        result = self.processor.request_start()
        self.assertFalse(result["started"])
        self.assertIn("--camera-id", result["message"])

    def test_request_start_spawns_visiongraph_json(self):
        processor = termux_web.VisionProcessor(
            600,
            400,
            state_path=self.state_path,
            camera_id="0",
            resolution=(640, 480),
            fps=2.0,
        )
        process = mock.Mock()
        process.pid = 4242
        with mock.patch.object(termux_web.subprocess, "Popen", return_value=process) as spawn:
            result = processor.request_start()
        self.assertTrue(result["started"])
        self.assertEqual(processor.pid, 4242)
        command = spawn.call_args.args[0]
        joined = " ".join(command)
        self.assertIn("visiongraph.py", joined)
        self.assertIn("--sink", command)
        self.assertIn("json", command)
        self.assertIn("--source", command)
        self.assertEqual(command[command.index("--source") + 1], "h264")
        self.assertIn("--marker-area", command)
        self.assertIn("600x400", command)
        self.assertIn("640x480", command)

    def test_request_start_can_select_mjpeg_fallback(self):
        processor = termux_web.VisionProcessor(
            600,
            400,
            state_path=self.state_path,
            camera_id="0",
            resolution=(640, 480),
            fps=2.0,
            source="mjpeg",
        )
        process = mock.Mock()
        process.pid = 4244
        with mock.patch.object(
            termux_web.subprocess, "Popen", return_value=process
        ) as spawn:
            self.assertTrue(processor.request_start()["started"])
        command = spawn.call_args.args[0]
        self.assertEqual(command[command.index("--source") + 1], "mjpeg")

    def test_request_start_forwards_roi_debug_flags(self):
        processor = termux_web.VisionProcessor(
            600,
            400,
            state_path=self.state_path,
            camera_id="0",
            resolution=(640, 480),
            fps=2.0,
            roi_detection=True,
            geometric_detection=True,
            marker_size_ratio=2.0,
            debug_roi=True,
        )
        process = mock.Mock()
        process.pid = 4243
        with mock.patch.object(
            termux_web.subprocess, "Popen", return_value=process
        ) as spawn:
            processor.request_start()
        command = spawn.call_args.args[0]
        self.assertIn("--roi-detection", command)
        self.assertIn("--geometric-detection", command)
        self.assertIn("--marker-size-ratio", command)
        self.assertIn("2", command)
        self.assertIn("--debug-roi", command)

    def test_request_start_refuses_a_second_worker(self):
        processor = termux_web.VisionProcessor(
            600,
            400,
            state_path=self.state_path,
            camera_id="0",
            resolution=(640, 480),
            fps=2.0,
        )
        processor.pid = 4242
        with mock.patch.object(processor, "_alive", return_value=True):
            result = processor.request_start()
        self.assertFalse(result["started"])

    def test_stop_terminates_the_worker(self):
        process = mock.Mock()
        process.pid = 4242
        process.wait.return_value = 0
        self.processor.process = process
        self.processor.pid = 4242
        with mock.patch.object(termux_web.os, "killpg") as killpg:
            result = self.processor.stop()
        self.assertTrue(result["stopped"])
        self.assertIsNone(self.processor.pid)
        self.assertIsNone(self.processor.process)
        killpg.assert_called_once()
        process.wait.assert_called_once()

    def test_alive_reaps_a_finished_worker(self):
        process = mock.Mock()
        process.poll.return_value = 0
        self.processor.process = process
        self.processor.pid = 4242
        self.assertFalse(self.processor._alive())
        self.assertIsNone(self.processor.process)
        self.assertIsNone(self.processor.pid)

    def test_alive_reports_a_running_worker(self):
        process = mock.Mock()
        process.poll.return_value = None
        self.processor.process = process
        self.processor.pid = 4242
        self.assertTrue(self.processor._alive())

    def test_state_json_reads_the_worker_snapshot(self):
        self.state_path.write_text(
            json.dumps(
                {
                    "pose": {"x_mm": 12.5, "calibration_confirmed": True},
                    "error": None,
                    "updated_at": 99.0,
                }
            ),
            encoding="utf-8",
        )
        state = self.processor.state_json()
        self.assertEqual(state["pose"]["x_mm"], 12.5)
        self.assertTrue(state["pose"]["calibration_confirmed"])
        self.assertEqual(state["updated_at"], 99.0)


class SharedWorkerTests(unittest.TestCase):
    def test_write_state_is_atomic_and_readable(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            state_store.write_state(path, {"pose": {"x_mm": 1.0}, "error": None})
            self.assertEqual(json.loads(path.read_text())["pose"]["x_mm"], 1.0)
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_jpeg_frames_parses_multipart_body(self):
        jpeg = b"\xff\xd8\xff\xd9"
        part = (
            b"--frame\r\nContent-Type: image/jpeg\r\n"
            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
            + jpeg
            + b"\r\n"
        )
        with mock.patch.object(
            sources.urllib.request, "urlopen", return_value=io.BytesIO(part)
        ):
            frames = list(sources.jpeg_frames("http://hub/stream"))
        self.assertEqual(frames, [jpeg])


class ModeValidationTests(unittest.TestCase):
    def test_requires_one_detector_when_roi_is_enabled(self):
        class FailingParser:
            def error(self, message):
                raise ValueError(message)

        with self.assertRaises(ValueError):
            termux_web._validate_detection_modes(
                FailingParser(),
                SimpleNamespace(
                    roi_detection=True,
                    previous_with_roi=False,
                    geometric_detection=False,
                ),
            )


class DebugRouteTests(unittest.TestCase):
    def test_debug_snapshot_route_is_removed(self):
        client = termux_web.create_app(FakeProcessor()).test_client()
        self.assertEqual(client.get("/debug/snapshot.jpg").status_code, 404)



if __name__ == "__main__":
    unittest.main()
