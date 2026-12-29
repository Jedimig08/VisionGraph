import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import phone_record
import record_video

CAMERAS = [
    {
        "id": "2",
        "facing": "Back",
        "type": "UltraWide",
        "focalLength": 5.4,
        "isPhysical": True,
        "supportedResolutions": [
            {"width": 960, "height": 720},
            {"width": 4000, "height": 3000},
            {"width": 960, "height": 720},
        ],
    }
]


class FakeClock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now


class FakeSocket:
    def __init__(self, events, clock, default_step=1.0):
        self.events = list(events)
        self.clock = clock
        self.default_step = default_step
        self.closed = False
        self.recv_timeouts = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.closed = True
        return False

    def recv(self, timeout=None):
        self.recv_timeouts.append(timeout)
        if not self.events:
            self.clock.now += self.default_step
            raise TimeoutError
        delta, value = self.events.pop(0)
        self.clock.now += delta
        if isinstance(value, BaseException):
            raise value
        return value


class CaptureTests(unittest.TestCase):
    def capture(self, events, *, seconds=2.0, clock=None, default_step=1.0, **kwargs):
        clock = clock or FakeClock()
        calls = []
        socket = FakeSocket(events, clock, default_step=default_step)

        def connect(url, **connect_kwargs):
            calls.append((url, connect_kwargs))
            return socket

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        raw = Path(directory.name) / "capture.h264"
        kwargs.setdefault("signal_handlers", False)
        printer_lines = []
        stats = phone_record._capture_raw(
            "ws://127.0.0.1:8080/h264-ws/2",
            raw,
            seconds,
            connect=connect,
            clock=clock,
            printer=lambda *args, **kw: printer_lines.append(
                " ".join(str(arg) for arg in args)
            ),
            **kwargs,
        )
        return stats, raw, calls, printer_lines

    def test_capture_writes_annexb_and_times_only_vcl_frames(self):
        config = b"\x00\x00\x00\x01\x67\x42\x00\x1e"
        keyframe = b"\x00\x00\x00\x01\x65\x88\x84\x00"
        ignored = "not binary"
        delta = b"\x00\x00\x00\x01\x41\x9a\x00"
        stats, raw, calls, lines = self.capture(
            [
                (0.1, config),
                (0.2, keyframe),
                (0.5, ignored),
                (0.5, delta),
                (0.7, TimeoutError()),
            ],
            progress_interval=0.5,
        )
        self.assertEqual(raw.read_bytes(), config + keyframe + delta)
        self.assertEqual(stats.messages, 3)
        self.assertEqual(stats.bytes_written, len(config + keyframe + delta))
        self.assertEqual(stats.frame_times, [100.3, 101.3])
        self.assertEqual(stats.elapsed, 2.0)
        self.assertFalse(stats.interrupted)
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            calls[0][0], "ws://127.0.0.1:8080/h264-ws/2"
        )
        self.assertEqual(
            calls[0][1],
            {
                "max_size": phone_record.H264_MAX_MESSAGE_BYTES,
                "open_timeout": 10.0,
            },
        )
        self.assertTrue(lines)

    def test_capture_marks_interruption_and_keeps_received_bytes(self):
        frame = b"\x00\x00\x00\x01\x65\x88"
        stats, raw, _, lines = self.capture(
            [
                (0.1, frame),
                (0.2, KeyboardInterrupt()),
            ]
        )
        self.assertEqual(raw.read_bytes(), frame)
        self.assertTrue(stats.interrupted)
        self.assertEqual(stats.frame_times, [100.1])
        self.assertTrue(any("interrupted" in line for line in lines))

    def test_capture_times_out_without_initial_data(self):
        clock = FakeClock()
        socket = FakeSocket([], clock, default_step=25.0)

        def connect(url, **kwargs):
            return socket

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        with self.assertRaisesRegex(phone_record.PhoneRecordError, "timed out"):
            phone_record._capture_raw(
                "ws://127.0.0.1:8080/h264-ws/2",
                Path(directory.name) / "capture.h264",
                100.0,
                timeout=20.0,
                connect=connect,
                clock=clock,
                printer=lambda *args, **kwargs: None,
                signal_handlers=False,
            )

    def test_capture_reports_connection_errors(self):
        def connect(url, **kwargs):
            raise OSError("refused")

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(
                phone_record.PhoneRecordError, "could not open H.264"
            ):
                phone_record._capture_raw(
                    "ws://127.0.0.1:8080/h264-ws/2",
                    Path(tmp) / "capture.h264",
                    2.0,
                    connect=connect,
                    signal_handlers=False,
                )


class TimestampedRemuxTests(unittest.TestCase):
    def test_aligned_frame_seconds_maps_arrival_times(self):
        self.assertEqual(
            phone_record._aligned_frame_seconds(3, [10.0, 11.0, 13.0]),
            [0.0, 1.0, 3.0],
        )
        self.assertEqual(
            phone_record._aligned_frame_seconds(3, [10.0, 12.0]),
            [0.0, 1.0, 2.0],
        )
        self.assertEqual(
            phone_record._aligned_frame_seconds(2, [10.0, 11.0, 13.0]),
            [0.0, 3.0],
        )
        self.assertIsNone(phone_record._aligned_frame_seconds(3, []))

    def test_format_fps_and_parse_rate(self):
        self.assertEqual(phone_record._format_fps(1.8742), "1.874")
        self.assertEqual(phone_record._format_fps(30.0), "30")
        self.assertAlmostEqual(phone_record._parse_rate("15/2"), 7.5)
        self.assertIsNone(phone_record._parse_rate("0/0"))
        self.assertIsNone(phone_record._parse_rate(None))

    def test_remux_preserves_frame_arrival_timestamps_and_fps(self):
        import av
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "capture.h264"
            mp4 = Path(tmp) / "capture.mp4"
            output = av.open(str(raw), "w", format="h264")
            stream = output.add_stream("libx264", rate=30)
            codec_ctx = getattr(stream, "cctx", stream)
            codec_ctx.width = 64
            codec_ctx.height = 48
            codec_ctx.pix_fmt = "yuv420p"
            codec_ctx.options = {"preset": "ultrafast", "tune": "zerolatency"}
            for index in range(4):
                frame = av.VideoFrame(64, 48, "yuv420p")
                frame.planes[0].update(
                    np.full((48, 64), (index * 50) % 255, dtype=np.uint8)
                )
                frame.planes[1].update(np.full((24, 32), 128, dtype=np.uint8))
                frame.planes[2].update(np.full((24, 32), 128, dtype=np.uint8))
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
            output.close()

            arrivals = [100.0, 100.5, 102.0, 103.5]
            phone_record._remux_h264(
                raw, mp4, 1.0, frame_times=arrivals
            )

            source = av.open(str(mp4))
            packets = [
                packet
                for packet in source.demux(source.streams.video[0])
                if packet.buffer_size > 0
            ]
            pts = [
                packet.pts * float(packet.time_base)
                for packet in packets
            ]
            source.close()
            self.assertEqual(len(pts), 4)
            self.assertAlmostEqual(pts[0], 0.0, places=3)
            self.assertAlmostEqual(pts[1], 0.5, places=3)
            self.assertAlmostEqual(pts[2], 2.0, places=3)
            self.assertAlmostEqual(pts[3], 3.5, places=3)


class HelperTests(unittest.TestCase):
    def test_resolution_normalization_and_marker_area(self):
        self.assertEqual(
            phone_record.normalize_resolutions(
                [
                    {"width": 960, "height": 720},
                    {"width": 4000, "height": 3000},
                    {"width": 960, "height": 720},
                    "320x240",
                    {"width": 0, "height": 100},
                ]
            ),
            [(320, 240), (960, 720), (4000, 3000)],
        )
        self.assertEqual(phone_record.parse_marker_area("600x400"), (600.0, 400.0))
        with self.assertRaises(ValueError):
            phone_record.parse_marker_area("bad")

    def test_h264_url_builds_websocket_path_and_query(self):
        self.assertEqual(
            phone_record._h264_url(
                "http://192.168.1.67:8080/", "2", 4000, 3000, 30, 8_000_000
            ),
            "ws://192.168.1.67:8080/h264-ws/2"
            "?res=4000x3000&fps=30&bitrate=8000000",
        )
        self.assertEqual(
            phone_record._h264_url(
                "https://hub.example/base/", "cam 1", 960, 720, 15, 2_000_000
            ),
            "wss://hub.example/base/h264-ws/cam%201"
            "?res=960x720&fps=15&bitrate=2000000",
        )

    def test_camera_selection_and_requested_resolution(self):
        camera = phone_record._select_camera(CAMERAS, "2")
        self.assertEqual(camera["id"], "2")
        with self.assertRaisesRegex(phone_record.PhoneRecordError, "not available"):
            phone_record._select_camera(CAMERAS, "9")
        supported = phone_record.normalize_resolutions(
            camera["supportedResolutions"]
        )
        self.assertEqual(
            phone_record._requested_resolution(None, supported),
            (4000, 3000),
        )
        self.assertEqual(
            phone_record._requested_resolution("960x720", supported),
            (960, 720),
        )
        with self.assertRaisesRegex(phone_record.PhoneRecordError, "not advertised"):
            phone_record._requested_resolution("640x480", supported)

    def test_playback_fps_uses_frame_arrival_times(self):
        self.assertAlmostEqual(
            phone_record._playback_fps([10.0, 11.0, 12.0], 3, 3.0, 30), 1.0
        )
        self.assertEqual(phone_record._playback_fps([10.0], 1, 5.0, 30), 30.0)
        self.assertEqual(phone_record._playback_fps([], 2, 4.0, 30), 0.5)


class RecordTests(unittest.TestCase):
    def parse(self, tmp, *extra):
        argv = [
            "--camera-id",
            "2",
            "--seconds",
            "3",
            "--fps",
            "15",
            "--bitrate",
            "8000000",
            "--marker-area",
            "600x400",
            "--work-dir",
            tmp,
            *extra,
        ]
        return phone_record.build_parser().parse_args(argv)

    def test_record_remuxes_sidecar_and_emits_result(self):
        import datetime

        with tempfile.TemporaryDirectory() as tmp:
            args = self.parse(tmp)
            stats = phone_record.CaptureStats(
                messages=3,
                bytes_written=100,
                frame_times=[10.0, 11.0, 12.0],
                elapsed=3.0,
                interrupted=False,
            )
            seen = {}

            def fake_capture(url, raw_path, seconds, **kwargs):
                seen["url"] = url
                seen["seconds"] = seconds
                Path(raw_path).write_bytes(b"raw-h264")
                return stats

            def fake_remux(raw_path, mp4_path, fps, frame_times=None):
                seen["remux_fps"] = fps
                seen["frame_times"] = frame_times
                seen["raw_exists"] = Path(raw_path).exists()
                Path(mp4_path).write_bytes(b"fake-mp4")

            def fake_probe(path):
                seen["probe_path"] = Path(path)
                return {
                    "width": 960,
                    "height": 720,
                    "frames": 3,
                    "codec": "h264",
                    "fps": 1.0,
                }

            with (
                mock.patch.object(
                    phone_record, "_fetch_cameras", return_value=CAMERAS
                ),
                mock.patch.object(
                    phone_record, "_capture_raw", side_effect=fake_capture
                ),
                mock.patch.object(
                    phone_record, "_remux_h264", side_effect=fake_remux
                ),
                mock.patch.object(
                    phone_record, "_probe_video", side_effect=fake_probe
                ),
            ):
                output = io.StringIO()
                with redirect_stdout(output):
                    code = phone_record.record(args)
            self.assertEqual(code, 0)
            self.assertEqual(
                seen["url"],
                "ws://127.0.0.1:8080/h264-ws/2"
                "?res=4000x3000&fps=15&bitrate=8000000&grayscale=true",
            )
            self.assertEqual(seen["seconds"], 3.0)
            self.assertEqual(seen["remux_fps"], 1.0)
            self.assertEqual(seen["frame_times"], [10.0, 11.0, 12.0])
            self.assertTrue(seen["raw_exists"])
            videos = list(Path(tmp).glob("*.mp4"))
            self.assertEqual(len(videos), 1)
            video = videos[0]
            self.assertIn("camera2_960x720_1fps_", video.name)
            self.assertFalse((Path(tmp) / "capture.h264").exists())
            sidecar = video.with_suffix(".json")
            self.assertTrue(sidecar.is_file())
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(metadata["camera_id"], "2")
            self.assertEqual(metadata["requested_resolution"], "4000x3000")
            self.assertEqual(metadata["recorded_resolution"], "960x720")
            self.assertEqual(metadata["frames"], 3)
            self.assertEqual(metadata["target_frames"], 45)
            self.assertEqual(metadata["seconds"], 3.0)
            self.assertEqual(metadata["fps"], 1.0)
            self.assertEqual(metadata["encoded_fps"], 1.0)
            self.assertEqual(metadata["delivery_fps"], 1.0)
            self.assertEqual(metadata["frame_times"], [0.0, 1.0, 2.0])
            self.assertEqual(metadata["source"], "h264")
            self.assertEqual(metadata["bitrate"], 8_000_000)
            self.assertEqual(metadata["codec"], "h264")
            self.assertEqual(metadata["recorded_on"], "termux")
            self.assertEqual(
                metadata["supported_resolutions"], ["960x720", "4000x3000"]
            )
            result_lines = [
                line
                for line in output.getvalue().splitlines()
                if line.startswith(phone_record.PHONE_RESULT_PREFIX)
            ]
            self.assertEqual(len(result_lines), 1)
            result = json.loads(
                result_lines[0][len(phone_record.PHONE_RESULT_PREFIX) :]
            )
            self.assertEqual(result["video_path"], str(video.resolve()))
            self.assertEqual(result["sidecar_path"], str(sidecar.resolve()))
            self.assertEqual(result["work_dir"], str(Path(tmp).resolve()))
            self.assertEqual(result["exit_code"], 0)

    def test_record_rejects_empty_stream_and_interrupted_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.parse(tmp)
            with mock.patch.object(
                phone_record, "_fetch_cameras", return_value=CAMERAS
            ), mock.patch.object(
                phone_record,
                "_capture_raw",
                return_value=phone_record.CaptureStats(),
            ):
                with self.assertRaisesRegex(
                    phone_record.PhoneRecordError, "no H.264 data"
                ):
                    phone_record.record(args)

        with tempfile.TemporaryDirectory() as tmp:
            args = self.parse(tmp)
            stats = phone_record.CaptureStats(
                messages=2,
                bytes_written=20,
                frame_times=[10.0, 11.0],
                elapsed=2.0,
                interrupted=True,
            )

            def fake_capture(url, raw_path, seconds, **kwargs):
                Path(raw_path).write_bytes(b"raw")
                return stats

            def fake_remux(raw_path, mp4_path, fps, frame_times=None):
                Path(mp4_path).write_bytes(b"mp4")

            with (
                mock.patch.object(
                    phone_record, "_fetch_cameras", return_value=CAMERAS
                ),
                mock.patch.object(
                    phone_record, "_capture_raw", side_effect=fake_capture
                ),
                mock.patch.object(
                    phone_record, "_remux_h264", side_effect=fake_remux
                ),
                mock.patch.object(
                    phone_record,
                    "_probe_video",
                    return_value={
                        "width": 960,
                        "height": 720,
                        "frames": 2,
                        "codec": "h264",
                    },
                ),
            ):
                with redirect_stdout(io.StringIO()):
                    code = phone_record.record(args)
            self.assertEqual(code, 130)
            sidecar = next(Path(tmp).glob("*.json"))
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertTrue(metadata["interrupted"])


class FakeProcess:
    def __init__(self, lines, returncode=0):
        self.stdout = io.StringIO("".join(lines))
        self.returncode = returncode
        self.waited = False

    def wait(self):
        self.waited = True
        return self.returncode


class PhoneOrchestrationTests(unittest.TestCase):
    def parse(self, tmp, *extra):
        argv = [
            "--camera-id",
            "2",
            "--seconds",
            "3",
            "--fps",
            "15",
            "--marker-area",
            "600x400",
            "--video-dir",
            tmp,
            "--phone",
            "visiongraph-phone",
            "--phone-port",
            "8022",
            *extra,
        ]
        return record_video.build_parser().parse_args(argv)

    def result_payload(self):
        metadata = {
            "frames": 30,
            "seconds": 30.0,
            "fps": 1.0,
            "delivery_fps": 1.0,
            "encoded_fps": 1.0,
        }
        return {
            "video_path": "/tmp/phone-work/camera2_4000x3000_30fps_now.mp4",
            "sidecar_path": "/tmp/phone-work/camera2_4000x3000_30fps_now.json",
            "work_dir": "/tmp/phone-work",
            "exit_code": 0,
            "metadata": metadata,
        }

    def test_phone_mode_pauses_records_copies_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.parse(tmp)
            result = self.result_payload()
            lines = [
                "Phone recording camera 2...\n",
                phone_record.PHONE_RESULT_PREFIX + json.dumps(result) + "\n",
            ]
            popen_calls = []
            runner_calls = []

            def fake_popen(command, **kwargs):
                popen_calls.append((command, kwargs))
                return FakeProcess(lines, returncode=0)

            def fake_runner(command, **kwargs):
                runner_calls.append((command, kwargs))
                if command[0] == "scp":
                    Path(command[-1]).write_text("copied", encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            printed = []

            def printer(message="", *args, **kwargs):
                printed.append(
                    message + kwargs.get("end", "\n")
                )

            code = phone_record.record_on_phone(
                args,
                tmp,
                popen=fake_popen,
                runner=fake_runner,
                printer=printer,
            )
            self.assertEqual(code, 0)
            ssh_command, ssh_kwargs = popen_calls[0]
            self.assertEqual(ssh_command[:4], ["ssh", "-p", "8022", "visiongraph-phone"])
            remote = ssh_command[4]
            self.assertIn("cd $HOME/VisionGraph", remote)
            self.assertIn("visiongraph-service stop", remote)
            self.assertIn("visiongraph-service start", remote)
            self.assertIn("trap cleanup EXIT", remote)
            self.assertIn("python3 phone_record.py", remote)
            self.assertIn("--camera-id 2", remote)
            self.assertIn("--seconds 3", remote)
            self.assertIn("--fps 15", remote)
            self.assertIn("--marker-area 600x400", remote)
            self.assertNotIn("--hub-url", remote)
            self.assertEqual(ssh_kwargs["stderr"], record_video.phone_record.subprocess.STDOUT)
            self.assertEqual(len(runner_calls), 3)
            scp_commands = [call[0] for call in runner_calls if call[0][0] == "scp"]
            self.assertEqual(len(scp_commands), 2)
            for command in scp_commands:
                self.assertEqual(command[:3], ["scp", "-P", "8022"])
                self.assertTrue(command[3].startswith("visiongraph-phone:/tmp/phone-work/"))
            local_video = Path(tmp) / "camera2_4000x3000_30fps_now.mp4"
            local_sidecar = local_video.with_suffix(".json")
            self.assertTrue(local_video.is_file())
            self.assertTrue(local_sidecar.is_file())
            cleanup = runner_calls[-1][0]
            self.assertEqual(
                cleanup,
                ["ssh", "-p", "8022", "visiongraph-phone", "rm -rf -- /tmp/phone-work"],
            )
            self.assertTrue(
                any("Saved 30 frames (30.00s realtime video" in line for line in printed)
            )
            self.assertTrue(
                any(str(local_video) in line for line in printed)
            )
            self.assertTrue(
                any("Metadata: " + str(local_sidecar) in line for line in printed)
            )

    def test_phone_mode_renames_on_local_collision_and_can_keep_phone_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "camera2_4000x3000_30fps_now.mp4"
            existing.write_bytes(b"old")
            args = self.parse(tmp, "--keep-phone-files")
            lines = [
                phone_record.PHONE_RESULT_PREFIX
                + json.dumps(self.result_payload())
                + "\n"
            ]
            runner_calls = []
            printed = []

            def fake_runner(command, **kwargs):
                runner_calls.append(command)
                if command[0] == "scp":
                    Path(command[-1]).write_text("copied", encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            code = phone_record.record_on_phone(
                args,
                tmp,
                popen=lambda command, **kwargs: FakeProcess(lines),
                runner=fake_runner,
                printer=lambda message="", *a, **k: printed.append(message),
            )
            self.assertEqual(code, 0)
            copied = Path(tmp) / "camera2_4000x3000_30fps_now-1.mp4"
            self.assertTrue(copied.is_file())
            self.assertTrue(copied.with_suffix(".json").is_file())
            self.assertEqual(existing.read_bytes(), b"old")
            self.assertTrue(all(command[0] == "scp" for command in runner_calls))
            self.assertTrue(
                any("Phone recording files kept at /tmp/phone-work" in line for line in printed)
            )

    def test_phone_mode_fails_without_result_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.parse(tmp)
            lines = ["Phone recording failed: camera missing\n"]
            with self.assertRaisesRegex(
                phone_record.PhoneRecordError, "ssh exit code 2"
            ):
                phone_record.record_on_phone(
                    args,
                    tmp,
                    popen=lambda command, **kwargs: FakeProcess(
                        lines, returncode=2
                    ),
                    runner=lambda *a, **k: SimpleNamespace(
                        returncode=0, stdout="", stderr=""
                    ),
                    printer=lambda *a, **k: None,
                )

    def test_phone_mode_forwards_optional_resolution_and_hub_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.parse(
                tmp, "--res", "960x720", "--hub-url", "http://192.168.1.67:8080"
            )
            remote = phone_record.build_remote_capture_command(args)
            self.assertIn("--res 960x720", remote)
            self.assertIn("--hub-url http://192.168.1.67:8080", remote)


class RecordVideoPhoneModeTests(unittest.TestCase):
    def test_phone_flag_dispatches_without_local_hub_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = record_video.build_parser().parse_args(
                [
                    "--camera-id",
                    "2",
                    "--seconds",
                    "2",
                    "--fps",
                    "10",
                    "--marker-area",
                    "600x400",
                    "--video-dir",
                    tmp,
                    "--phone",
                ]
            )
            record_video._validate_numbers(record_video.build_parser(), args)
            with mock.patch.object(
                record_video.phone_record,
                "record_on_phone",
                return_value=0,
            ) as record_on_phone, mock.patch.object(
                record_video.camera_select, "get_cameras"
            ) as get_cameras:
                code = record_video.record(args)
            self.assertEqual(code, 0)
            get_cameras.assert_not_called()
            call = record_on_phone.call_args
            self.assertIs(call.args[0], args)
            self.assertEqual(call.args[1], Path(tmp))
            self.assertEqual(args.phone, "visiongraph-phone")

    def test_phone_mode_rejects_mjpeg_and_explicit_codec(self):
        parser = record_video.build_parser()
        with self.assertRaises(SystemExit):
            args = parser.parse_args(
                [
                    "--camera-id",
                    "2",
                    "--marker-area",
                    "600x400",
                    "--source",
                    "mjpeg",
                    "--phone",
                ]
            )
            record_video._validate_numbers(parser, args)
        with self.assertRaises(SystemExit):
            args = parser.parse_args(
                [
                    "--camera-id",
                    "2",
                    "--marker-area",
                    "600x400",
                    "--codec",
                    "mjpg",
                    "--phone",
                ]
            )
            record_video._validate_numbers(parser, args)


if __name__ == "__main__":
    unittest.main()
