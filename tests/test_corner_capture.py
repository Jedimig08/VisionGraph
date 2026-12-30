import json
import tempfile
import unittest
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import corner_capture
import corner_session

RAW_640 = bytes([114]) * (640 * 480)  # lit scene, brightness 114
NAL = b"\x00\x00\x00\x01\x65" + bytes(100)  # VCL NAL, type 5 (IDR)
SPS = b"\x00\x00\x00\x01\x67" + bytes(20)   # NAL type 7
PPS = b"\x00\x00\x00\x01\x68" + bytes(10)   # NAL type 8
NON_IDR = b"\x00\x00\x00\x01\x41" + bytes(50)  # NAL type 1


class FakeClock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now


class FakeSocket:
    def __init__(self, events, clock, default_step=0.5):
        self.events = list(events)
        self.clock = clock
        self.default_step = default_step
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        return False

    def recv(self, timeout=None):
        if not self.events:
            self.clock.now += self.default_step
            raise TimeoutError
        delta, value = self.events.pop(0)
        self.clock.now += delta
        if isinstance(value, BaseException):
            raise value
        return value


class FakeConnect:
    """Hands out queued sockets; each entry is a socket or an exception."""

    def __init__(self, queue):
        self.queue = list(queue)
        self.urls = []

    def __call__(self, url, max_size=None, open_timeout=None):
        self.urls.append(url)
        if not self.queue:
            raise AssertionError(f"unexpected connect to {url}")
        item = self.queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def raw_events(clock, kept_frames, frame=RAW_640, step=0.02):
    # One warmup frame, then kept frames starting at warmup end (t=101).
    events = [(0.5, frame), (0.5, frame)]
    events += [(step, frame)] * (kept_frames - 1)
    return FakeSocket(events, clock)


def h264_events(clock, kept_messages=60, step=0.02):
    # SPS/PPS arrive at connect, inside warmup; kept recording starts
    # at the first IDR at warmup end (t=101).
    events = [(0.5, SPS + PPS), (0.5, NAL)]
    events += [(step, NAL)] * (kept_messages - 1)
    return FakeSocket(events, clock)


def make_args(directory, **overrides):
    args = SimpleNamespace(
        hub_url="http://127.0.0.1:8080", camera_id="2",
        device_name="galaxy", video_dir=str(Path(directory) / "videos"),
        fps=30, warmup_seconds=1.0, seconds=1.0, cooldown_seconds=0.0,
        group_cooldown_seconds=0.0, resolutions="640x480", bitrates="8",
        marker_area=None, session_dir=None, idle_timeout=10.0,
        no_marker_check=True,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def fake_remux(part, provisional, fps, frame_times):
    Path(provisional).write_bytes(b"fake-mp4")


def fake_probe(path):
    return {"width": 640, "height": 480, "frames": 60,
            "codec": "h264", "fps": 30.0}


class CaptureSessionTests(unittest.TestCase):
    def run_quality(self, directory, connect, clock, remux=fake_remux,
                    **arg_overrides):
        args = make_args(directory, **arg_overrides)
        return corner_capture.run_session(
            args, "quality", connect=connect, clock=clock,
            sleep=lambda seconds: None, printer=lambda *a: None,
            remux=remux, probe=fake_probe, run_preflight=False, spread=lambda path: 0.0,
        )

    def test_quality_group_end_to_end(self):
        clock = FakeClock()
        connect = FakeConnect([
            raw_events(clock, 55),       # raw reference (>= 50 frames)
            h264_events(clock),          # colour 8 Mbps
            h264_events(clock),          # gray 8 Mbps
            raw_events(clock, 31),       # drift repeat (30 frames, stops)
        ])
        with tempfile.TemporaryDirectory() as directory:
            summary = self.run_quality(directory, connect, clock)
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["completed"], 4)
            session_dir = Path(summary["session_dir"])
            names = sorted(p.name for p in session_dir.iterdir())
            self.assertEqual(len([n for n in names if n.endswith(".gray")]), 2)
            self.assertEqual(len([n for n in names if n.endswith(".mp4")]), 2)
            self.assertFalse([n for n in names if n.endswith(".part")])
            sidecars = [json.loads(p.read_text())
                        for p in session_dir.glob("*.json")
                        if p.name != "session.json"]
            self.assertEqual(len(sidecars), 4)
            for sidecar in sidecars:
                self.assertEqual(corner_session.validate_sidecar(sidecar), [])
            raw = next(s for s in sidecars if s["role"] == "reference")
            self.assertGreaterEqual(raw["frames"], 50)
            self.assertEqual(
                (session_dir / raw["data_file"]).stat().st_size,
                raw["frames"] * 640 * 480,
            )
            self.assertEqual(raw["frame_bytes"], 640 * 480)
            gray = next(s for s in sidecars if s["transport"] == "h264-gray")
            self.assertTrue(gray["grayscale"])
            self.assertIn("grayscale=true", connect.urls[2])
            self.assertIn("/gray-ws/2", connect.urls[0])
            session = corner_session.load_session(session_dir)
            self.assertEqual(session["status"], "complete")

    def test_raw_length_validation_retries_once(self):
        clock = FakeClock()
        bad = FakeSocket([(0.5, b"short")], clock)
        connect = FakeConnect([
            bad, raw_events(clock, 55), h264_events(clock),
            h264_events(clock), raw_events(clock, 31),
        ])
        with tempfile.TemporaryDirectory() as directory:
            summary = self.run_quality(directory, connect, clock)
            self.assertEqual(summary["status"], "complete")
            session = corner_session.load_session(summary["session_dir"])
            first = session["cells"][0]
            self.assertEqual(first["attempts"], 2)
            self.assertEqual(len(first["failures"]), 1)
            self.assertIn("expected", first["failures"][0]["error"])

    def test_two_consecutive_failures_stop_session(self):
        clock = FakeClock()
        connect = FakeConnect([
            FakeSocket([(0.5, b"short")], clock),
            FakeSocket([(0.5, b"short")], clock),
            ConnectionError("refused"),
            ConnectionError("refused"),
        ])
        with tempfile.TemporaryDirectory() as directory:
            summary = self.run_quality(directory, connect, clock)
            self.assertEqual(summary["status"], "stopped")
            self.assertEqual(summary["failed"], 2)
            session = corner_session.load_session(summary["session_dir"])
            statuses = [c["status"] for c in session["cells"]]
            self.assertEqual(statuses, ["failed", "failed",
                                        "pending", "pending"])

    def test_resume_skips_completed_cells(self):
        clock = FakeClock()
        connect = FakeConnect([
            raw_events(clock, 55), h264_events(clock),
            h264_events(clock), raw_events(clock, 31),
        ])
        with tempfile.TemporaryDirectory() as directory:
            summary = self.run_quality(directory, connect, clock)
            args = make_args(directory, session_dir=summary["session_dir"])
            again = corner_capture.run_session(
                args, "quality", connect=FakeConnect([]), clock=clock,
                sleep=lambda s: None, printer=lambda *a: None,
                remux=fake_remux, probe=fake_probe, run_preflight=False, spread=lambda path: 0.0,
            )
            self.assertEqual(again["status"], "complete")
            self.assertEqual(again["completed"], 0)
            self.assertEqual(again["skipped"], 4)

    def test_interrupt_pauses_after_current_cell(self):
        clock = FakeClock()
        events = [(0.5, RAW_640), (0.5, RAW_640), (0.02, RAW_640),
                  (0.02, KeyboardInterrupt())]
        connect = FakeConnect([FakeSocket(events, clock)])
        with tempfile.TemporaryDirectory() as directory:
            summary = self.run_quality(directory, connect, clock)
            self.assertEqual(summary["status"], "paused")
            self.assertEqual(summary["completed"], 1)
            session = corner_session.load_session(summary["session_dir"])
            self.assertEqual(session["cells"][0]["status"], "complete")
            self.assertEqual(session["cells"][1]["status"], "pending")


    def test_smoke_test_session(self):
        clock = FakeClock()
        raw_4k = bytes([114]) * (4000 * 3000)
        connect = FakeConnect([
            raw_events(clock, 55), h264_events(clock), h264_events(clock),
            raw_events(clock, 11, frame=raw_4k),
        ])
        with tempfile.TemporaryDirectory() as directory:
            args = make_args(directory, resolutions=None, bitrates=None)
            summary = corner_capture.run_session(
                args, "smoke-test", connect=connect, clock=clock,
                sleep=lambda s: None, printer=lambda *a: None,
                remux=fake_remux, probe=fake_probe, run_preflight=False, spread=lambda path: 0.0,
            )
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["completed"], 4)
            self.assertIn("smoke-test", summary["session_id"])


class H264WarmupGateTests(unittest.TestCase):
    def test_recording_starts_at_first_idr_with_cached_sps_pps(self):
        clock = FakeClock()
        # Colour cell: SPS/PPS + non-IDR in warmup, one non-IDR in the
        # kept window before the first IDR, then IDR + 9 slices.
        colour = FakeSocket(
            [(0.5, SPS + PPS), (0.4, NON_IDR), (0.2, NON_IDR),
             (0.02, NAL)] + [(0.05, NON_IDR)] * 9,
            clock,
        )
        connect = FakeConnect([
            raw_events(clock, 55), colour, h264_events(clock),
            raw_events(clock, 31),
        ])
        remux_calls = []

        def recording_remux(part, provisional, fps, frame_times):
            remux_calls.append((
                Path(part).name, Path(provisional).name,
                Path(part).read_bytes(), list(frame_times),
            ))
            Path(provisional).write_bytes(b"fake-mp4")

        with tempfile.TemporaryDirectory() as directory:
            args = make_args(directory)
            summary = corner_capture.run_session(
                args, "quality", connect=connect, clock=clock,
                sleep=lambda s: None, printer=lambda *a: None,
                remux=recording_remux, probe=fake_probe, spread=lambda path: 0.0,
                run_preflight=False,
            )
            self.assertEqual(summary["status"], "complete")
            part_name, provisional_name, written, frame_times = remux_calls[0]
            # Temp input ends in .h264 for PyAV format detection.
            self.assertTrue(part_name.endswith(".part.h264"), part_name)
            self.assertTrue(provisional_name.endswith(".mp4"),
                            provisional_name)
            # Written stream starts SPS, PPS, IDR exactly once.
            self.assertTrue(written.startswith(SPS + PPS + NAL))
            self.assertEqual(written.count(SPS), 1)
            self.assertEqual(written.count(PPS), 1)
            # Frame times count only from the IDR: 1 IDR + 9 slices.
            self.assertEqual(len(frame_times), 10)
            sidecars = [json.loads(p.read_text())
                        for p in Path(summary["session_dir"]).glob("*.json")
                        if p.name != "session.json"]
            colour_sidecar = next(
                s for s in sidecars if s["transport"] == "h264-colour")
            # 2 warmup + 1 pre-IDR kept-window message discarded.
            self.assertEqual(colour_sidecar["discarded_messages"], 3)
            self.assertEqual(colour_sidecar["message_count"], 10)
            self.assertEqual(colour_sidecar["byte_count"], len(written))
            self.assertEqual(colour_sidecar["frames"], 10)

    def test_missing_sps_pps_at_first_idr_fails_clearly(self):
        recorder = corner_capture._H264Recorder()
        recorder(NON_IDR, False)
        with self.assertRaises(corner_capture.CaptureError) as caught:
            recorder(NAL, True)
        self.assertIn("without SPS", str(caught.exception))
        recorder = corner_capture._H264Recorder()
        recorder(SPS, False)
        with self.assertRaises(corner_capture.CaptureError) as caught:
            recorder(NAL, True)
        self.assertIn("without PPS", str(caught.exception))

    def test_in_band_sps_pps_with_idr_not_duplicated(self):
        recorder = corner_capture._H264Recorder()
        recorder(SPS + PPS, False)  # warmup, cached
        kept, payload = recorder(SPS + PPS + NAL, True)
        self.assertTrue(kept)
        self.assertEqual(payload, SPS + PPS + NAL)
        # Later in-band repeats pass through untouched.
        kept, payload = recorder(SPS + PPS + NAL, True)
        self.assertEqual(payload, SPS + PPS + NAL)

    def test_multi_nal_warmup_message_caches_sps_pps(self):
        recorder = corner_capture._H264Recorder()
        kept, _payload = recorder(SPS + PPS + NAL, False)
        self.assertFalse(kept)
        kept, _payload = recorder(NON_IDR, True)
        self.assertFalse(kept)  # pre-IDR in kept window: discarded
        kept, payload = recorder(NAL, True)
        self.assertTrue(kept)
        self.assertEqual(payload, SPS + PPS + NAL)


class SustainedTests(unittest.TestCase):
    def test_sustained_stats_only(self):
        clock = FakeClock()
        sockets = []
        for frame in (RAW_640, NAL, NAL):
            events = [(0.5, frame), (0.5, frame)] + [(0.1, frame)] * 30
            sockets.append(FakeSocket(events, clock))
        connect = FakeConnect(sockets)
        with tempfile.TemporaryDirectory() as directory:
            args = make_args(directory, seconds=2.0, marker_area="600x400")
            summary = corner_capture.run_session(
                args, "sustained", connect=connect, clock=clock,
                sleep=lambda s: None, printer=lambda *a: None,
                step=lambda frame, cell: 1.5,
                decoder=lambda data: [data],
                run_preflight=False,
            )
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["completed"], 3)
            session_dir = Path(summary["session_dir"])
            stats_files = list((session_dir / "sustained").glob("*.json"))
            self.assertEqual(len(stats_files), 3)
            self.assertFalse(list(session_dir.rglob("*.mp4")))
            self.assertFalse(list(session_dir.rglob("*.gray")))
            stats = json.loads(stats_files[0].read_text())
            self.assertEqual(stats["file_format"], "json-stats")
            self.assertGreater(stats["arrived_frames"], 0)
            self.assertEqual(len(stats["step_ms"]),
                             stats["processed_frames"])
            self.assertIn("fps_split", stats)
            self.assertIn("thermal_start", stats)
            self.assertEqual(stats["connection_attempts"], 1)
            self.assertEqual(stats["step_frame_format"], "injected-step")
            self.assertIsNone(stats["pipeline_status"])


class ConnectionRetryTests(unittest.TestCase):
    def collect_raw(self, connect, clock, sleeps):
        kept = []
        return corner_capture.collect(
            # fps-1: CommandHub stale-state workaround, see cell_url.
            "ws://127.0.0.1:8080/gray-ws/2?res=640x480&fps=29",
            connect=connect, clock=clock, warmup_seconds=1.0,
            seconds=1.0, is_frame=lambda data: True,
            on_message=lambda data, is_kept: kept.append(data) if is_kept else None,
            min_frames=50, max_seconds=20.0, sleep=sleeps.append,
        ), kept

    def test_retry_after_close_before_frames(self):
        clock = FakeClock()
        sleeps = []
        connect = FakeConnect([
            FakeSocket([(0.1, ConnectionError("closed"))], clock),
            raw_events(clock, 55),
        ])
        stats, kept = self.collect_raw(connect, clock, sleeps)
        self.assertEqual(stats.connection_attempts, 2)
        self.assertEqual(sleeps, [2.0])
        self.assertGreaterEqual(len(stats.frame_times), 50)
        self.assertEqual(len(kept), len(stats.frame_times))

    def test_partial_recording_failure_not_restarted(self):
        clock = FakeClock()
        sleeps = []
        events = [(0.5, RAW_640), (0.5, RAW_640),
                  (0.02, ConnectionError("closed mid-recording"))]
        connect = FakeConnect([FakeSocket(events, clock)])
        with self.assertRaises(corner_capture.CaptureError):
            self.collect_raw(connect, clock, sleeps)
        self.assertEqual(len(connect.urls), 1)
        self.assertEqual(sleeps, [])


class MarkerCheckTests(unittest.TestCase):
    def run_with_checker(self, directory, checker, printed):
        clock = FakeClock()
        connect = FakeConnect([
            raw_events(clock, 2),  # marker-check grab
            raw_events(clock, 55), h264_events(clock),
            h264_events(clock), raw_events(clock, 31),
        ])
        args = make_args(directory, no_marker_check=False)
        return corner_capture.run_session(
            args, "quality", connect=connect, clock=clock,
            sleep=lambda s: None, printer=printed.append,
            remux=fake_remux, probe=fake_probe, run_preflight=False, spread=lambda path: 0.0,
            marker_checker=checker,
        )

    def test_aruco_ids_at_least_three_passes(self):
        printed = []
        with tempfile.TemporaryDirectory() as directory:
            summary = self.run_with_checker(
                directory, lambda frame, cell: [0, 1, 3], printed)
            self.assertEqual(summary["status"], "complete")
            self.assertTrue(any("ArUco ids [0, 1, 3]" in line
                                for line in printed))

    def test_too_few_aruco_ids_aborts_group(self):
        printed = []
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(corner_capture.CaptureError) as caught:
                self.run_with_checker(
                    directory, lambda frame, cell: [0, 1], printed)
            self.assertIn("at least 3 of 0-4", str(caught.exception))


class SustainedMarkerAreaTests(unittest.TestCase):
    def test_sustained_requires_marker_area(self):
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as directory:
            args = make_args(directory, seconds=2.0, marker_area=None)
            with self.assertRaises(corner_capture.CaptureError) as caught:
                corner_capture.run_session(
                    args, "sustained", connect=FakeConnect([]), clock=clock,
                    sleep=lambda s: None, printer=lambda *a: None,
                    step=lambda frame, cell: 1.5,
                    decoder=lambda data: [data], run_preflight=False,
                )
            self.assertIn("--marker-area", str(caught.exception))
            self.assertFalse((Path(directory) / "videos").exists())

    def test_sustained_connect_retry_recorded(self):
        clock = FakeClock()
        sleeps = []
        sockets = [FakeSocket([(0.1, ConnectionError("closed"))], clock)]
        for frame in (RAW_640, NAL, NAL):
            events = [(0.5, frame), (0.5, frame)] + [(0.1, frame)] * 30
            sockets.append(FakeSocket(events, clock))
        with tempfile.TemporaryDirectory() as directory:
            args = make_args(directory, seconds=2.0,
                             marker_area="600x400")
            summary = corner_capture.run_session(
                args, "sustained", connect=FakeConnect(sockets), clock=clock,
                sleep=sleeps.append, printer=lambda *a: None,
                step=lambda frame, cell: 1.5,
                decoder=lambda data: [data], run_preflight=False,
            )
            self.assertEqual(summary["status"], "complete")
            stats_files = sorted(
                (Path(summary["session_dir"]) / "sustained").glob("*.json"))
            first = json.loads(stats_files[0].read_text())
            self.assertEqual(first["connection_attempts"], 2)
            self.assertEqual(sleeps, [2.0])


class PreflightTests(unittest.TestCase):
    def args(self, directory):
        return make_args(directory)

    def fetch(self, cameras):
        def fetch_json(url):
            if url.endswith("/api/cameras"):
                return cameras
            raise ConnectionError("no capabilities")
        return fetch_json

    def test_preflight_ok(self):
        cameras = [{
            "id": "2", "facing": "Back", "type": "UltraWide",
            "supportedResolutions": [{"width": 640, "height": 480}],
        }]
        usage = namedtuple("usage", "total used free")(0, 0, 10**12)
        with tempfile.TemporaryDirectory() as directory:
            info = corner_capture.preflight(
                self.args(directory),
                corner_session.quality_cells(
                    resolutions=((640, 480),), bitrates_mbps=(8,)),
                fetch_json=self.fetch(cameras),
                disk_usage=lambda path: usage,
            )
            self.assertEqual(info["supported_resolutions"], ["640x480"])

    def test_preflight_missing_camera_and_disk(self):
        usage = namedtuple("usage", "total used free")(0, 0, 10**12)
        cells = corner_session.smoke_test_cells()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(corner_capture.CaptureError):
                corner_capture.preflight(
                    self.args(directory), cells,
                    fetch_json=self.fetch([{"id": "0"}]),
                    disk_usage=lambda path: usage,
                )
            cameras = [{
                "id": "2",
                "supportedResolutions": [
                    {"width": w, "height": h}
                    for w, h in corner_session.RESOLUTIONS
                ],
            }]
            tiny = namedtuple("usage", "total used free")(0, 0, 1)
            with self.assertRaises(corner_capture.CaptureError):
                corner_capture.preflight(
                    self.args(directory), cells,
                    fetch_json=self.fetch(cameras),
                    disk_usage=lambda path: tiny,
                )


class CliTests(unittest.TestCase):
    def test_parser_defaults(self):
        parser = corner_capture.build_parser()
        args = parser.parse_args(["quality"])
        self.assertEqual(args.hub_url, "http://127.0.0.1:8080")
        self.assertIsNone(args.camera_id)
        self.assertEqual(args.device_name, "galaxy")
        self.assertEqual(args.fps, 30)
        self.assertIsNone(args.seconds)
        self.assertIsNone(args.marker_area)
        args = parser.parse_args(["smoke-test", "--no-marker-check"])
        self.assertTrue(args.no_marker_check)

    def test_cell_urls(self):
        raw = corner_session.smoke_test_cells()[0]
        self.assertEqual(
            corner_capture.cell_url("http://127.0.0.1:8080", "2", raw, 30),
            # fps-1: CommandHub stale-state workaround, see cell_url.
            "ws://127.0.0.1:8080/gray-ws/2?res=640x480&fps=29",
        )
        gray = corner_session.smoke_test_cells()[2]
        self.assertIn("grayscale=true",
                      corner_capture.cell_url("http://127.0.0.1:8080",
                                              "2", gray, 30))


class SceneSanityTests(unittest.TestCase):
    def test_frame_brightness(self):
        self.assertEqual(corner_capture.frame_brightness(bytes([0, 0])), 0.0)
        self.assertEqual(
            corner_capture.frame_brightness(bytes([100, 120])), 110.0)
        self.assertEqual(corner_capture.frame_brightness(b""), 0.0)

    def test_channel_spread(self):
        import numpy as np

        gray = np.full((4, 4, 3), 100, np.uint8)
        self.assertEqual(corner_capture.channel_spread(gray), 0.0)
        colour = gray.copy()
        colour[:, :, 0] = 160
        self.assertEqual(corner_capture.channel_spread(colour), 60.0)


if __name__ == "__main__":
    unittest.main()
