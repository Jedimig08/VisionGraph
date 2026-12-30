import sys
import unittest
from unittest import mock

import cv2
import numpy as np

import sources
import video_fixtures


def make_jpeg(value):
    image = np.full((4, 4, 3), value, dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return buffer.tobytes()


class MjpegSourceTests(unittest.TestCase):
    def test_read_reconnects_when_the_stream_drops(self):
        payloads = [make_jpeg(10), make_jpeg(200)]
        calls = []

        def fake_frames(url, timeout=20.0):
            calls.append(url)
            if len(calls) == 1:
                yield payloads[0]
                raise ConnectionError("dropped")
            yield payloads[1]

        errors = []
        with mock.patch.object(sources, "jpeg_frames", side_effect=fake_frames):
            source = sources.MjpegSource(
                "http://camera/stream",
                retry_seconds=0,
                on_error=errors.append,
            )
            first = source.read()
            second = source.read()
            source.close()
            stopped = source.read()

        self.assertEqual(first.shape, (4, 4, 3))
        self.assertEqual(second.shape, (4, 4, 3))
        self.assertIsNone(stopped)
        self.assertEqual(len(calls), 2)
        self.assertTrue(any("reconnect" in message.lower() for message in errors))

    def test_skips_undecodable_frame_instead_of_ending_the_stream(self):
        errors = []

        def fake_frames(url, timeout=20.0):
            yield b"not a jpeg"
            yield make_jpeg(90)

        with mock.patch.object(sources, "jpeg_frames", side_effect=fake_frames):
            source = sources.MjpegSource(
                "http://camera/stream",
                retry_seconds=0,
                on_error=errors.append,
            )
            frame = source.read()
            source.close()

        self.assertEqual(frame.shape, (4, 4, 3))
        self.assertTrue(any("undecodable" in message.lower() for message in errors))

    def test_reopen_switches_url_and_clears_closed_state(self):
        seen = []

        def fake_frames(url, timeout=20.0):
            seen.append(url)
            yield make_jpeg(5)

        with mock.patch.object(sources, "jpeg_frames", side_effect=fake_frames):
            source = sources.MjpegSource("http://camera/a")
            source.read()
            source.reopen("http://camera/b")
            source.read()
            source.close()

        self.assertEqual(seen, ["http://camera/a", "http://camera/b"])

    def test_interrupted_encode_returns_none_when_closed(self):
        source = sources.MjpegSource("http://camera/stream")
        source.close()

        self.assertIsNone(source.read())
        self.assertEqual(list(source), [])


class FakeDecodedFrame:
    def __init__(self, array):
        self.array = array
        self.formats = []

    def to_ndarray(self, format=None):
        self.formats.append(format)
        return self.array


class FakeDecoder:
    def __init__(self, script):
        self.script = script
        self.parse_calls = []

    def parse(self, data):
        self.parse_calls.append(data)
        return [data]

    def decode(self, packet):
        result = self.script.get(packet, [])
        if isinstance(result, Exception):
            raise result
        return result


class FakeCodecContext:
    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.instances = []

    def create(self, name, mode):
        if (name, mode) != ("h264", "r"):
            raise AssertionError((name, mode))
        script = self.scripts.pop(0) if self.scripts else {}
        decoder = FakeDecoder(script)
        self.instances.append(decoder)
        return decoder


class FakeAv:
    def __init__(self, scripts):
        self.CodecContext = FakeCodecContext(scripts)


class FakeSocket:
    def __init__(self, messages):
        self.messages = list(messages)
        self.closed = False
        self.recv_timeouts = []

    def recv(self, timeout=None):
        self.recv_timeouts.append(timeout)
        if not self.messages:
            raise TimeoutError
        message = self.messages.pop(0)
        if isinstance(message, Exception):
            raise message
        return message

    def close(self):
        self.closed = True


class FakeConnector:
    def __init__(self, sockets):
        self.sockets = list(sockets)
        self.calls = []

    def __call__(self, url, **kwargs):
        self.calls.append((url, kwargs))
        socket = self.sockets.pop(0)
        if isinstance(socket, Exception):
            raise socket
        return socket


class H264WebSocketSourceTests(unittest.TestCase):
    def make_source(self, sockets, scripts, **kwargs):
        connector = FakeConnector(sockets)
        av = FakeAv(scripts)
        source = sources.H264WebSocketSource(
            kwargs.pop("url", "ws://hub/h264-ws/2"),
            retry_seconds=0,
            on_error=kwargs.pop("on_error", lambda _message: None),
            **kwargs,
        )
        patches = (
            mock.patch.object(
                sources, "load_h264_dependencies", return_value=(av, connector)
            ),
            mock.patch.object(sources.time, "sleep"),
        )
        return source, connector, av, patches

    def test_decodes_bgr24_frames_across_messages_and_ignores_config_only(self):
        raw = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
        source_frame = np.asfortranarray(raw)
        decoded = FakeDecodedFrame(source_frame)
        source, connector, av, patches = self.make_source(
            [FakeSocket([b"\x00\x00\x00\x01cfg", b"p1"])],
            [{b"\x00\x00\x00\x01cfg": [], b"p1": [decoded]}],
            timeout=5.0,
        )
        with patches[0], patches[1]:
            frame = source.read()
            source.close()
        self.assertEqual(decoded.formats, ["bgr24"])
        self.assertTrue(frame.flags["C_CONTIGUOUS"])
        self.assertTrue(np.array_equal(frame, raw))
        self.assertEqual(connector.calls[0][1], {
            "max_size": sources.H264_MAX_MESSAGE_BYTES,
            "open_timeout": 5.0,
        })
        self.assertEqual(av.CodecContext.instances[0].parse_calls, [b"\x00\x00\x00\x01cfg", b"p1"])

    def test_frame_buffered_from_multi_frame_message_is_returned(self):
        first = FakeDecodedFrame(np.full((2, 2, 3), 10, dtype=np.uint8))
        second = FakeDecodedFrame(np.full((2, 2, 3), 20, dtype=np.uint8))
        source, connector, av, patches = self.make_source(
            [FakeSocket([b"chunk"])],
            [{b"chunk": [first, second]}],
        )
        with patches[0], patches[1]:
            frame1 = source.read()
            frame2 = source.read()
            source.close()
        self.assertEqual(int(frame1[0, 0, 0]), 10)
        self.assertEqual(int(frame2[0, 0, 0]), 20)

    def test_config_only_and_text_messages_wait_for_a_frame(self):
        frame = FakeDecodedFrame(np.full((2, 2, 3), 30, dtype=np.uint8))
        source, connector, av, patches = self.make_source(
            [FakeSocket([b"sps-pps", "text", b"frame"])],
            [{b"sps-pps": [], b"frame": [frame]}],
        )
        with patches[0], patches[1]:
            result = source.read()
            source.close()
        self.assertEqual(int(result[0, 0, 0]), 30)
        self.assertEqual(len(av.CodecContext.instances), 1)

    def test_reconnects_with_a_fresh_decoder_after_timeout(self):
        errors = []
        frame = FakeDecodedFrame(np.full((2, 2, 3), 40, dtype=np.uint8))
        first_socket = FakeSocket([b"empty"])
        second_socket = FakeSocket([b"frame"])
        source, connector, av, patches = self.make_source(
            [first_socket, second_socket],
            [{b"empty": []}, {b"frame": [frame]}],
            on_error=errors.append,
        )
        with patches[0], patches[1]:
            result = source.read()
            source.close()
        self.assertEqual(int(result[0, 0, 0]), 40)
        self.assertEqual(len(av.CodecContext.instances), 2)
        self.assertTrue(first_socket.closed)
        self.assertEqual(len(connector.calls), 2)
        self.assertTrue(any("timed out" in message.lower() for message in errors))

    def test_skips_undecodable_chunk_and_continues(self):
        errors = []
        frame = FakeDecodedFrame(np.full((2, 2, 3), 50, dtype=np.uint8))
        source, connector, av, patches = self.make_source(
            [FakeSocket([b"bad", b"good"])],
            [{b"bad": ValueError("bad nal"), b"good": [frame]}],
            on_error=errors.append,
        )
        with patches[0], patches[1]:
            result = source.read()
            source.close()
        self.assertEqual(int(result[0, 0, 0]), 50)
        self.assertTrue(any("undecodable" in message.lower() for message in errors))
        self.assertEqual(
            av.CodecContext.instances[0].parse_calls, [b"bad", b"good"]
        )

    def test_close_and_reopen_switch_url_and_reset_state(self):
        first = FakeDecodedFrame(np.full((2, 2, 3), 60, dtype=np.uint8))
        second = FakeDecodedFrame(np.full((2, 2, 3), 70, dtype=np.uint8))
        socket1 = FakeSocket([b"a"])
        socket2 = FakeSocket([b"b"])
        source, connector, av, patches = self.make_source(
            [socket1, socket2],
            [{b"a": [first]}, {b"b": [second]}],
            url="ws://hub/h264-ws/a",
        )
        with patches[0], patches[1]:
            self.assertEqual(int(source.read()[0, 0, 0]), 60)
            source.close()
            self.assertTrue(socket1.closed)
            self.assertIsNone(source.read())
            source.reopen("ws://hub/h264-ws/b")
            self.assertEqual(int(source.read()[0, 0, 0]), 70)
            source.close()
        self.assertEqual(
            [url for url, _kwargs in connector.calls],
            ["ws://hub/h264-ws/a", "ws://hub/h264-ws/b"],
        )
        self.assertEqual(len(av.CodecContext.instances), 2)

    def test_custom_large_message_limit_is_passed(self):
        frame = FakeDecodedFrame(np.zeros((2, 2, 3), dtype=np.uint8))
        source, connector, av, patches = self.make_source(
            [FakeSocket([b"frame"])],
            [{b"frame": [frame]}],
            max_message_bytes=32 * 1024 * 1024,
        )
        with patches[0], patches[1]:
            source.read()
            source.close()
        self.assertEqual(
            connector.calls[0][1]["max_size"], 32 * 1024 * 1024
        )

    def test_missing_dependencies_raise_actionable_error_without_retrying(self):
        with (
            mock.patch.dict(
                sys.modules,
                {
                    "av": None,
                    "websockets": None,
                    "websockets.sync": None,
                    "websockets.sync.client": None,
                },
            ),
            mock.patch.object(sources.time, "sleep") as sleep,
        ):
            with self.assertRaisesRegex(RuntimeError, "--source mjpeg"):
                sources.require_h264_dependencies()
            source = sources.H264WebSocketSource("ws://hub/h264-ws/2")
            with self.assertRaisesRegex(RuntimeError, "pip install av websockets"):
                source.read()
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()


def write_test_video(path, size=(64, 48), fps=15.0, frames=4):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        float(fps),
        size,
    )
    if not writer.isOpened():
        raise RuntimeError("could not open MJPG test writer")
    try:
        for index in range(frames):
            frame = np.full((size[1], size[0], 3), index * 30, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


class FakeCapture:
    """Minimal VideoCapture stand-in with scripted per-frame timestamps."""

    def __init__(self, frames, timestamps_ms, fps=30.0):
        self._frames = list(frames)
        self._timestamps = list(timestamps_ms)
        self._fps = fps
        self._index = 0

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == sources.cv2.CAP_PROP_FRAME_WIDTH:
            return 64
        if prop == sources.cv2.CAP_PROP_FRAME_HEIGHT:
            return 48
        if prop == sources.cv2.CAP_PROP_FPS:
            return self._fps
        if prop == sources.cv2.CAP_PROP_FRAME_COUNT:
            return len(self._frames)
        if prop == sources.cv2.CAP_PROP_POS_MSEC:
            index = self._index - 1
            if 0 <= index < len(self._timestamps):
                return self._timestamps[index]
            return -1.0
        return 0

    def read(self):
        if self._index >= len(self._frames):
            return False, None
        frame = self._frames[self._index]
        self._index += 1
        return True, frame

    def set(self, prop, value):
        if prop == sources.cv2.CAP_PROP_POS_FRAMES:
            self._index = int(value)
        return True

    def release(self):
        pass


class VideoFileSourceTests(unittest.TestCase):
    def test_reads_frames_with_deterministic_time_and_native_metadata(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.avi"
            write_test_video(path, size=(64, 48), fps=15.0, frames=4)
            source = sources.VideoFileSource(path)
            first = source.read()
            self.assertEqual(first.shape, (48, 64, 3))
            self.assertEqual((source.width, source.height), (64, 48))
            self.assertAlmostEqual(source.fps, 15.0, places=1)
            self.assertAlmostEqual(source.time, 0.0)
            self.assertEqual(source.frame_count, 4)
            self.assertTrue(source.is_video)

            second = source.read()
            self.assertIsNotNone(second)
            self.assertAlmostEqual(source.time, 1.0 / source.fps, places=5)
            source.reopen()
            self.assertIsNotNone(source.read())
            self.assertAlmostEqual(source.time, 0.0)
            source.close()
            self.assertIsNone(source.read())

    def test_uses_each_frames_real_timestamp_for_variable_fps(self):
        # Frames at 0ms, 10ms, 200ms: spacing is not 1/fps.
        capture = FakeCapture(
            frames=["a", "b", "c"], timestamps_ms=[0.0, 10.0, 200.0], fps=30.0
        )
        with mock.patch.object(sources.cv2, "VideoCapture", return_value=capture):
            source = sources.VideoFileSource("clip.mp4")
            times = []
            for _ in range(3):
                self.assertIsNotNone(source.read())
                times.append(source.time)
            self.assertEqual(times, [0.0, 0.01, 0.2])
            source.close()

    def test_uses_timestamps_sidecar_for_variable_fps(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.avi"
            write_test_video(path, size=(64, 48), fps=15.0, frames=4)
            times = [0.0, 0.02, 0.31, 0.35]
            video_fixtures.save_timestamps(path, times)
            source = sources.VideoFileSource(path)
            read_times = []
            for _ in range(4):
                self.assertIsNotNone(source.read())
                read_times.append(source.time)
            self.assertEqual(read_times, times)
            source.close()

    def test_timestamps_sidecar_continues_clock_across_loop(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.avi"
            write_test_video(path, size=(64, 48), fps=15.0, frames=3)
            video_fixtures.save_timestamps(path, [0.0, 0.1, 0.5])
            source = sources.VideoFileSource(path, loop=True)
            read_times = []
            for _ in range(5):
                self.assertIsNotNone(source.read())
                read_times.append(source.time)
            self.assertEqual(read_times[:3], [0.0, 0.1, 0.5])
            self.assertGreater(read_times[3], 0.5)
            self.assertAlmostEqual(read_times[4] - read_times[3], 0.1)
            source.close()

    def test_falls_back_to_frame_count_over_fps_without_timestamps(self):
        capture = FakeCapture(
            frames=["a", "b", "c"], timestamps_ms=[-1.0, -1.0, -1.0], fps=10.0
        )
        with mock.patch.object(sources.cv2, "VideoCapture", return_value=capture):
            source = sources.VideoFileSource("clip.mp4")
            times = []
            for _ in range(3):
                self.assertIsNotNone(source.read())
                times.append(source.time)
            self.assertEqual(times, [0.0, 0.1, 0.2])
            source.close()

    def test_time_never_goes_backwards(self):
        capture = FakeCapture(
            frames=["a", "b", "c"], timestamps_ms=[0.0, 100.0, 50.0], fps=30.0
        )
        with mock.patch.object(sources.cv2, "VideoCapture", return_value=capture):
            source = sources.VideoFileSource("clip.mp4")
            times = []
            for _ in range(3):
                self.assertIsNotNone(source.read())
                times.append(source.time)
            self.assertEqual(times, [0.0, 0.1, 0.1])
            source.close()

    def test_loop_wraps_back_to_first_frame(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.avi"
            write_test_video(path, size=(32, 32), fps=10.0, frames=2)
            source = sources.VideoFileSource(path, loop=True)
            frames = [source.read() for _ in range(5)]
            self.assertTrue(all(frame is not None for frame in frames))
            self.assertAlmostEqual(source.time, 4.0 / source.fps, places=5)
            source.close()


class DownscaleSourceTests(unittest.TestCase):
    def test_downscales_frames_and_forwards_time_and_fps(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.avi"
            write_test_video(path, size=(64, 48), fps=10.0, frames=2)
            video = sources.VideoFileSource(path)
            source = sources.DownscaleSource(video, (32, 24), fit="crop")
            self.assertAlmostEqual(source.fps, video.fps, places=1)
            frame = source.read()
            self.assertEqual(frame.shape, (24, 32, 3))
            self.assertAlmostEqual(source.time, 0.0)
            self.assertGreaterEqual(source.last_resize_seconds, 0.0)
            second = source.read()
            self.assertEqual(second.shape, (24, 32, 3))
            self.assertAlmostEqual(source.time, 1.0 / source.fps, places=5)
            self.assertIsNone(source.read())
            source.close()


class GrayscaleDecodeTests(unittest.TestCase):
    def test_decode_jpeg_grayscale_returns_single_channel(self):
        import cv2
        import numpy as np

        image = np.zeros((20, 30, 3), dtype=np.uint8)
        image[:, :, 2] = 200
        ok, jpeg = cv2.imencode(".jpg", image)
        self.assertTrue(ok)
        colour = sources.decode_jpeg(jpeg.tobytes())
        gray = sources.decode_jpeg(jpeg.tobytes(), grayscale=True)
        self.assertEqual(colour.shape, (20, 30, 3))
        self.assertEqual(gray.shape, (20, 30))

    def test_sources_accept_grayscale_flag(self):
        self.assertTrue(sources.MjpegSource("http://camera/a", grayscale=True).grayscale)
        self.assertFalse(sources.MjpegSource("http://camera/a").grayscale)
        self.assertTrue(
            sources.H264WebSocketSource("ws://hub/h264-ws/2", grayscale=True).grayscale
        )
        self.assertFalse(sources.H264WebSocketSource("ws://hub/h264-ws/2").grayscale)


class H264SourceSelectionTests(unittest.TestCase):
    def test_pyav_preferred_when_available(self):
        with mock.patch.object(sources, "require_h264_dependencies"):
            with mock.patch.object(sources, "H264WebSocketSource") as cls:
                sources.h264_source("ws://hub/h264-ws/2?res=1280x720")
                cls.assert_called_once()

    def test_ffmpeg_fallback_without_pyav(self):
        with mock.patch.object(
            sources, "require_h264_dependencies",
            side_effect=RuntimeError("no av"),
        ):
            with mock.patch.object(sources, "FfmpegH264Source") as cls:
                sources.h264_source(
                    "ws://hub/h264-ws/0?res=1280x720", grayscale=True
                )
                cls.assert_called_once()
                self.assertTrue(cls.call_args.kwargs["grayscale"])


class _FakeProc:
    def __init__(self, chunks):
        import io
        self.stdout = io.BytesIO(b"".join(chunks))
        self.killed = False

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return 0


class FfmpegReconnectTests(unittest.TestCase):
    def _source(self, procs, grayscale=True):
        src = sources.FfmpegH264Source(
            "ws://hub/h264-ws/0?res=4x2", retry_seconds=0,
            on_error=lambda *_: None, grayscale=grayscale,
        )
        queue = list(procs)

        def fake_start():
            src._generation += 1
            src._proc = queue.pop(0)

        src._start = fake_start
        return src

    def test_reconnects_after_drop(self):
        frame = bytes(range(8))  # 4x2 gray
        src = self._source([_FakeProc([frame]), _FakeProc([frame])])
        self.assertEqual(src.read().shape, (2, 4))
        # second read hits EOF on first proc, reconnects, gets frame
        self.assertEqual(src.read().shape, (2, 4))

    def test_close_stops_reconnect(self):
        src = self._source([_FakeProc([])])
        src.close()
        self.assertIsNone(src.read())

    def test_reopen_new_url(self):
        frame = bytes(range(8))
        src = self._source([_FakeProc([frame])])
        src.reopen("ws://hub/h264-ws/1?res=4x2")
        self.assertEqual(src.url, "ws://hub/h264-ws/1?res=4x2")
        self.assertEqual(src.read().shape, (2, 4))

    def test_colour_frame_shape(self):
        frame = bytes(4 * 2 * 3)
        src = self._source([_FakeProc([frame])], grayscale=False)
        self.assertEqual(src.read().shape, (2, 4, 3))
