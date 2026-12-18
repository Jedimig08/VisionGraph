import unittest
from unittest import mock

import cv2
import numpy as np

import sources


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
