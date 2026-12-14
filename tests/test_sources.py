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
