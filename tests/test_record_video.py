import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import record_video

CAMERAS = [
    {
        "id": "2",
        "facing": "Back",
        "type": "UltraWide",
        "supportedResolutions": [
            {"width": 320, "height": 240},
            {"width": 640, "height": 480},
        ],
    }
]


class FakeSource:
    def __init__(self, size=(640, 480), frames=10, interrupt_at=None):
        self.frames = frames
        self.size = size
        self.interrupt_at = interrupt_at
        self.reads = 0
        self.closed = False

    def read(self):
        if self.interrupt_at is not None and self.reads == self.interrupt_at:
            raise KeyboardInterrupt
        if self.reads >= self.frames:
            return None
        self.reads += 1
        height, width = self.size[1], self.size[0]
        return np.full((height, width, 3), self.reads * 10, dtype=np.uint8)

    def close(self):
        self.closed = True


class RecordVideoTests(unittest.TestCase):
    def parse(self, tmp, **extra):
        argv = [
            "--camera-id",
            "2",
            "--seconds",
            "0.2",
            "--fps",
            "10",
            "--codec",
            "mjpg",
            "--marker-area",
            "600x400",
            "--video-dir",
            tmp,
        ]
        for flag, value in extra.items():
            argv.extend([f"--{flag.replace('_', '-')}", str(value)])
        return record_video.build_parser().parse_args(argv)

    def record(self, args, fake):
        with mock.patch.object(
            record_video.camera_select, "get_cameras", return_value=CAMERAS
        ), mock.patch.object(
            record_video.sources, "MjpegSource", return_value=fake
        ):
            return record_video.record(args)

    def test_records_highest_resolution_clip_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeSource(size=(640, 480), frames=10)
            args = self.parse(tmp)
            self.assertEqual(self.record(args, fake), 0)
            self.assertTrue(fake.closed)

            videos = list(Path(tmp).glob("*.avi"))
            self.assertEqual(len(videos), 1)
            video = videos[0]
            self.assertIn("640x480", video.name)
            metadata = json.loads(
                video.with_suffix(".json").read_text(encoding="utf-8")
            )
            self.assertEqual(metadata["camera_id"], "2")
            self.assertEqual(metadata["requested_resolution"], "640x480")
            self.assertEqual(metadata["recorded_resolution"], "640x480")
            self.assertEqual(metadata["frames"], 2)
            self.assertEqual(metadata["target_frames"], 2)
            self.assertEqual(metadata["codec"], "MJPG")
            self.assertEqual(
                metadata["marker_area"],
                {"width": 600.0, "height": 400.0},
            )
            self.assertEqual(
                metadata["supported_resolutions"], ["320x240", "640x480"]
            )
            listing = (Path(tmp) / "camera2_resolutions.txt").read_text(
                encoding="utf-8"
            )
            self.assertEqual(listing, "320x240\n640x480\n")

            capture = cv2.VideoCapture(str(video))
            self.assertTrue(capture.isOpened())
            self.assertEqual(
                (
                    int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                ),
                (640, 480, 2),
            )
            capture.release()

    def test_requested_resolution_and_interruption_are_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeSource(size=(320, 240), frames=10)
            args = self.parse(tmp, res="320x240")
            self.assertEqual(self.record(args, fake), 0)
            videos = list(Path(tmp).glob("*_320x240_*.avi"))
            self.assertEqual(len(videos), 1)

            fake = FakeSource(size=(320, 240), frames=10, interrupt_at=1)
            args = self.parse(tmp, res="320x240")
            self.assertEqual(self.record(args, fake), 130)
            interrupted = sorted(Path(tmp).glob("*.json"))
            self.assertEqual(len(interrupted), 2)
            newest = max(interrupted, key=lambda path: path.stat().st_mtime)
            metadata = json.loads(newest.read_text(encoding="utf-8"))
            self.assertTrue(metadata["interrupted"])
            self.assertEqual(metadata["frames"], 1)
            self.assertTrue(fake.closed)

    def test_invalid_requested_resolution_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.parse(tmp, res="999x999")
            with mock.patch.object(
                record_video.camera_select, "get_cameras", return_value=CAMERAS
            ):
                with self.assertRaisesRegex(
                    record_video.RecordingError, "not advertised"
                ):
                    record_video.record(args)

    def test_video_dir_env_override_is_used_when_flag_is_omitted(self):
        import os

        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeSource(size=(640, 480), frames=10)
            args = record_video.build_parser().parse_args(
                [
                    "--camera-id",
                    "2",
                    "--seconds",
                    "0.2",
                    "--fps",
                    "10",
                    "--codec",
                    "mjpg",
                    "--marker-area",
                    "600x400",
                ]
            )
            with mock.patch.dict(
                os.environ, {"VISIONGRAPH_VIDEO_DIR": tmp}, clear=False
            ):
                self.assertEqual(self.record(args, fake), 0)
            self.assertEqual(len(list(Path(tmp).glob("*.avi"))), 1)

    def test_main_reports_recording_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                record_video.camera_select, "get_cameras", return_value=[]
            ):
                code = record_video.main(
                    [
                        "--camera-id",
                        "2",
                        "--marker-area",
                        "600x400",
                        "--video-dir",
                        tmp,
                    ]
                )
            self.assertEqual(code, 2)

    def test_marker_area_is_required_and_validated(self):
        with self.assertRaises(SystemExit):
            record_video.build_parser().parse_args(
                ["--camera-id", "2", "--video-dir", "/tmp/videos"]
            )
        with self.assertRaises(SystemExit):
            record_video.build_parser().parse_args(
                [
                    "--camera-id",
                    "2",
                    "--marker-area",
                    "bad",
                    "--video-dir",
                    "/tmp/videos",
                ]
            )

    def test_frame_for_writer_resizes(self):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        self.assertIs(record_video._frame_for_writer(frame, (64, 48)), frame)
        resized = record_video._frame_for_writer(frame, (32, 24))
        self.assertEqual(resized.shape, (24, 32, 3))


if __name__ == "__main__":
    unittest.main()
