import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import video_fixtures


def write_video(path, size=(64, 48), fps=15.0, frames=3):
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
            frame = np.full((size[1], size[0], 3), index * 20, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


class ResolutionTests(unittest.TestCase):
    def test_parse_and_format_resolution(self):
        self.assertEqual(video_fixtures.parse_resolution("1280x720"), (1280, 720))
        self.assertEqual(video_fixtures.format_resolution((1280, 720)), "1280x720")
        with self.assertRaises(ValueError):
            video_fixtures.parse_resolution("bad")

    def test_normalize_resolutions_deduplicates_sorts_and_filters(self):
        values = [
            "1280x720",
            "640x480",
            (640, 480),
            "0x100",
            "abc",
            {"width": 10, "height": 20},
        ]
        result = video_fixtures.normalize_resolutions(values)
        self.assertEqual(result, [(10, 20), (640, 480), (1280, 720)])

    def test_target_resolutions_respects_minimum_and_maximum(self):
        metadata = {
            "supported_resolutions": [
                "320x240",
                "640x480",
                "1280x720",
                "1920x1080",
            ]
        }
        self.assertEqual(
            video_fixtures.target_resolutions(
                metadata, max_size=(1280, 720)
            ),
            [(640, 480), (1280, 720)],
        )
        self.assertEqual(
            video_fixtures.target_resolutions(
                metadata, max_size=(960, 540)
            ),
            [(640, 480)],
        )


class MetadataTests(unittest.TestCase):
    def test_save_load_metadata_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "camera2.avi"
            metadata = {
                "video": video.name,
                "camera_id": 2,
                "requested_fps": 30,
                "supported_resolutions": ["640x480", "1280x720"],
            }
            path = video_fixtures.save_metadata(video, metadata)
            self.assertEqual(path, video_fixtures.sidecar_path(video))
            self.assertEqual(video_fixtures.load_metadata(video), metadata)
            self.assertTrue(path.exists())

    def test_missing_metadata_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "camera2.avi"
            video.write_bytes(b"x")
            with self.assertRaises(video_fixtures.VideoFixtureError):
                video_fixtures.load_metadata(video)

    def test_metadata_marker_area_accepts_dict_list_and_text(self):
        self.assertEqual(
            video_fixtures.metadata_marker_area(
                {"marker_area": {"width": 600, "height": 400}}
            ),
            (600.0, 400.0),
        )
        self.assertEqual(
            video_fixtures.metadata_marker_area({"marker_area": [210, 297]}),
            (210.0, 297.0),
        )
        self.assertEqual(
            video_fixtures.metadata_marker_area({"marker_area": "600x400"}),
            (600.0, 400.0),
        )

    def test_metadata_marker_area_rejects_missing_or_invalid_values(self):
        for metadata in (
            {},
            {"marker_area": None},
            {"marker_area": "bad"},
            {"marker_area": {"width": 0, "height": 400}},
            {"marker_area": {"width": 600, "height": float("nan")}},
        ):
            with self.subTest(metadata=metadata):
                with self.assertRaises(video_fixtures.VideoFixtureError):
                    video_fixtures.metadata_marker_area(metadata)

    def test_write_resolution_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = video_fixtures.write_resolution_list(
                tmp, 2, [(640, 480), (1280, 720)]
            )
            self.assertEqual(path, Path(tmp) / "camera2_resolutions.txt")
            self.assertEqual(
                path.read_text(encoding="utf-8"),
                "640x480\n1280x720\n",
            )


class FolderTests(unittest.TestCase):
    def test_resolve_video_dir_uses_explicit_env_or_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                video_fixtures.resolve_video_dir(tmp), Path(tmp).resolve()
            )
        with mock.patch.dict(
            os.environ, {"VISIONGRAPH_VIDEO_DIR": "/tmp/vg-videos"}, clear=False
        ):
            self.assertEqual(
                video_fixtures.resolve_video_dir(), Path("/tmp/vg-videos")
            )

    def test_find_videos_missing_or_empty_folder_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"
            with self.assertRaisesRegex(
                video_fixtures.VideoFixtureError, "does not exist"
            ):
                video_fixtures.find_videos(missing)

            empty = Path(tmp) / "empty"
            empty.mkdir()
            with self.assertRaisesRegex(video_fixtures.VideoFixtureError, "empty"):
                video_fixtures.find_videos(empty)

    def test_find_videos_ignores_sidecars_and_orders_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            videos = [
                root / "b_clip.mp4",
                root / "a_clip.avi",
                root / "notes.txt",
                root / "a_clip.json",
            ]
            for path in videos:
                path.write_bytes(b"not really a video")
            self.assertEqual(
                video_fixtures.find_videos(root),
                [root / "a_clip.avi", root / "b_clip.mp4"],
            )

    def test_probe_video_reads_actual_properties(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.avi"
            write_video(video, size=(64, 48), fps=15.0, frames=4)
            probe = video_fixtures.probe_video(video)
            self.assertEqual(probe["resolution"], (64, 48))
            self.assertAlmostEqual(probe["fps"], 15.0, places=1)
            self.assertAlmostEqual(probe["frame_count"], 4.0, places=0)


class ResizeTests(unittest.TestCase):
    def test_crop_box_crops_the_longer_dimension_for_aspect(self):
        self.assertEqual(
            video_fixtures._crop_box((400, 300), (320, 180)),
            (0, 37, 400, 225),
        )
        self.assertEqual(
            video_fixtures._crop_box((400, 300), (200, 200)),
            (50, 0, 300, 300),
        )

    def test_resize_frame_center_crops_to_target_aspect(self):
        frame = np.zeros((300, 400, 3), dtype=np.uint8)
        frame[37:262, :, :] = 200
        result = video_fixtures.resize_frame(
            frame, (320, 180), fit="crop"
        )
        self.assertEqual(result.shape, (180, 320, 3))
        np.testing.assert_allclose(result.mean(), 200.0, atol=20.0)

    def test_resize_frame_returns_same_frame_when_size_matches(self):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        self.assertIs(
            video_fixtures.resize_frame(frame, (64, 48), fit="crop"), frame
        )

    def test_resize_frame_stretch_and_oversized_target(self):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        stretched = video_fixtures.resize_frame(frame, (32, 24), fit="stretch")
        self.assertEqual(stretched.shape, (24, 32, 3))
        with self.assertRaisesRegex(video_fixtures.VideoFixtureError, "larger"):
            video_fixtures.resize_frame(frame, (128, 96), fit="crop")


if __name__ == "__main__":
    unittest.main()
