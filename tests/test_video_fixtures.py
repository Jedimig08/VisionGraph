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

    def test_write_resolution_list_is_removed(self):
        self.assertFalse(hasattr(video_fixtures, "write_resolution_list"))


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

    def test_resize_frame_pad_letterboxes_without_cropping(self):
        frame = np.zeros((300, 400, 3), dtype=np.uint8)
        frame[:37, :, :] = 200
        frame[262:, :, :] = 200
        result = video_fixtures.resize_frame(frame, (320, 180), fit="pad")
        self.assertEqual(result.shape, (180, 320, 3))
        np.testing.assert_allclose(result[:, :40, :].mean(), 0.0, atol=1.0)
        np.testing.assert_allclose(result[:, 280:, :].mean(), 0.0, atol=1.0)
        np.testing.assert_allclose(result[:20, 40:280, :].mean(), 200.0, atol=20.0)
        np.testing.assert_allclose(result[160:, 40:280, :].mean(), 200.0, atol=20.0)
        np.testing.assert_allclose(result[70:110, 40:280, :].mean(), 0.0, atol=1.0)

    def test_pad_is_available_in_fit_modes_and_variant_names(self):
        self.assertIn("pad", video_fixtures.FIT_MODES)
        self.assertEqual(
            video_fixtures.variant_path("clip.mp4", (640, 480), fit="pad").name,
            "clip_640x480_pad.mp4",
        )


class VariantTests(unittest.TestCase):
    def test_native_resolution_passthrough_creates_no_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            write_video(video, size=(64, 48), fps=15.0, frames=3)
            result = video_fixtures.ensure_downscaled_variant(
                video, (64, 48), fit="crop", printer=None
            )
            self.assertEqual(result, video)
            self.assertFalse(
                (Path(tmp) / video_fixtures.DOWNSCALED_DIR_NAME).exists()
            )

    def test_creates_cached_variant_with_timestamps_and_reuses_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            write_video(video, size=(64, 48), fps=15.0, frames=3)
            messages = []
            variant = video_fixtures.ensure_downscaled_variant(
                video, (32, 24), fit="crop", printer=messages.append
            )
            self.assertEqual(
                variant,
                Path(tmp)
                / video_fixtures.DOWNSCALED_DIR_NAME
                / "clip_32x24_crop.mp4",
            )
            self.assertTrue(variant.is_file())
            self.assertTrue(
                messages
                and "Creating downscaled variant" in messages[0]
            )
            stamps = video_fixtures.load_timestamps(variant)
            self.assertEqual(len(stamps), 3)
            self.assertEqual(stamps[0], 0.0)

            probe = video_fixtures.probe_video(variant)
            self.assertEqual(probe["resolution"], (32, 24))
            self.assertEqual(probe["frame_count"], 3)

            mtime = variant.stat().st_mtime_ns
            again = video_fixtures.ensure_downscaled_variant(
                video, (32, 24), fit="crop", printer=messages.append
            )
            self.assertEqual(again, variant)
            self.assertEqual(variant.stat().st_mtime_ns, mtime)
            self.assertEqual(len(messages), 1)

    def test_pad_variant_preserves_full_frame_and_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            writer = cv2.VideoWriter(
                str(video),
                cv2.VideoWriter_fourcc(*"MJPG"),
                15.0,
                (64, 48),
            )
            try:
                for _ in range(3):
                    writer.write(np.full((48, 64, 3), 180, dtype=np.uint8))
            finally:
                writer.release()
            variant = video_fixtures.ensure_downscaled_variant(
                video, (32, 32), fit="pad", printer=None
            )
            self.assertEqual(variant.name, "clip_32x32_pad.mp4")
            self.assertEqual(
                video_fixtures.probe_video(variant)["resolution"], (32, 32)
            )
            self.assertEqual(len(video_fixtures.load_timestamps(variant)), 3)
            capture = cv2.VideoCapture(str(variant))
            ok, frame = capture.read()
            capture.release()
            self.assertTrue(ok)
            np.testing.assert_allclose(frame[:3, :, :].mean(), 0.0, atol=2.0)
            np.testing.assert_allclose(frame[10:22, :, :].mean(), 180.0, atol=5.0)

    def test_interrupted_variant_creation_leaves_no_partial_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            write_video(video, size=(64, 48), fps=15.0, frames=3)
            variant = video_fixtures.variant_path(video, (32, 24), fit="crop")
            with mock.patch.object(
                video_fixtures, "save_timestamps", side_effect=OSError("interrupted")
            ):
                with self.assertRaises(OSError):
                    video_fixtures.ensure_downscaled_variant(
                        video, (32, 24), fit="crop", printer=None
                    )
            self.assertFalse(variant.exists())
            self.assertFalse(video_fixtures.timestamps_path(variant).exists())
            self.assertEqual(
                list((Path(tmp) / video_fixtures.DOWNSCALED_DIR_NAME).iterdir()), []
            )

    def test_interrupted_variant_creation_cleans_up_on_keyboard_interrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            write_video(video, size=(64, 48), fps=15.0, frames=3)
            variant = video_fixtures.variant_path(video, (32, 24), fit="crop")
            with mock.patch.object(
                video_fixtures, "save_timestamps", side_effect=KeyboardInterrupt
            ):
                with self.assertRaises(KeyboardInterrupt):
                    video_fixtures.ensure_downscaled_variant(
                        video, (32, 24), fit="crop", printer=None
                    )
            self.assertFalse(variant.exists())
            self.assertFalse(video_fixtures.timestamps_path(variant).exists())
            self.assertEqual(
                list((Path(tmp) / video_fixtures.DOWNSCALED_DIR_NAME).iterdir()), []
            )

    def test_failed_final_replace_leaves_no_partial_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            write_video(video, size=(64, 48), fps=15.0, frames=3)
            variant = video_fixtures.variant_path(video, (32, 24), fit="crop")
            real_replace = os.replace

            def fail_on_final(source, destination):
                if Path(destination) == variant:
                    raise OSError("simulated crash before commit")
                return real_replace(source, destination)

            with mock.patch.object(video_fixtures.os, "replace", side_effect=fail_on_final):
                with self.assertRaises(OSError):
                    video_fixtures.ensure_downscaled_variant(
                        video, (32, 24), fit="crop", printer=None
                    )
            self.assertFalse(variant.exists())
            self.assertEqual(
                [
                    item.name
                    for item in (Path(tmp) / video_fixtures.DOWNSCALED_DIR_NAME).iterdir()
                ],
                [video_fixtures.timestamps_path(variant).name],
            )

    def test_stale_timestamps_sidecar_triggers_regeneration(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            write_video(video, size=(64, 48), fps=15.0, frames=3)
            messages = []
            variant = video_fixtures.ensure_downscaled_variant(
                video, (32, 24), fit="crop", printer=messages.append
            )
            video_fixtures.save_timestamps(variant, [0.0, 0.1])
            again = video_fixtures.ensure_downscaled_variant(
                video, (32, 24), fit="crop", printer=messages.append
            )
            self.assertEqual(again, variant)
            self.assertEqual(len(messages), 2)
            self.assertEqual(
                len(video_fixtures.load_timestamps(variant)),
                video_fixtures.probe_video(variant)["frame_count"],
            )

    def test_variant_uses_high_quality_yuv444p_encoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            write_video(video, size=(64, 48), fps=15.0, frames=3)
            self.assertEqual(video_fixtures.VARIANT_CODEC, "libx264")
            self.assertIn(video_fixtures.VARIANT_CRF, ("10", "11", "12"))
            variant = video_fixtures.ensure_downscaled_variant(
                video, (32, 24), fit="crop", printer=None
            )
            import av

            with av.open(str(variant)) as container:
                context = container.streams.video[0].codec_context
                self.assertEqual(context.name, "h264")
                self.assertEqual(context.pix_fmt, "yuv444p")

    def test_source_update_regenerates_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            write_video(video, size=(64, 48), fps=15.0, frames=3)
            variant = video_fixtures.ensure_downscaled_variant(
                video, (32, 24), fit="stretch", printer=None
            )
            mtime = variant.stat().st_mtime_ns
            os.utime(video, ns=(video.stat().st_atime_ns, mtime + 10_000_000))
            again = video_fixtures.ensure_downscaled_variant(
                video, (32, 24), fit="stretch", printer=None
            )
            self.assertEqual(again, variant)
            self.assertGreater(variant.stat().st_mtime_ns, mtime)

    def test_timestamps_sidecar_round_trip_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            video.write_bytes(b"not a video")
            self.assertIsNone(video_fixtures.load_timestamps(video))
            path = video_fixtures.save_timestamps(video, [0.0, 0.05, 0.5])
            self.assertEqual(path, video_fixtures.timestamps_path(video))
            self.assertEqual(
                video_fixtures.load_timestamps(video), [0.0, 0.05, 0.5]
            )
            path.write_text("[0.0, -1.0]", encoding="utf-8")
            self.assertIsNone(video_fixtures.load_timestamps(video))
            path.write_text("not json", encoding="utf-8")
            self.assertIsNone(video_fixtures.load_timestamps(video))

    def test_variant_preserves_variable_fps_frame_spacing(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            write_video(video, size=(64, 48), fps=15.0, frames=4)
            irregular_ms = [0.0, 40.0, 380.0, 400.0]
            original = video_fixtures.cv2.VideoCapture

            class TimedCapture:
                def __init__(self, path):
                    self._capture = original(str(path))
                    self._index = 0

                def isOpened(self):
                    return self._capture.isOpened()

                def get(self, prop):
                    if prop == video_fixtures.cv2.CAP_PROP_POS_MSEC:
                        index = self._index - 1
                        return (
                            irregular_ms[index]
                            if 0 <= index < len(irregular_ms)
                            else -1.0
                        )
                    return self._capture.get(prop)

                def read(self):
                    ok, frame = self._capture.read()
                    if ok:
                        self._index += 1
                    return ok, frame

                def release(self):
                    self._capture.release()

            with mock.patch.object(
                video_fixtures.cv2, "VideoCapture", TimedCapture
            ):
                variant = video_fixtures.ensure_downscaled_variant(
                    video, (32, 24), fit="crop", printer=None
                )
            self.assertEqual(
                video_fixtures.load_timestamps(variant),
                [0.0, 0.04, 0.38, 0.4],
            )


class CachedVariantTests(unittest.TestCase):
    def make_source_and_variant(self, directory):
        source = Path(directory) / "clip.avi"
        write_video(source, size=(64, 48), fps=15.0, frames=3)
        variant = video_fixtures.ensure_downscaled_variant(
            source, (32, 24), fit="pad", printer=None
        )
        return source, variant

    def test_enumerates_existing_variants_with_baked_in_properties(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, variant = self.make_source_and_variant(tmp)
            unrelated = Path(tmp) / video_fixtures.DOWNSCALED_DIR_NAME / "other_32x24_pad.mp4"
            unrelated.write_bytes(b"not a variant of this source")
            variants = video_fixtures.cached_variants(source)
            self.assertEqual(
                variants,
                [video_fixtures.CachedVariant(variant, (32, 24), "pad")],
            )

    def test_missing_or_invalid_timestamps_raise_without_regenerating(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, variant = self.make_source_and_variant(tmp)
            video_fixtures.timestamps_path(variant).unlink()
            with self.assertRaisesRegex(
                video_fixtures.VideoFixtureError, "timestamps"
            ):
                video_fixtures.cached_variants(source)
            self.assertTrue(variant.is_file())

    def test_stale_variant_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, variant = self.make_source_and_variant(tmp)
            os.utime(
                source,
                ns=(source.stat().st_atime_ns, variant.stat().st_mtime_ns + 1),
            )
            with self.assertRaisesRegex(
                video_fixtures.VideoFixtureError, "older"
            ):
                video_fixtures.cached_variants(source)

    def test_frame_count_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, variant = self.make_source_and_variant(tmp)
            video_fixtures.save_timestamps(variant, [0.0])
            with self.assertRaisesRegex(
                video_fixtures.VideoFixtureError, "frames"
            ):
                video_fixtures.cached_variants(source)

    def test_missing_cache_directory_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.avi"
            write_video(source)
            self.assertEqual(video_fixtures.cached_variants(source), [])


if __name__ == "__main__":
    unittest.main()
