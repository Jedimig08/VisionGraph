import tempfile
import unittest
from pathlib import Path

import corner_session
from corner_session import Cell


class MatrixTests(unittest.TestCase):
    def test_quality_matrix_counts_and_order(self):
        cells = corner_session.quality_cells()
        self.assertEqual(len(cells), 60)
        roles = [cell.role for cell in cells]
        self.assertEqual(roles.count("reference"), 5)
        self.assertEqual(roles.count("quality"), 50)
        self.assertEqual(roles.count("drift-check"), 5)
        transports = [cell.transport for cell in cells]
        self.assertEqual(transports.count("raw"), 10)
        self.assertEqual(transports.count("h264-colour"), 25)
        self.assertEqual(transports.count("h264-gl"), 25)
        # First group: raw, colour/GL-gray pairs ascending, raw drift.
        first_group = cells[:12]
        self.assertEqual(
            [(c.transport, c.bitrate_mbps) for c in first_group],
            [("raw", None)]
            + [(t, float(b)) for b in (2, 4, 8, 16, 32)
               for t in ("h264-colour", "h264-gl")]
            + [("raw", None)],
        )
        self.assertTrue(all(c.resolution == (640, 480) for c in first_group))
        self.assertEqual(cells[-1].resolution, (4000, 3000))
        self.assertEqual(cells[-1].role, "drift-check")
        self.assertEqual([c.sequence for c in cells], list(range(1, 61)))
        self.assertEqual(len({c.key for c in cells}), 60)

    def test_quality_subset(self):
        cells = corner_session.quality_cells(
            resolutions=((640, 480),), bitrates_mbps=(8,)
        )
        self.assertEqual(len(cells), 4)

    def test_quality_reverse_order(self):
        cells = corner_session.quality_cells(
            resolutions=((640, 480),), bitrates_mbps=(0.5, 1, 2, 3),
            reverse=True,
        )
        self.assertEqual(
            [(c.transport, c.bitrate_mbps) for c in cells],
            [("raw", None)]
            + [(t, float(b)) for b in (3, 2, 1, 0.5)
               for t in ("h264-gl", "h264-colour")]
            + [("raw", None)],
        )
        self.assertEqual([c.sequence for c in cells], list(range(1, 11)))

    def test_sustained_matrix(self):
        cells = corner_session.sustained_cells()
        self.assertEqual(len(cells), 15)
        self.assertEqual(
            [c.transport for c in cells[:3]],
            ["raw", "h264-colour", "h264-gl"],
        )
        bitrates = {c.resolution: c.bitrate_mbps for c in cells
                    if c.transport == "h264-colour"}
        self.assertEqual(bitrates[(640, 480)], 8.0)
        self.assertEqual(bitrates[(1920, 1440)], 8.0)
        self.assertEqual(bitrates[(4000, 3000)], 32.4)
        self.assertTrue(all(c.bitrate_mbps is None for c in cells
                            if c.transport == "raw"))

    def test_smoke_test_cells(self):
        cells = corner_session.smoke_test_cells()
        self.assertEqual(len(cells), 4)
        self.assertEqual(cells[-1].resolution, (4000, 3000))
        self.assertEqual(cells[-1].transport, "raw")


class NamingTests(unittest.TestCase):
    def test_quality_stems(self):
        raw = Cell(1, "quality", (640, 480), "raw", "reference")
        self.assertEqual(
            corner_session.build_stem(raw, "galaxy", "2", 29.87,
                                      "20261228-213105"),
            "001_galaxy_camera2_640x480_raw_29.87fps_20261228-213105",
        )
        gray = Cell(7, "quality", (1920, 1440), "h264-gl", "quality", 8.0)
        self.assertEqual(
            corner_session.build_stem(gray, "galaxy", "2", 24.5,
                                      "20261228-213105"),
            "007_galaxy_camera2_1920x1440_h264-gl-8mbps_24.5fps_20261228-213105",
        )
        drift = Cell(12, "quality", (640, 480), "raw", "drift-check")
        self.assertIn("_raw-drift_", corner_session.build_stem(
            drift, "galaxy", "2", 30, "20261228-213105"))

    def test_sustained_stem(self):
        cell = Cell(13, "sustained", (4000, 3000), "h264-colour",
                    "sustained", 32.4)
        self.assertEqual(
            corner_session.build_stem(cell, "galaxy", "2", 24.36,
                                      "20261228-220000"),
            "013_galaxy_camera2_4000x3000_h264-colour-32.4mbps"
            "_sustained_24.36fps_20261228-220000",
        )

    def test_legacy_h264_gray_name_normalizes_to_gl(self):
        cell = Cell(7, "quality", (1920, 1440), "h264-gray", "quality", 8.0)
        self.assertEqual(cell.transport, "h264-gl")
        self.assertTrue(cell.grayscale)

    def test_cell_dict_round_trip(self):
        cell = corner_session.quality_cells()[5]
        self.assertEqual(Cell.from_dict(cell.to_dict()), cell)


class FpsTests(unittest.TestCase):
    def test_effective_fps(self):
        self.assertEqual(corner_session.effective_fps([]), 0.0)
        self.assertEqual(corner_session.effective_fps([1.0]), 0.0)
        self.assertAlmostEqual(
            corner_session.effective_fps([0.0, 0.5, 1.0]), 2.0)

    def test_fps_split(self):
        times = [i * 0.1 for i in range(601)]  # 60 s at 10 fps
        split = corner_session.fps_split(times, window_seconds=10.0)
        self.assertAlmostEqual(split["first_window_fps"], 10.0)
        self.assertAlmostEqual(split["last_window_fps"], 10.0)


class SidecarTests(unittest.TestCase):
    def build(self, **overrides):
        cell = Cell(2, "quality", (640, 480), "h264-colour", "quality", 2.0)
        kwargs = dict(
            session_id="s1", device={"name": "galaxy"}, camera_id="2",
            requested_fps=30, frame_times=[10.0, 10.5, 11.0], elapsed=2.0,
            message_count=5, byte_count=1234, file_format="mp4-h264",
        )
        kwargs.update(overrides)
        return corner_session.build_sidecar(cell, **kwargs)

    def test_build_sidecar_fields(self):
        sidecar = self.build(marker_area="600x400")
        self.assertEqual(sidecar["purpose"], "corner-deviation")
        self.assertEqual(sidecar["fps"], 2.0)
        self.assertEqual(sidecar["frame_times"], [0.0, 0.5, 1.0])
        self.assertEqual(sidecar["bitrate"], 2_000_000)
        self.assertEqual(sidecar["marker_area"],
                         {"width": 600.0, "height": 400.0})
        self.assertFalse(sidecar["grayscale"])
        self.assertEqual(sidecar["connection_attempts"], 1)
        self.assertEqual(
            self.build(connection_attempts=3)["connection_attempts"], 3)
        self.assertEqual(corner_session.validate_sidecar(sidecar), [])

    def test_marker_area_optional(self):
        self.assertIsNone(self.build()["marker_area"])

    def test_validate_sidecar_catches_problems(self):
        sidecar = self.build()
        del sidecar["transport"]
        self.assertTrue(corner_session.validate_sidecar(sidecar))
        sidecar = self.build()
        sidecar["transport"] = "h264-gray"  # legacy session sidecar
        self.assertEqual(corner_session.validate_sidecar(sidecar), [])
        sidecar = self.build()
        sidecar["connection_attempts"] = 0
        self.assertTrue(any("connection_attempts" in e
                            for e in corner_session.validate_sidecar(sidecar)))
        sidecar = self.build()
        sidecar["frames"] = 99
        self.assertTrue(any("frame_times" in e
                            for e in corner_session.validate_sidecar(sidecar)))


class SessionStateTests(unittest.TestCase):
    def test_resume_skips_completed(self):
        cells = corner_session.smoke_test_cells()
        session = corner_session.new_session("smoke-test", "galaxy", "2", cells)
        with tempfile.TemporaryDirectory() as directory:
            corner_session.write_session(directory, session)
            loaded = corner_session.load_session(directory)
            self.assertEqual(len(corner_session.pending_cells(loaded, cells)), 4)
            corner_session.mark_cell(loaded, cells[0], "complete",
                                     result={"frames": 10})
            corner_session.write_session(directory, loaded)
            reloaded = corner_session.load_session(directory)
            pending = corner_session.pending_cells(reloaded, cells)
            self.assertEqual([c.sequence for c in pending], [2, 3, 4])

    def test_load_session_normalizes_legacy_gl_cell(self):
        cells = corner_session.smoke_test_cells()
        session = corner_session.new_session("smoke-test", "galaxy", "2", cells)
        session["cells"][2]["transport"] = "h264-gray"
        session["cells"][2]["key"] = session["cells"][2]["key"].replace(
            "h264-gl", "h264-gray")
        with tempfile.TemporaryDirectory() as directory:
            corner_session.write_session(directory, session)
            loaded = corner_session.load_session(directory)
            self.assertEqual(loaded["cells"][2]["transport"], "h264-gl")
            self.assertEqual(
                [c.sequence for c in corner_session.pending_cells(loaded, cells)],
                [1, 2, 3, 4],
            )

    def test_load_session_rejects_foreign_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(corner_session.SessionError):
                corner_session.load_session(directory)
            Path(directory, "session.json").write_text('{"purpose": "other"}')
            with self.assertRaises(corner_session.SessionError):
                corner_session.load_session(directory)

    def test_estimate_bytes(self):
        cells = corner_session.quality_cells(
            resolutions=((640, 480),), bitrates_mbps=(8,))
        # raw 640*480*30*5 + drift capped at 30 frames + 2 x 8Mbps x 5s
        expected = 640 * 480 * 30 * 5 + 640 * 480 * 30 + 2 * 8_000_000 * 5 // 8
        self.assertEqual(corner_session.estimate_bytes(cells, 5, 30), expected)
        sustained = corner_session.sustained_cells()
        self.assertEqual(corner_session.estimate_bytes(sustained, 60, 30), 0)


class ParsingTests(unittest.TestCase):
    def test_parse_subsets(self):
        self.assertEqual(
            corner_session.parse_resolutions("960x720,640x480"),
            ((640, 480), (960, 720)),
        )
        self.assertEqual(corner_session.parse_bitrates("8,2"), (2.0, 8.0))
        with self.assertRaises(ValueError):
            corner_session.parse_resolutions("1280x720")
        with self.assertRaises(ValueError):
            corner_session.parse_bitrates("0")


if __name__ == "__main__":
    unittest.main()
