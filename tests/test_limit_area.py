import tempfile
import unittest
from pathlib import Path

import limit_area


class LimitAreaTests(unittest.TestCase):
    def test_bounds_can_extend_beyond_the_marker_area(self):
        area = limit_area.LimitArea(-100, -50, 700, 450)

        self.assertTrue(area.contains(-100, 450))
        self.assertFalse(area.contains(-101, 450))
        self.assertFalse(area.contains(0, 451))

    def test_invalid_bounds_and_margin_are_rejected(self):
        with self.assertRaises(ValueError):
            limit_area.LimitArea(0, 0, 0, 400)
        with self.assertRaises(ValueError):
            limit_area.LimitArea(0, 0, 600, float("nan"))
        with self.assertRaises(ValueError):
            limit_area.LimitArea(0, 0, 600, 400, -1)

    def test_core_excludes_the_warning_band(self):
        area = limit_area.LimitArea(0, 0, 600, 400, 50)

        self.assertTrue(area.inside_core(100, 100))
        self.assertTrue(area.contains(10, 100))
        self.assertFalse(area.inside_core(10, 100))

    def test_default_fits_inside_the_marker_area(self):
        area = limit_area.default_for(600, 400, 20)

        self.assertEqual(area.bounds, (20, 20, 580, 380))
        self.assertEqual(area.margin_mm, 20)

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "limit_area.json"
            saved = limit_area.save(limit_area.LimitArea(10, 20, 590, 380, 15), path)

            self.assertEqual(saved, path)
            self.assertEqual(
                limit_area.load(path).to_dict(),
                limit_area.LimitArea(10, 20, 590, 380, 15).to_dict(),
            )

    def test_load_returns_none_when_missing_and_rejects_bad_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "limit_area.json"

            self.assertIsNone(limit_area.load(path))

            path.write_text("not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                limit_area.load(path)


if __name__ == "__main__":
    unittest.main()
