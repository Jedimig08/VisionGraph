import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import corner_analyze as ca


def write_cell(session, sequence, role, transport, bitrate, frames):
    h, w = frames[0].shape
    stem = f"{sequence:02d}_{transport}"
    data_name = stem + ".gray"
    Path(session, data_name).write_bytes(b"".join(f.tobytes() for f in frames))
    sidecar = {
        "sequence": sequence,
        "role": role,
        "transport": transport,
        "bitrate_mbps": bitrate,
        "requested_resolution": f"{w}x{h}",
        "data_file": data_name,
        "frames": len(frames),
        "effective_fps": 28.0,
        "byte_count": 1_250_000,
        "elapsed_seconds": 10.0,
    }
    Path(session, stem + ".json").write_text(json.dumps(sidecar))


class TestCornerAnalyze(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.session = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        base = np.full((48, 64), 100, np.uint8)
        base[10:30, 10:30] = 200  # strong edge square
        noisy = [
            np.clip(base.astype(int) + rng.normal(0, 2, base.shape), 0, 255)
            .astype(np.uint8)
            for _ in range(10)
        ]
        write_cell(self.session, 1, "reference", "raw", None, noisy)
        write_cell(self.session, 2, "drift-check", "raw", None, noisy[:5])
        # near-lossless quality cell: tiny noise
        good = [
            np.clip(base.astype(int) + rng.normal(0, 2, base.shape), 0, 255)
            .astype(np.uint8)
            for _ in range(5)
        ]
        write_cell(self.session, 3, "quality", "h264-colour", 8.0, good)
        # damaged cell: heavy noise
        bad = [
            np.clip(base.astype(int) + rng.normal(0, 25, base.shape), 0, 255)
            .astype(np.uint8)
            for _ in range(5)
        ]
        write_cell(self.session, 4, "quality", "h264-gray", 2.0, bad)
        Path(self.session, "session.json").write_text("{}")

    def tearDown(self):
        self.tmp.cleanup()

    def test_psnr_identical_is_inf(self):
        ref = np.full((4, 4), 100.0)
        metrics = ca.frame_metrics(
            np.full((4, 4), 100, np.uint8), ref, np.ones((4, 4), bool)
        )
        self.assertEqual(metrics["psnr"], float("inf"))
        self.assertEqual(metrics["edge_mae"], 0.0)
        self.assertEqual(metrics["mean_offset"], 0.0)

    def test_constant_offset_is_not_codec_damage(self):
        ref = np.full((4, 4), 100.0)
        metrics = ca.frame_metrics(
            np.full((4, 4), 110, np.uint8), ref, np.ones((4, 4), bool)
        )
        self.assertEqual(metrics["mean_offset"], 10.0)
        self.assertLess(metrics["psnr"], 30.0)
        self.assertEqual(metrics["psnr_offset_corrected"], float("inf"))

    def test_actual_bitrate_from_sidecar_bytes(self):
        cell = {"byte_count": 1_250_000, "elapsed_seconds": 10.0}
        self.assertEqual(ca.actual_bitrate_mbps(cell), 1.0)
        self.assertIsNone(ca.actual_bitrate_mbps({}))

    def test_analyze_and_verdict(self):
        results = ca.analyze(self.session)
        data = results["resolutions"]["64x48"]
        self.assertIsNotNone(data["noise_floor"])
        cells = {c["transport"]: c for c in data["cells"]}
        self.assertGreater(
            cells["h264-colour"]["psnr_mean"], cells["h264-gray"]["psnr_mean"]
        )
        self.assertEqual(cells["h264-colour"]["actual_bitrate_mbps"], 1.0)
        self.assertIn("mean_offset", cells["h264-colour"])
        verdict = results["verdict"]["64x48"]
        self.assertEqual(verdict["h264-colour"]["min_bitrate_mbps"], 8.0)
        self.assertIsNone(verdict["h264-gray"])


if __name__ == "__main__":
    unittest.main()
