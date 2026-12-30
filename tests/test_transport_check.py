import json
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import camera_select
import machine_config
import transport_check as tc


class FakeSource:
    def __init__(self, frame, count=100):
        self.frame = frame
        self.count = count

    def read(self):
        if self.count <= 0:
            return None
        self.count -= 1
        return self.frame

    def close(self):
        pass


class ModeUrlTests(unittest.TestCase):
    def test_urls(self):
        base = "http://hub:8080"
        self.assertIn("grayscale=mono", tc.mode_url(base, "2", "mono", "960x720"))
        self.assertIn("grayscale=gl", tc.mode_url(base, "2", "gl", "960x720"))
        self.assertNotIn("grayscale", tc.mode_url(base, "2", "colour", "960x720"))
        self.assertIn("/gray-ws/2", tc.mode_url(base, "2", "raw", "960x720"))


class CheckModeTests(unittest.TestCase):
    def test_gray_verdict_and_spread(self):
        frame = np.full((8, 8, 3), 100, dtype=np.uint8)
        ticks = iter([0.0] + [0.1 * i for i in range(1, 200)])
        row = tc.check_mode(
            "mono", "ws://x", seconds=5.0,
            source_factory=lambda u: FakeSource(frame),
            stats={"grayscaleMode": "mono"},
            clock=lambda: next(ticks),
        )
        self.assertEqual(row["spread"], 0.0)
        self.assertEqual(row["verdict"], "gray ok")
        self.assertGreater(row["fps"], 0)

    def test_fake_gray_flagged(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        frame[:, :, 0] = 200
        row = tc.check_mode(
            "mono", "ws://x", seconds=0.05,
            source_factory=lambda u: FakeSource(frame),
            stats={"grayscaleMode": "mono"},
        )
        self.assertIn("NOT GRAY", row["verdict"])

    def test_mode_mismatch_flagged(self):
        self.assertIn(
            "mismatch",
            tc.verdict_for("gl", 0.0, {"grayscaleMode": "off"}),
        )

    def test_camerax_fallback_flagged_for_h264_modes(self):
        stats = {"h264Pipeline": "camerax", "grayscaleMode": "gl"}
        self.assertEqual(
            tc.verdict_for("gl", 0.0, stats),
            "gray ok; CameraX fallback",
        )
        self.assertEqual(
            tc.verdict_for(
                "colour",
                12.0,
                {"h264Pipeline": "camerax", "grayscaleMode": "off"},
            ),
            "colour ok; CameraX fallback",
        )

    def test_decoder_lag_flagged_when_encoded_far_above_decoded(self):
        verdict = tc.verdict_for(
            "colour", 40.0,
            {"h264Pipeline": "camera2-surface", "grayscaleMode": "off"},
            encoded_fps=29.9, decoded_fps=7.9,
        )
        self.assertIn("DECODER LAG encoded 29.9 decoded 7.9", verdict)

    def test_no_decoder_lag_when_decoded_keeps_up(self):
        verdict = tc.verdict_for(
            "gl", 0.0,
            {"h264Pipeline": "camera2-surface", "grayscaleMode": "gl"},
            encoded_fps=30.0, decoded_fps=29.9,
        )
        self.assertEqual(verdict, "gray ok")

    def test_raw_camerax_pipeline_is_not_fallback_warning(self):
        self.assertEqual(
            tc.verdict_for("raw", 0.0, {"h264Pipeline": "camerax"}),
            "raw ok",
        )

    def test_no_frames_and_unmeasured_spread_are_not_gray_ok(self):
        self.assertIn(
            "unmeasured",
            tc.verdict_for("mono", None, {"grayscaleMode": "mono"}),
        )
        self.assertNotIn(
            "gray ok",
            tc.verdict_for("mono", None, {"grayscaleMode": "mono"}),
        )
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        row = tc.check_mode(
            "gl", "ws://x", seconds=0.01,
            source_factory=lambda u: FakeSource(frame, count=0),
            stats={"grayscaleMode": "gl"},
        )
        self.assertEqual(row["fps"], 0.0)
        self.assertEqual(row["verdict"], "no frames")

    def test_stats_fetched_while_stream_is_active(self):
        frame = np.full((8, 8, 3), 100, dtype=np.uint8)
        active = []
        ticks = iter([0.0] + [0.1 * i for i in range(1, 200)])

        def source_factory(url):
            source = FakeSource(frame, count=50)
            original_read = source.read

            def read():
                active.append(True)
                return original_read()

            source.read = read
            return source

        def stats_fetch():
            self.assertTrue(active, "stats must be fetched during the stream")
            return {"h264Pipeline": "camera2-surface", "grayscaleMode": "mono"}

        row = tc.check_mode(
            "mono", "ws://x", seconds=5.0,
            source_factory=source_factory,
            stats_fetch=stats_fetch,
            clock=lambda: next(ticks),
        )
        self.assertEqual(row["pipeline"], "camera2-surface")
        self.assertEqual(row["grayscale_mode"], "mono")
        self.assertEqual(row["verdict"], "gray ok")


def make_row(mode, fps, spread=0.0, stats=None, resolution="960x720",
             frames=None):
    if stats is None:
        stats = {
            "h264Pipeline": "camera2-surface",
            "grayscaleMode": "off" if mode == "colour" else mode,
        }
    if fps <= 0:
        frames = 0 if frames is None else frames
    else:
        frames = 100 if frames is None else frames
    return {
        "mode": mode,
        "resolution": resolution,
        "frames": frames,
        "fps": fps,
        "encoded_fps": stats.get("encodedFps"),
        "decoded_fps": fps,
        "spread": spread if frames else None,
        "brightness": 100.0 if frames else None,
        "pipeline": stats.get("h264Pipeline"),
        "grayscale_mode": stats.get("grayscaleMode"),
        "locks": None,
        "stats": stats,
        "camerax_fallback": tc.stats_has_camerax_fallback(stats),
        "verdict": tc.verdict_for(mode, spread if frames else None, stats),
        "chosen": False,
    }


class ModeChoiceTests(unittest.TestCase):
    def test_galaxy_like_mono_not_gray_gl_within_cutoff(self):
        rows = [
            make_row("colour", 30.8, 18.5),
            make_row("mono", 30.4, 18.2),
            make_row("gl", 30.5, 0.0),
        ]
        self.assertEqual(tc.choose_mode_for_resolution(rows), "gl")
        self.assertIn("NOT GRAY", rows[1]["verdict"])

    def test_tcl_like_real_mono_fastest_gl_slow(self):
        rows = [
            make_row("colour", 19.2, 7.2),
            make_row("mono", 19.4, 0.0),
            make_row("gl", 9.8, 0.0),
        ]
        self.assertEqual(tc.choose_mode_for_resolution(rows), "mono")

    def test_mono_and_gl_within_cutoff_prefer_mono(self):
        rows = [
            make_row("colour", 30.0, 18.0),
            make_row("mono", 29.5, 0.0),
            make_row("gl", 29.9, 0.0),
        ]
        self.assertEqual(tc.choose_mode_for_resolution(rows), "mono")

    def test_mono_outside_cutoff_gl_inside(self):
        rows = [
            make_row("colour", 30.0, 18.0),
            make_row("mono", 28.9, 0.0),
            make_row("gl", 29.5, 0.0),
        ]
        self.assertEqual(tc.choose_mode_for_resolution(rows), "gl")

    def test_neither_gray_inside_cutoff_chooses_colour(self):
        rows = [
            make_row("colour", 30.0, 18.0),
            make_row("mono", 20.0, 0.0),
            make_row("gl", 21.0, 0.0),
        ]
        self.assertEqual(tc.choose_mode_for_resolution(rows), "color")

    def test_stats_mismatch_invalidates_mono_and_gl(self):
        mismatch = {"h264Pipeline": "camera2-surface", "grayscaleMode": "off"}
        rows = [
            make_row("colour", 30.0, 18.0),
            make_row("mono", 29.9, 0.0, stats=mismatch),
            make_row("gl", 29.8, 0.0),
        ]
        self.assertEqual(tc.choose_mode_for_resolution(rows), "gl")
        self.assertIn("mismatch", rows[1]["verdict"])

    def test_camerax_fallback_invalidates_even_good_fps_and_spread(self):
        fallback = {"h264Pipeline": "camerax", "grayscaleMode": "mono"}
        rows = [
            make_row("colour", 30.0, 18.0),
            make_row("mono", 30.0, 0.0, stats=fallback),
            make_row("gl", 29.9, 0.0),
        ]
        self.assertFalse(tc.mode_is_valid(rows[1]))
        self.assertIn("CameraX fallback", rows[1]["verdict"])
        self.assertEqual(tc.choose_mode_for_resolution(rows), "gl")

        all_fallback = [
            make_row(
                mode,
                30.0,
                0.0 if mode != "colour" else 18.0,
                stats={"h264Pipeline": "camerax", "grayscaleMode": "off" if mode == "colour" else mode},
            )
            for mode in tc.BENCHMARK_MODES
        ]
        self.assertIsNone(tc.choose_mode_for_resolution(all_fallback))

    def test_no_frames_or_unmeasured_spread_gives_no_choice(self):
        rows = [make_row(mode, 0.0) for mode in tc.BENCHMARK_MODES]
        self.assertIsNone(tc.choose_mode_for_resolution(rows))
        unmeasured = [
            make_row("colour", 30.0, 18.0),
            make_row("mono", 30.0, None),
            make_row("gl", 30.0, None),
        ]
        self.assertEqual(tc.choose_mode_for_resolution(unmeasured), "color")


class DefaultResolutionTests(unittest.TestCase):
    def test_highest_pixel_count_above_15_fps(self):
        rows = []
        modes = {}
        for resolution, fps, mode in (
            ("640x480", 30.0, "gl"),
            ("960x720", 30.0, "gl"),
            ("4000x3000", 14.0, "gl"),
            ("1920x1440", 20.0, "mono"),
        ):
            modes[resolution] = mode
            rows.append(make_row(mode, fps, resolution=resolution))
        self.assertEqual(
            tc.pick_default_resolution(modes, rows), ("1920x1440", True)
        )

    def test_tie_break_by_width_then_height(self):
        modes = {"1280x720": "gl", "960x960": "mono"}
        rows = [
            make_row("gl", 20.0, resolution="1280x720"),
            make_row("mono", 20.0, resolution="960x960"),
        ]
        self.assertEqual(
            tc.pick_default_resolution(modes, rows), ("1280x720", True)
        )

    def test_fallback_when_nothing_exceeds_15_fps(self):
        modes = {"640x480": "gl", "960x720": "mono"}
        rows = [
            make_row("gl", 12.0, resolution="640x480"),
            make_row("mono", 9.8, resolution="960x720"),
        ]
        self.assertEqual(
            tc.pick_default_resolution(modes, rows), ("640x480", False)
        )
        with mock.patch.object(tc, "format_benchmark_table", return_value="TABLE"):
            summary = tc.format_benchmark_summary(
                rows, modes, "640x480", False, 30,
                config_path=Path("/tmp/machine.json"),
            )
        self.assertIn("Warning: no resolution exceeded 15 fps", summary)
        self.assertIn("640x480 @ 30 fps requested, mode gl", summary)


CAMERAS = [
    {
        "id": "2",
        "facing": "Back",
        "supportedResolutions": [
            {"width": 960, "height": 720},
            {"width": 640, "height": 480},
            {"width": 960, "height": 720},
        ],
    }
]


def test_benchmark_resolutions_dedupe_and_do_not_invent():
    assert tc.benchmark_resolutions(CAMERAS[0]) == ["960x720", "640x480"]


def test_benchmark_sweep_uses_scaled_bitrate_and_no_raw():
    seen = []
    fake_stats = {"h264Pipeline": "camera2-surface", "grayscaleMode": "off"}

    def fake_check(mode, url, seconds, stats_fetch, source_factory):
        seen.append((mode, url, seconds, stats_fetch()))
        fps = 25.0 if mode == "colour" else (24.5 if mode == "mono" else 24.8)
        spread = 18.0 if mode == "colour" else 0.0
        stats = dict(fake_stats, grayscaleMode="off" if mode == "colour" else mode)
        return make_row(mode, fps, spread, stats=stats, resolution="960x720")

    rows = tc.benchmark_sweep(
        "http://hub:8080", "2", ["960x720"],
        fps=30, seconds=8.0,
        check=fake_check,
        stats_fetch=lambda: fake_stats,
    )
    assert [row["mode"] for row in rows] == ["colour", "mono", "gl"]
    assert len(seen) == 3
    expected_bitrate = camera_select.scaled_bitrate(960, 720, 30)
    for mode, url, seconds, _ in seen:
        assert seconds == 8.0
        assert f"bitrate={expected_bitrate}" in url
        assert f"res=960x720&fps=30" in url
        assert ("grayscale=" + mode) in url if mode != "colour" else "grayscale" not in url
    assert all(row["bitrate"] == expected_bitrate for row in rows)
    assert tc.choose_modes(rows) == {"960x720": "mono"}
    assert [row["chosen"] for row in rows] == [False, True, False]


def test_benchmark_sweep_explicit_bitrate_override():
    urls = []
    fake_stats = {"h264Pipeline": "camera2-surface", "grayscaleMode": "off"}

    def fake_check(mode, url, seconds, stats_fetch, source_factory):
        urls.append(url)
        return make_row(mode, 20.0, 0.0 if mode != "colour" else 10.0,
                        stats=dict(fake_stats, grayscaleMode="off" if mode == "colour" else mode))

    tc.benchmark_sweep(
        "http://hub:8080", "2", ["640x480"],
        check=fake_check, stats_fetch=lambda: fake_stats, bitrate=12_000_000,
    )
    assert len(urls) == 3
    assert all("bitrate=12000000" in url for url in urls)


def test_main_benchmark_write_config_only_when_requested(tmp_path, monkeypatch, capsys):
    import camera_select

    config_path = tmp_path / "machine.json"
    monkeypatch.setattr(machine_config, "CONFIG_PATH", config_path)
    monkeypatch.setattr(camera_select, "get_cameras", lambda: CAMERAS)
    fake_stats = {"h264Pipeline": "camera2-surface", "grayscaleMode": "off"}

    def fake_check(mode, url, seconds, stats_fetch, source_factory):
        resolution = url.split("res=")[1].split("&")[0]
        fps = 25.0 if mode == "colour" else (24.5 if mode == "mono" else 24.8)
        spread = 18.0 if mode == "colour" else 0.0
        stats = dict(fake_stats, grayscaleMode="off" if mode == "colour" else mode)
        return make_row(mode, fps, spread, stats=stats, resolution=resolution)

    monkeypatch.setattr(tc, "check_mode", fake_check)
    monkeypatch.setattr(tc, "fetch_stats", lambda *a, **kw: fake_stats)

    code = tc.main(["--benchmark", "--camera-id", "2", "--fps", "30"])
    assert code == 0
    assert not config_path.exists()
    out = capsys.readouterr().out
    assert "Chosen:" in out and "960x720 -> mono" in out
    assert "Default: 960x720 @ 30 fps requested, mode mono" in out
    assert "(not written)" in out

    code = tc.main(["--benchmark", "--write-config", "--camera-id", "2"])
    assert code == 0
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    assert payload["stream_setup"] == {"resolution": "960x720", "fps": 30}
    assert payload["stream_modes_by_resolution"] == {
        "960x720": "mono", "640x480": "mono"
    }
    assert "written" in capsys.readouterr().out


def test_main_benchmark_subset_write_merges_existing_modes(tmp_path, monkeypatch, capsys):
    config_path = tmp_path / "machine.json"
    config_path.write_text(json.dumps({
        "camera_id": "2",
        "stream_setup": {"resolution": "1920x1440", "fps": 30},
        "stream_modes_by_resolution": {
            "640x480": "gl",
            "960x720": "gl",
            "1920x1440": "gl",
        },
    }), encoding="utf-8")
    monkeypatch.setattr(machine_config, "CONFIG_PATH", config_path)
    fake_stats = {"h264Pipeline": "camera2-surface", "grayscaleMode": "off"}

    def fake_check(mode, url, seconds, stats_fetch, source_factory):
        resolution = url.split("res=")[1].split("&")[0]
        fps = 25.0 if mode == "colour" else (24.5 if mode == "mono" else 24.8)
        spread = 18.0 if mode == "colour" else 0.0
        stats = dict(fake_stats, grayscaleMode="off" if mode == "colour" else mode)
        return make_row(mode, fps, spread, stats=stats, resolution=resolution)

    monkeypatch.setattr(tc, "check_mode", fake_check)
    monkeypatch.setattr(tc, "fetch_stats", lambda *a, **kw: fake_stats)

    code = tc.main([
        "--benchmark", "--write-config", "--camera-id", "2",
        "--resolutions", "960x720",
    ])

    assert code == 0
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    assert payload["stream_setup"] == {"resolution": "1920x1440", "fps": 30}
    assert payload["stream_modes_by_resolution"] == {
        "640x480": "gl",
        "960x720": "mono",
        "1920x1440": "gl",
    }
    assert "Default: 1920x1440 @ 30 fps requested, mode gl" in capsys.readouterr().out


def test_main_benchmark_all_failed_cells_does_not_write_config(tmp_path, monkeypatch, capsys):
    import camera_select

    config_path = tmp_path / "machine.json"
    monkeypatch.setattr(machine_config, "CONFIG_PATH", config_path)
    monkeypatch.setattr(camera_select, "get_cameras", lambda: CAMERAS)
    monkeypatch.setattr(
        tc, "check_mode",
        lambda mode, url, seconds, stats_fetch, source_factory: make_row(
            mode, 0.0, resolution=url.split("res=")[1].split("&")[0]
        ),
    )
    monkeypatch.setattr(tc, "fetch_stats", lambda *a, **kw: {})

    code = tc.main(["--benchmark", "--write-config", "--camera-id", "2"])
    assert code == 1
    assert not config_path.exists()
    assert "no valid mode" in capsys.readouterr().err


def test_main_benchmark_failed_cell_does_not_crash_sweep(tmp_path, monkeypatch, capsys):
    import camera_select

    config_path = tmp_path / "machine.json"
    monkeypatch.setattr(machine_config, "CONFIG_PATH", config_path)
    monkeypatch.setattr(camera_select, "get_cameras", lambda: CAMERAS)
    fake_stats = {"h264Pipeline": "camera2-surface", "grayscaleMode": "off"}

    def flaky_check(mode, url, seconds, stats_fetch, source_factory):
        if mode == "gl":
            raise RuntimeError("socket dropped")
        return make_row(
            mode, 25.0, 18.0 if mode == "colour" else 0.0,
            stats=dict(fake_stats, grayscaleMode="off" if mode == "colour" else mode),
            resolution=url.split("res=")[1].split("&")[0],
        )

    monkeypatch.setattr(tc, "check_mode", flaky_check)
    monkeypatch.setattr(tc, "fetch_stats", lambda *a, **kw: fake_stats)

    code = tc.main(["--benchmark", "--write-config", "--camera-id", "2"])
    assert code == 0
    assert "error: socket dropped" in capsys.readouterr().out
    assert json.loads(config_path.read_text(encoding="utf-8"))[
        "stream_modes_by_resolution"
    ] == {"960x720": "mono", "640x480": "mono"}


def test_benchmark_table_shows_encoded_and_decoded_fps():
    row = make_row(
        "colour", 7.9, 40.0,
        stats={
            "h264Pipeline": "camera2-surface",
            "grayscaleMode": "off",
            "encodedFps": 29.9,
        },
        resolution="4000x3000",
    )
    row["verdict"] = tc.verdict_for(
        "colour", 40.0, row["stats"], encoded_fps=29.9, decoded_fps=7.9
    )
    table = tc.format_benchmark_table([row])
    assert "enc_fps" in table and "dec_fps" in table
    assert "29.9" in table and "7.9" in table
    assert "DECODER LAG" in table
