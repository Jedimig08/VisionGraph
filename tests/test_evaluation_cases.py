import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from evaluation import cases
from evaluation.patching import ScopedPatches


def fake_fixtures(
    *,
    metadata=None,
    probe=None,
    variants=(),
    targets=((640, 480), (960, 720)),
):
    metadata = metadata if metadata is not None else {"camera_id": "2"}
    probe = probe or {"resolution": (4000, 3000), "fps": 27.187}
    patches = [
        mock.patch.object(
            cases.video_fixtures, "load_metadata", return_value=metadata
        ),
        mock.patch.object(
            cases.video_fixtures,
            "metadata_marker_area",
            return_value=(210.0, 297.0),
        ),
        mock.patch.object(cases.video_fixtures, "probe_video", return_value=probe),
        mock.patch.object(
            cases.video_fixtures, "cached_variants", return_value=list(variants)
        ),
        mock.patch.object(
            cases.video_fixtures,
            "target_resolutions",
            return_value=list(targets),
        ),
    ]
    for patcher in patches:
        patcher.start()
    return patches


class ModeSpecTests(unittest.TestCase):
    def test_mode_specs_carry_flags_and_kwargs(self):
        self.assertEqual(cases.DEFAULT_MODES, ("previous", "previous-with-ROI", "geometric"))
        self.assertEqual(
            cases.mode_spec("geometric").flags,
            ("--roi-detection", "--geometric-detection"),
        )
        self.assertTrue(cases.mode_kwargs("geometric")["geometric_detection"])
        self.assertFalse(cases.mode_kwargs("previous")["roi_detection"])
        self.assertEqual(
            cases.MODES,
            tuple((spec.name, spec.flags) for spec in cases.MODE_SPECS),
        )

    def test_resolve_modes(self):
        self.assertEqual(cases.resolve_modes(None), cases.DEFAULT_MODES)
        self.assertEqual(cases.resolve_modes(["all"]), cases.DEFAULT_MODES)
        self.assertEqual(cases.resolve_modes("geometric"), ("geometric",))
        with self.assertRaises(ValueError):
            cases.resolve_modes(["all", "geometric"])
        with self.assertRaises(ValueError):
            cases.resolve_modes(["nope"])

    def test_rotation(self):
        names = [spec.name for spec in cases.rotated_mode_specs(1)]
        self.assertEqual(names, ["previous-with-ROI", "geometric", "previous"])
        names = [spec.name for spec in cases.rotated_mode_specs(3)]
        self.assertEqual(names, list(cases.DEFAULT_MODES))


class DiscoveryTests(unittest.TestCase):
    def tearDown(self):
        mock.patch.stopall()

    def test_cached_policy_native_plus_matching_fit_variants(self):
        variants = [
            SimpleNamespace(
                path=Path("videos/.downscaled/clip_640x480_pad.mp4"),
                target_size=(640, 480),
                fit="pad",
            ),
            SimpleNamespace(
                path=Path("videos/.downscaled/clip_640x480_crop.mp4"),
                target_size=(640, 480),
                fit="crop",
            ),
        ]
        fake_fixtures(variants=variants)
        result = cases.discover_video_cases(
            [Path("videos/clip.mp4")],
            policy=cases.POLICY_CACHED,
            modes=("geometric",),
            fit="pad",
        )
        self.assertEqual(
            [(case.target, case.replay) for case in result.cases],
            [
                ("4000x3000", Path("videos/clip.mp4")),
                ("640x480", Path("videos/.downscaled/clip_640x480_pad.mp4")),
            ],
        )
        self.assertIn("cached variants only", result.messages[0])
        self.assertIn("2 target resolution(s)", result.messages[-1])

    def test_cached_policy_warns_when_no_variants(self):
        fake_fixtures(variants=())
        result = cases.discover_video_cases(
            [Path("videos/clip.mp4")],
            policy=cases.POLICY_CACHED,
            modes=("geometric",),
        )
        self.assertEqual(len(result.cases), 1)
        self.assertTrue(
            any("only the native resolution" in m for m in result.messages)
        )

    def test_cached_policy_resolution_filter(self):
        variants = [
            SimpleNamespace(
                path=Path("videos/.downscaled/clip_640x480_pad.mp4"),
                target_size=(640, 480),
                fit="pad",
            )
        ]
        fake_fixtures(variants=variants)
        result = cases.discover_video_cases(
            [Path("videos/clip.mp4")],
            policy=cases.POLICY_CACHED,
            modes=("geometric",),
            res_filter={(640, 480)},
        )
        self.assertEqual([case.target for case in result.cases], ["640x480"])
        self.assertFalse(any("only the native" in m for m in result.messages))

    def test_advertised_policy_replay_is_none_and_order_kept(self):
        fake_fixtures()
        result = cases.discover_video_cases(
            [Path("videos/clip.mp4")],
            policy=cases.POLICY_ADVERTISED,
            modes=("geometric", "previous"),
            fit="pad",
        )
        self.assertEqual(
            [(case.target, case.mode) for case in result.cases],
            [
                ("640x480", "geometric"),
                ("640x480", "previous"),
                ("960x720", "geometric"),
                ("960x720", "previous"),
            ],
        )
        self.assertTrue(all(case.replay is None for case in result.cases))

    def test_marker_area_override_beats_sidecar(self):
        fake_fixtures()
        result = cases.discover_video_cases(
            [Path("videos/clip.mp4")],
            policy=cases.POLICY_ADVERTISED,
            modes=("geometric",),
            marker_area_override=(600, 400),
        )
        self.assertEqual(result.cases[0].marker_area, (600.0, 400.0))

    def test_benchmark_policy_camera_filter_and_rotation(self):
        fake_fixtures(metadata={"camera_id": "2", "requested_fps": 15})
        result = cases.discover_video_cases(
            [Path("videos/clip.mp4")],
            policy=cases.POLICY_BENCHMARK_VIDEO,
            fit="crop",
            camera_id="2",
            rotate_modes=True,
        )
        self.assertEqual(
            [case.mode for case in result.cases],
            [
                "previous",
                "previous-with-ROI",
                "geometric",
                "previous-with-ROI",
                "geometric",
                "previous",
            ],
        )
        self.assertTrue(all(case.video_fps == 15.0 for case in result.cases))
        self.assertEqual(result.messages, ())

    def test_benchmark_policy_no_matching_camera_raises(self):
        fake_fixtures(metadata={"camera_id": "2"})
        with self.assertRaisesRegex(cases.CaseDiscoveryError, "no eligible"):
            cases.discover_video_cases(
                [Path("videos/clip.mp4")],
                policy=cases.POLICY_BENCHMARK_VIDEO,
                camera_id="9",
                rotate_modes=True,
            )

    def test_no_targets_raises(self):
        fake_fixtures(targets=())
        with self.assertRaisesRegex(
            cases.CaseDiscoveryError, "no eligible resolutions"
        ):
            cases.discover_video_cases(
                [Path("videos/clip.mp4")],
                policy=cases.POLICY_ADVERTISED,
                modes=("geometric",),
            )

    def test_unknown_policy_raises(self):
        with self.assertRaises(ValueError):
            cases.discover_video_cases([], policy="everything")


class ScopedPatchesTests(unittest.TestCase):
    def test_restores_on_exception(self):
        owner = SimpleNamespace(value=lambda: "original")
        original = owner.value
        patches = ScopedPatches()
        patches.add(
            owner,
            "value",
            lambda orig: (lambda: "wrapped"),
        )
        with self.assertRaises(RuntimeError):
            with patches:
                self.assertEqual(owner.value(), "wrapped")
                raise RuntimeError("boom")
        self.assertIs(owner.value, original)

    def test_duplicate_and_nested_rejected(self):
        owner = SimpleNamespace(value=lambda: 1)
        patches = ScopedPatches()
        patches.add(owner, "value", lambda orig: orig)
        with self.assertRaises(RuntimeError):
            patches.add(owner, "value", lambda orig: orig)
        with patches:
            other = ScopedPatches()
            other.add(owner, "value", lambda orig: orig)
            with self.assertRaises(RuntimeError):
                other.install()
        self.assertFalse(patches.installed)


if __name__ == "__main__":
    unittest.main()
