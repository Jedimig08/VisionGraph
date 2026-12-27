import unittest
from unittest import mock

import evaluate


class EvaluateFrontDoorTests(unittest.TestCase):
    def test_check_dispatches_to_detection_test_unchanged(self):
        with mock.patch("video_detection_test.main", return_value=7) as main:
            result = evaluate.main(["check", "--mode", "geometric"])
        self.assertEqual(result, 7)
        main.assert_called_once_with(["--mode", "geometric"])

    def test_bench_dispatches_to_benchmark_unchanged(self):
        with mock.patch("benchmark.main", return_value=3) as main:
            result = evaluate.main(["bench", "--video"])
        self.assertEqual(result, 3)
        main.assert_called_once_with(["--video"])

    def test_help_and_no_args(self):
        self.assertEqual(evaluate.main(["--help"]), 0)
        self.assertEqual(evaluate.main([]), 2)

    def test_unknown_command(self):
        self.assertEqual(evaluate.main(["nope"]), 2)


if __name__ == "__main__":
    unittest.main()


class EvaluateBothTests(unittest.TestCase):
    def test_both_runs_bench_only_after_check_passes(self):
        with (
            mock.patch("video_detection_test.main", return_value=0) as check,
            mock.patch("benchmark.main", return_value=5) as bench,
        ):
            result = evaluate.main(
                ["both", "--mode", "geometric", "--fit", "pad"]
            )
        self.assertEqual(result, 5)
        check.assert_called_once_with(["--mode", "geometric", "--fit", "pad"])
        bench.assert_called_once_with(
            ["--video", "--mode", "geometric", "--fit", "pad"]
        )

    def test_both_skips_bench_when_check_fails(self):
        with (
            mock.patch("video_detection_test.main", return_value=1),
            mock.patch("benchmark.main") as bench,
        ):
            result = evaluate.main(["both", "--mode", "geometric"])
        self.assertEqual(result, 1)
        bench.assert_not_called()

    def test_both_separator_splits_arguments(self):
        with (
            mock.patch("video_detection_test.main", return_value=0) as check,
            mock.patch("benchmark.main", return_value=0) as bench,
        ):
            result = evaluate.main(
                ["both", "--mode", "geometric", "--", "--camera-id", "2"]
            )
        self.assertEqual(result, 0)
        check.assert_called_once_with(["--mode", "geometric"])
        bench.assert_called_once_with(["--camera-id", "2"])
