import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import remote_run


class TTYBuffer(io.StringIO):
    def isatty(self):
        return True


class DummyResult:
    def __init__(self, returncode=0):
        self.returncode = returncode


class ParserTests(unittest.TestCase):
    def test_default_action_is_detection(self):
        args = remote_run.build_parser().parse_args([])
        self.assertEqual(args.action, "detection")
        self.assertEqual(args.host, "zetoserver")
        self.assertEqual(args.remote_dir, "~/VisionGraph")
        self.assertEqual(args.forward, [])
        self.assertEqual(args.output, "videos/benchmark.csv")

    def test_forwarded_args_follow_action(self):
        args = remote_run.build_parser().parse_args(
            [
                "--host",
                "server",
                "--output",
                "out.csv",
                "benchmark",
                "--measure-video-seconds",
                "5",
            ]
        )
        self.assertEqual(args.action, "benchmark")
        self.assertEqual(args.forward, ["--measure-video-seconds", "5"])
        self.assertEqual(args.host, "server")
        self.assertEqual(args.output, "out.csv")


class CommandBuilderTests(unittest.TestCase):
    def make_args(self, **updates):
        values = {
            "host": "zetoserver",
            "remote_dir": "~/VisionGraph",
            "identity": None,
        }
        values.update(updates)
        return SimpleNamespace(**values)

    def test_remote_dir_expression(self):
        self.assertEqual(
            remote_run.remote_dir_expr("~/VisionGraph"),
            "$HOME/VisionGraph",
        )
        self.assertEqual(remote_run.remote_dir_expr("~"), "$HOME")
        self.assertEqual(
            remote_run.remote_dir_expr("/srv/My Project"),
            "'/srv/My Project'",
        )

    def test_detection_remote_command_quotes_forwarded_args(self):
        args = self.make_args()
        command = remote_run.build_remote_run_command(
            args,
            "detection",
            ["--res", "640x480", "--mode", "previous", "geometric"],
        )
        self.assertEqual(
            command,
            "cd $HOME/VisionGraph && .venv/bin/python "
            "video_detection_test.py --res 640x480 --mode previous geometric",
        )

    def test_detection_remote_command_defaults_to_all_cached(self):
        args = self.make_args()
        command = remote_run.build_remote_run_command(args, "detection", [])
        self.assertTrue(
            command.endswith("video_detection_test.py --all-cached")
        )
        command = remote_run.build_remote_run_command(
            args, "detection", ["--all-resolutions"]
        )
        self.assertTrue(
            command.endswith("video_detection_test.py --all-resolutions")
        )
        self.assertNotIn("--all-cached", command)

    def test_benchmark_remote_command_adds_video_and_output(self):
        args = self.make_args()
        command = remote_run.build_remote_run_command(
            args, "benchmark", ["--fit", "stretch"]
        )
        self.assertIn("rm -f -- videos/benchmark.csv", command)
        self.assertIn(
            ".venv/bin/python benchmark.py --video --fit stretch "
            "--output videos/benchmark.csv",
            command,
        )
        already_video = remote_run.build_remote_run_command(
            args, "benchmark", ["--video", "--camera-id", "2"]
        )
        self.assertEqual(already_video.count("--video"), 1)

    def test_benchmark_rejects_forwarded_output(self):
        args = self.make_args()
        for forward in (
            ["--output", "remote.csv"],
            ["--output=remote.csv"],
        ):
            with self.subTest(forward=forward), self.assertRaisesRegex(
                remote_run.RemoteRunError, "--output"
            ):
                remote_run.build_remote_run_command(
                    args, "benchmark", forward
                )

    def test_rsync_commands_exclude_code_and_sync_videos_separately(self):
        args = self.make_args()
        code = remote_run.build_rsync_command(args, videos=False)
        self.assertEqual(code[0], "rsync")
        self.assertIn("--delete", code)
        for pattern in (".git", ".venv", "videos", "__pycache__"):
            self.assertIn(pattern, code)
        self.assertEqual(code[-1], "zetoserver:~/VisionGraph/")
        self.assertEqual(code[-2], str(remote_run.REPO_ROOT) + "/")

        videos = remote_run.build_rsync_command(args, videos=True)
        self.assertNotIn("--exclude", videos)
        self.assertEqual(
            videos[-2], str(remote_run.REPO_ROOT / "videos") + "/"
        )
        self.assertEqual(videos[-1], "zetoserver:~/VisionGraph/videos/")

    def test_identity_is_passed_to_ssh_and_rsync(self):
        args = self.make_args(identity="/home/user/.ssh/key")
        ssh_command = remote_run.build_ssh_command(
            args, "echo ok", tty=True
        )
        self.assertEqual(ssh_command[:3], ["ssh", "-i", "/home/user/.ssh/key"])
        self.assertIn("-tt", ssh_command)
        self.assertEqual(ssh_command[-1], "echo ok")
        rsync_command = remote_run.build_rsync_command(args)
        self.assertIn("--rsh", rsync_command)
        self.assertIn("ssh -i /home/user/.ssh/key", rsync_command)

    def test_pull_command_and_setup_script(self):
        args = self.make_args()
        pull = remote_run.build_pull_command(
            args, "videos/benchmark.csv", "/tmp/out.csv"
        )
        self.assertEqual(
            pull[-2], "zetoserver:~/VisionGraph/videos/benchmark.csv"
        )
        self.assertEqual(pull[-1], "/tmp/out.csv")
        script = remote_run.build_setup_script("~/VisionGraph", "abc123")
        self.assertIn("cd $HOME/VisionGraph", script)
        self.assertIn("python3 -m venv .venv", script)
        self.assertIn(
            ".venv/bin/python -m pip install -r requirements-server.txt",
            script,
        )
        self.assertIn('import cv2, numpy', script)
        self.assertIn("abc123", script)

    def test_requirements_hash(self):
        digest = remote_run.requirements_hash()
        self.assertEqual(len(digest), 64)
        self.assertTrue((remote_run.REPO_ROOT / "requirements-server.txt").is_file())


class RunRemoteTests(unittest.TestCase):
    def test_detection_flow_calls_setup_sync_and_run(self):
        calls = []

        def fake_run(command, check=False):
            calls.append(command)
            return DummyResult(0)

        argv = [
            "--host",
            "server",
            "--remote-dir",
            "~/VisionGraph",
            "detection",
            "--res",
            "640x480",
        ]
        with mock.patch(
            "remote_run.subprocess.run", side_effect=fake_run
        ), redirect_stdout(io.StringIO()):
            code = remote_run.main(argv)
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 5)
        self.assertEqual(calls[0][0], "ssh")
        self.assertIn("mkdir -p -- $HOME/VisionGraph", calls[0][-1])
        self.assertEqual(calls[1][0], "rsync")
        self.assertIn("--exclude", calls[1])
        self.assertEqual(calls[2][0], "rsync")
        self.assertNotIn("--exclude", calls[2])
        self.assertEqual(calls[3][0], "ssh")
        self.assertIn("python3 -m venv .venv", calls[3][-1])
        self.assertEqual(calls[4][0], "ssh")
        self.assertNotIn("-tt", calls[4])
        self.assertIn("video_detection_test.py", calls[4][-1])
        self.assertNotIn("benchmark.py", calls[4][-1])

    def test_benchmark_flow_uses_tty_and_copies_csv_back(self):
        calls = []

        def fake_run(command, check=False):
            calls.append(command)
            return DummyResult(0)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "bench.csv"
            options = remote_run.build_parser().parse_args(
                [
                    "--host",
                    "server",
                    "--output",
                    str(output),
                    "benchmark",
                    "--fit",
                    "stretch",
                ]
            )
            stdout = TTYBuffer()
            with mock.patch(
                "remote_run.subprocess.run", side_effect=fake_run
            ), mock.patch.object(
                remote_run.sys,
                "stdin",
                SimpleNamespace(isatty=lambda: True),
            ), redirect_stdout(stdout):
                code = remote_run.run_remote(options)
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 6)
        self.assertIn("-tt", calls[4])
        self.assertIn("benchmark.py --video --fit stretch", calls[4][-1])
        self.assertIn("--output videos/benchmark.csv", calls[4][-1])
        self.assertEqual(calls[5][0], "rsync")
        self.assertEqual(
            calls[5][-2], "server:~/VisionGraph/videos/benchmark.csv"
        )
        self.assertEqual(calls[5][-1], str(output))
        self.assertIn(
            f"Benchmark CSV saved locally: {output}", stdout.getvalue()
        )

    def test_benchmark_failure_still_copies_csv_and_returns_remote_code(self):
        calls = []
        returncodes = [0, 0, 0, 0, 7, 0]

        def fake_run(command, check=False):
            calls.append(command)
            return DummyResult(returncodes.pop(0))

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "bench.csv"
            options = remote_run.build_parser().parse_args(
                ["--host", "server", "--output", str(output), "benchmark"]
            )
            with mock.patch(
                "remote_run.subprocess.run", side_effect=fake_run
            ), redirect_stdout(io.StringIO()):
                code = remote_run.run_remote(options)
        self.assertEqual(code, 7)
        self.assertEqual(len(calls), 6)
        self.assertEqual(calls[-1][0], "rsync")

    def test_dry_run_prints_without_calling_subprocess(self):
        stdout = io.StringIO()
        with mock.patch(
            "remote_run.subprocess.run",
            side_effect=AssertionError("must not run"),
        ), redirect_stdout(stdout):
            code = remote_run.main(
                [
                    "--host",
                    "server",
                    "--remote-dir",
                    "~/VisionGraph",
                    "--dry-run",
                    "detection",
                ]
            )
        self.assertEqual(code, 0)
        output = stdout.getvalue()
        self.assertIn("+ rsync -az", output)
        self.assertIn("+ ssh", output)
        self.assertIn("video_detection_test.py", output)

    def test_dry_run_reinstall_prints_venv_removal(self):
        stdout = io.StringIO()
        with mock.patch("remote_run.subprocess.run"), redirect_stdout(stdout):
            code = remote_run.main(
                [
                    "--host",
                    "server",
                    "--skip-sync",
                    "--reinstall",
                    "--dry-run",
                    "detection",
                ]
            )
        self.assertEqual(code, 0)
        output = stdout.getvalue()
        self.assertIn("rm -rf -- $HOME/VisionGraph/.venv", output)

    def test_forwarded_benchmark_output_is_rejected(self):
        stderr = io.StringIO()
        with mock.patch("remote_run.subprocess.run") as run_mock, redirect_stderr(
            stderr
        ):
            code = remote_run.main(
                ["benchmark", "--output", "remote.csv"]
            )
        self.assertEqual(code, 2)
        run_mock.assert_not_called()
        self.assertIn("--output", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
