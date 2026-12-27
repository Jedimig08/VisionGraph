"""Sync VisionGraph to a remote server and run video checks there.

The launcher provisions a dedicated Python environment on the SSH host, copies
the working tree and local video fixtures, then runs either the untimed
detection checks or the video benchmark with live terminal output.
"""

from __future__ import annotations

import argparse
import hashlib
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_HOST = "zetoserver"
DEFAULT_REMOTE_DIR = "~/VisionGraph"
DEFAULT_LOCAL_OUTPUT = "videos/benchmark.csv"
REMOTE_BENCHMARK_OUTPUT = "videos/benchmark.csv"
SERVER_REQUIREMENTS = "requirements-server.txt"
ACTIONS = ("detection", "benchmark")
CODE_EXCLUDES = (
    ".git",
    ".venv",
    "videos",
    "__pycache__",
    "*.pyc",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
)


class RemoteRunError(RuntimeError):
    """A launcher, SSH, rsync, or remote setup problem."""


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Sync VisionGraph to a remote host and run video tests there. "
            "Launcher options go before the action; arguments after the action "
            "are forwarded to the selected VisionGraph script."
        )
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"SSH host alias or address (default {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--remote-dir",
        default=DEFAULT_REMOTE_DIR,
        help=f"remote checkout directory (default {DEFAULT_REMOTE_DIR})",
    )
    parser.add_argument(
        "--identity",
        help="optional SSH private key path passed to ssh and rsync",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_LOCAL_OUTPUT,
        help=(
            "local destination for the benchmark CSV, when running benchmark "
            f"(default {DEFAULT_LOCAL_OUTPUT})"
        ),
    )
    parser.add_argument(
        "--skip-videos",
        action="store_true",
        help="do not sync the local videos folder to the server",
    )
    parser.add_argument(
        "--skip-sync",
        action="store_true",
        help="skip code and video syncing; use files already on the server",
    )
    parser.add_argument(
        "--reinstall",
        action="store_true",
        help="delete and rebuild the remote .venv before running",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the SSH/rsync commands without running them",
    )
    parser.add_argument(
        "action",
        nargs="?",
        choices=ACTIONS,
        default="detection",
        help="what to run on the server (default detection)",
    )
    parser.add_argument(
        "forward",
        nargs=argparse.REMAINDER,
        help="arguments forwarded to video_detection_test.py or benchmark.py",
    )
    return parser


def remote_dir_expr(remote_dir):
    text = str(remote_dir)
    if text == "~":
        return "$HOME"
    if text.startswith("~/"):
        rest = text[2:]
        return "$HOME/" + shlex.quote(rest) if rest else "$HOME"
    return shlex.quote(text)


def ssh_prefix(args):
    command = ["ssh"]
    if args.identity:
        command.extend(["-i", str(args.identity)])
    command.extend(["-o", "ConnectTimeout=10"])
    return command


def build_ssh_command(args, remote_command, tty=False):
    command = ssh_prefix(args)
    if tty:
        command.append("-tt")
    command.extend([str(args.host), remote_command])
    return command


def _rsync_command(args):
    command = ["rsync", "-az"]
    if args.identity:
        command.extend(
            ["--rsh", shlex.join(["ssh", "-i", str(args.identity)])]
        )
    return command


def build_rsync_command(args, *, videos=False, delete=True):
    command = _rsync_command(args)
    if delete:
        command.append("--delete")
    if not videos:
        for pattern in CODE_EXCLUDES:
            command.extend(["--exclude", pattern])
        source = str(REPO_ROOT) + "/"
    else:
        videos_dir = REPO_ROOT / "videos"
        source = str(videos_dir) + "/"
    remote_root = str(args.remote_dir).rstrip("/") or "/"
    remote_suffix = "videos/" if videos else ""
    destination = f"{args.host}:{remote_root}/{remote_suffix}"
    command.extend([source, destination])
    return command


def build_pull_command(args, remote_relative_path, local_path):
    local = Path(local_path)
    remote_root = str(args.remote_dir).rstrip("/") or "/"
    remote = f"{args.host}:{remote_root}/{remote_relative_path.lstrip('/')}"
    command = _rsync_command(args)
    command.extend([remote, str(local)])
    return command


def requirements_hash():
    path = REPO_ROOT / SERVER_REQUIREMENTS
    if not path.is_file():
        raise RemoteRunError(f"missing {SERVER_REQUIREMENTS} in {REPO_ROOT}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_setup_script(remote_dir, req_hash):
    directory = remote_dir_expr(remote_dir)
    return (
        "set -eu\n"
        f"cd {directory}\n"
        "if [ ! -x .venv/bin/python ]; then\n"
        "  python3 -m venv .venv\n"
        "fi\n"
        "if [ \"$(cat .venv/.visiongraph-requirements.sha256 "
        "2>/dev/null || true)\" != "
        f"\"{req_hash}\" ]; then\n"
        "  .venv/bin/python -m pip install --upgrade pip\n"
        f"  .venv/bin/python -m pip install -r {SERVER_REQUIREMENTS}\n"
        "  printf '%s\\n' "
        f"\"{req_hash}\" > .venv/.visiongraph-requirements.sha256\n"
        "fi\n"
        ".venv/bin/python -c \"import cv2, numpy\"\n"
    )


def _has_option(tokens, name):
    return any(token == name or token.startswith(name + "=") for token in tokens)


def _validate_forward(action, forward):
    if action == "benchmark" and _has_option(forward, "--output"):
        raise RemoteRunError(
            "do not forward --output to benchmark.py; use the launcher's "
            "--output before the action to choose the local CSV destination"
        )


def build_remote_run_command(args, action, forward):
    forward = [str(token) for token in forward]
    _validate_forward(action, forward)
    directory = remote_dir_expr(args.remote_dir)
    if action == "benchmark":
        if "--video" not in forward:
            forward = ["--video", *forward]
        forward.extend(["--output", REMOTE_BENCHMARK_OUTPUT])
        script = "benchmark.py"
        remove = f"rm -f -- {shlex.quote(REMOTE_BENCHMARK_OUTPUT)} && "
    else:
        script = "video_detection_test.py"
        remove = ""
        if not (
            _has_option(forward, "--res")
            or _has_option(forward, "--all-cached")
            or _has_option(forward, "--all-resolutions")
        ):
            forward = ["--all-cached", *forward]
    forwarded = " ".join(shlex.quote(token) for token in forward)
    command = f"cd {directory} && {remove}.venv/bin/python {script}"
    if forwarded:
        command += " " + forwarded
    return command


def _print_command(command):
    print("+ " + shlex.join(str(part) for part in command), flush=True)


def run_checked(command, description, dry_run=False):
    print(f"[remote_run] {description}", flush=True)
    if dry_run:
        _print_command(command)
        return
    try:
        result = subprocess.run(command, check=False)
    except FileNotFoundError as exc:
        raise RemoteRunError(f"{command[0]} not found: {exc}") from exc
    if result.returncode != 0:
        raise RemoteRunError(
            f"{description} failed with exit code {result.returncode}"
        )


def run_streaming(command, description, dry_run=False):
    print(f"[remote_run] {description}", flush=True)
    if dry_run:
        _print_command(command)
        return 0
    try:
        return subprocess.run(command, check=False).returncode
    except FileNotFoundError as exc:
        raise RemoteRunError(f"{command[0]} not found: {exc}") from exc


def run_remote(args):
    action = args.action or "detection"
    forward = list(args.forward)
    _validate_forward(action, forward)
    req_hash = requirements_hash()
    directory = remote_dir_expr(args.remote_dir)

    if args.reinstall:
        run_checked(
            build_ssh_command(
                args,
                f"rm -rf -- {directory}/.venv",
            ),
            f"removing remote virtualenv on {args.host}",
            dry_run=args.dry_run,
        )

    if not args.skip_sync:
        run_checked(
            build_ssh_command(
                args,
                f"mkdir -p -- {directory}",
            ),
            f"creating remote directory on {args.host}",
            dry_run=args.dry_run,
        )
        run_checked(
            build_rsync_command(args, videos=False),
            f"syncing code to {args.host}",
            dry_run=args.dry_run,
        )
        if not args.skip_videos:
            run_checked(
                build_rsync_command(args, videos=True),
                f"syncing videos to {args.host}",
                dry_run=args.dry_run,
            )

    setup_script = build_setup_script(args.remote_dir, req_hash)
    run_checked(
        build_ssh_command(args, setup_script),
        f"setting up Python environment on {args.host}",
        dry_run=args.dry_run,
    )

    remote_command = build_remote_run_command(args, action, forward)
    use_tty = sys.stdin.isatty() and sys.stdout.isatty()
    exit_code = run_streaming(
        build_ssh_command(args, remote_command, tty=use_tty),
        f"running {action} on {args.host}",
        dry_run=args.dry_run,
    )

    if action == "benchmark":
        local_output = Path(args.output)
        parent = local_output.parent
        if not args.dry_run:
            parent.mkdir(parents=True, exist_ok=True)
        pull_command = build_pull_command(
            args, REMOTE_BENCHMARK_OUTPUT, local_output
        )
        print(
            f"[remote_run] copying benchmark CSV to {local_output}",
            flush=True,
        )
        if args.dry_run:
            _print_command(pull_command)
        else:
            try:
                pull_result = subprocess.run(pull_command, check=False)
            except FileNotFoundError as exc:
                raise RemoteRunError(f"rsync not found: {exc}") from exc
            if pull_result.returncode != 0:
                print(
                    "warning: could not copy benchmark CSV back from "
                    f"{args.host}",
                    file=sys.stderr,
                )
                if exit_code == 0:
                    exit_code = pull_result.returncode or 1
            else:
                print(f"Benchmark CSV saved locally: {local_output}", flush=True)

    return exit_code


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_remote(args)
    except RemoteRunError as exc:
        print(f"remote_run: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
