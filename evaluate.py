"""One front door for the two evaluation tools.

``evaluate.py check ...`` runs the detection correctness gate
(``video_detection_test.py``); ``evaluate.py bench ...`` runs the
performance benchmark (``benchmark.py``).  Arguments after the
subcommand are passed through unchanged, so each tool keeps its own
flags, defaults, and meaning: check replays cached variants and
judges pass/fail, bench runs the real app path and times it,
including per-frame resizing.  The original commands keep working.

``evaluate.py both [check arguments...] -- [bench arguments...]``
runs check first and, only if it passes, bench afterwards -- never
in parallel, so benchmark timings are not distorted by the check
competing for CPU.  With no ``--`` separator, bench runs with
``--video`` plus any ``--video-dir``/``--marker-area``/``--fit``/``--mode``
given for check.
"""

import sys

USAGE = """usage: evaluate.py {check,bench,both} [tool arguments...]

  check   detection correctness gate (video_detection_test.py)
          e.g. evaluate.py check --mode geometric
  bench   performance benchmark (benchmark.py)
          e.g. evaluate.py bench --video
  both    check first, then bench only if check passes
          e.g. evaluate.py both --mode geometric
               evaluate.py both --mode geometric -- --video --fit pad

Arguments after check/bench go to that tool unchanged; for both,
arguments before `--` go to check and arguments after it to bench.
Use `evaluate.py check --help` or `evaluate.py bench --help`
for each tool's flags."""

_SHARED_BENCH_FLAGS = ("--video-dir", "--marker-area", "--fit", "--mode")


def _bench_args_from_check(check_args):
    bench_args = ["--video"]
    index = 0
    while index < len(check_args):
        flag = check_args[index]
        if flag in _SHARED_BENCH_FLAGS and index + 1 < len(check_args):
            bench_args.append(flag)
            index += 1
            while index < len(check_args) and not check_args[index].startswith("-"):
                bench_args.append(check_args[index])
                index += 1
                if flag != "--mode":
                    break
        else:
            index += 1
    return bench_args


def _run_both(rest):
    if "--" in rest:
        split = rest.index("--")
        check_args, bench_args = rest[:split], rest[split + 1 :]
    else:
        check_args = rest
        bench_args = _bench_args_from_check(check_args)

    import video_detection_test

    print("== evaluate both: check ==")
    result = video_detection_test.main(check_args)
    if result != 0:
        print("== evaluate both: check failed, bench not run ==")
        return result

    import benchmark

    print("== evaluate both: bench ==")
    return benchmark.main(bench_args)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return 0 if argv else 2
    command, rest = argv[0], argv[1:]
    if command == "check":
        import video_detection_test

        return video_detection_test.main(rest)
    if command == "bench":
        import benchmark

        return benchmark.main(rest)
    if command == "both":
        return _run_both(rest)
    print(f"evaluate.py: unknown command {command!r}\n\n{USAGE}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
