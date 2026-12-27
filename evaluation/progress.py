"""Shared terminal progress mechanics for the evaluation commands.

Only the rendering mechanics live here: TTY detection, redraw interval,
live-block clear/redraw, the elapsed/ETA progress line, and clock
formatting.  Stage lines, result lines, and summaries stay in the adapters
because detection progress is driven by bootstrap/measuring video time
while benchmark progress is driven by calibration/measurement time.
"""

from __future__ import annotations

import sys
import time


def format_clock(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def format_summary(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60}m{seconds % 60:02d}s"


class LiveProgress:
    """Base class handling live redraw; subclasses supply the lines."""

    def __init__(
        self,
        stream=None,
        clock=time.monotonic,
        tty_interval=0.5,
        plain_interval=5.0,
    ):
        self.stream = stream if stream is not None else sys.stdout
        try:
            self.tty = bool(self.stream.isatty())
        except (AttributeError, ValueError):
            self.tty = False
        self.clock = clock
        self.tty_interval = float(tty_interval)
        self.plain_interval = float(plain_interval)
        self.total = 0
        self.start_time = None
        self.current = None
        self.last_render = 0.0
        self.block_active = False
        self.block_lines = 0

    def _write(self, text):
        self.stream.write(text)
        try:
            self.stream.flush()
        except (AttributeError, ValueError):
            pass

    def _interval(self):
        return self.tty_interval if self.tty else self.plain_interval

    def _begin(self, index, total, item):
        self.total = total
        self.current = (index, item)
        self.last_render = 0.0
        self.render(None, force=True)

    def tick(self, state):
        self.render(state, force=False)

    def render(self, state, force=False):
        if self.current is None:
            return
        now = self.clock()
        if not force and now - self.last_render < self._interval():
            return
        self.last_render = now
        index, item = self.current
        if self.tty:
            lines = [
                self._progress_line(index, state, now),
                self._stage_line(index, item, state, now),
            ]
            self._render_live(lines)
        else:
            self._write(self._stage_line(index, item, state, now) + "\n")

    def _finish(self, index, total, row):
        if self.tty:
            self._clear_live()
        self.current = None
        self.last_render = 0.0
        self._write(self._result_line(index, total, row) + "\n")

    def _progress_line(self, index, state, now):
        completed = index - 1
        fraction = self._fraction(state, now)
        overall = (completed + fraction) / self.total if self.total else 0.0
        percent = int(overall * 100)
        filled = int(round(overall * 10))
        bar = "\u2588" * filled + "\u2591" * (10 - filled)
        elapsed = now - self.start_time if self.start_time is not None else 0.0
        eta = elapsed / overall - elapsed if overall > 0 else 0.0
        return (
            f"[{bar}] {percent:3d}% {index}/{self.total} "
            f"elapsed {format_clock(elapsed)} ETA {format_clock(eta)}"
        )

    def _summary_line(self, passed, failed):
        elapsed = (
            self.clock() - self.start_time if self.start_time is not None else 0.0
        )
        return (
            "=" * 16
            + f" {passed} passed, {failed} failed in {format_summary(elapsed)} "
            + "=" * 16
            + "\n"
        )

    def _render_live(self, lines):
        if self.block_active:
            self._write(f"\x1b[{self.block_lines}A")
        for line in lines:
            self._write("\x1b[2K" + line + "\n")
        self.block_lines = len(lines)
        self.block_active = True

    def _clear_live(self):
        if not self.block_active:
            return
        self._write(f"\x1b[{self.block_lines}A")
        for _ in range(self.block_lines):
            self._write("\x1b[2K\n")
        self._write(f"\x1b[{self.block_lines}A")
        self.block_active = False
        self.block_lines = 0

    # Hooks supplied by the adapters.
    def _fraction(self, state, now):  # pragma: no cover - overridden
        return 0.0

    def _stage_line(self, index, item, state, now):  # pragma: no cover
        raise NotImplementedError

    def _result_line(self, index, total, row):  # pragma: no cover
        raise NotImplementedError
