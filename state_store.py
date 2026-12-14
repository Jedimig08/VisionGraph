"""Runtime state and debug file helpers.

State lives in a per-user runtime directory rather than ``~/.config`` so the
worker and viewer never fight over a persisted file.  Writes are atomic so the
reader always sees a complete JSON document.
"""

import json
import os
import tempfile
from pathlib import Path


def runtime_dir():
    base = (
        os.environ.get("XDG_RUNTIME_DIR")
        or os.environ.get("TMPDIR")
        or tempfile.gettempdir()
    )
    return Path(base) / "visiongraph"


def default_state_path():
    return runtime_dir() / "vision_state.json"


def default_debug_path():
    return runtime_dir() / "debug.jpg"


def atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f"{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def write_state(path, payload):
    atomic_write_bytes(path, json.dumps(payload).encode("utf-8"))


class StateReader:
    """Read the state file, re-parsing only when it changes on disk."""

    def __init__(self, path):
        self.path = Path(path)
        self._key = None
        self._data = None

    def read(self):
        try:
            stat = self.path.stat()
        except OSError:
            return None
        key = (stat.st_mtime_ns, stat.st_size)
        if key == self._key:
            return self._data
        try:
            self._data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._data = None
        self._key = key
        return self._data
