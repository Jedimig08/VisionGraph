"""Scoped instrumentation patching shared by the evaluation commands.

A :class:`ScopedPatches` set installs wrappers on the objects actually
called and restores every original on success, failure, and exception.
Installing the same target twice in one set, or nesting a set over an
already-wrapped target, is rejected clearly instead of silently stacking
wrappers.
"""

from __future__ import annotations


class ScopedPatches:
    """A set of attribute patches with guaranteed restoration."""

    def __init__(self):
        self._pending = []
        self._installed = []

    def add(self, owner, name, make_wrapper):
        """Queue ``owner.name`` to be replaced by ``make_wrapper(original)``."""
        if any(o is owner and n == name for o, n, _ in self._pending):
            raise RuntimeError(f"duplicate patch target: {owner!r}.{name}")
        self._pending.append((owner, name, make_wrapper))
        return self

    @property
    def installed(self):
        return bool(self._installed)

    def install(self):
        if self._installed:
            raise RuntimeError("patch set is already installed")
        try:
            for owner, name, make_wrapper in self._pending:
                original = getattr(owner, name)
                if getattr(original, "_evaluation_wrapped", False):
                    raise RuntimeError(
                        f"patch target already wrapped: {owner!r}.{name}"
                    )
                wrapper = make_wrapper(original)
                wrapper._evaluation_wrapped = True
                wrapper.__wrapped__ = original
                setattr(owner, name, wrapper)
                self._installed.append((owner, name, original))
        except BaseException:
            self.uninstall()
            raise
        return self

    def uninstall(self):
        while self._installed:
            owner, name, original = self._installed.pop()
            setattr(owner, name, original)

    def __enter__(self):
        return self.install()

    def __exit__(self, exc_type, exc, tb):
        self.uninstall()
        return False
