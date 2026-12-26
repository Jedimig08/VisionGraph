"""Compatibility shim for ``vision.pipeline``."""

import sys

from vision import pipeline as _impl

sys.modules[__name__] = _impl
