"""Compatibility shim for ``vision.detection.subpixel``."""

import sys

from vision.detection import subpixel as _impl

sys.modules[__name__] = _impl
