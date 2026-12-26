"""Compatibility shim for ``vision.tracking.pose``."""

import sys

from vision.tracking import pose as _impl

sys.modules[__name__] = _impl
