"""Optional C accelerator for subpixel corner refinement.

Loads native/librefine.so (built from native/refine.c) when present and
exposes refine_corners_c() with the same maths as the Python refinement
in subpixel.py. Returns None when the library is missing or fails, so
callers fall back to the Python implementation. Corners were verified
identical to Python within ~1e-5px (matching OpenCV remap float32
coordinates is required; see native/refine.c).
"""
from __future__ import annotations

import ctypes
import os

import numpy as np

_lib = None
_tried = False


def _load():
    global _lib, _tried
    if _tried:
        return _lib
    _tried = True
    candidates = [
        os.environ.get("VISIONGRAPH_REFINE_LIB", ""),
        os.path.join(os.path.dirname(__file__), "..", "..", "native", "librefine.so"),
        os.path.expanduser("~/librefine.so"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            try:
                lib = ctypes.CDLL(path)
                lib.refine.restype = ctypes.c_int
                lib.refine.argtypes = (
                    [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                     ctypes.c_int]
                    + [ctypes.c_double] * 3
                    + [ctypes.c_int]
                    + [ctypes.c_double] * 4
                    + [ctypes.c_void_p] * 3
                )
                _lib = lib
                return _lib
            except OSError:
                continue
    return None


def refine_corners_c(gray, corners, config):
    """Return (corners, rms, edge_rms) or None to fall back to Python."""
    lib = _load()
    if lib is None:
        return None
    image = np.ascontiguousarray(gray, dtype=np.float32)
    if image.ndim != 2:
        return None
    points = np.ascontiguousarray(corners, dtype=np.float64).reshape(-1, 2)
    if points.shape != (4, 2):
        return None
    out = np.empty(8, dtype=np.float64)
    rms = np.empty(1, dtype=np.float64)
    edge_rms = np.empty(4, dtype=np.float64)
    ok = lib.refine(
        image.ctypes.data, image.shape[1], image.shape[0], points.ctypes.data,
        int(config.samples_per_edge), float(config.search_radius_px),
        float(config.scan_step_px), float(config.min_gradient),
        int(config.min_inliers_per_edge), float(config.max_fit_error_px),
        float(config.max_corner_shift_px), float(config.edge_margin),
        float(config.min_edge_length_px),
        out.ctypes.data, rms.ctypes.data, edge_rms.ctypes.data,
    )
    if not ok:
        return None
    return out.reshape(4, 2), float(rms[0]), tuple(float(v) for v in edge_rms)
