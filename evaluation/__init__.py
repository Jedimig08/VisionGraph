"""Shared evaluation engine for the benchmark and merged pass.

``evaluate.py`` is the one evaluation tool: timing/CSV through the real
``visiongraph.py`` path, live camera support, cached-variant replay in
video mode, and -- with ``--verdict`` (``evaluate.py``) -- the
correctness verdict from the same frames.  This package owns the shared
machinery: mode definitions, recorded-video case discovery, progress
rendering, scoped instrumentation patching, observations, and verdict
rules.
"""
