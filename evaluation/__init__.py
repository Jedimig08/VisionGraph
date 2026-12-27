"""Shared evaluation engine for the detection test and the benchmark.

The two commands stay separate: ``video_detection_test.py`` is the
correctness gate and ``benchmark.py`` is the performance tool.  This package
owns only the machinery they genuinely share -- mode definitions, recorded
video case discovery, progress rendering, scoped instrumentation patching,
and the direct recorded-video replay observations.  Defaults, verdicts,
timing semantics, and CSV output stay in the command adapters.
"""
