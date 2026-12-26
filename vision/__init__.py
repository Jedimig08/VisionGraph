"""VisionGraph computer-vision package.

Subpackages:
- ``vision.detection``: ArUco, geometric, and subpixel marker detection.
- ``vision.tracking``: calibration, marker tracking, and pose estimation.
- ``vision.pipeline``: platform-independent frame pipeline.
- ``vision.roi``: region-of-interest helpers.

Top-level ``marker_tracking``, ``pipeline``, ``pose_estimator``, and
``subpixel_refiner`` modules remain as compatibility shims for older external
scripts; new code should import from ``vision.*``.
"""
