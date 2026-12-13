"""Unified pose snapshot schema shared by the phone worker and web viewer."""

import time


def empty_pose(reason="not started"):
    return {
        "valid": False,
        "reason": reason,
        "x_mm": None,
        "y_mm": None,
        "angle_deg": None,
        "reliability": 0.0,
        "predicted": False,
        "calibrated": False,
        "calibration_pending": False,
        "calibration_confirmed": False,
        "detected_ids": [],
        "missing_ids": [],
    }


def pose_payload(estimate, result):
    return {
        "valid": bool(estimate.valid),
        "reason": estimate.reason,
        "x_mm": estimate.x_mm,
        "y_mm": estimate.y_mm,
        "angle_deg": estimate.angle_deg,
        "reliability": float(estimate.reliability),
        "predicted": bool(estimate.predicted),
        "calibrated": bool(result.calibrated),
        "calibration_pending": bool(result.calibration_pending),
        "calibration_confirmed": bool(result.calibration_confirmed),
        "detected_ids": sorted(int(value) for value in result.live),
        "missing_ids": sorted(int(value) for value in result.missing),
    }


def state_payload(pose, error=None, updated_at=None):
    return {
        "pose": pose,
        "error": error,
        "updated_at": time.time() if updated_at is None else updated_at,
    }
