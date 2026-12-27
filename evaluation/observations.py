"""Raw per-case observations returned by the direct video runner.

Observations are facts, not verdicts: the detection adapter converts them
into reasons, coverage thresholds, summaries, and exit codes.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CaseProgress:
    """Live progress snapshot for the currently running case."""

    phase: str = "calibrating"
    elapsed_video: float = 0.0
    bootstrap_frames: int = 0
    live_frames: int = 0
    started_wall: float = 0.0


@dataclass
class VideoObservation:
    bootstrap_frames: int = 0
    live_frames: int = 0
    calibrated_frames: int = 0
    confirmed_frames: int = 0
    marker4_frames: int = 0
    valid_pose_frames: int = 0
    modes_seen: frozenset = frozenset()
    full_scan_calls: int = 0
    aruco_calls: int = 0
    aruco_full_calls: int = 0
    measured_video_seconds: float = 0.0
    wall_seconds: float = 0.0
    stop_reason: str | None = None
    calibration_detail: str | None = None
    # Extra raw state the detection verdict needs.
    bootstrap_done: bool = True
    bootstrap_priors_missing: tuple = ()
    calibration_stopped_early: bool = False
    calibration_stop_detail: str | None = None
    last_confirmed: bool = False
    replay_kind: str = "cached"
    extra: dict = field(default_factory=dict)
