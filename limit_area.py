"""The machine's working limits, separate from calibration geometry.

The marker area is defined by the corner markers and belongs to the
calibration.  The limit area is defined in the same millimetre coordinates but
is independent: it may be smaller or larger than the marker area.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

CONFIG_PATH = Path.home() / ".config" / "visiongraph" / "limit_area.json"


@dataclass(frozen=True)
class LimitArea:
    """A rectangular working envelope in calibrated millimetre coordinates."""

    xmin_mm: float
    ymin_mm: float
    xmax_mm: float
    ymax_mm: float
    margin_mm: float = 0.0

    def __post_init__(self):
        values = (
            float(self.xmin_mm),
            float(self.ymin_mm),
            float(self.xmax_mm),
            float(self.ymax_mm),
            float(self.margin_mm),
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Limit-area values must be finite")
        if values[0] >= values[2] or values[1] >= values[3]:
            raise ValueError("Limit-area minimums must be below maximums")
        if values[4] < 0:
            raise ValueError("Limit-area margin cannot be negative")
        object.__setattr__(self, "xmin_mm", values[0])
        object.__setattr__(self, "ymin_mm", values[1])
        object.__setattr__(self, "xmax_mm", values[2])
        object.__setattr__(self, "ymax_mm", values[3])
        object.__setattr__(self, "margin_mm", values[4])

    @property
    def bounds(self):
        return (self.xmin_mm, self.ymin_mm, self.xmax_mm, self.ymax_mm)

    def contains(self, x_mm, y_mm):
        """Whether a pose is inside the outer working bounds."""
        return (
            math.isfinite(float(x_mm))
            and math.isfinite(float(y_mm))
            and self.xmin_mm <= x_mm <= self.xmax_mm
            and self.ymin_mm <= y_mm <= self.ymax_mm
        )

    def inside_core(self, x_mm, y_mm):
        """Whether a pose is outside the warning band at the edges."""
        return (
            self.contains(x_mm, y_mm)
            and self.xmin_mm + self.margin_mm <= x_mm <= self.xmax_mm - self.margin_mm
            and self.ymin_mm + self.margin_mm <= y_mm <= self.ymax_mm - self.margin_mm
        )

    def to_dict(self):
        return {
            "xmin_mm": self.xmin_mm,
            "ymin_mm": self.ymin_mm,
            "xmax_mm": self.xmax_mm,
            "ymax_mm": self.ymax_mm,
            "margin_mm": self.margin_mm,
        }

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict):
            raise ValueError("Limit area must be a JSON object")
        try:
            return cls(
                payload["xmin_mm"],
                payload["ymin_mm"],
                payload["xmax_mm"],
                payload["ymax_mm"],
                payload.get("margin_mm", 0.0),
            )
        except KeyError as exc:
            raise ValueError(f"Limit area is missing {exc.args[0]}") from exc


def default_for(marker_width_mm, marker_height_mm, margin_mm=None):
    """Build a limit area inset inside the calibrated marker area."""
    width = float(marker_width_mm)
    height = float(marker_height_mm)
    if not math.isfinite(width) or not math.isfinite(height) or width <= 0 or height <= 0:
        raise ValueError("Marker-area dimensions must be finite and positive")
    if margin_mm is None:
        margin_mm = min(width, height) * 0.05
    margin = float(margin_mm)
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Limit-area margin must be finite and non-negative")
    if margin * 2 >= min(width, height):
        raise ValueError("Limit-area margin is too large for the marker area")
    return LimitArea(margin, margin, width - margin, height - margin, margin)


def load(path=None):
    """Return the saved limit area, or None when no file exists."""
    source = CONFIG_PATH if path is None else Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Saved limit area is not valid JSON: {source}") from exc
    return LimitArea.from_dict(payload)


def save(area, path=None):
    """Persist a limit area independently of any calibration."""
    if not isinstance(area, LimitArea):
        raise TypeError("area must be a LimitArea")
    destination = CONFIG_PATH if path is None else Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(area.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination
