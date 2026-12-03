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
    margin_x_mm: float | None = None
    margin_y_mm: float | None = None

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
        margin_x = values[4] if self.margin_x_mm is None else float(self.margin_x_mm)
        margin_y = values[4] if self.margin_y_mm is None else float(self.margin_y_mm)
        if (
            not math.isfinite(margin_x)
            or not math.isfinite(margin_y)
            or margin_x < 0
            or margin_y < 0
        ):
            raise ValueError("Limit-area margins must be finite and non-negative")
        object.__setattr__(self, "xmin_mm", values[0])
        object.__setattr__(self, "ymin_mm", values[1])
        object.__setattr__(self, "xmax_mm", values[2])
        object.__setattr__(self, "ymax_mm", values[3])
        object.__setattr__(self, "margin_mm", margin_x)
        object.__setattr__(self, "margin_x_mm", margin_x)
        object.__setattr__(self, "margin_y_mm", margin_y)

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
            and self.xmin_mm + self.margin_x_mm <= x_mm <= self.xmax_mm - self.margin_x_mm
            and self.ymin_mm + self.margin_y_mm <= y_mm <= self.ymax_mm - self.margin_y_mm
        )

    def to_dict(self):
        return {
            "xmin_mm": self.xmin_mm,
            "ymin_mm": self.ymin_mm,
            "xmax_mm": self.xmax_mm,
            "ymax_mm": self.ymax_mm,
            "margin_mm": self.margin_mm,
            "margin_x_mm": self.margin_x_mm,
            "margin_y_mm": self.margin_y_mm,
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
                payload.get(
                    "margin_mm",
                    payload.get("margin_x_mm", 0.0),
                ),
                payload.get("margin_x_mm"),
                payload.get("margin_y_mm"),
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


def from_scales(marker_width_mm, marker_height_mm, limit_scale=2.0, warning_scale=1.8):
    """Build rectangles centered on the marker area using scale factors.

    ``limit_scale=2`` makes the limit rectangle twice the marker size;
    ``warning_scale=1.8`` puts the warning boundary inside it. Both rectangles
    share the marker area's centre.
    """
    width = float(marker_width_mm)
    height = float(marker_height_mm)
    if not math.isfinite(width) or not math.isfinite(height) or width <= 0 or height <= 0:
        raise ValueError("Marker-area dimensions must be finite and positive")
    limit_scale = float(limit_scale)
    warning_scale = float(warning_scale)
    if not math.isfinite(limit_scale) or limit_scale <= 0:
        raise ValueError("Limit scale must be positive")
    if (
        not math.isfinite(warning_scale)
        or warning_scale <= 0
        or warning_scale > limit_scale
    ):
        raise ValueError("Warning scale must be positive and no larger than the limit scale")
    limit_width = width * limit_scale
    limit_height = height * limit_scale
    xmin = (width - limit_width) / 2.0
    ymin = (height - limit_height) / 2.0
    margin_x = (limit_scale - warning_scale) * width / 2.0
    margin_y = (limit_scale - warning_scale) * height / 2.0
    return LimitArea(
        xmin,
        ymin,
        xmin + limit_width,
        ymin + limit_height,
        margin_x,
        margin_x,
        margin_y,
    )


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
