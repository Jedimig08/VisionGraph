"""Detection mode specs and recorded-video case discovery.

Case discovery takes an explicit target-selection policy so the shared code
never decides that cached coverage and full advertised coverage are
equivalent:

- ``cached``: native clip plus valid cached variants matching the fit;
- ``advertised``: every eligible advertised resolution;
- ``benchmark-video``: advertised resolutions with benchmark camera
  filtering and FPS selection.

The adapters choose the policy and their own defaults.  Discovery returns
the cases plus ordered human-readable messages (coverage warnings and
per-video summaries) for the adapter to print where its users expect them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import video_fixtures

POLICY_CACHED = "cached"
POLICY_ADVERTISED = "advertised"
POLICIES = (POLICY_CACHED, POLICY_ADVERTISED)


class CaseDiscoveryError(RuntimeError):
    """No usable cases could be built for the requested policy."""


@dataclass(frozen=True)
class ModeSpec:
    """One detection mode: CLI flags and direct pipeline kwargs together."""

    name: str
    flags: tuple = ()
    roi_detection: bool = False
    previous_with_roi: bool = False
    geometric_detection: bool = False
    sentinel_enabled: bool = True

    def pipeline_kwargs(self):
        return {
            "roi_detection": self.roi_detection,
            "previous_with_roi": self.previous_with_roi,
            "geometric_detection": self.geometric_detection,
            "sentinel_enabled": self.sentinel_enabled,
        }


MODE_SPECS = (
    ModeSpec("previous"),
    ModeSpec(
        "previous-with-ROI",
        ("--roi-detection", "--previous-with-roi"),
        roi_detection=True,
        previous_with_roi=True,
    ),
    ModeSpec(
        "geometric",
        ("--roi-detection", "--geometric-detection"),
        roi_detection=True,
        geometric_detection=True,
    ),
    # Geometric with no sentinel: assumes the board/phone never moves
    # after calibration, so only the carriage is ever tracked.
    ModeSpec(
        "geometric-no-sentinel",
        ("--roi-detection", "--geometric-detection", "--no-sentinel"),
        roi_detection=True,
        geometric_detection=True,
        sentinel_enabled=False,
    ),
)

# Geometric is the default run. --mode all runs the three baseline modes.
# Opt-in modes (geometric-no-sentinel) are selectable by name only.
DEFAULT_MODES = ("geometric",)
ALL_MODES = ("previous", "previous-with-ROI", "geometric")
# Legacy (name, flags) pairs for the default modes.
MODES = tuple(
    (spec.name, spec.flags)
    for spec in MODE_SPECS
    if spec.name in ALL_MODES
)
_SPECS_BY_NAME = {spec.name: spec for spec in MODE_SPECS}


def mode_spec(name):
    try:
        return _SPECS_BY_NAME[name]
    except KeyError:
        raise ValueError(f"unknown detection mode: {name}") from None


def mode_kwargs(name):
    return mode_spec(name).pipeline_kwargs()


def resolve_modes(values):
    """Expand a requested mode list, resolving ``all`` to every mode."""
    if values is None:
        return DEFAULT_MODES
    if isinstance(values, str):
        values = [values]
    values = tuple(values)
    if "all" in values:
        if len(values) != 1:
            raise ValueError("--mode all cannot be combined with other modes")
        return ALL_MODES
    unknown = set(values) - {spec.name for spec in MODE_SPECS}
    if unknown:
        raise ValueError(
            "unknown detection mode(s): " + ", ".join(sorted(unknown))
        )
    return values


def rotated_mode_specs(offset, modes=None):
    if modes is None:
        modes = tuple(_SPECS_BY_NAME[name] for name in DEFAULT_MODES)
    """Mode specs rotated by ``offset`` to reduce ordering bias."""
    modes = tuple(modes)
    if not modes:
        return ()
    offset %= len(modes)
    return modes[offset:] + modes[:offset]


@dataclass(frozen=True)
class VideoCase:
    """One recorded-video evaluation case.

    ``replay=None`` means the execution adapter is responsible for creating
    or selecting the replay source.  A concrete ``replay`` path means replay
    that exact file and do not create or repair cache entries.
    """

    video: Path
    camera_id: str
    marker_area: tuple
    target_size: tuple
    mode: str
    fit: str
    replay: Path | None
    source_resolution: tuple
    video_fps: float

    @property
    def target(self):
        return video_fixtures.format_resolution(self.target_size)

    @property
    def flags(self):
        return mode_spec(self.mode).flags


@dataclass(frozen=True)
class DiscoveryResult:
    cases: tuple
    messages: tuple = ()


def _video_fps(metadata, probe):
    # The clip's actual fps, not the requested one: a clip recorded at
    # 27.187 fps must not be labelled with the 30 fps that was asked for.
    for value in (probe.get("fps"), metadata.get("requested_fps")):
        try:
            fps = float(value or 0.0)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fps) and fps > 0:
            return fps
    return 30.0


def discover_video_cases(
    videos,
    *,
    policy,
    modes=DEFAULT_MODES,
    fit="pad",
    marker_area_override=None,
    res_filter=None,
    camera_id=None,
    rotate_modes=False,
    grayscale=True,
):
    """Build the case matrix for ``videos`` under an explicit policy.

    Mode order is the requested order unless ``rotate_modes`` is set, in
    which case modes rotate per target resolution (benchmark ordering).
    Raises :class:`CaseDiscoveryError` when a clip has no eligible targets
    Fixture metadata errors propagate as ``VideoFixtureError``.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown target policy: {policy}")
    specs = tuple(mode_spec(name) for name in modes)
    messages = []
    if policy == POLICY_CACHED:
        messages.append(
            "Coverage: cached variants only (native clip plus existing "
            "downscaled variants); advertised resolutions without a cached "
            "variant are not tested. Use --all-resolutions for full coverage."
        )
    cases = []
    combo = 0
    for video in videos:
        video = Path(video)
        metadata = video_fixtures.load_metadata(video)
        raw_camera_id = metadata.get("camera_id", "?")
        video_camera_id = str(raw_camera_id)
        if marker_area_override is not None:
            marker_area = (
                float(marker_area_override[0]),
                float(marker_area_override[1]),
            )
        else:
            marker_area = video_fixtures.metadata_marker_area(metadata)
        probe = video_fixtures.probe_video(video)
        source_resolution = tuple(probe["resolution"])
        video_fps = _video_fps(metadata, probe)
        if policy == POLICY_CACHED:
            # Include the native clip even when it is below the normal --res
            # eligibility floor. Cached variants must match the fit.
            targets = [(source_resolution, video, fit)]
            variants = video_fixtures.cached_variants(video, grayscale=grayscale)
            if not variants and res_filter is None:
                messages.append(
                    f"Warning: {video.name} has no cached variants, so only "
                    "the native resolution will be tested."
                )
            for variant in variants:
                if variant.fit == fit:
                    targets.append((variant.target_size, variant.path, variant.fit))
            if res_filter is not None:
                targets = [t for t in targets if t[0] in res_filter]
        else:
            targets = video_fixtures.target_resolutions(
                metadata, max_size=source_resolution
            )
            if res_filter is not None:
                targets = [t for t in targets if t in res_filter]
            targets = [(target, None, fit) for target in targets]
        if not targets:
            raise CaseDiscoveryError(
                f"{video.name}: no eligible resolutions to test "
                f"(need width >= {video_fixtures.MIN_WIDTH} and height >= "
                f"{video_fixtures.MIN_HEIGHT})"
            )
        if True:
            messages.append(
                f"Video {video.name}: camera {video_camera_id}, "
                f"{video_fixtures.format_resolution(source_resolution)} @ "
                f"{probe['fps']:g} fps, marker area "
                f"{marker_area[0]:g}x{marker_area[1]:g} mm, "
                f"{len(targets)} target resolution(s)"
            )
        for target, replay, case_fit in targets:
            ordered = rotated_mode_specs(combo, specs) if rotate_modes else specs
            for spec in ordered:
                cases.append(
                    VideoCase(
                        video=video,
                        camera_id=video_camera_id,
                        marker_area=marker_area,
                        target_size=tuple(target),
                        mode=spec.name,
                        fit=case_fit,
                        replay=replay,
                        source_resolution=source_resolution,
                        video_fps=video_fps,
                    )
                )
            combo += 1
    if not cases:
        raise CaseDiscoveryError(
            "no eligible video runs were found in the video folder"
        )
    return DiscoveryResult(cases=tuple(cases), messages=tuple(messages))
