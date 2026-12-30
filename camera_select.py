"""Select the best camera for the overhead polargraph view.

Queries the CommandHub ``/api/cameras`` endpoint and chooses the camera
that is most suitable, together with a moderate frame rate and resolution.
It only performs selection; the MJPEG stream is read in ``sources``.
"""

import json
import math
import time
import urllib.parse
import urllib.request

import discovery

MODERATE_FPS = 15
MODERATE_WIDTH = 640
MODERATE_HEIGHT = 480
DEFAULT_H264_BITRATE = 8_000_000
# Bits per pixel per frame. A fixed bitrate starves high resolutions:
# at 4000x3000 the old 8 Mbps smeared marker edges and angle jitter
# tripled vs 30 Mbps (measured live 2026-12-28). Scale with pixels,
# floored at the old default, capped at CommandHub's 50 Mbps clamp.
BITRATE_BITS_PER_PIXEL_FRAME = 0.09
MAX_H264_BITRATE = 50_000_000


def scaled_bitrate(width, height, fps):
    """H.264 bitrate scaled to resolution and frame rate."""
    scaled = int(width) * int(height) * float(fps) * BITRATE_BITS_PER_PIXEL_FRAME
    return int(max(DEFAULT_H264_BITRATE, min(MAX_H264_BITRATE, scaled)))
HUB_HTTP_TIMEOUT_SECONDS = 5.0
HUB_RETRY_SECONDS = 3.0

_TYPE_SCORES = {
    "UltraWide": 20,
    "Wide": 50,
    "Telephoto": 10,
}


def _fetch_cameras(url):
    with urllib.request.urlopen(url, timeout=HUB_HTTP_TIMEOUT_SECONDS) as response:
        return json.load(response)


def fetch_camera_stats(timeout=2.0):
    """Return CommandHub camera stats, or {} when they cannot be read."""
    try:
        with urllib.request.urlopen(
            discovery.app_url().rstrip("/") + "/api/camera/stats",
            timeout=timeout,
        ) as response:
            stats = json.load(response)
    except Exception:
        return {}
    return stats if isinstance(stats, dict) else {}


def stats_warnings(stats, grayscale_mode="color", warn_unavailable=True):
    """Warnings for silent CommandHub fallback or grayscale-mode mismatch."""
    stats = stats or {}
    if not stats:
        if warn_unavailable:
            return [
                "CommandHub stats unavailable; cannot verify Camera2 "
                "pipeline or grayscale mode"
            ]
        return []

    warnings = []
    pipeline = str(stats.get("h264Pipeline") or "")
    if "camerax" in pipeline.lower():
        warnings.append(
            f"CommandHub fell back to CameraX pipeline ({pipeline}); "
            "Camera2 locks/mode may not apply"
        )

    mode = str(grayscale_mode or "color").lower()
    if mode == "colour":
        mode = "color"
    expected = {"color": "off", "mono": "mono", "gl": "gl"}.get(mode)
    reported = stats.get("grayscaleMode")
    if expected is not None and reported and reported != expected:
        warnings.append(
            f"CommandHub grayscale mode mismatch: requested {mode}, "
            f"stats report {reported}"
        )
    return warnings


def get_cameras():
    """Return the list of CameraInfo dicts reported by the CommandHub."""
    discovery.choose_hub()
    url = f"{discovery.app_url()}/api/cameras"
    try:
        cameras = _fetch_cameras(url)
    except (urllib.error.URLError, TimeoutError) as error:
        source = "Saved" if discovery.saved_url_selected else "Discovered"
        print(f"{source} CommandHub URL did not respond ({error}); searching for the hub...")
        while True:
            discovery.discover()
            url = f"{discovery.app_url()}/api/cameras"
            try:
                cameras = _fetch_cameras(url)
                break
            except (urllib.error.URLError, TimeoutError) as error:
                print(
                    f"CommandHub was discovered at {url} but is not reachable "
                    f"({error}).\n"
                    "Check that the phone is on the same Wi-Fi, the CommandHub "
                    "app is running, and VPN or guest-network isolation is not "
                    f"blocking the connection. Retrying in {HUB_RETRY_SECONDS:g} "
                    "seconds..."
                )
                time.sleep(HUB_RETRY_SECONDS)

    discovery.remember_hub_url()
    return cameras


def score_camera(camera):
    """Higher is better. Prefers the back main (Wide) camera."""
    score = 0

    if camera.get("facing") == "Back":
        score += 100
    elif camera.get("facing") == "External":
        score += 40

    camera_type = camera.get("type", "")
    for name, points in _TYPE_SCORES.items():
        if name in camera_type:
            score += points
            break

    if camera.get("isPhysical", True):
        score += 5

    max_pixels = max(
        (res["width"] * res["height"] for res in camera.get("supportedResolutions", [])),
        default=0,
    )
    score += max_pixels / 1_000_000

    return score


def select_camera(cameras=None):
    """Choose the best available camera, or raise if none are reported."""
    if cameras is None:
        cameras = get_cameras()
    if not cameras:
        raise RuntimeError("CommandHub reported no cameras")
    return max(cameras, key=score_camera)


def choose_resolution_steps(camera, width=MODERATE_WIDTH, height=MODERATE_HEIGHT):
    """Return supported resolutions from best quality to lower quality."""
    resolutions = camera.get("supportedResolutions", [])
    if not resolutions:
        return [(width, height)]

    unique = sorted(
        {
            (int(res["width"]), int(res["height"]))
            for res in resolutions
            if int(res.get("width", 0)) > 0 and int(res.get("height", 0)) > 0
        },
        key=lambda res: res[0] * res[1],
        reverse=True,
    )

    requested = (width, height)
    if requested not in unique:
        unique.append(requested)
    unique = sorted(set(unique), key=lambda res: res[0] * res[1], reverse=True)
    return unique


def stream_url(
    camera,
    width=MODERATE_WIDTH,
    height=MODERATE_HEIGHT,
    fps=MODERATE_FPS,
    grayscale=False,
):
    """Build the camera stream URL for the selected camera and resolution."""
    url = f"{discovery.app_url()}/stream/{camera['id']}?res={width}x{height}&fps={fps:g}"
    if grayscale:
        url += "&grayscale=true"
    return url


def validate_h264_fps(fps):
    """Return a positive integer FPS, or raise if CommandHub would round it."""
    try:
        value = float(fps)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "H.264 FPS must be a positive integer because CommandHub parses "
            f"fps as an integer; got {fps!r}"
        ) from exc
    if not math.isfinite(value) or value <= 0 or value != int(value):
        raise ValueError(
            "H.264 FPS must be a positive integer because CommandHub parses "
            f"fps as an integer; got {fps!r}"
        )
    return int(value)


def validate_bitrate(bitrate):
    """Return a positive integer bitrate, or raise."""
    try:
        value = int(bitrate)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"H.264 bitrate must be a positive integer; got {bitrate!r}"
        ) from exc
    if value <= 0 or (isinstance(bitrate, float) and not bitrate.is_integer()):
        raise ValueError(
            f"H.264 bitrate must be a positive integer; got {bitrate!r}"
        )
    return value


def h264_url(
    camera,
    width=MODERATE_WIDTH,
    height=MODERATE_HEIGHT,
    fps=MODERATE_FPS,
    bitrate=None,
    grayscale_mode="color",
):
    """Build the CommandHub H.264 WebSocket URL for a camera."""
    rate = validate_h264_fps(fps)
    if bitrate is None:
        bitrate = scaled_bitrate(width, height, rate)
    rate_bits = validate_bitrate(bitrate)
    parts = urllib.parse.urlsplit(discovery.app_url())
    scheme = {
        "http": "ws",
        "https": "wss",
        "ws": "ws",
        "wss": "wss",
    }.get(parts.scheme.lower(), "ws")
    camera_id = urllib.parse.quote(str(camera["id"]), safe="")
    path = f"{parts.path.rstrip('/')}/h264-ws/{camera_id}"
    mode = str(grayscale_mode or "color").lower()
    if mode == "colour":
        mode = "color"
    if mode not in ("color", "mono", "gl"):
        raise ValueError("grayscale_mode must be one of color, mono, gl")
    query_values = {
        "res": f"{int(width)}x{int(height)}",
        "fps": rate,
        "bitrate": rate_bits,
    }
    if mode in ("mono", "gl"):
        query_values["grayscale"] = mode
    query = urllib.parse.urlencode(query_values)
    return urllib.parse.urlunsplit((scheme, parts.netloc, path, query, ""))
