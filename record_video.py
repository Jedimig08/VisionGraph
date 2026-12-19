"""Record a local VisionGraph test clip from CommandHub's live camera stream.

The clip is read from the H.264 WebSocket by default (``--source mjpeg`` keeps
the MJPEG stream), written at the camera's highest advertised resolution by
default, and saved with a JSON sidecar containing every resolution that camera
advertises.  The folder is local-only and ignored by git.
"""

from __future__ import annotations

import argparse
import datetime
import math
import signal
import sys
import time
from pathlib import Path

import cv2

import argv_config
import camera_select
import discovery
import phone_record
import setup_config
import sources
import video_fixtures

DEFAULT_SECONDS = 30.0
DEFAULT_FPS = 30.0
DEFAULT_OUTPUT_DIR = video_fixtures.DEFAULT_VIDEO_DIR
CODEC_CHOICES = ("auto", "mjpg", "mp4v", "avc1")


class RecordingError(RuntimeError):
    """A user-facing recording setup or stream problem."""


def _marker_area_type(value):
    try:
        return argv_config.parse_marker_area(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_parser():
    parser = argparse.ArgumentParser(
        description="Record a local video fixture from CommandHub for VisionGraph"
    )
    parser.add_argument(
        "--camera-id",
        required=True,
        help="CommandHub camera id to record",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=DEFAULT_SECONDS,
        help=f"clip length in video seconds (default {DEFAULT_SECONDS:g})",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help=f"recording frame rate (default {DEFAULT_FPS:g})",
    )
    parser.add_argument(
        "--source",
        choices=["h264", "mjpeg"],
        default="h264",
        help="live camera stream type (default h264)",
    )
    parser.add_argument(
        "--bitrate",
        type=int,
        default=camera_select.DEFAULT_H264_BITRATE,
        help="H.264 target bitrate in bits per second",
    )
    parser.add_argument(
        "--res",
        help="resolution to request; default is the camera's highest advertised",
    )
    parser.add_argument(
        "--marker-area",
        required=True,
        type=_marker_area_type,
        help="marker area as WxH in millimetres, e.g. 600x400",
    )
    parser.add_argument(
        "--codec",
        choices=CODEC_CHOICES,
        default="auto",
        help="video codec (auto tries H.264/MP4, MP4V, then MJPG)",
    )
    parser.add_argument(
        "--video-dir",
        help=(
            "local output folder (default VISIONGRAPH_VIDEO_DIR or "
            f"{DEFAULT_OUTPUT_DIR})"
        ),
    )
    parser.add_argument(
        "--hub-url", help="CommandHub base URL (skips mDNS)"
    )
    parser.add_argument(
        "--phone",
        nargs="?",
        const=phone_record.DEFAULT_PHONE_HOST,
        metavar="SSH_HOST",
        help=(
            "record on the Termux phone over SSH and copy the clip back to "
            "this PC (default host visiongraph-phone); the phone viewer is "
            "paused while recording and restarted afterward"
        ),
    )
    parser.add_argument(
        "--phone-dir",
        default=phone_record.DEFAULT_PHONE_DIR,
        help=(
            f"VisionGraph directory on the phone "
            f"(default {phone_record.DEFAULT_PHONE_DIR})"
        ),
    )
    parser.add_argument(
        "--phone-port",
        type=int,
        help="optional SSH/scp port for the phone (default uses SSH config)",
    )
    parser.add_argument(
        "--keep-phone-files",
        action="store_true",
        help="leave the recorded clip and metadata on the phone after copying",
    )
    return parser


def _validate_numbers(parser, args):
    for name, value in (("--seconds", args.seconds), ("--fps", args.fps)):
        if not math.isfinite(float(value)) or float(value) <= 0:
            parser.error(f"{name} must be a positive finite number")
    if args.bitrate <= 0:
        parser.error("--bitrate must be a positive integer")
    if args.source == "h264":
        try:
            camera_select.validate_h264_fps(args.fps)
        except ValueError as exc:
            parser.error(str(exc))
    if getattr(args, "phone", None):
        if args.source != "h264":
            parser.error("--phone records the H.264 stream; use --source h264")
        if args.codec != "auto":
            parser.error(
                "--phone remuxes H.264 without re-encoding; use --codec auto"
            )


def _camera_resolutions(camera):
    resolutions = video_fixtures.normalize_resolutions(
        camera.get("supportedResolutions", [])
    )
    if not resolutions:
        raise RecordingError(
            f"camera {camera.get('id')} advertises no supportedResolutions"
        )
    return resolutions


def _requested_resolution(args, camera, supported):
    if not args.res:
        return max(supported, key=lambda item: (item[0] * item[1], item[0], item[1]))
    try:
        requested = setup_config.parse_resolution(args.res)
    except (TypeError, ValueError) as exc:
        raise RecordingError(str(exc)) from exc
    if requested not in set(supported):
        raise RecordingError(
            f"resolution {video_fixtures.format_resolution(requested)} is not "
            f"advertised by camera {camera.get('id')}; available: "
            + ", ".join(video_fixtures.format_resolution(r) for r in supported)
        )
    return requested


def _codec_candidates(codec):
    if codec == "mjpg":
        return [("MJPG", ".avi")]
    if codec == "mp4v":
        return [("mp4v", ".mp4")]
    if codec == "avc1":
        return [("avc1", ".mp4")]
    return [("avc1", ".mp4"), ("mp4v", ".mp4"), ("MJPG", ".avi")]


def _unique_path(folder, stem, extension):
    path = folder / f"{stem}{extension}"
    suffix = 1
    while path.exists() or video_fixtures.sidecar_path(path).exists():
        path = folder / f"{stem}-{suffix}{extension}"
        suffix += 1
    return path


def _open_writer(folder, stem, fps, size, codec):
    width, height = size
    last_error = None
    for fourcc, extension in _codec_candidates(codec):
        path = _unique_path(folder, stem, extension)
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*fourcc),
            float(fps),
            (int(width), int(height)),
        )
        if writer.isOpened():
            return writer, path, fourcc
        last_error = fourcc
        writer.release()
        try:
            path.unlink()
        except OSError:
            pass
    raise RecordingError(
        f"could not open a VideoWriter for codecs "
        f"{', '.join(fourcc for fourcc, _ in _codec_candidates(codec))}"
        + (f" (last tried {last_error})" if last_error else "")
        + "; try --codec mjpg or a different --res"
    )


def _frame_for_writer(frame, size):
    height, width = frame.shape[:2]
    target_width, target_height = int(size[0]), int(size[1])
    if width == target_width and height == target_height:
        return frame
    return cv2.resize(
        frame, (target_width, target_height), interpolation=cv2.INTER_AREA
    )


def _camera_summary(camera):
    keys = ("id", "facing", "type", "focalLength", "isPhysical")
    return {key: camera.get(key) for key in keys if key in camera}


def record(args):
    if getattr(args, "phone", None):
        try:
            local_video_dir = video_fixtures.resolve_video_dir(args.video_dir)
        except (OSError, ValueError) as exc:
            raise RecordingError(f"invalid video folder: {exc}") from exc
        return phone_record.record_on_phone(args, local_video_dir)
    if args.hub_url:
        discovery.use_static_url(args.hub_url)
    cameras = camera_select.get_cameras()
    try:
        camera = setup_config.select_camera(cameras, args.camera_id)
    except (RuntimeError, ValueError) as exc:
        raise RecordingError(str(exc)) from exc

    supported = _camera_resolutions(camera)
    requested = _requested_resolution(args, camera, supported)
    requested_text = video_fixtures.format_resolution(requested)
    marker_width, marker_height = args.marker_area
    marker_text = f"{marker_width:g}x{marker_height:g}"
    fps = float(args.fps)
    target_frames = max(1, int(round(float(args.seconds) * fps)))

    if args.source == "h264":
        try:
            stream_url = camera_select.h264_url(
                camera, requested[0], requested[1], fps, args.bitrate
            )
            sources.require_h264_dependencies()
        except (RuntimeError, ValueError) as exc:
            raise RecordingError(str(exc)) from exc
        source_label = f"H.264 at {args.bitrate} bps"
        source = sources.H264WebSocketSource(stream_url)
    else:
        stream_url = camera_select.stream_url(
            camera, requested[0], requested[1], fps
        )
        source_label = "MJPEG"
        source = sources.MjpegSource(stream_url)
    print(
        f"Recording camera {camera['id']} "
        f"({camera.get('facing')} {camera.get('type')}) at {requested_text} "
        f"@{fps:g} fps over {source_label} for {args.seconds:g}s "
        f"({target_frames} frames), marker area {marker_text} mm"
    )
    print(f"Connecting to {stream_url}...")
    writer = None
    video_path = None
    frames_written = 0
    interrupted = False
    started = time.monotonic()
    try:
        first = source.read()
        if first is None:
            raise RecordingError("camera stream ended before the first frame")
        actual_height, actual_width = first.shape[:2]
        actual = (int(actual_width), int(actual_height))
        actual_text = video_fixtures.format_resolution(actual)
        if actual != requested:
            print(
                f"CommandHub delivered {actual_text} instead of requested "
                f"{requested_text}; recording {actual_text}"
            )

        folder = video_fixtures.resolve_video_dir(args.video_dir)
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RecordingError(
                f"cannot create video folder {folder}: {exc}"
            ) from exc

        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        stem = f"camera{camera['id']}_{actual_text}_{fps:g}fps_{stamp}"
        writer, video_path, codec = _open_writer(
            folder, stem, fps, actual, args.codec
        )
        print(f"Writing {video_path} ({codec})")

        previous_handler = signal.getsignal(signal.SIGTERM)

        def request_stop(signum, frame):
            raise KeyboardInterrupt

        try:
            signal.signal(signal.SIGTERM, request_stop)
        except ValueError:
            previous_handler = None

        frame = first
        try:
            while frames_written < target_frames:
                if frame is None:
                    break
                writer.write(_frame_for_writer(frame, actual))
                frames_written += 1
                if frames_written >= target_frames:
                    break
                frame = source.read()
        except KeyboardInterrupt:
            interrupted = True
            print("\nRecording interrupted; saving the captured frames...")
        finally:
            if previous_handler is not None:
                try:
                    signal.signal(signal.SIGTERM, previous_handler)
                except ValueError:
                    pass
    finally:
        source.close()
        if writer is not None:
            writer.release()

    if video_path is None or frames_written <= 0:
        if video_path is not None:
            try:
                video_path.unlink()
            except OSError:
                pass
        raise RecordingError("no frames were recorded")

    elapsed = max(1e-9, time.monotonic() - started)
    delivery_fps = frames_written / elapsed
    metadata = {
        "camera_id": str(camera.get("id")),
        "camera": _camera_summary(camera),
        "requested_resolution": requested_text,
        "recorded_resolution": video_fixtures.format_resolution(actual),
        "marker_area": {
            "width": float(marker_width),
            "height": float(marker_height),
        },
        "requested_fps": fps,
        "delivery_fps": round(delivery_fps, 3),
        "target_fps": fps,
        "frames": frames_written,
        "target_frames": target_frames,
        "seconds": round(frames_written / fps, 3),
        "target_seconds": float(args.seconds),
        "supported_resolutions": [
            video_fixtures.format_resolution(res) for res in supported
        ],
        "source": args.source,
        "bitrate": int(args.bitrate) if args.source == "h264" else None,
        "codec": codec,
        "interrupted": interrupted,
        "recorded_at": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
    }
    sidecar = video_fixtures.save_metadata(video_path, metadata)
    list_path = video_fixtures.write_resolution_list(
        video_path.parent, camera["id"], supported
    )
    print(
        f"Saved {frames_written} frames ({frames_written / fps:.2f}s video, "
        f"{delivery_fps:.2f} fps delivered) to {video_path}"
    )
    print(f"Metadata: {sidecar}")
    print(f"Resolution list: {list_path}")

    if interrupted:
        return 130
    if frames_written < target_frames:
        print(
            f"Warning: recorded {frames_written}/{target_frames} frames; the "
            "stream ended early.",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_numbers(parser, args)
    try:
        return record(args)
    except (RecordingError, video_fixtures.VideoFixtureError) as exc:
        print(f"Recording failed: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - user-facing CLI error
        print(f"Recording failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
