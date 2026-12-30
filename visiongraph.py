"""Single VisionGraph entrypoint for the PC window and the phone state worker.

The vision pipeline, camera source, overlay, and state schema are shared; only
the sink differs.  ``--sink render`` opens an OpenCV window on the PC, while
``--sink json`` writes the pose state file consumed by the phone web viewer.
"""

import os
import sys


def _requested_sink(argv):
    for index, value in enumerate(argv):
        if value == "--sink" and index + 1 < len(argv):
            return argv[index + 1]
        if value.startswith("--sink="):
            return value.split("=", 1)[1]
    return "render"


# Qt's platform plugin must be chosen before OpenCV/highgui initialises, which
# can happen as soon as a module below imports cv2.  This pre-parse is only an
# environment hint for that import; argparse in main() stays authoritative and
# main() re-applies the hint for programmatic callers.
if _requested_sink(sys.argv[1:]) != "json":
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts")

import argparse
import math
import signal
import time
from collections import deque
from pathlib import Path

import argv_config
import camera_select
import discovery
import overlay
import setup_config
import sources
import video_fixtures
from vision import pipeline


FPS_WINDOW_SECONDS = 3.0
ROI_BOOTSTRAP_SECONDS = 15.0
ROI_STATUS_SECONDS = 3.0


def _fps_levels(fps):
    rate = float(fps)
    levels = [rate]
    while rate > 1.0:
        rate = max(1.0, rate / 2.0)
        if levels[-1] != rate:
            levels.append(rate)
    return tuple(levels)


def _validate_detection_modes(parser, args):
    ratio = float(args.marker_size_ratio)
    if not math.isfinite(ratio) or ratio <= 0:
        parser.error("--marker-size-ratio must be positive and finite")
    if not args.roi_detection and (
        args.previous_with_roi or args.geometric_detection
    ):
        parser.error("--roi-detection is required for ROI detection modes")
    if args.roi_detection and args.previous_with_roi == args.geometric_detection:
        parser.error(
            "--roi-detection requires exactly one of --previous-with-roi or --geometric-detection"
        )


def _validate_source_options(parser, args):
    if args.bitrate is not None and args.bitrate <= 0:
        parser.error("--bitrate must be a positive integer")


def build_parser():
    parser = argparse.ArgumentParser(description="VisionGraph runtime")
    parser.add_argument(
        "--source", choices=["h264", "mjpeg", "video"], default="h264"
    )
    parser.add_argument(
        "--bitrate",
        type=int,
        default=None,
        help="H.264 target bitrate in bits per second "
        "(default: scaled to resolution and fps)",
    )
    parser.add_argument("--video", help="local video file for --source video")
    parser.add_argument(
        "--fit",
        choices=video_fixtures.FIT_MODES,
        default="pad",
        help="how to adapt a recorded video to --res (default pad)",
    )
    parser.add_argument("--sink", choices=["render", "json"], default="render")
    parser.add_argument("--output", help="state file for --sink json")
    parser.add_argument("--debug-frames", help="annotated JPEG for browser debugging")
    parser.add_argument("--debug-width", type=int, default=640)
    parser.add_argument(
        "--debug-roi",
        action="store_true",
        help="overlay ROI boxes and black-square candidates on the debug stream/window",
    )
    parser.add_argument("--hub-url", help="CommandHub base URL (skips mDNS)")
    parser.add_argument("--roi-detection", action="store_true")
    parser.add_argument("--previous-with-roi", action="store_true")
    parser.add_argument("--geometric-detection", action="store_true")
    parser.add_argument(
        "--no-sentinel",
        action="store_true",
        help="assume the board/phone never moves after calibration; "
        "track the carriage only, never sentinel-check the corners",
    )
    parser.add_argument("--marker-size-ratio", type=float, default=1.8)
    parser.add_argument("--threaded-source", action="store_true")
    parser.add_argument(
        "--gray",
        action="store_true",
        default=True,
        help="decode grayscale Y-plane frames for detection, skipping the "
        "colour conversion (default; viewer/debug frames are grayscale too)",
    )
    parser.add_argument(
        "--color",
        dest="gray",
        action="store_false",
        help="decode colour frames instead of grayscale Y-plane frames",
    )
    argv_config.add_arguments(parser, marker_area=True, limit=True)
    return parser


def _resolve_config(parser, argv, args):
    if args.source == "video":
        default_marker_area = None
        if (
            not any(
                value is not None
                for value in (
                    getattr(args, "marker_area", None),
                    getattr(args, "marker_width", None),
                    getattr(args, "marker_height", None),
                )
            )
            and args.video
        ):
            video_path = Path(args.video).expanduser()
            if video_path.is_file():
                try:
                    metadata = video_fixtures.load_metadata(video_path)
                    default_marker_area = video_fixtures.metadata_marker_area(
                        metadata
                    )
                except video_fixtures.VideoFixtureError as exc:
                    parser.error(str(exc))
        try:
            return argv_config.resolve_video(
                argv,
                args,
                require_marker_area=True,
                require_limit=args.sink == "render",
                default_marker_area=default_marker_area,
            )
        except argv_config.ConfigError as exc:
            parser.error(str(exc))
    if args.hub_url:
        discovery.use_static_url(args.hub_url)
    try:
        return argv_config.resolve(
            argv,
            args,
            require_marker_area=True,
            require_limit=args.sink == "render",
        )
    except argv_config.ConfigError as exc:
        parser.error(str(exc))


def _source_now(source):
    value = getattr(source, "time", None)
    return float(value) if value is not None else time.monotonic()


def _warn_commandhub_stats(grayscale_mode):
    """Print stats warnings once the H.264 stream is actually delivering."""
    stats = camera_select.fetch_camera_stats()
    for warning in camera_select.stats_warnings(stats, grayscale_mode):
        print(f"Warning: {warning}", file=sys.stderr)


def _make_sink(args, pipe, marker_area, working_area, reset):
    if args.sink == "json":
        import json_sink

        return json_sink.JsonSink(args.output)
    import window_sink

    return window_sink.WindowSink(pipe, marker_area, working_area, on_reset=reset)


def _make_debug(args):
    if not args.debug_frames:
        return None
    import stream_sink

    return stream_sink.StreamSink(args.debug_frames, max_width=args.debug_width)


def _publish_vision_step(
    sink,
    debug,
    step,
    frame,
    stream_fps,
    args,
    pipe,
    marker_area,
    working_area,
    force_full_frame=False,
):
    roi_debug = pipe.roi_debug if args.debug_roi else None
    if args.sink == "json":
        sink.handle(step, frame)
        if debug is not None:
            debug.publish(
                overlay.prepare_display_frame(
                    frame,
                    step.result,
                    bool(args.debug_roi or force_full_frame),
                    step.estimate,
                    marker_area,
                    working_area,
                    roi_debug=roi_debug,
                )
            )
        return True
    display = sink.render(
        step,
        frame,
        stream_fps,
        roi_debug=roi_debug,
        force_full_frame=bool(args.debug_roi or force_full_frame),
    )
    if debug is not None:
        debug.publish(display)
    return sink.handle_key()


def _run_roi_bootstrap(
    args,
    source,
    pipe,
    sink,
    debug,
    marker_area,
    working_area,
    stop,
    on_first_frame=None,
):
    started = _source_now(source)
    first_frame_seen = False
    last_status = started - ROI_STATUS_SECONDS
    print("Waiting for geometric calibration and ArUco carriage confirmation...")
    while not stop["requested"]:
        frame = source.read()
        if frame is None:
            print(
                "Video/stream ended before geometric calibration completed.",
                file=sys.stderr,
            )
            return False
        if not first_frame_seen:
            first_frame_seen = True
            if on_first_frame is not None:
                on_first_frame()
        now = _source_now(source)
        elapsed = now - started
        if elapsed >= ROI_BOOTSTRAP_SECONDS:
            status = (pipe.roi_debug or {}).get("status", "no black-square candidates")
            print(
                f"Geometric bootstrap timed out after {elapsed:.0f}s: {status}\n"
                "Check --debug-roi output and camera framing, then restart VisionGraph.",
                file=sys.stderr,
            )
            return False
        step = pipe.bootstrap_step(frame, now=now)
        if args.debug_roi and pipe.roi_debug is None:
            pipe.debug_full_frame(frame)
        if not _publish_vision_step(
            sink,
            debug,
            step,
            frame,
            None,
            args,
            pipe,
            marker_area,
            working_area,
            force_full_frame=True,
        ):
            return "stopped"
        if step.result.calibrated and getattr(pipe, "bootstrap_ready", True):
            pipe.finish_bootstrap()
            print("Calibration complete; starting ROI tracking.")
            return True
        if now - last_status >= ROI_STATUS_SECONDS:
            status = (pipe.roi_debug or {}).get("status", "no black-square candidates")
            print(f"Bootstrap {elapsed:.0f}s: {status}")
            last_status = now
    return "stopped"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_detection_modes(parser, args)
    _validate_source_options(parser, args)
    if args.sink != "json":
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
        os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts")
    if args.sink == "json" and not args.output:
        parser.error("--output is required with --sink json")
    config = _resolve_config(parser, argv, args)

    camera = config.get("camera")
    marker_width = config["marker_width"]
    marker_height = config["marker_height"]
    marker_area = (marker_width, marker_height)
    working_area = config.get("area")
    grayscale_mode = config.get("grayscale_mode", "color")

    if args.source == "video":
        if not args.video:
            parser.error("--video is required with --source video")
        video_path = Path(args.video).expanduser()
        if not video_path.is_file():
            parser.error(f"video file {video_path} does not exist")
        try:
            raw_source = sources.VideoFileSource(video_path, grayscale=args.gray)
        except video_fixtures.VideoFixtureError as exc:
            parser.error(str(exc))
        target = (raw_source.width, raw_source.height)
        if args.res:
            try:
                target = setup_config.parse_resolution(args.res)
            except (TypeError, ValueError) as exc:
                raw_source.close()
                parser.error(str(exc))
            if target[0] > raw_source.width or target[1] > raw_source.height:
                raw_source.close()
                parser.error(
                    f"--res {target[0]}x{target[1]} is larger than video "
                    f"{raw_source.width}x{raw_source.height}"
                )
        try:
            source = sources.DownscaleSource(raw_source, target, fit=args.fit)
        except ValueError as exc:
            raw_source.close()
            parser.error(str(exc))
        width, height = target
        requested_fps = source.fps
        print(
            f"Selected video {video_path} at {raw_source.width}x{raw_source.height} "
            f"-> {width}x{height} @ {requested_fps:g} FPS"
        )
        camera = None
    else:
        width, height = config["resolution"]
        requested_fps = config["fps"]
        if args.source == "h264":
            try:
                stream_url = camera_select.h264_url(
                    camera,
                    width,
                    height,
                    requested_fps,
                    args.bitrate,
                    grayscale_mode=grayscale_mode,
                )
            except (RuntimeError, ValueError) as exc:
                parser.error(str(exc))
            source = sources.h264_source(stream_url, grayscale=args.gray)
            effective = args.bitrate or camera_select.scaled_bitrate(
                width, height, requested_fps
            )
            source_label = f"H.264 {grayscale_mode} at {effective} bps"
        else:
            stream_url = camera_select.stream_url(
                camera,
                width,
                height,
                requested_fps,
                grayscale=grayscale_mode != "color",
            )
            source = sources.MjpegSource(stream_url, grayscale=args.gray)
            source_label = f"MJPEG {grayscale_mode}"
        print(
            f"Selected camera {camera['id']} "
            f"({camera.get('facing')} {camera.get('type')}) "
            f"at {width}x{height} @ {requested_fps:g} FPS {source_label}"
        )
        print(f"Connecting to {stream_url}...")

    pipe = pipeline.VisionPipeline(
        marker_width,
        marker_height,
        roi_detection=args.roi_detection,
        previous_with_roi=args.previous_with_roi,
        geometric_detection=args.geometric_detection,
        marker_size_ratio=args.marker_size_ratio,
        sentinel_enabled=not args.no_sentinel,
    )
    output_size = pipe.output_size
    if working_area is not None:
        print(f"Machine limit area: {working_area.to_dict()}")
    print(
        f"Marker-area aspect ratio: {marker_width:g}x{marker_height:g}; "
        f"corrected area size: {output_size[0]}x{output_size[1]} pixels "
        "(longest edge 1000 pixels)"
    )

    frame_times = deque()

    def reset_calibration():
        pipe.reset()

    debug = _make_debug(args)
    sink = _make_sink(args, pipe, marker_area, working_area, reset_calibration)

    stop = {"requested": False}

    def request_stop(signum, frame):
        stop["requested"] = True

    if args.sink == "json":
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)

    if args.debug_roi and debug is None:
        print(
            "--debug-roi is visible in the render window; add --debug-frames PATH "
            "to publish the overlay to the browser debug stream."
        )

    stats_checked = {"done": False}

    def check_stats_once():
        if stats_checked["done"] or args.source != "h264":
            return
        stats_checked["done"] = True
        _warn_commandhub_stats(grayscale_mode)

    try:
        if args.roi_detection:
            bootstrapped = _run_roi_bootstrap(
                args,
                source,
                pipe,
                sink,
                debug,
                marker_area,
                working_area,
                stop,
                on_first_frame=check_stats_once,
            )
            if bootstrapped is False:
                raise SystemExit(1)
            if bootstrapped == "stopped":
                return
        while not stop["requested"]:
            frame = source.read()
            if frame is None:
                break
            check_stats_once()
            if args.source == "video":
                pipeline_now = _source_now(source)
                stream_fps = getattr(source, "fps", None)
            else:
                frame_time = time.monotonic()
                frame_times.append(frame_time)
                while (
                    frame_times
                    and frame_times[0] < frame_time - FPS_WINDOW_SECONDS
                ):
                    frame_times.popleft()
                stream_fps = None
                if len(frame_times) >= 2:
                    elapsed = frame_times[-1] - frame_times[0]
                    if elapsed >= FPS_WINDOW_SECONDS * 0.8:
                        stream_fps = (len(frame_times) - 1) / elapsed
                pipeline_now = frame_time

            step = pipe.step(frame, now=pipeline_now)
            if args.debug_roi and pipe.roi_debug is None:
                pipe.debug_full_frame(frame)
            if not _publish_vision_step(
                sink,
                debug,
                step,
                frame,
                stream_fps,
                args,
                pipe,
                marker_area,
                working_area,
            ):
                break
    finally:
        source.close()
        if args.sink == "render":
            sink.close()


if __name__ == "__main__":
    main()
