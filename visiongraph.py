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
import signal
import time
from collections import deque

import argv_config
import camera_select
import discovery
import overlay
import pipeline
import sources


FPS_WINDOW_SECONDS = 3.0
CALIBRATION_RETRY_SECONDS = 15.0


def _fps_levels(requested_fps):
    """Descending FPS ladder that can step below the requested rate."""
    requested = float(requested_fps)
    levels = [requested]
    floor = min(1.0, requested)
    while len(levels) < 6:
        next_level = max(floor, round(levels[-1] * 0.8, 1))
        if next_level >= levels[-1]:
            break
        levels.append(next_level)
    return tuple(levels)


def build_parser():
    parser = argparse.ArgumentParser(description="VisionGraph runtime")
    parser.add_argument("--source", choices=["mjpeg"], default="mjpeg")
    parser.add_argument("--sink", choices=["render", "json"], default="render")
    parser.add_argument("--policy", choices=["fixed", "adaptive"], default="fixed")
    parser.add_argument("--output", help="state file for --sink json")
    parser.add_argument("--debug-frames", help="annotated JPEG for browser debugging")
    parser.add_argument("--debug-width", type=int, default=640)
    parser.add_argument("--hub-url", help="CommandHub base URL (skips mDNS)")
    argv_config.add_arguments(parser, marker_area=True, limit=True)
    return parser


def _resolve_config(parser, argv, args):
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


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.sink != "json":
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
        os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts")
    if args.sink == "json" and not args.output:
        parser.error("--output is required with --sink json")
    config = _resolve_config(parser, argv, args)

    camera = config["camera"]
    width, height = config["resolution"]
    marker_width = config["marker_width"]
    marker_height = config["marker_height"]
    marker_area = (marker_width, marker_height)
    working_area = config.get("area")
    requested_fps = config["fps"]

    pipe = pipeline.VisionPipeline(marker_width, marker_height)
    output_size = pipe.output_size
    if working_area is not None:
        print(f"Machine limit area: {working_area.to_dict()}")
    print(
        f"Marker-area aspect ratio: {marker_width:g}x{marker_height:g}; "
        f"corrected area size: {output_size[0]}x{output_size[1]} pixels "
        "(longest edge 1000 pixels)"
    )

    stream_url = camera_select.stream_url(camera, width, height, requested_fps)
    print(
        f"Selected camera {camera['id']} "
        f"({camera.get('facing')} {camera.get('type')}) "
        f"at {width}x{height} @ {requested_fps} FPS"
    )
    print(f"Connecting to {stream_url}...")
    source = sources.MjpegSource(stream_url)

    adaptive = args.policy == "adaptive" and args.sink == "render"
    resolutions = camera_select.choose_resolution_steps(camera)
    try:
        resolution_index = resolutions.index((width, height))
    except ValueError:
        resolution_index = 0
    fps_levels = _fps_levels(requested_fps)
    fps_index = 0

    frame_times = deque()
    slow_windows = 0
    started = time.monotonic()
    last_fps_evaluation = started
    calibration_started = started
    last_resolution_retry = started

    def reset_calibration():
        nonlocal calibration_started
        pipe.reset()
        calibration_started = time.monotonic()

    debug = _make_debug(args)
    sink = _make_sink(args, pipe, marker_area, working_area, reset_calibration)

    stop = {"requested": False}

    def request_stop(signum, frame):
        stop["requested"] = True

    if args.sink == "json":
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)

    try:
        while not stop["requested"]:
            frame = source.read()
            if frame is None:
                break
            frame_time = time.monotonic()
            frame_times.append(frame_time)
            while frame_times and frame_times[0] < frame_time - FPS_WINDOW_SECONDS:
                frame_times.popleft()
            stream_fps = None
            if len(frame_times) >= 2:
                elapsed = frame_times[-1] - frame_times[0]
                if elapsed >= FPS_WINDOW_SECONDS * 0.8:
                    stream_fps = (len(frame_times) - 1) / elapsed

            step = pipe.step(frame, now=frame_time)

            if adaptive:
                if (
                    not step.result.calibrated
                    and frame_time - calibration_started >= CALIBRATION_RETRY_SECONDS
                ):
                    if (
                        resolution_index > 0
                        and frame_time - last_resolution_retry
                        >= CALIBRATION_RETRY_SECONDS
                    ):
                        resolution_index -= 1
                        width, height = resolutions[resolution_index]
                        print(
                            "Calibration is still incomplete; trying higher "
                            f"resolution {width}x{height} before reducing FPS"
                        )
                        stream_url = camera_select.stream_url(
                            camera, width, height, requested_fps
                        )
                        source.reopen(stream_url)
                        pipe.reset()
                        frame_times.clear()
                        now = time.monotonic()
                        last_fps_evaluation = now
                        calibration_started = now
                        last_resolution_retry = now
                        slow_windows = 0
                        continue
                    calibration_started = frame_time

                if (
                    stream_fps is not None
                    and frame_time - last_fps_evaluation >= FPS_WINDOW_SECONDS
                    and (step.result.calibrated or resolution_index == 0)
                ):
                    if stream_fps < requested_fps * 0.75:
                        slow_windows += 1
                    else:
                        slow_windows = 0
                    last_fps_evaluation = frame_time

                    if slow_windows >= 2:
                        if fps_index + 1 < len(fps_levels):
                            fps_index += 1
                            requested_fps = fps_levels[fps_index]
                            print(
                                f"Stream is slow; keeping {width}x{height} "
                                f"resolution and reducing requested FPS to "
                                f"{requested_fps}"
                            )
                            stream_url = camera_select.stream_url(
                                camera, width, height, requested_fps
                            )
                            source.reopen(stream_url)
                            frame_times.clear()
                            last_fps_evaluation = time.monotonic()
                        else:
                            print(
                                "Stream remains slow at "
                                f"{requested_fps} requested FPS"
                            )
                        slow_windows = 0

            if args.sink == "json":
                sink.handle(step, frame)
                if debug is not None:
                    debug.publish(
                        overlay.prepare_display_frame(
                            frame,
                            step.result,
                            False,
                            step.estimate,
                            marker_area,
                            working_area,
                        )
                    )
            else:
                display = sink.render(step, frame, stream_fps)
                if debug is not None:
                    debug.publish(display)
                if not sink.handle_key():
                    break
    finally:
        source.close()
        if args.sink == "render":
            sink.close()


if __name__ == "__main__":
    main()
