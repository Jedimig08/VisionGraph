#!/usr/bin/env python3
"""Minimal text-only viewer for the VisionGraph phone runtime."""

import argparse
import atexit
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from flask import Flask, jsonify, send_file, send_from_directory

import argv_config
import camera_select
import discovery
import snapshot
import state_store

WEB_DIR = Path(__file__).resolve().parent / "web"
VISION_SCRIPT = Path(__file__).resolve().with_name("visiongraph.py")
STATE_PATH = state_store.default_state_path()
HUB_URL = "http://127.0.0.1:8080"

empty_pose = snapshot.empty_pose


def _validate_detection_modes(parser, args):
    if not args.roi_detection and (
        args.previous_with_roi or args.geometric_detection
    ):
        parser.error("--roi-detection is required for ROI detection modes")
    if args.roi_detection and args.previous_with_roi == args.geometric_detection:
        parser.error(
            "--roi-detection requires exactly one of --previous-with-roi or --geometric-detection"
        )


class VisionProcessor:
    def __init__(
        self,
        area_width,
        area_height,
        fps=2.0,
        camera_id=None,
        resolution=None,
        state_path=None,
        debug_frames=None,
        debug_width=None,
        roi_detection=False,
        previous_with_roi=False,
        geometric_detection=False,
        marker_size_ratio=1.8,
        debug_roi=False,
    ):
        self.area_width = float(area_width)
        self.area_height = float(area_height)
        self.fps = float(fps)
        self.camera_id = str(camera_id) if camera_id else None
        self.resolution = tuple(resolution) if resolution else None
        self.state_path = Path(state_path) if state_path else STATE_PATH
        self.debug_frames = Path(debug_frames) if debug_frames else None
        self.debug_width = int(debug_width) if debug_width else None
        self.roi_detection = bool(roi_detection)
        self.previous_with_roi = bool(previous_with_roi)
        self.geometric_detection = bool(geometric_detection)
        self.marker_size_ratio = float(marker_size_ratio)
        self.debug_roi = bool(debug_roi)
        self.reader = state_store.StateReader(self.state_path)
        self.process = None
        self.pid = None
        self.cameras = []
        self.error = None

    def camera_options(self):
        return [
            {
                "id": str(camera.get("id", "")),
                "facing": camera.get("facing"),
                "type": camera.get("type"),
                "resolutions": [
                    [int(entry["width"]), int(entry["height"])]
                    for entry in camera.get("supportedResolutions", [])
                ],
            }
            for camera in self.cameras
        ]

    def refresh_cameras(self):
        try:
            cameras = camera_select.get_cameras()
        except Exception as exc:
            self.error = str(exc)
            return {"refreshed": False, "message": f"could not list cameras: {exc}"}
        self.cameras = cameras
        self.error = None
        return {"refreshed": True, "message": f"found {len(cameras)} cameras"}

    def _alive(self):
        if self.process is None:
            return False
        if self.process.poll() is None:
            return True
        self.process = None
        self.pid = None
        return False

    def state_json(self):
        pose = empty_pose()
        error = None
        updated_at = None
        data = self.reader.read()
        if isinstance(data, dict):
            if isinstance(data.get("pose"), dict):
                pose = data["pose"]
            error = data.get("error")
            updated_at = data.get("updated_at")
        return {
            "running": self._alive(),
            "camera_id": self.camera_id,
            "resolution": list(self.resolution) if self.resolution else None,
            "fps": self.fps,
            "area": [self.area_width, self.area_height],
            "roi_detection": self.roi_detection,
            "previous_with_roi": self.previous_with_roi,
            "geometric_detection": self.geometric_detection,
            "marker_size_ratio": self.marker_size_ratio,
            "debug_roi": self.debug_roi,
            "cameras": self.camera_options(),
            "pose": pose,
            "error": self.error or error,
            "updated_at": updated_at,
        }

    def request_start(self):
        if self._alive():
            return {"started": False, "message": "vision worker is already running"}
        if not self.camera_id or not self.resolution:
            return {
                "started": False,
                "message": "camera and resolution must be supplied with --camera-id and --res",
            }
        camera_id = self.camera_id
        chosen = self.resolution
        fps = self.fps

        self.state_path.unlink(missing_ok=True)
        command = [
            sys.executable,
            str(VISION_SCRIPT),
            "--sink",
            "json",
            "--source",
            "mjpeg",
            "--hub-url",
            HUB_URL,
            "--camera-id",
            camera_id,
            "--res",
            f"{chosen[0]}x{chosen[1]}",
            "--fps",
            f"{fps:g}",
            "--marker-area",
            f"{self.area_width:g}x{self.area_height:g}",
            "--output",
            str(self.state_path),
        ]
        if self.debug_frames is not None:
            command += ["--debug-frames", str(self.debug_frames)]
            if self.debug_width:
                command += ["--debug-width", str(self.debug_width)]
        if self.roi_detection:
            command += ["--roi-detection"]
            if self.previous_with_roi:
                command += ["--previous-with-roi"]
            if self.geometric_detection:
                command += ["--geometric-detection"]
        command += ["--marker-size-ratio", f"{self.marker_size_ratio:g}"]
        if self.debug_roi:
            command += ["--debug-roi"]
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.pid = self.process.pid
        self.camera_id = camera_id
        self.resolution = chosen
        self.fps = fps
        self.error = None
        return {
            "started": True,
            "message": f"starting camera {camera_id} at {chosen[0]}x{chosen[1]}",
        }

    def stop(self):
        process = self.process
        self.process = None
        self.pid = None
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
        try:
            state_store.write_state(
                self.state_path,
                snapshot.state_payload(
                    snapshot.empty_pose("stopped"), None, time.time()
                ),
            )
        except OSError:
            pass
        return {"stopped": True, "message": "vision loop stopped"}


def create_app(processor):
    app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="/static")

    @app.after_request
    def no_cache(response):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        return response

    @app.get("/")
    def index():
        return send_from_directory(WEB_DIR, "index.html")

    @app.get("/debug/snapshot.jpg")
    def debug_snapshot():
        debug_frames = getattr(processor, "debug_frames", None)
        if debug_frames is None or not debug_frames.exists():
            return jsonify({"error": "debug frames disabled"}), 404
        return send_file(debug_frames, mimetype="image/jpeg")

    @app.get("/api/state")
    def state():
        return jsonify(processor.state_json())

    @app.get("/api/status")
    def status():
        data = processor.state_json()
        return jsonify({"running": data["running"], "updated_at": data["updated_at"]})

    @app.post("/api/cameras/refresh")
    def refresh_cameras():
        return jsonify(processor.refresh_cameras())

    @app.post("/api/start")
    def start():
        result = processor.request_start()
        return jsonify(result), 200 if result["started"] else 400

    @app.post("/api/stop")
    def stop():
        return jsonify(processor.stop())

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description="VisionGraph text-only phone viewer")
    parser.add_argument("--width", type=float, required=True)
    parser.add_argument("--height", type=float, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug-frames")
    parser.add_argument("--debug-width", type=int, default=640)
    parser.add_argument("--roi-detection", action="store_true")
    parser.add_argument("--previous-with-roi", action="store_true")
    parser.add_argument("--geometric-detection", action="store_true")
    parser.add_argument("--marker-size-ratio", type=float, default=1.8)
    parser.add_argument("--debug-roi", action="store_true")
    argv_config.add_arguments(parser)
    args = parser.parse_args(argv)
    _validate_detection_modes(parser, args)
    discovery.use_static_url(HUB_URL)
    try:
        config = argv_config.resolve(sys.argv[1:] if argv is None else argv, args)
    except argv_config.ConfigError as exc:
        parser.error(str(exc))

    processor = VisionProcessor(
        args.width,
        args.height,
        fps=config["fps"],
        camera_id=config["camera_id"],
        resolution=config["resolution"],
        debug_frames=args.debug_frames,
        debug_width=args.debug_width,
        roi_detection=args.roi_detection,
        previous_with_roi=args.previous_with_roi,
        geometric_detection=args.geometric_detection,
        marker_size_ratio=args.marker_size_ratio,
        debug_roi=args.debug_roi,
    )
    processor.cameras = config["cameras"]

    def shutdown(_signum, _frame):
        processor.stop()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    atexit.register(processor.stop)
    create_app(processor).run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
