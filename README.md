# VisionGraph
A low-cost camera-feedback polargraph controlled by a phone and ESP32.

## Layout

One codebase runs on both the PC and the phone. `visiongraph.py` is the single
entrypoint: `--sink render` opens the PC window, `--sink json` writes the pose
state file read by the phone viewer. The pipeline, camera source, overlay, and
state schema (`pipeline.py`, `sources.py`, `overlay.py`, `snapshot.py`) are
shared. Platform extras live in `window_sink.py` (PC) and `termux_web.py`,
`web/`, and `termux/` (phone). Discovery uses mDNS when `zeroconf` is installed
and otherwise falls back to `--hub-url` (PC) or `127.0.0.1` (phone).

## Concept

VisionGraph uses a camera to track markers for a polargraph. In the current
prototype, the phone's CommandHub provides camera discovery and video, while
the host PC runs the OpenCV ArUco detection and displays the live stream.

The ESP32 is intended to act as a simple motor controller. Polargraph
kinematics and motor-command integration are not implemented in this client.

## Architecture

Host PC
└── OpenCV ArUco detection and live display
        │ HTTP camera list and video stream
        ↓
Phone running CommandHub
└── Camera access
        │
        ↓
      ESP32 (planned motor control)

## Run

Install dependencies with `python -m pip install -r requirements.txt`. Camera,
resolution, and FPS come from command-line arguments; discovery uses mDNS unless
`--hub-url` pins the CommandHub.

PC window:

```
python visiongraph.py --sink render --source mjpeg \
  --hub-url http://192.168.1.67:8080 --camera-id 2 --res 640x480 --fps 2 \
  --marker-area 600x400 --limit-scale 2 --warning-scale 1.8
```

Press `f` to toggle fullscreen, `c` to confirm a ready calibration and lock it,
`r` to clear the lock and marker history and recalibrate, `v` to toggle between
the full camera frame and the calibrated area, or `q` to quit. The calibrated
area is shown by default. If the stream drops, the source reconnects every three
seconds. On the phone the same pipeline runs headless as
`python visiongraph.py --sink json --output <state.json>` and is spawned by
`termux_web.py`; see `termux/README.md`.

`--debug-frames PATH` additionally publishes an annotated JPEG (`--debug-width`
to downscale, default 640) that the phone viewer serves at `/debug/snapshot.jpg`.
It is off by default.

There are three detection modes:

- Default: previous full-frame detection, unchanged.
- `--roi-detection --previous-with-roi`: geometry seeds ROI boxes from the four
  corner markers, with the carriage assumed inside them; previous detection then
  runs only inside those boxes.
- `--roi-detection --geometric-detection`: ArUco confirms the middle marker (ID
  `4`) during bootstrap and its corners seed the carriage ROI. The four corners
  are found geometrically, then all live detection is geometric inside the ROI
  boxes. Corner candidates must have a dark border and a light inner square and
  share a similar size within `--marker-size-ratio` (default `1.8`). The
  carriage is exempt from that size check and is not re-decoded with ArUco live.

Examples, added to any `visiongraph.py` command:

```
--roi-detection --geometric-detection --debug-roi
--roi-detection --previous-with-roi --marker-size-ratio 1.8
```

Both ROI modes do one full-frame bootstrap before tracking, then never scan the
full frame again. Geometric mode waits for ArUco to confirm the middle marker
and seeds the carriage ROI from it. If bootstrap cannot calibrate within 15
seconds it exits with an error. `--debug-roi` draws candidates, ArUco carriage
seed, black/white confirmation, size rejects, ROI boxes, and refined corners on
the debug JPEG and render window.
On the phone, set `ROI_DETECTION=1`, `PREVIOUS_WITH_ROI=1` or
`GEOMETRIC_DETECTION=1`, `MARKER_SIZE_RATIO=1.8`, `ROI_DEBUG=1`, and
`DEBUG_FRAMES=1` in `~/.config/visiongraph/termux_service.conf`.

At startup, supply the marker-area size with `--marker-area WxH` in mm (e.g.
`600x400`). The marker area is the region bounded by the four corner markers; it
belongs to calibration and sets the millimetre scale of pose estimates. The
corrected image preserves its aspect ratio with its longest edge scaled to 1000
pixels, and the outward-facing corners of the corner markers align exactly with
the four corners of the corrected view.

The machine's limit area is separate from the marker area and may be smaller or
larger than it. It is stored at `~/.config/visiongraph/limit_area.json`; when no
file exists, startup asks for two scale factors relative to the marker area:
the limit scale (`2` means a rectangle twice the marker size) and the warning
scale (`1.8`; it must be positive and no larger than the limit scale, and a
value below `1` puts the warning rectangle inside the marker area). Both
rectangles are centered on the marker area, so the warning band is the difference between
them. Press Enter to accept `2` and `1.8`, or type `a` at the first prompt to
enter raw minimum/maximum X/Y and per-axis warning margins in millimetres. In
the calibrated view the marker area is outlined in yellow and the limit area in
orange. A carriage pose outside either area is flagged on screen.

## Realtime Benchmark

`benchmark.py` measures the real `visiongraph.py --sink json` path against the
live CommandHub MJPEG stream. It requires an explicit camera and marker area,
discovers every advertised >=640x480 resolution for that camera at runtime, and
tests all three detection modes (`previous`, `previous-with-ROI`, `geometric`)
at 30 FPS. Each run is timed for exactly 10 seconds after calibration.

```
python benchmark.py --camera-id 2 --marker-area 210x297 \
  [--hub-url http://127.0.0.1:8080] [--output /sdcard/Download/visiongraph_benchmark.csv]
```

Rows are appended to the CSV as each run finishes (default
`/sdcard/Download/visiongraph_benchmark.csv`), and progress, PASS/FAIL lines,
and a summary are printed with only the standard library. `--calibration-timeout`
(default 60 seconds) bounds how long a run may spend calibrating before it is
marked failed and the matrix continues.

## Local Video Fixtures

Recordings let the detection and benchmark checks run without the phone in the
loop. `record_video.py` records a CommandHub camera at its highest advertised
resolution (30 s at 30 FPS by default) into the local `videos/` folder:

```
python record_video.py --camera-id 2 --marker-area 600x400 \
  [--hub-url http://192.168.1.67:8080] [--seconds 30] [--fps 30] [--res 1280x720]
```

For each clip it writes a JSON sidecar listing the recorded marker area and
every advertised resolution plus a plain `camera<id>_resolutions.txt` list.
`--video-dir` or `VISIONGRAPH_VIDEO_DIR` overrides the default `<repo>/videos/`
folder. Recordings and sidecars stay local: `videos/` and video extensions are
gitignored and must not be committed.

Run the untimed detection checks over every clip in the folder, every eligible
resolution (`>=640x480` and no larger than the recording), and all three
detection modes. The marker area comes from each clip's sidecar by default;
`--marker-area` overrides it for every clip:

```
python video_detection_test.py [--marker-area 600x400] [--modes previous previous-with-ROI geometric]
```

The checks exit non-zero if calibration is not reached and confirmed, if marker
`4` or a valid pose is missing on more than `--min-coverage` (default 80%) of
calibrated live frames, or if a ROI mode scans the full frame again. They assert
no timing values.

For performance, add `--video` to `benchmark.py`:

```
python benchmark.py --video [--marker-area 210x297] \
  [--video-dir videos] [--camera-id 2] [--fit crop|stretch] [--measure-video-seconds 10]
```

It scans the folder (an absent or empty folder exits with an error), runs every
clip through every eligible sidecar resolution and detection mode using the
sidecar marker area (`--marker-area` overrides it), and measures the pipeline in
wall time over a fixed window of video seconds after calibration. Pipeline
timestamps advance deterministically with the video frame clock. `--fit crop`
(default) center-crops to the target aspect ratio before resizing; `--fit
stretch` resizes without cropping. `visiongraph.py --source video --video PATH
[--res WxH] [--fit crop|stretch]` replays a single clip using its sidecar marker
area unless `--marker-area` is supplied.

## Manual Carriage Control

`python commandhub_manual_control.py` is a standalone, human-in-the-loop bench
tool for driving the carriage by keypress. It uses the same CommandHub
discovery as the camera client and sends raw `P <pin> <0-255>` commands to
`POST /bluetooth-send`, which the phone relays over Bluetooth to the
ESP32/Arduino. It fetches the paired devices from `GET /api/bluetooth/devices`
(the same list shown on CommandHub's `/bluetooth` page) and shows a numbered
menu; press Enter to accept the first device. `--device <MAC>` skips the menu.
The tool calls `POST /bluetooth-connect` and only starts the key controls when
CommandHub reports `Connected to ...`; a failed connection exits without
sending any motor commands. Bluetooth must be enabled in CommandHub's privacy
settings.
Enter the up/down speed for each motor after connecting (motor 1:
IN1 32 / IN2 33; motor 2: IN3 25 / IN4 26). Left/right arrows select a motor,
up/down drive it, space stops all motors, and `q` stops all and exits. The
control panel needs at least 76 columns by 12 rows; if the terminal is smaller
it displays a resize message and waits (ignoring keys) until you enlarge it.

This tool is not used by the CV client and moves the carriage only in response
to your keys.

## Marker Tracking and Calibration

The client uses the `DICT_4X4_50` ArUco dictionary. IDs 0, 1, 3, and 2 define
the surface corners clockwise from the top-left; the homography maps the
outward-facing corner of each marker directly to a corner of the corrected
view. ID 4 is detected and tracked as an additional reference but is not
assumed to be at the center or used to calculate the homography. Each corner
marker must be consistently observed in at least 3 of the latest 5 frames.

Calibration observations are collected across frames, so all four corner
markers do not need to appear together. Each incoming frame is warped to the
top-down view, then live detections and tracking overlays are drawn at their
transformed positions. Remembered positions expire after two seconds and are
never used to calibrate. Movement of a corner marker invalidates calibration.
Detection gathers candidates from several image-processing variants and chooses
the one closest to the marker's consensus size instead of the largest contour,
so a threshold variant cannot fuse the black border with the white background
and report an oversized box. Each expected ID also has a continuous track: a
new detection is accepted only if it appears near the position predicted from
recent motion, so markers cannot teleport, and brief dropouts are coasted over.
The carriage pose may use a coasted position only for 0.3 seconds and is
flagged as `PREDICTED`; calibration always uses fresh detections only. Position
and speed gates can be tuned with the `MarkerTracker` and `PoseEstimator`
configuration objects.

Calibration is provisional until you press `c`. Confirming it locks the
homography and the calibrated cutout; only the carriage marker (ID 4) is then
tracked and drawn, while corner markers are still detected solely to notice
movement. If a corner marker moves consistently, the lock is cleared, a new
provisional calibration is computed, and `c` must be pressed again. `r` clears
the lock and recollects calibration observations at any time.

The app tries higher resolutions if calibration remains incomplete and never
lowers resolution automatically. Requested FPS is reduced only when the stream
is persistently running slowly. Camera controls such as autofocus, exposure,
and buffer size belong to CommandHub: this client only reads its MJPEG stream,
so it cannot lock them.

Run tests with `python -m unittest discover -s tests`.

## CommandHub API Contract

This client expects CommandHub to expose these HTTP endpoints:

- `GET /api/cameras` returns a JSON array of camera objects. Each object must
  include `id`; camera scoring also uses `facing`, `type`, and `isPhysical`,
  while resolution selection uses `supportedResolutions`, an array of objects
  with integer `width` and `height` fields.
- `GET /stream/{id}?res={width}x{height}&fps={fps}` returns a live video stream
  readable by OpenCV. The client starts at 15 FPS and may lower its FPS
  request when the stream is persistently slow; it keeps the selected
  resolution.

The CommandHub URL is discovered over local zeroconf HTTP service discovery or
loaded from `~/.config/visiongraph/last_hub_url`. This documents the client-side
contract; the endpoint implementation belongs to the CommandHub project.

## Status

Early development.
