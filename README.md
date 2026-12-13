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
python visiongraph.py --sink render --source mjpeg --policy adaptive \
  --hub-url http://192.168.1.67:8080 --camera-id 2 --res 640x480 --fps 2 \
  --marker-width 600 --marker-height 400 --limit-scale 2 --warning-scale 1.8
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

At startup, enter the marker-area width and height (unless a saved calibration
supplies them). The marker area is the region bounded by the four corner
markers; it belongs to calibration and sets the millimetre scale of pose
estimates. The corrected image preserves its aspect ratio with its longest edge
scaled to 1000 pixels, and the outward-facing corners of the corner markers
align exactly with the four corners of the corrected view.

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

## Saving and Loading Calibration

Calibrations are stored in a named catalog at
`~/.config/visiongraph/calibrations.json`, so you can keep several setups and
switch between them. Press `s` once calibration is ready and enter a name; the
default is `cam-<camera_id>-<WxH>`, and pressing `s` again with that name updates
it. A saved calibration records the homography, the calibrated cutout size, the
marker area, the camera ID, and the camera resolution. The machine limit area is
not part of the calibration. At startup the client finds a saved calibration
with the same camera ID and resolution and loads it without prompting; when
several match, the last used one wins. If nothing matches, the marker-area
dimensions are requested and a new calibration is started. Loading restores
everything as a locked calibration, so the homography and cutout are not
recalculated. Press `l` during a run to manually pick another saved calibration
after pressing `r`; press `0` to cancel. A saved calibration is tied to its
camera ID, resolution, and corner-marker positions; if those change, the lock
is cleared and calibration starts again.

The app defaults to the largest camera resolution, tries higher resolutions if
calibration remains incomplete, and never lowers resolution automatically.
Requested FPS is reduced only when the stream is persistently running slowly.
The camera backend's autofocus and exposure controls are requested when
available; the app reports when the stream backend cannot lock them.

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
