# VisionGraph on Termux

This is the phone runtime. `termux_web.py` serves a text-only viewer and spawns
`visiongraph.py --sink json`; the `termux/` scripts run it as a service against
the local CommandHub (`127.0.0.1:8080`). The vision pipeline, camera source,
overlay, and pose schema are shared with the PC (`pipeline.py`, `sources.py`,
`overlay.py`, `snapshot.py`), and discovery is unified: mDNS when `zeroconf` is
present, otherwise the fixed local URL. Calibration is fresh per run and
confirms itself after two stable seconds; there is no saved-calibration catalog.

## 1. Set up sshd on the phone

Open Termux and run:

```sh
pkg update
pkg install -y openssh
passwd
sshd
whoami
ifconfig | grep inet
```

`sshd` listens on port **8022** by default. `whoami` prints your username (for example
`u0_a351`) and `ifconfig` prints the phone's IP (for example `192.168.1.67`).

From the PC:

```sh
ssh -p 8022 <username>@<phone-ip>
```

If password login is refused, edit `$PREFIX/etc/ssh/sshd_config` so it contains
`PasswordAuthentication yes`, then run `sshd` again.

To start sshd automatically after Termux is killed, either install the Termux:Boot app
and add a boot script that runs `sshd`, or add this to `~/.bashrc`:

```sh
if ! pgrep -x sshd >/dev/null 2>&1; then sshd; fi
```

## 2. Install the code and dependencies

Copy this branch to the phone (for example with `scp -P 8022`), then run:

```sh
cd ~/VisionGraph/termux
chmod +x install.sh
./install.sh
```

The installer installs only what is missing, then copies the Python files into
`$HOME/VisionGraph` (override with `VISIONGRAPH_DIR`) and verifies that `numpy`, `cv2`,
`cv2.aruco`, and `flask` import successfully.

OpenCV on Termux is provided by `opencv-python` from `x11-repo`. Adding `x11-repo` only
enables that package source — it does not install or start an X server, and the Termux
client never calls `cv2.imshow`. The installer adds the repo only when `cv2` is missing.
There is no headless OpenCV package in Termux yet (a request is still open upstream), so
using the packaged `opencv-python` without a display is still the lightest working option.

`zeroconf` is **not** installed or used on the phone. CommandHub is reached directly at
`http://127.0.0.1:8080`; its camera endpoints are `/api/cameras` and
`/stream/{id}?res=WxH&fps=N`.

If the verification step reports that `cv2.aruco` is missing, the installed OpenCV build
does not include the contrib modules. Install a build that provides `cv2.aruco` before
running the vision pipeline; the installer exits with an error in that case.

## 3. CommandHub launcher

The launcher should point at the local processing server (for example
`http://127.0.0.1:5000/`). Clicking **Launch Processing UI** from a laptop saves the URL
and opens `http://<phone-ip>:8080/processing-ui/`, where CommandHub proxies the page
running in Termux. CommandHub's access mode must be `ONLINE` for laptop access.

## 4. Run the web viewer

Only the drawing-area size is required:

```sh
cd ~/VisionGraph
python3 termux_web.py --width 600 --height 400 --fps 5
```

`--fps` is the capture and page refresh rate. Lower it (even below 1) for a lighter
setup. The server binds `127.0.0.1:5000`; override with `--host` and `--port`. The page
shows a low-FPS snapshot image, plain-text pose and status blocks, and buttons for
starting and stopping processing. Calibration is fresh per run and confirms itself;
there is no saved-calibration catalog.

The **Setup** panel accepts the same choices as `visiongraph.py`: drawing-area width and
height in mm, a camera, a resolution, and FPS. **Apply & Restart** saves them to the
service config and restarts the viewer; **Restart** restarts with the saved settings.
`--camera-id` and `--res WxH` are available when launching by hand.

## 5. HTTP API

The viewer is a text-only page: no camera image is served or displayed, and there
are no camera/resolution/FPS selectors. Those values come from command-line flags
(`--camera-id`, `--res`, `--fps`) validated by the shared `argv_config.py` module;
missing or invalid values exit with an error naming the argv index and listing
the available cameras and resolutions. The service script passes them from
`~/.config/visiongraph/termux_service.conf`.

- `GET /` — the small static page (`web/index.html`).
- `GET /api/state` — running flag, configured camera/resolution/FPS, calibration
  state, detected/missing marker IDs, pose (`x_mm`, `y_mm`, `angle_deg`, `valid`,
  `reason`, `reliability`), error, and timestamp.
- `GET /api/status` — lightweight health check (`running`, `updated_at`) used by
  the service script.
- `POST /api/cameras/refresh` — re-query CommandHub for cameras.
- `POST /api/start` — starts the vision worker with the argv configuration and
  returns immediately; the request body is ignored.
- `POST /api/stop` — stops the loop and releases the camera.
- `GET /debug/snapshot.jpg` — latest annotated debug frame (404 when
  `DEBUG_FRAMES=0`).

All responses send `Cache-Control: no-store`. The page polls `/api/state` once a
second; there are no image requests. Calibration confirms itself in the tracker
after two stable seconds, so the page has no calibration buttons.

## 6. Run as a service and autostart at boot

The installer creates a `visiongraph-service` command and a boot hook. Use it instead
of launching `termux_web.py` by hand:

```sh
visiongraph-service start
visiongraph-service status
visiongraph-service stop
visiongraph-service restart
```

`start` also launches `sshd` if it is not already running, then prints where the viewer
is available and how to stop it. The viewer PID is kept in
`~/.config/visiongraph/termux_web.pid` and output in `termux_web.log`. Settings live in
`~/.config/visiongraph/termux_service.conf` (`WIDTH`, `HEIGHT`, `FPS`, `CAMERA_ID`,
`RES`, `HOST`, `PORT`, `DEBUG_FRAMES`, `DEBUG_WIDTH`, `ROI_DETECTION`,
`PREVIOUS_WITH_ROI`, `GEOMETRIC_DETECTION`, `MARKER_SIZE_RATIO`, `ROI_DEBUG`).
Set `ROI_DETECTION=1` and exactly one of `PREVIOUS_WITH_ROI=1` or
`GEOMETRIC_DETECTION=1` to enable an ROI mode. Empty `CAMERA_ID` and `RES`
mean auto-select; edit the file or use the web Setup panel to change them.

The installer adds guarded lines to `~/.bashrc`, so opening Termux starts `sshd` and
the viewer if they are not already running. It also places an optional boot hook at
`~/.termux/boot/visiongraph`; install **Termux:Boot** from F-Droid and open it once if
you want them started at device boot without opening Termux first. Disable battery
optimization for Termux so the service is not killed while the screen is off.
