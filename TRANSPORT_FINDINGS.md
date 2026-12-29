# Camera Transport Findings: Raw Y vs H.264 Colour vs H.264 Grayscale

Date: 2026-12-28/29
Device: Galaxy S20 FE 5G (SM-G781B), camera 2 (UltraWide), CommandHub
serving, VisionGraph in Termux receiving. Marker area 210x297 mm.
Supporting data: quality session `20261228-223254_galaxy_camera2_quality`
(60/60 cells), sustained sessions `20261228-235756` (light off, fps
only) and `20261229-004837` (light on, fps + step), all synced to
zetoserver under `~/VisionGraph-latest/videos/corner-deviation/`.
Plan and session log: `~/workspace/corner-deviation-plan.md`.

## Conclusion

Raw Y transport is not viable and should be removed. H.264 is the
transport at every resolution, on strong and weak phones alike.
Colour vs grayscale H.264 makes no measurable speed difference; whether
grayscale saves bandwidth at equal precision is the open question part
two (corner-deviation analysis) will answer. Tracking detection is fast
(~5 ms); bootstrap detection is the bottleneck above 960x720 and needs
a downscaled-search redesign.

## How we got here

### 1. The question

VisionGraph only needs brightness (Y) to find black/white markers.
Three ways to get frames from CommandHub to VisionGraph were candidates:

1. Raw Y: uncompressed grayscale plane over websocket
   (`/gray-ws/{id}?res=WxH&fps=30`), `width*height` bytes per frame.
2. H.264 colour: hardware-encoded video (`/h264-ws/{id}`).
3. H.264 grayscale: same endpoint with `grayscale=true`, mono capture
   effect before the MediaCodec surface encoder.

Hypotheses: raw might be more precise (no compression) and cheaper to
process (no decode, no colour conversion); grayscale H.264 might save
bandwidth/CPU versus colour. Miguel rejected angle jitter as the
quality metric (resolution confounds it) and chose corner deviation
against a raw reference, plus sustained fps/step. Planning came first:
"Let's not do it blindly."

### 2. What was built

- CommandHub (uncommitted on zetoserver, installed on Galaxy): raw
  `/gray-ws` endpoint copying only the Y plane; `grayscale=true` on
  `/h264-ws` via `CaptureRequest.CONTROL_EFFECT_MODE` mono.
- VisionGraph `corner_session.py` + `corner_capture.py` + tests
  (pushed: `7a90425`, `718a61c`, `b6f7380`, `1eb5a66`): quality matrix
  (5 resolutions 640x480..4000x3000, 4:3 only; H.264 bitrates
  2/4/8/16/32 Mbps colour+gray; raw reference + raw drift repeat per
  group; 60 cells) and sustained matrix (5 resolutions x 3 transports,
  60 s each, scaled bitrate 0.09 bits/pixel/frame, floor 8 Mbps,
  stats JSON only). Raw captures stored as `.gray` binary (exact Y
  bytes, memmap-able). Sustained step uses the real `VisionPipeline`
  (bootstrap_step until calibrated, then step), after Miguel rejected
  an invented simplified step workload.

### 3. Bugs found on the way (all fixed, all instructive)

- Raw-gray first connection after idle/transport switch could close
  with no frames: fixed with up to 3 attempts, 2 s/5 s backoff.
- H.264 warmup discard threw away SPS/PPS (sent once at connect),
  producing unremuxable files: fixed by caching SPS/PPS during warmup
  and starting recording at the first IDR.
- Sustained H.264 decoder fed websocket messages as packets: fixed to
  `codec.parse()` then decode, matching the live viewer.
- CommandHub OOM at 4000x3000 raw: 18 MB NV21 buffer + 12 MB copy per
  frame, 256 MB heap. Fixed by direct Y-plane copy, `largeHeap`, and
  decisively `flush()` after websocket send so Ktor cannot queue 12 MB
  frames faster than they drain.
- Scene change went unnoticed: someone turned the room light off
  during the first sustained session; calibration never locked after
  cell 1 and step times were bootstrap-in-the-dark. Brightness audit
  proved the quality session was clean (mean ~104.4 constant across
  all 60 cells); sustained was rerun with light on. Image-change
  guard (brightness/marker alert) deferred to another day at Miguel's
  direction.

### 4. Evidence

Delivered fps, sustained 60 s, light-on rerun (first-10 s vs last-10 s
showed no throttling decay in any cell):

| Resolution | Raw | H.264 colour | H.264 gray |
|---|---:|---:|---:|
| 640x480 | 20.5 | 28.4 | 28.2 |
| 960x720 | 21.1 | 28.3 | 28.5 |
| 1440x1080 | 21.7 | 28.7 | 28.9 |
| 1920x1440 | 21.6 | 27.8 | 28.1 |
| 4000x3000 | 6.2 | 14.1 | 13.8 |

Raw caps ~21 fps at every normal resolution and collapses at
4000x3000. H.264 holds ~28.5 fps to 1920x1440. Quality-session fps
agreed (raw 19.8-22.3, 12.0 at 4000x3000; H.264 26.3-29.3 everywhere).
Colour vs gray: no meaningful difference anywhere.

Step times, separated into B step (bootstrap, full-frame search before
calibration) and T step (tracking, ROI detection after calibration) —
merging them into one column was a reporting error that made the
system look broken at high resolution:

| Resolution | Transport | B step median | T step median | Calibrated |
|---|---|---:|---:|---|
| 640x480 | raw | — | 3.7 ms | yes |
| 640x480 | H.264 colour | — | 4.8 ms | yes |
| 640x480 | H.264 gray | — | 4.7 ms | yes |
| 960x720 | raw | 66.9 ms | — | late |
| 960x720 | H.264 colour | — | 5.0 ms | yes |
| 960x720 | H.264 gray | — | 5.1 ms | yes |
| 1440x1080 | raw | 159.5 ms | — | no |
| 1440x1080 | H.264 colour | 130.4 ms | — | no |
| 1440x1080 | H.264 gray | 130.4 ms | — | no |
| 1920x1440 | raw | 360.9 ms | — | no |
| 1920x1440 | H.264 colour | 257.7 ms | — | no |
| 1920x1440 | H.264 gray | 257.7 ms | — | no |
| 4000x3000 | raw | 2689 ms | — | no |
| 4000x3000 | H.264 colour | 2429 ms (n=1) | — | no |
| 4000x3000 | H.264 gray | 2446 ms (n=1) | — | no |

Blanks are phases that finished too fast to isolate (B at low
resolution) or never ran (T where calibration never locked). T step
~5 ms is a median of 1600-1700 frames; B step at 4000x3000 H.264 is a
single processed frame, order-of-magnitude only.

Why calibration fails above 960x720: ArUco IDs found in raw reference
frames are [0,1,2,3,4] at 640x480 but only [2,3,4] from 960x720 up.
Markers 0 and 1 are not detected at higher resolutions on this scene
(bootstrap status: "3/5 IDs from 4 candidates"), and calibration needs
all four corners stable. Lower resolution detects more robustly,
likely because downscaling smooths shadow/scribble noise. Bootstrap
cost also scales with pixels (130 ms at 1440x1080 to ~2.4 s at
4000x3000), so processed frames are sparse. Fix direction: bootstrap
search on a downscaled copy, refine corners at full resolution, then
ROI-track as now. Tracking itself is not the problem; evaluate
already measured ~3 ms geometric step at 1920x1080 on this phone.

Weak-phone evidence (TCL 5033F, 1280x720, 10 s counts, 2026-12-28):
raw Y 5.3 fps at 4.93 MB/s vs H.264 24 fps at 0.88 MB/s. Grayscale vs
colour byte count at fixed 8 Mbps showed no saving (encoder fills its
budget). Raw gets relatively worse as the phone gets weaker: hardware
H.264 encode is free, raw pixel copying through CPU/websocket/Python
is not. Raw is not the fix for older phones; it is the opposite.

Precision evidence so far: at 4000x3000, H.264 8 Mbps smeared marker
edges (angle jitter range 0.29 deg); scaled bitrate 32.4 Mbps reduced
range to 0.08 deg. Compression damage is a bitrate-starvation effect,
mostly gone at scaled bitrate. Raw's remaining precision edge is
expected near the sensor noise floor; part two will measure it exactly
(corner deviation vs raw reference, per resolution/bitrate/colour-gray,
minimum bitrate at <=1.5x noise floor, derived bits/pixel/frame for
colour and gray versus the current 0.09 formula).

### 5. Decisions

- Remove raw Y transport: `/gray-ws` endpoint in CommandHub and raw
  mode in capture/live paths. Keep raw captures already on disk as the
  deviation-analysis reference. (Removal not yet executed; CommandHub
  changes are uncommitted, so removal there is partly "don't commit
  the endpoint".)
- Ship H.264 with scaled bitrate (0.09 bits/pixel/frame, floor 8 Mbps,
  cap 50 Mbps) until part two replaces 0.09 with a measured value,
  possibly different for colour and gray.
- Colour vs gray decided by part two: gray only wins if it reaches
  noise-floor precision at a lower bitrate; then measure what the
  saved bandwidth buys in fps/CPU, Galaxy first, TCL after.
- Rebuild bootstrap with downscaled search; separate B step and T step
  in all future reporting.
- TCL modes (faked 720p step, no-step bitrate/fps table) remain
  planned, tracked as goal_b30dda4ea2e4; TCL has no PyAV on arm32
  Termux, so it cannot run the current capture as-is.
- Shared config file for machine defaults (marker area 210x297) to be
  raised after part one and part two, tracked as goal_9ab9d2fa233d.

## Open questions

- Part two deviation numbers: minimum bitrate per resolution for
  colour and gray, measured bits/pixel/frame, raw precision edge size.
- T step live at 1440x1080+ (unmeasured; expected ~5 ms, blocked by
  bootstrap).
- Image-change guard design (brightness/marker-count alert during
  capture).
- CommandHub uncommitted changes: keep grayscale endpoint + OOM fixes,
  drop raw endpoint, then commit/push on Miguel's approval.
