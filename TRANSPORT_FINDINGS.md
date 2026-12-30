# Camera Transport Findings: Raw Y vs H.264 Colour vs Mono/GL Grayscale

> **UPDATE (2026-12-30): real grayscale now measured, conclusions
> superseded where they conflict.** CommandHub is Camera2-primary
> with CameraX fallback only (pushed `7d2477f`), AE/AF/AWB settle
> then lock, HAL noise reduction/edge enhancement/stabilisation off.
> Two grayscale modes: `grayscale=true`/`mono` = Camera2 mono
> effect, camera -> encoder directly; `grayscale=gl` = GL shader,
> camera -> SurfaceTexture -> GLES luminance -> encoder.
> Verified with VisionGraph `transport_check.py` (decoded fps +
> channel spread; real gray spread 0):
>
> | Phone | colour | mono | gl | raw |
> |---|---:|---:|---:|---:|
> | Galaxy 960x720 | 30.8 fps, spread 18.5 | 30.4, spread 18.2 NOT GRAY | 30.5, spread 0 | 8.2 |
> | TCL 1280x720 | 19.2, spread 7.2 | 19.4, spread 0 gray | 9.8, spread 0 | 9.8 |
>
> Mono works on TCL (advertises no mono support) and does nothing
> on Galaxy (advertises mono). GL gray is real everywhere but TCL's
> GPU/HAL SurfaceTexture path caps ~9.8 fps at any resolution.
> Recommendation: TCL mono, Galaxy GL. Camera2 colour roughly
> doubles CameraX colour on TCL (~19 vs ~8-11 fps) because frames
> go camera -> encoder surface with no CPU copy.
>
> Low-bitrate corner run (2026-12-30, still scene, proper
> corner_capture/analyze): GL gray Y closer to raw than colour Y
> at 960x720 (offset-corrected PSNR ~31.9 vs ~29.2 dB) and
> 4000x3000 (~29.8-32.3 vs ~28.3-29.3), edge error lower
> everywhere; precision flat 0.5-3 Mbps configured at 960x720
> (encoder floor ~1.3-1.6 Mbps actual), 4000x3000 gray keeps
> gaining to 3 Mbps. Motion untested. Gray has a larger systematic
> offset vs raw (~-5.3 vs ~-3 levels): calibrate and run in the
> same mode.
>
> TCL background-load evaluate (dark and torch-lit): GL gray load
> step lower than colour load, but gray delivered ~8.8 fps vs
> colour ~11-13, so not an equal-frame-rate comparison. With mono
> at full fps on TCL this tradeoff is moot there.
>
> Still open: motion quality, TCL GL orientation check, gray live
> default per phone, stats fallback warning in VisionGraph.

Date: 2026-12-28/29
Device: Galaxy S20 FE 5G (SM-G781B), camera 2 (UltraWide), CommandHub
serving, VisionGraph in Termux receiving. Marker area 210x297 mm.
Supporting data: quality session `20261228-223254_galaxy_camera2_quality`
(60/60 cells), sustained sessions `20261228-235756` (light off, fps
only) and `20261229-004837` (light on, fps + step), all synced to
zetoserver under `~/VisionGraph-latest/videos/corner-deviation/`.
Plan and session log: `~/workspace/corner-deviation-plan.md`.

## Conclusion

Raw Y transport is not viable as the live transport. It stays in
CommandHub as a measuring/debugging instrument (Miguel, 2026-12-29). H.264 is the
transport at every resolution, on strong and weak phones alike.
Colour vs grayscale H.264 has since been measured (see 2026-12-30
update above): GL gray Y is closer to raw than colour Y, mono is
real gray on TCL only. Tracking detection is fast
(~5 ms); bootstrap detection is the bottleneck above 960x720 and needs
a downscaled-search redesign.

## How we got here

### 1. The question

VisionGraph only needs brightness (Y) to find black/white markers.
Three ways to get frames from CommandHub to VisionGraph were candidates:

1. Raw Y: uncompressed grayscale plane over websocket
   (`/gray-ws/{id}?res=WxH&fps=30`), `width*height` bytes per frame.
2. H.264 colour: hardware-encoded video (`/h264-ws/{id}`).
3. H.264 grayscale: same endpoint. Historically requested as
   `grayscale=true` (Camera2 mono effect); now requested explicitly
   as `grayscale=mono` or `grayscale=gl` (see 2026-12-30 update).

Hypotheses: raw might be more precise (no compression) and cheaper to
process (no decode, no colour conversion); grayscale H.264 might save
bandwidth/CPU versus colour. Miguel rejected angle jitter as the
quality metric (resolution confounds it) and chose corner deviation
against a raw reference, plus sustained fps/step. Planning came first:
"Let's not do it blindly."

### 2. What was built

- CommandHub: raw `/gray-ws` endpoint copying only the Y plane;
  historical `grayscale=true` on `/h264-ws` via
  `CaptureRequest.CONTROL_EFFECT_MODE` mono. That Galaxy stream was
  later proven colour, not gray; explicit mono/GL modes supersede it.
- VisionGraph `corner_session.py` + `corner_capture.py` + tests
  (pushed: `7a90425`, `718a61c`, `b6f7380`, `1eb5a66`): quality matrix
  (5 resolutions 640x480..4000x3000, 4:3 only; H.264 bitrates
  2/4/8/16/32 Mbps colour+supposed-gray; raw reference + raw drift repeat per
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

| Resolution | Raw | H.264 colour |
|---|---:|---:|
| 640x480 | 20.5 | 28.4 |
| 960x720 | 21.1 | 28.3 |
| 1440x1080 | 21.7 | 28.7 |
| 1920x1440 | 21.6 | 27.8 |
| 4000x3000 | 6.2 | 14.1 |

Supposed-gray fps cells are omitted: on Galaxy they were colour
streams, so they are not grayscale evidence.

Raw caps ~21 fps at every normal resolution and collapses at
4000x3000. H.264 holds ~28.5 fps to 1920x1440. Quality-session fps
agreed (raw 19.8-22.3, 12.0 at 4000x3000; H.264 26.3-29.3 everywhere).
No colour-vs-gray conclusion comes from this session: the
supposed-gray cells were colour.

Step times, separated into B step (bootstrap, full-frame search before
calibration) and T step (tracking, ROI detection after calibration) —
merging them into one column was a reporting error that made the
system look broken at high resolution:

| Resolution | Transport | B step median | T step median | Calibrated |
|---|---|---:|---:|---|
| 640x480 | raw | — | 3.7 ms | yes |
| 640x480 | H.264 colour | — | 4.8 ms | yes |
| 960x720 | raw | 66.9 ms | — | late |
| 960x720 | H.264 colour | — | 5.0 ms | yes |
| 1440x1080 | raw | 159.5 ms | — | no |
| 1440x1080 | H.264 colour | 130.4 ms | — | no |
| 1920x1440 | raw | 360.9 ms | — | no |
| 1920x1440 | H.264 colour | 257.7 ms | — | no |
| 4000x3000 | raw | 2689 ms | — | no |
| 4000x3000 | H.264 colour | 2429 ms (n=1) | — | no |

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
raw Y 5.3 fps at 4.93 MB/s vs H.264 24 fps at 0.88 MB/s. Raw gets
relatively worse as the phone gets weaker: hardware
H.264 encode is free, raw pixel copying through CPU/websocket/Python
is not. Raw is not the fix for older phones; it is the opposite.

Precision evidence so far: at 4000x3000, H.264 8 Mbps smeared marker
edges (angle jitter range 0.29 deg); scaled bitrate 32.4 Mbps reduced
range to 0.08 deg. Compression damage is a bitrate-starvation effect,
mostly gone at scaled bitrate. Raw's remaining precision edge is
expected near the sensor noise floor; part two measured colour
against raw, and the 2026-12-30 low-bitrate run measured GL gray
against raw (see update above).

### 5. Decisions

- Keep raw Y in CommandHub for measuring/debugging; never use it as
  the live transport. CommandHub changes (raw endpoint, grayscale
  H.264, OOM fixes) pushed 2026-12-29 as commit `6c6f610`.
- Ship H.264 with scaled bitrate (0.09 bits/pixel/frame, floor 8 Mbps,
  cap 50 Mbps) as motion/bad-light margin. Still-scene quality
  saturates far below it; lowering it needs motion evidence.
- Grayscale mode is per phone: TCL mono, Galaxy GL (2026-12-30
  update). Live default per phone is still open; do not use a
  generic "gray" request.
- Rebuild bootstrap with downscaled search; separate B step and T step
  in all future reporting.
- TCL modes (faked 720p step, no-step bitrate/fps table) remain
  planned, tracked as goal_b30dda4ea2e4; TCL has no PyAV on arm32
  Termux, so H.264 decode there uses the ffmpeg path.
- Shared machine config is done: marker area and camera_id live in
  `~/.config/visiongraph/machine.json`, CLI flags override/update.

## Open questions

- Motion quality at low bitrate, mono vs GL vs colour.
- TCL GL orientation check in light.
- Gray live default per phone and VisionGraph stats fallback warning.
- T step live at 1440x1080+ (unmeasured; expected ~5 ms, blocked by
  bootstrap).
- Image-change guard design (brightness/marker-count alert during
  capture).

## Part two results (2026-12-29): PSNR / edge error, no detection

Method (Miguel's call: standard metrics, not corner detection):
`corner_analyze.py` on zetoserver. Per resolution, reference = mean of
all raw reference frames; noise floor = raw drift frames vs that mean;
each H.264 cell sampled 25 frames, PSNR on Y + mean absolute Y error
inside an edge mask (strong reference gradients dilated ~3 px).

| Resolution | Noise floor PSNR | Colour 2 Mbps | Colour 8 Mbps | Edge MAE @2 Mbps (colour) |
|---|---:|---:|---:|---:|
| 640x480 | 42.7 dB | 48.3 | 47.7 | 1.30 |
| 960x720 | 40.1 dB | 47.0 | 46.7 | 2.06 |
| 1440x1080 | 38.2 dB | 41.0 | 43.6 | 5.49 |
| 1920x1440 | 36.7 dB | 45.3 | 46.1 | 3.69 |
| 4000x3000 | 39.1 dB | 38.2 | 41.8 | 13.1 |

Supposed-gray columns are omitted: those Galaxy cells were colour,
so they cannot support a grayscale conclusion. Real GL-gray numbers
are in the 2026-12-30 update above.

Findings:
- ~~Grayscale saves nothing~~ VOID: the supposed-gray cells were
  colour (mono effect ignored by the Galaxy HAL). No grayscale
  conclusion can be drawn from this data.
- H.264 beats the noise floor: encoder temporal smoothing removes
  sensor noise, so compressed frames sit closer to the averaged raw
  reference than single raw frames do. Compression damage at >=2 Mbps
  is below sensor noise except 4000x3000 edge error (needs ~4-8 Mbps).
  At 640x480 PSNR falls as bitrate rises (48.3 dB @2 Mbps, 46.7 @32)
  because higher bitrate preserves noise.
- Quality saturates by ~8 Mbps at normal resolutions; delivered fps
  ~28 at every bitrate. Scaled bitrate (0.09 bits/px/frame, 8 Mbps
  floor) is 3-4x headroom over still-scene need; keep as margin for
  motion/bad light. Even 2 Mbps at 1920x1440 is 0.024 bits/px/frame.
- Anomaly: 960x720 16/32 Mbps cells PSNR 31-36 dB; phase correlation
  shows ~1 px camera shift during those cells. Invalid for comparison,
  not codec damage.
- Verdict then: colour H.264 scaled bitrate was the transport, with
  grayscale unmeasured. Superseded by the 2026-12-30 update: TCL
  mono, Galaxy GL, raw stays for measuring/debugging.
  Lower bitrate for weaker phones is plausible (quality saturates
  early) but untested under motion; TCL mono is full-fps real gray,
  and TCL H.264 decode uses ffmpeg because arm32 has no PyAV.
