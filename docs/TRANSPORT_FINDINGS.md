# Camera Transport Findings

Last updated: 2027-01-01. Devices: Galaxy S20 FE 5G, TCL 5033F.
Marker area: 210x297 mm.

## Verdict

| Use | Transport |
|---|---|
| Galaxy live | H.264 colour + Y-plane decode |
| TCL live | H.264 `grayscale=mono` (real gray) |
| Measuring/debugging | Raw Y `/gray-ws` (corner-capture reference only) |
| Not default | GL (adds ~1 frame age), raw (bandwidth/CPU bound) |
| Never live | Raw Y; ambiguous H.264 `grayscale=true` |

Freshness is the binding constraint, not bandwidth or fps alone. A stream
can deliver 30 fps while every frame is 4+ frames old.

## Modes and the spread check

| Mode | Request | Path |
|---|---|---|
| Colour | no grayscale parameter | camera -> encoder |
| Mono | `grayscale=mono` | camera -> encoder, HAL mono effect |
| GL | `grayscale=gl` | camera -> SurfaceTexture -> GLES luminance -> encoder |
| Raw | `/gray-ws/{camera}` | camera -> CPU Y-plane copy -> websocket |

Channel spread is `max(R,G,B) - min(R,G,B)` averaged over pixels. Real gray
has spread 0. A requested mode is not evidence; spread is the check.

Mono is fake/partial on Galaxy camera 0 and camera 2 (spread ~5-11, same
as colour) despite advertised support. Mono is real gray on TCL (spread 0)
despite no advertised support. GL is real gray on both, but TCL GL caps at
~9.8 fps (HAL/GPU SurfaceTexture ceiling) and Galaxy GL costs age, below.
Verify spread on every new phone/camera. Earlier Galaxy "grayscale"
measurements that requested mono were colour measurements; colour-vs-gray
conclusions from those cells are void.

CommandHub is Camera2-primary, CameraX fallback only. TCL Camera2 colour is
~19 fps vs ~8-11 fps through the old CameraX CPU-copy path.

## Frame age measurement

CommandHub prepends a 32-byte `VGTS` header (sequence, capture stamp
normalised to elapsed-realtime, encoder-dequeue stamp) for clients
requesting `?timestamps=1`; other clients get the header stripped.
VisionGraph `sources.py` matches stamps to decoded frames and exposes
`last_frame_age_ms`; `transport_measure.py` reports age p50/p95/max,
encode-age p50 and sequence gaps. Age is only honest phone-local (same
phone encodes in CommandHub, decodes in Termux, shared clock). Remote
decode age/fps are invalid for selection. Age p95 is inflated by
`transport_measure.py`'s own stats polling blocking reads; trust p50 until
polling moves to a thread.

Stamp clock is mode-dependent on Galaxy: colour/mono `presentationTimeUs`
is monotonic/uptime, GL is elapsed-realtime/boottime. The header normalises
to elapsed-realtime; Termux reads `CLOCK_BOOTTIME`. TCL mono stamps are
elapsed/uptime (identical there, no sleep offset).

## Galaxy age: baseline, GL, raw, resolution

Colour camera 2, 1920x1440@30, torch lit, AE, ~8 Mbps formula bitrate:
age p50 ~137 ms, dec ~30 fps, brightness ~113. Encode-side ~90 ms,
websocket/decode ~48 ms. Frames are ~4 frames old at pose time before
detection.

| Mode, camera 2 1920x1440@30 lit | dec fps | age p50 |
|---|---:|---:|
| colour | 29.95 / 29.97 | 138.1 / 138.4 ms |
| GL | 29.92 / 29.96 | 175.3 / 170.4 ms |

GL adds ~32-37 ms, almost exactly one frame: the extra
SurfaceTexture -> shader -> encoder hop. Its only win was ~28% bitrate at
high Mbps. GL is explicit-only in transport tests
(`transport_measure.py` defaults mono,colour; `--modes gl` still works).

Raw Y has no encoder queue but 1920x1440 gray is 2.76 MB/frame
(~660 Mbps at 30 fps) and raw decode measured ~20 fps on Galaxy. Raw is
not in transport tests; corner capture owns raw as precision reference.

Resolution grid, colour camera 2 @30 lit:

| Res | dec fps | age p50 |
|---|---:|---:|
| 1920x1440 | 30.05 | 136.7 ms |
| 1440x1080 | 30.05 | 130.7 ms |
| 1280x720 | 29.93 | 123.3 ms |
| 960x720 | 29.96 | 124.6 ms |
| 640x480 | 30.14 | 120.0 ms |

Lower resolution buys only ~17 ms total. Age is mostly fixed pipeline
queue, not pixel count; not worth losing detail for.

## Backlog: TCL age is real, floor ~650 ms

Backlog = frames waiting in queues because decode is slower than encode.
Fps and gaps can look fine while every pose is seconds old. TCL mono
960x720@20: enc ~18.9 fps, dec 17.7-18.3 fps, age grew to 0.8-2.3 s.
Clock was identified first; the age was genuine backlog, not clock error.

Mitigations pushed: CommandHub H.264 flow buffer 32/SUSPEND -> 2/DROP_OLDEST
and route queue 32 -> 4 (CommandHub `231f40f`); VisionGraph ffmpeg pump
drops P-frames arriving >500 ms old until next IDR (VisionGraph
`3477b4a`). TCL age p50 improved 2349 -> 846 ms in the test run.

TCL mono grid, torch lit:

| Res | fps | dec fps | age p50 |
|---|---:|---:|---:|
| 1280x720 | 20 | 18.25 | 1325.9 ms |
| 1280x720 | 15 | 16.48 | 805.1 ms |
| 960x720 | 20 | 19.78 | 668.7 ms |
| 960x720 | 15 | 14.89 | 665.4 ms |
| 640x480 | 20 | 19.22 | 650.3 ms |
| 640x480 | 15 | 14.92 | 649.3 ms |

TCL floor is ~650 ms even at 640x480@15: fixed pipeline + ffmpeg decode
latency, not just backlog. TCL cannot control anything fast; it is a
measuring/backup phone unless prediction carries it.

## Bitrate and encoder keys

Lower bitrate is fresher, higher is staler (Galaxy colour camera 2
1920x1440@30 lit): 1 Mbps 131.9 ms, 2 Mbps 133.7, 4 Mbps ~135.5-136,
8 Mbps ~137.6-138.8, 16 Mbps 141.2, 32 Mbps 144.9. About 6 ms from
8 -> 2 Mbps. Still-scene actual bitrate often sits at the encoder floor
(~0.87-1.0 Mbps) regardless of configured 2 vs 8 Mbps, so configured
bitrate is not wire bitrate; measure actual.

Encoder low-latency keys `KEY_LATENCY=1`, `KEY_PRIORITY=0`,
`KEY_MAX_B_FRAMES=0` pushed (CommandHub `7d582ba`): Galaxy no effect
(137.9 -> 136.2-138.0 ms, Samsung HAL ignores them), TCL suggestive
(794 -> 684 ms, dec fps up, but TCL backlog numbers vary run to run).
Harmless and standard for realtime; keep.

## Manual exposure + low bitrate: candidate, precision unproven

AE was using ~20 ms exposure. Manual short exposure cuts age; combined
with low bitrate it is the biggest win found. Costs: higher ISO noise,
lower brightness, low-bitrate precision unknown.

| Condition, 1920x1440@30 lit | age p50 | bright |
|---|---:|---:|
| Camera 2 AE + 8 Mbps | ~136-138 ms | ~113 |
| Camera 2 manual 4 ms/ISO2500 + 2 Mbps | 107.4-115.8 ms | ~98 |
| Camera 0 AE + 8 Mbps | ~128-136 ms | ~117 |
| Camera 0 manual 2 ms/ISO625 + 2 Mbps | 113.0 ms | 124.1 |
| Camera 0 manual 1 ms/ISO1250 + 2 Mbps | 106.4 ms | 123.8 |

Precision check was scene-invalid: Galaxy was not facing the board, no
ArUco markers visible on any camera, so no corner deviation exists.
Edge/noise metrics vs raw reference (camera 2): edge MAE 19.18 (AE+8)
-> 24.91 (manual+2), +30% worse; temporal std 3.06 -> 2.09, jitter
better; metrics conflict and neither is corner deviation.
**Do not adopt manual + low bitrate yet.** Required: phone facing board,
markers detected, A/B/A/B corner sessions, real deviation mean/p95/max.
Manual params are implemented (`?exposureMs=&iso=`, CommandHub stack
`0874164`); `setFlashlight` must not re-enable AE in manual mode, and the
config-switch hang from manual params is fixed (`a8d1fbb`, one config-key
builder; 6 switches verified without restart).

## Camera 0 vs camera 2

Ignoring FOV, camera 0 wide back is better: ~10 ms fresher AE at
1920x1440, 1280x720 AE age 111.9 ms, manual settings reach 106-113 ms at
lower ISO than ultrawide (625-1250 vs 2500, less noise). HAL quantises
exposure/ISO into coarse brightness steps; manual values are per-camera
(camera 2 settings blew out camera 0, brightness 245). Camera 1 front is
dark, no manual sensor, not feasible for the machine.

Only reason to stay on camera 2 is FOV/board coverage up close. Untested:
needs phone facing board, marker visibility per camera.

## Camera2 limits and no-effect results

Normal Camera2 session is hard-capped 30 fps on Galaxy: AE fps ranges max
30, every YUV size `minFrameDuration=33.3 ms`. Requesting 60 delivers 30.

High-speed: camera 2 has none. Camera 0 advertises 1280x720/1920x1080
@120 and @240, but constrained high-speed session outputs black frames to
the encoder surface at 60/120 on this HAL. YUV/preview surface + CPU/GL
encode would likely eat the gain. Dead end for now.

Tested, no age gain: stream use case (Galaxy advertises none, session
config fails to CameraX fallback), request-key bundle
(intent/face-detect/statistics/tonemap/colour-correction/shading/hot-pixel;
worse/variable), `TEMPLATE_PREVIEW` vs `RECORD`, session parameters,
encoder `KEY_OPERATING_RATE`, I-frame interval 5 s, decoder PyAV
low-delay flag, decoder thread_count=1, gray vs BGR decode.
Avoid: decoder thread_count=4 (+34 ms), decoder FRAME threading
(+222 ms).

CameraX age was lying (~78 ms) because encoder pts was `System.nanoTime()`
at analyzer callback, hiding sensor->analyzer latency. Fixed to sensor
timestamp; true CameraX age 150.6 ms at ~27 fps, worse than Camera2.
Pushed in CommandHub `0874164` with capabilities probe fields, manual
exposure params and the config-switch hang fix.

## Detection step and image quality (still standing)

B step = bootstrap full-frame search before calibration. T step = tracking
ROI detection after calibration. Never merge them. Tracking is fast
(~5 ms Galaxy 960x720 H.264 colour); calibration fails above 960x720 on
the measured scene because markers 0/1 are not reliably detected at high
resolution (strings/shadow break borders). Fix direction: downscaled
bootstrap search, full-resolution corner refinement, then ROI-track.

Still-scene image quality vs averaged raw reference: H.264 compression
damage at 2 Mbps is near/below sensor noise at normal resolutions;
4000x3000 edge error needs roughly 4-8 Mbps. Scaled bitrate formula is
0.09 bits/pixel/frame, floor 8 Mbps, cap 50 Mbps (~3-4x still-scene
need). Motion quality at low bitrate is unmeasured, and low bitrate is
now also an age lever, so motion + precision must be measured together
before lowering defaults. Calibrate and run in the same mode; gray/colour
brightness offsets vs raw differ and are not precision loss.

## Decisions

- Live: H.264 only. Galaxy colour + Y-plane decode; TCL mono gray.
- GL and raw are not default transport-test modes. GL explicit-only for
  measuring; raw only as corner-capture precision reference.
- Request `grayscale=mono` or `grayscale=gl` explicitly; never ambiguous
  `grayscale=true`. Verify gray by spread, not flag or advertised support.
- Age p50 is a selection criterion alongside dec fps, gap, spread,
  brightness and precision. Fps alone chooses stale streams.
- Manual exposure + low bitrate is a candidate, not a default, until
  board-scene corner precision holds.
- Report B step and T step separately. Encoded fps is not decoded fps.

## Open

- Board-scene corner precision: manual + 2 Mbps vs AE + 8 Mbps, camera 0
  and camera 2, including FOV/marker coverage per camera.
- Pose prediction (pose + velocity x age): next age lever, cancels much
  constant-speed error without reducing age.
- Fix `transport_measure.py` age p95 inflation (stats polling in thread).
- Motion quality at low bitrate, measured with precision and age together.
- Downscaled bootstrap search, then refine at full resolution.
- Chooser: weigh transport + age + bitrate/precision, short-screen then
  confirm top cells, per-camera defaults. `transport_measure.py` only
  measures; integrity verdict only, quality judgement is the chooser's.
