# Camera Transport Findings

Last updated: 2026-12-30. Devices: Galaxy S20 FE 5G camera 2, TCL 5033F.
Marker area: 210x297 mm.

## Verdict

| Use | Transport |
|---|---|
| Galaxy live | H.264 `grayscale=gl` |
| TCL live | H.264 `grayscale=mono` |
| Measuring/debugging | Raw Y `/gray-ws` |
| Never live | Raw Y; ambiguous H.264 `grayscale=true` |

H.264 is the live transport. Raw Y is too slow and heavy. Grayscale mode is
per phone because mono support is unreliable.

## What the modes mean

| Mode | Request | Path | Meaning |
|---|---|---|---|
| Colour | no grayscale parameter | camera -> encoder | Normal colour H.264 |
| Mono | `grayscale=mono` | camera -> encoder | Asks camera HAL for mono effect |
| GL | `grayscale=gl` | camera -> SurfaceTexture -> GLES luminance -> encoder | Shader makes gray before encoding |
| Raw | `/gray-ws/{camera}` | camera -> CPU Y-plane copy -> websocket | Uncompressed brightness only |

`grayscale=true` is a legacy mono alias in CommandHub. VisionGraph does not
request it for H.264 because "gray" does not say which mechanism ran.

Channel spread is `max(R,G,B) - min(R,G,B)` averaged over pixels. Real gray
has spread 0. Colour has spread >0. A requested mode is not evidence; spread
is the check.

## Mono: fake on Galaxy, real on TCL

Measured with `transport_check.py`, decoded frames, 8 s per mode:

| Phone | Resolution | Mode | Decoded fps | Spread | Verdict |
|---|---:|---|---:|---:|---|
| Galaxy | 960x720 | colour | 30.8 | 18.5 | colour |
| Galaxy | 960x720 | mono | 30.4 | 18.2 | **NOT GRAY** |
| Galaxy | 960x720 | gl | 30.5 | 0 | gray |
| Galaxy | 960x720 | raw | 8.2 | 0 | gray |
| TCL | 1280x720 | colour | 19.2 | 7.2 | colour |
| TCL | 1280x720 | mono | 19.4 | 0 | gray |
| TCL | 1280x720 | gl | 9.8 | 0 | gray |
| TCL | 1280x720 | raw | 9.8 | 0 | gray |

Explanation:

- Galaxy advertises mono support, but its HAL ignores or only partially
  applies the effect. Mono fps is fine; the frames are still colour.
- TCL advertises no mono support, but applies it correctly. Mono is real
  gray at full colour fps.
- GL is real gray on both phones. Galaxy runs it at full fps. TCL caps at
  about 9.8 fps at 640x480, 960x720 and 1280x720, so the limit is the TCL
  HAL/GPU SurfaceTexture path, not resolution or shader maths.
- Therefore: **Galaxy GL, TCL mono**. Do not infer mono support from the
  advertised effect list. Verify spread on every new phone/camera.

Earlier "grayscale" measurements that requested mono on Galaxy were colour
measurements. Any colour-vs-gray conclusion from those cells is void. Raw,
colour, fps, step and bitrate conclusions from those runs still stand where
they did not depend on the frames being gray.

## Why H.264, not raw

Galaxy sustained 60 s, light on, requested 30 fps:

| Resolution | Raw fps | H.264 colour fps |
|---:|---:|---:|
| 640x480 | 20.5 | 28.4 |
| 960x720 | 21.1 | 28.3 |
| 1440x1080 | 21.7 | 28.7 |
| 1920x1440 | 21.6 | 27.8 |
| 4000x3000 | 6.2 | 14.1 |

TCL 1280x720 earlier weak-phone check: raw 5.3 fps at 4.93 MB/s; H.264
24 fps at 0.88 MB/s. Hardware encoding is cheap. Raw copies every pixel
through CPU, websocket and Python, so it gets worse on weaker phones.

Camera2 also matters: TCL Camera2 colour is about 19 fps, versus about
8-11 fps through the old CameraX CPU-copy path. CommandHub is Camera2-primary
with CameraX fallback only.

## Detection step: bootstrap is the bottleneck

B step = bootstrap, full-frame search before calibration. T step = tracking,
ROI detection after calibration. Never merge them.

Galaxy sustained medians:

| Resolution | Transport | B step | T step | Calibrated |
|---:|---|---:|---:|---|
| 640x480 | raw | - | 3.7 ms | yes |
| 640x480 | H.264 colour | - | 4.8 ms | yes |
| 960x720 | raw | 66.9 ms | - | late |
| 960x720 | H.264 colour | - | 5.0 ms | yes |
| 1440x1080 | raw | 159.5 ms | - | no |
| 1440x1080 | H.264 colour | 130.4 ms | - | no |
| 1920x1440 | raw | 360.9 ms | - | no |
| 1920x1440 | H.264 colour | 257.7 ms | - | no |
| 4000x3000 | raw | 2689 ms | - | no |
| 4000x3000 | H.264 colour | 2429 ms, n=1 | - | no |

Tracking is fast. Calibration fails above 960x720 because markers 0 and 1
are not reliably detected at high resolution on this scene; strings/shadow
break their borders. Fix direction: search a downscaled copy for bootstrap,
refine corners at full resolution, then ROI-track.

## Image quality and bitrate

Reference: averaged raw Y frames. Noise floor: raw drift frames versus that
reference. Higher PSNR is closer to raw. Edge MAE is mean absolute Y error
near strong edges; lower is better.

| Resolution | Noise-floor PSNR | Colour 2 Mbps | Colour 8 Mbps | Edge MAE, colour 2 Mbps |
|---:|---:|---:|---:|---:|
| 640x480 | 42.7 dB | 48.3 | 47.7 | 1.30 |
| 960x720 | 40.1 dB | 47.0 | 46.7 | 2.06 |
| 1440x1080 | 38.2 dB | 41.0 | 43.6 | 5.49 |
| 1920x1440 | 36.7 dB | 45.3 | 46.1 | 3.69 |
| 4000x3000 | 39.1 dB | 38.2 | 41.8 | 13.1 |

Reading:

- H.264 can beat the single-frame noise floor because temporal smoothing
  removes sensor noise.
- At normal resolutions, compression damage at 2 Mbps is already near or
  below sensor noise in this still scene.
- 4000x3000 edge error needs roughly 4-8 Mbps.
- Current scaled bitrate is 0.09 bits/pixel/frame, floor 8 Mbps, cap
  50 Mbps. That is about 3-4x still-scene need; keep it as motion/bad-light
  margin until motion is measured.

Low-bitrate GL run, still scene:

| Resolution | Result |
|---:|---|
| 960x720 | GL gray Y closer to raw than colour Y: offset-corrected PSNR about 31.9 vs 29.2 dB; precision flat from 0.5-3 Mbps configured, actual encoder floor about 1.3-1.6 Mbps |
| 4000x3000 | GL gray Y closer to raw: about 29.8-32.3 vs 28.3-29.3 dB; gray keeps improving to about 3 Mbps |

Gray has a larger systematic brightness offset versus raw, about -5.3 levels
versus about -3 for colour. Calibrate and run in the same mode; do not mix
colour calibration with gray tracking and call the offset a precision loss.

## Background-load check

TCL replay with a real CommandHub load decoding in the background:

| Load | Detection step | Load fps |
|---|---:|---:|
| none | 18.1 ms | - |
| GL gray | 24.0/24.8 ms | 8.6/8.9 |
| colour | 33.5 ms | 10.9 |

GL gray load was lighter, but it also delivered fewer frames, so this is not
an equal-fps comparison. On TCL, mono at full fps makes the tradeoff moot.

## Decisions

- Live: H.264 only.
- Galaxy: colour + Y-plane decode. TCL: mono gray. (GL superseded 2026-12-31, see below.)
- Raw Y stays for measuring/debugging only.
- Request `grayscale=mono` or `grayscale=gl` explicitly; never ambiguous
  H.264 `grayscale=true` from VisionGraph.
- Verify gray by channel spread, not by requested flag or advertised HAL
  support.
- Keep scaled bitrate until motion quality is measured.
- Report B step and T step separately.
- Machine defaults live in each checkout's local `machine.json`; CLI flags
  override and update it.

## Open

- Motion quality at low bitrate: mono vs GL vs colour.
- TCL GL orientation check in light.
- Stats fallback warning when CameraX fallback or reported grayscale mode
  does not match the request.
- Downscaled bootstrap search, then refine at full resolution.
- Benchmark every resolution/mode per phone and write preferred mode per
  resolution to `machine.json`.

## Frame age: GL and raw not viable (2026-12-31)

Phone-local frame age (CommandHub timestamp header, Termux decode),
Galaxy camera 2, 1920x1440@30, torch lit, brightness ~111-113 both modes,
alternating runs:

| Mode | dec fps | age p50 |
|---|---:|---:|
| GL | 29.92 / 29.96 | 175.3 / 170.4 ms |
| colour | 29.95 / 29.97 | 138.1 / 138.4 ms |

GL adds ~32-37 ms, almost exactly one frame at 30 fps: the extra
SurfaceTexture -> shader -> encoder hop. Its only win was ~28% bitrate
at high Mbps; bandwidth is not the binding constraint, freshness is.
Dark runs agreed (GL 184-223 ms vs colour ~151 ms).

Raw Y: no encoder queue, but 1920x1440 gray is 2.76 MB/frame
(~660 Mbps at 30 fps over websocket) and measured raw decode was only
~20 fps on Galaxy. Dies on bandwidth/CPU before age matters.

Decision: live path is H.264 colour+Y (Galaxy) / mono (TCL). GL and raw
are not default transport-test modes; `transport_measure.py` defaults to
mono,colour (explicit --modes gl still works for measuring it). GL remains in CommandHub only as a
per-session option if bitrate ever becomes the constraint.
