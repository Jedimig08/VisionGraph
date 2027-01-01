# VisionGraph overview

System: phone (CommandHub) encodes camera H.264 -> VisionGraph decodes
phone-local (Termux), geometric detection finds carriage pose -> pose
state -> (future) control thread -> ESP32 dead-man motor commands.
Age p95 is the freshness metric; reader/analysis threads, latest-frame
slot, never queues (see TRANSPORT_FINDINGS threading design).

## Live path
- `visiongraph.py` entrypoint: PC window sink or phone JSON state sink.
- `sources.py` frame sources (H.264 ws + VGTS age header, raw, files).
- `vision/pipeline.py` detection pipeline glue.
- `vision/detection/aruco.py` bootstrap/recovery + prior-box tracking step.
- `vision/detection/geometric.py` square finding, ID by position/prior.
- `vision/detection/subpixel.py` + `crefine.py` corner refinement (C accel, Python fallback).
- `vision/tracking/` calibration, pose, tracker state.
- `vision/roi.py` ROI helpers (geometric-only plan: merge/rename).
- `overlay.py`, `window_sink.py`, `json_sink.py`, `stream_sink.py`, `state_store.py` outputs.
- `machine_config.py` machine.json (becomes per-camera picks + global profiles, SHARED_BUILDER_PLAN).
- `argv_config.py`, `setup_config.py`, `camera_select.py`, `discovery.py` config/discovery.
- `limit_area.py` working-area limits.

## Measurement tools (measure only, chooser decides)
- `transport_measure.py` transport cells: dec/enc fps, spread, bright, gap, age p50/p95. Reader/analysis threads.
- `record_video.py --corner` + `corner_capture.py` + `corner_session.py` corner sessions; `corner_analyze.py` deviation/jitter vs raw.
- `evaluate.py` replay evaluation, B/T step, fps includes decode.
- `background_load.py` load testing. `snapshot.py`, `video_fixtures.py`, `h264_utils.py` fixtures/recording.
- `remote_run.py`, `commandhub_manual_control.py` device helpers.

## Docs
- TRANSPORT_FINDINGS: measured truth. SHARED_BUILDER_PLAN: chooser/config design.
- GEOMETRIC_ONLY_PLAN: cleanup stages. FUTURE_ESP_IMPROVEMENT: dead-man motors.
- DETECTION_REVIEW_ISSUES, ROI_DETECTION_PLAN, DOWNSCALED_VARIANTS_PLAN,
  FUTURE_IDLE_SENTINEL_PLAN, WORLD_MODEL_PLAN, MBPS_COUPLING, Black_Box_Simulator: plans/reviews, check date before trusting.

## Size (2027-01-01)
79 Python files; ~14.2k lines non-test, ~10.1k test lines, 1.5k doc lines.
Biggest: evaluate 1483, h264_utils 790, sources 753, record_video 738,
corner_capture 637, pipeline 524, visiongraph 505.

## Slop audit (2027-01-01)
- evaluate.py 1483 lines: biggest file, split candidate.
- Docs: 11 files, several stale plans; findings/builder are live truth.
- Geometric-only stage 1 (~-130 lines naming/ModeSpec/debug) not done.
- No TODO/FIXME debt found in Python.
- Tests: 536 tests, suite ~3-6 s. Healthy.
