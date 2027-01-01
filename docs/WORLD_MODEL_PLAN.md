# VisionGraph World-Model Plan

> **Status 2027-01-01: superseded / historical.** Live truth: `docs/TRANSPORT_FINDINGS.md`, `docs/SHARED_BUILDER_PLAN.md`, `docs/OVERVIEW.md`. Kept for history; do not plan from this file.


## 1. Goal

Build a data-only world model of the VisionGraph polargraph: learn from real logs how commanded motor PWM maps to camera-observed carriage pose, with no CAD model and no built-in physics. The human intervenes only when the system's own diagnostics say it is stuck.

Immediate scope: guardrails, data logging, and a premade bootstrap motion algorithm on the phone. Model discovery, autonomy, and RL come later.

## Repository layout

- Single `main` branch; PC and phone runtimes share the same modules.
- `visiongraph.py` is the only vision entrypoint: `--sink render` for the PC viewer, `--sink json` for the phone worker.
- The phone UI `termux_web.py` (plus the `termux/` service scripts) starts and stops `visiongraph.py --sink json` as a subprocess and reads its JSON state through `state_store`/`snapshot`; it does not run detection in-process.

## 2. Decisions made

| Topic | Decision |
|---|---|
| Background | Embedded hardware; Python/ML math learned as needed |
| Physics priors | None at start; human answers become provenance-tagged constraints |
| Discovery | Machine-first; human only via escalation tickets |
| Self-excitation | Allowed inside a human-defined safety envelope |
| Vision host | Phone in Termux, not the PC |
| Data | Logged locally on the phone |
| First data | Premade waypoint sweep, not human driving |
| Safe area | User-entered numeric rectangle in mm |
| Violation | Hard stop + logged event, latched until manual resume |
| Guardrail host | Phone/Termux, single command choke point |
| PC-side safety (earlier choice) | Superseded by phone-side guardrail |
| Vision entrypoint | Single `visiongraph.py`: `--sink render` on the PC, `--sink json` on the phone |
| Calibration identity | Computed fresh on every run; equivalent calibrations (same camera, resolution, marker area, and corner-source positions within tolerance) reuse the same identity/name so training data joins; no manual picker, save, or load |
| Data versioning | Append-only tables: changing any source value creates a new version row; nothing is overwritten |
| Broken calibration | End the current run, keep its data tagged with the old calibration ID, force recalibration |

## 3. What exists today

- `visiongraph.py` — the only vision entrypoint. Parses/validates arguments through `argv_config`, selects a camera via `camera_select`, reads the CommandHub MJPEG stream via `sources.MjpegSource`, runs `pipeline.VisionPipeline.step`, and under the adaptive render policy reduces the requested FPS when the stream is persistently slow. `--sink render` shows the local viewer; `--sink json` writes state for the phone.
- `pipeline.VisionPipeline` — owns `ArucoMarkerDetector`, `MarkerTracker`, and `PoseEstimator`; `step` runs detect -> track -> pose.
- `sources.MjpegSource` — the shared reconnectable multipart-MJPEG reader used by both PC and phone.
- `termux_web.py` — Flask viewer/controller. `VisionProcessor` spawns `visiongraph.py --sink json` as a subprocess (not an in-process detection thread), stops/reaps it cleanly, and reads pose/calibration fields from the worker's JSON state. `discovery.use_static_url` pins the local CommandHub URL.
- `marker_tracking.py` — corner markers 0/1/3/2 define the marker area for calibration; marker 4 is the carriage. Calibration locks and invalidates when the corner markers move.
- `pose_estimator.py` — `PoseEstimate` with `x_mm`, `y_mm`, `angle_deg`, `reliability`, `predicted`, `refined`, `fit_error_px`, and `inside_marker_area` (legacy alias `inside_drawing_area`); 180-degree angle period; predicted poses are flagged and coasted for at most `max_prediction_age_seconds` (0.3 s) and are not subpixel-refined.
- `overlay.py` — shared annotated-frame rendering used by `window_sink`, `stream_sink`, and debug snapshots.
- `window_sink.py`, `json_sink.py`, `stream_sink.py` — render, JSON-state, and MJPEG-debug sinks.
- `snapshot.py` — unified pose snapshot schema shared by the worker and the phone viewer.
- `state_store.py` — runtime state and debug-file paths; atomic writes use a unique temporary file in the target directory.
- `limit_area.py` — the machine's working rectangle, stored separately at `~/.config/visiongraph/limit_area.json` with per-axis margins; it may be smaller or larger than the marker area. Render-mode flags are persisted automatically for later runs.
- `argv_config.py`, `camera_select.py`, `discovery.py`, `setup_config.py`, `subpixel_refiner.py` — argument validation, camera discovery/selection, setup helpers, and subpixel edge refinement.
- `commandhub_manual_control.py` — manual PWM helper and `CommandHub` HTTP client (pins 32/33 and 25/26).
- Removed: `cv_stream.py` (legacy OpenCV viewer shim) and the named calibration catalog with manual save/load. Calibration is fresh per run today; automatic identity matching is planned (section 6).
- Tests use `.venv/bin/python -m unittest discover -s tests` (184 tests passing).

Key existing behaviors to preserve: calibration locks and invalidates when corner markers move; predicted poses are flagged and only coasted for 0.3 s; angle is circular with 180-degree symmetry; predicted poses are never subpixel-refined.

## 4. Target architecture

```
Phone (Termux)
  CommandHub localhost:8080    ->  camera MJPEG + Bluetooth relay
  termux_web.py (Flask UI)     ->  starts/stops the worker, reads JSON state
  visiongraph.py --sink json   ->  PoseEstimate written to runtime state
  guardrail (planned)          ->  ARMED / STOPPED
  command gate (planned)       ->  all commands pass through here
  bootstrap sweep / future model
  SQLite store                 ->  ~/.config/visiongraph/visiongraph.db
  Flask UI                     ->  area config, status, events, logs

PC (dev only)
  visiongraph.py --sink render ->  tracking/calibration debugging

Later, after data exists:
  discovery engine -> model registry -> Gymnasium env -> controller
```

The guardrail runs where commands are issued, consuming the freshest worker pose; whether that is inside the worker loop or in the phone process reading `state_store` is an open item (section 13).

The model represents the whole loop — command, relay, motors, cables, carriage, camera, CV — not just the mechanics. This is deliberate: no polargraph kinematics exist today.

## 5. State, action, and versioned data contract

- `x = [x_mm, y_mm, angle_deg]`; represent angle as `sin(2θ), cos(2θ)` to respect marker symmetry. This is a sensor convention, not a physics prior.
- `u = [u1, u2]`, signed PWM in `[-255, 255]`, derived from the four up/down pins.
- Calibration geometry, the safe-area rectangle, camera config, and run logs are **completely separate data**. Each is append-only: when any one of their source values changes, a new immutable version row is created and the old one is never mutated. Runs reference exact versions by ID, not by friendly name.
- A calibration record carries `camera_id`, `resolution`, and `marker_area_mm`, plus the corner-marker source positions used to decide whether a freshly confirmed calibration is equivalent to an existing one; these are part of the record, not just the active stream settings.
- The **marker area** is the region bounded by the corner markers and belongs to calibration: it sets the millimetre scale of pose estimates. The **limit area** is the machine's working envelope in the same coordinates and is independent: it may be smaller or larger than the marker area.
- Raw marker pixels are stored separately from calibrated poses: uncalibrated marker-4 corner pixels remain valid evidence even when the homography that produced `x_mm/y_mm` becomes invalid.
- Only rows with `valid=True`, `reliability >= threshold`, `predicted=False`, and `valid_for_training=1` are training data. Rejected poses are logged separately.

## 6. Phase 0 — Guardrails, logging, bootstrap (next)

**`guardrail.py`** (pure logic, Flask-free):
- Config: either scale factors (`limit_scale=2`, `warning_scale=1.8`, both centered on the marker area, converted to bounds plus per-axis margins) or raw `{xmin_mm, ymin_mm, xmax_mm, ymax_mm, margin_x_mm, margin_y_mm}`. `POST /api/guardrail/config` appends a new `area_versions` row; the latest row is active. Validate finite, `min < max`, `0 < warning_scale <= limit_scale`. The limit area is **not** required to fit inside the marker area; bounds outside it are allowed but homography extrapolation there is less reliable.
- State: `DISARMED -> ARMED -> STOPPED` (latched). Arming requires confirmed calibration, loaded config, fresh valid pose.
- On every new pose (consumed from the worker's fresh JSON state; see the integration-point open item): outside rectangle, invalid/unreliable/predicted for > N frames, calibration cleared, or stream lost -> hard stop.
- Command choke point: manual, bootstrap, and future model commands all pass through the gate; only `ARMED` passes.
- Hard stop sends four zero-PWM commands, latches `STOPPED`, writes an event with timestamp, pose, last commands, and reason.
- Resume only via explicit `POST /api/guardrail/resume`.

**`termux_web.py` changes:**
- UI: numeric mm min/max + margin inputs, Arm/Stop/Resume, status, event list. No calibration picker.
- Endpoints: `GET/POST /api/guardrail/config`, `POST /api/guardrail/{arm,stop,resume}`, `GET /api/guardrail/events`. No manual calibration save/load or picker in the phone flow.
- Draw the rectangle on the calibrated view through `overlay.prepare_display_frame`, shared by the window and stream sinks.

**Automatic calibration identity (no load/save):**
- Calibration is always produced live; nothing is loaded from disk to seed it.
- When a calibration is confirmed, compute a signature from `camera_id`, `resolution`, `marker_area_mm`, and the detected corner-marker source positions.
- Compare the signature with known calibrations. If it matches within a small pixel tolerance, reuse the existing calibration ID and name so runs and training rows join automatically; do not rewrite the stored geometry.
- If it differs beyond tolerance, append a new calibration version with an auto-generated name (`cam-<camera_id>-<WxH>`, with a suffix when the configuration is reused).
- Corner-marker movement still invalidates the active calibration; if the board really moved, the new geometry becomes a new identity.
- Rows are written automatically after confirmation and compare on the next calibration; there is no manual picker, rename, save, or load flow.

**`motor_client.py`** (new shared module): extract `CommandHub` and PWM helpers from `commandhub_manual_control.py`; keep that tool's public names so its tests still pass.

**Bootstrap waypoint sweep:**
1. Probe phase: short +/- pulses per motor; log pose velocity to estimate a crude 2x2 PWM-to-(x,y) velocity map.
2. Serpentine waypoints inside the rectangle inset by `margin_mm`, tracked with a proportional controller using that map.
3. Abort on any guardrail event; never fight the stop state.

**Logging:** SQLite at `~/.config/visiongraph/visiongraph.db`, using stdlib `sqlite3` on the phone. Version rows are append-only, and identity links never rewrite stored geometry:

| Table | One row per | Key fields |
|---|---|---|
| `calibration_versions` | confirmed calibration | `id`, `created_at`, `camera_id`, `resolution`, `marker_area_mm`, `sources` (corner-marker pixel positions), `homography`, `output_size`; indexed on `(camera_id, resolution)` for identity matching |
| `calibration_names` | friendly name -> stable version | `name` (normally auto-generated `cam-<camera_id>-<WxH>`), `calibration_id` (identity pointer only; joining never rewrites geometry) |
| `area_versions` | machine limit-rectangle definition | `id`, `xmin/ymin/xmax/ymax_mm`, `margin_mm`, `supersedes_id`; independent of `calibration_id`, may exceed the marker area |
| `camera_configs` | camera/resolution/FPS setting | `id`, `camera_id`, `resolution`, `fps` |
| `runs` | one logging session | `id`, `started_at`, `ended_at`, `calibration_id`, `area_id`, `camera_config_id`, `status`, `end_reason` |
| `pose_samples` | fresh carriage pose | `run_id`, `t`, `x_mm`, `y_mm`, `angle_deg`, `reliability`, `predicted`, `inside_area`, `corner_drift_px`, `valid_for_training` |
| `marker_pixels` | raw uncalibrated marker corners | `run_id`, `t`, `marker_id`, `corners_px` — survives calibration loss |
| `commands` | every issued PWM command | `run_id`, `t`, `u1`, `u2`, `source`, `guardrail_state` |
| `events` | guardrail/invalidation events | `run_id`, `t`, `type`, `detail`, `pose_snapshot`, `calibration_id` |

There is no calibration catalog today. Phase 0 adds the append-only calibration tables above; when a freshly confirmed calibration matches an existing identity, new runs and samples reference that identity so training data joins, otherwise a new version is appended. Stored geometry is never overwritten, and nothing is loaded to seed a calibration.

Command and pose timestamps are stored in separate tables; the fitting step will estimate command-to-camera delay by cross-correlation.

**Run lifecycle on calibration loss:** `MarkerTracker._invalidate_if_moved` flips `calibration_confirmed` from true to false when corner markers move consistently. On that transition the phone hard-stops, closes the current run with `end_reason="corner_marker_moved"` tagged with the **old** calibration ID, appends an event of type `calibration_invalidated` carrying that ID, and disarms. Validity is derived from events, so no existing row is updated. The data stays; nothing is deleted. A new confirmation either joins an existing calibration identity or creates a new version, and the next run references it. Gradual drift below the invalidation threshold is recorded per row as `corner_drift_px` (distance from live corner centres to `calibration_sources`), with `valid_for_training=0` above a warning threshold.

**Tests:** new `tests/test_guardrail.py` for geometry, state transitions, fail-safe, events; new `tests/test_run_store.py` for append-only versions, calibration identity matching, run closure on invalidation, and drift flagging; extend `tests/test_termux_web.py` with a richer fake processor and calibration-identity join cases.

## 7. Phase 1 — First model from real data

- Fit `dx = f(x, u)` (discrete), not `x_dot = f(x, u)`, avoiding numerical differentiation of noisy poses.
- Estimate and correct the command delay; resample variable frame rate to a fixed grid; split train/validation/test by trajectory, and never mix rows from different calibration or area versions.
- Two candidate tracks: sparse regression (SINDy-c / DiscreteSINDy with polynomial/trig/control library) and PySR expressions. Compare on held-out multi-step rollouts, not one-step R-squared.
- Gate: rollout stays stable inside the safe rectangle on unseen trajectories for a declared horizon.

## 8. Phase 2 — Autonomy and escalation

Loop: collect -> discover -> validate -> diagnose -> self-excite or open a ticket.

| Signal | Machine action | Ask human only if |
|---|---|---|
| Poor train fit | Expand library | Budget exhausted |
| Good 1-step, bad rollout | More data in region, ensemble | Persists after coverage |
| Structured residuals | Add candidate features | Variable semantics unclear |
| Tracks disagree | Active experiment there | Persists after experiment |
| Unstable coefficients | Targeted excitation | Region unreachable |
| Coverage gap | Self-excite inside rectangle | Would violate guardrail |
| Suspect sensor | Cross-check sensors | Hardware fault suspected |
| Cables/contact regimes | Segment trajectories | Regime labeling ambiguous |

Ticket: `{failure class, failing metric + evidence, region, ranked candidates, repairs tried, one precise question, allowed answer types}`. Answers become versioned constraints with provenance (`discovered` / `human`). Model versions are never overwritten.

## 9. Phase 3 — Simulator and control

Gymnasium env with obs = learned state, action = PWM, `step()` integrating the learned model, termination on leaving the known envelope. Short rollouts only; model error compounds with horizon. Train a controller to reach target poses and compare against camera-only feedback. Hardware validation stays inside the guardrail.

## 10. Safety

V1: phone-side hard stop, independent of the model, latched fault, explicit resume, physical stop available. Never trust model predictions outside the rectangle. Firmware-side limits on the ESP32 are a later hardening step, not a v1 dependency.

## 11. Risks and kill criteria

- Predicted poses in training data -> teaches the model the tracker's guesses.
- Unestimated command/camera delay -> wrong attribution of cause and effect.
- Calibration, resolution, marker-area, or limit-area change -> model invalid; start a new version and a new run, never reuse old rows under the new identity.
- Limit area extending outside the marker area -> pose there relies on homography extrapolation; flag such rows as lower-confidence and do not treat them as well-supported training data.
- Logs silently mixed across calibration versions -> wrong mm coordinates; every sample is tagged with immutable IDs and drift status.
- Two different calibrations judged equivalent -> wrong data join; require matching camera/resolution/marker area plus corner-source proximity within tolerance, and record the match provenance.
- A freshly confirmed calibration accidentally joins a stale identity after camera/resolution reuse -> fall back to a new identity when corner-source distance exceeds tolerance.
- Pose gaps and stream reconnects -> split trajectories, do not interpolate.
- Rollout diverges quickly -> fix state definition or data coverage before adding autonomy.
- Cable slack/contact -> separate regimes rather than one global equation.

## 12. What to learn

Python (`numpy`, `scipy`, `pandas`) -> least squares and conditioning -> sampling/aliasing/filtering -> state-space and Euler/RK4 -> system ID (excitation, residual checks) -> PySINDy (SINDy with control) and PySR -> Gymnasium and PPO/SAC.

## 13. Open items

- Calibration equivalence signature and tolerance: default is same `camera_id`, `resolution`, and `marker_area_mm`, with corner-marker source positions within a small pixel tolerance.
- Guardrail integration point: run it in the worker loop, or in the phone process consuming fresh `state_store` JSON. Choice affects how command gating stays fail-safe.
- Archival/retention policy for closed runs and events on the phone (no automatic deletion without approval).
