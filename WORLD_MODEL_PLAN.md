# VisionGraph World-Model Plan

## 1. Goal

Build a data-only world model of the VisionGraph polargraph: learn from real logs how commanded motor PWM maps to camera-observed carriage pose, with no CAD model and no built-in physics. The human intervenes only when the system's own diagnostics say it is stuck.

Immediate scope: guardrails, data logging, and a premade bootstrap motion algorithm on the phone. Model discovery, autonomy, and RL come later.

## Branch layout

- `main` is the PC development branch: `cv_stream.py`, calibration auto-matching by camera and resolution, `marker_area` vs machine `limit_area`, `limit_area.py`, and the PC tests. It discovers CommandHub over zeroconf.
- `termux` is the phone-runtime branch built on the same shared code: `termux_web.py`, the `termux/` service scripts, a fixed local CommandHub URL, and phone-side pose/calibration fields. Shared modules are kept in sync with `main`.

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
| `cv_stream.py` | Kept as a PC development/debugging tool; not used in the phone pipeline |
| Data versioning | Append-only tables: changing any source value creates a new version row; nothing is overwritten |
| Broken calibration | End the current run, keep its data tagged with the old calibration ID, force recalibration |
| Calibration selection | Automatic on startup: match saved calibration by camera ID + resolution; no manual picking in the phone flow |

## 3. What exists today

- `cv_stream.py` — host-PC OpenCV viewer and calibration flow. Kept as a dev tool for debugging tracking and calibration on the PC; the phone pipeline does not depend on it.
- `termux_web.py` — Flask viewer that already runs on the phone: camera via localhost CommandHub (`discovery.use_static_url`, line 708), detection thread (`Processor.run`, 368-419), pose endpoint, calibration endpoints.
- `pose_estimator.py` — `PoseEstimate` with `x_mm`, `y_mm`, `angle_deg`, `reliability`, `predicted`, `inside_marker_area` (legacy alias `inside_drawing_area`); 180-degree angle period (29-41).
- `marker_tracking.py` — corner markers 0/1/3/2 define the marker area for calibration; marker 4 is the carriage.
- `limit_area.py` — the machine's working rectangle, stored separately at `~/.config/visiongraph/limit_area.json`; it may be smaller or larger than the marker area.
- `commandhub_manual_control.py` — PWM helper functions (54-70) and `CommandHub` HTTP client (73-104); pins 32/33 and 25/26.
- `calibration_store.py` — named calibration catalog under `~/.config/visiongraph/`; `normalize_calibration` carries `marker_area` (legacy `drawing_area` alias), `resolution`, and `camera_id`.
- Tests use `python -m unittest discover -s tests`.

Key existing behaviors to preserve: calibration locks and invalidates on resolution change; predicted poses are flagged and only coasted for 0.3 s; angle is circular with 180-degree symmetry.

## 4. Target architecture

```
Phone (Termux)
  CommandHub localhost:8080  ->  camera MJPEG + Bluetooth relay
  vision thread              ->  PoseEstimate
  guardrail                  ->  ARMED / STOPPED
  command gate               ->  all commands pass through here
  bootstrap sweep / future model
  SQLite store               ->  ~/.config/visiongraph/visiongraph.db
  Flask UI                   ->  area config, status, events, logs

PC (dev only)
  cv_stream.py               ->  tracking/calibration debugging

Later, after data exists:
  discovery engine -> model registry -> Gymnasium env -> controller
```

The model represents the whole loop — command, relay, motors, cables, carriage, camera, CV — not just the mechanics. This is deliberate: no polargraph kinematics exist today.

## 5. State, action, and versioned data contract

- `x = [x_mm, y_mm, angle_deg]`; represent angle as `sin(2θ), cos(2θ)` to respect marker symmetry. This is a sensor convention, not a physics prior.
- `u = [u1, u2]`, signed PWM in `[-255, 255]`, derived from the four up/down pins.
- Calibration geometry, the safe-area rectangle, camera config, and run logs are **completely separate data**. Each is append-only: when any one of their source values changes, a new immutable version row is created and the old one is never mutated. Runs reference exact versions by ID, not by friendly name.
- A calibration version is identified by `camera_id` + `resolution` (+ `marker_area_mm`); these are part of the calibration record and table, not just the active stream settings.
- The **marker area** is the region bounded by the corner markers and belongs to calibration: it sets the millimetre scale of pose estimates. The **limit area** is the machine's working envelope in the same coordinates and is independent: it may be smaller or larger than the marker area.
- Raw marker pixels are stored separately from calibrated poses: uncalibrated marker-4 corner pixels remain valid evidence even when the homography that produced `x_mm/y_mm` becomes invalid.
- Only rows with `valid=True`, `reliability >= threshold`, `predicted=False`, and `valid_for_training=1` are training data. Rejected poses are logged separately.

## 6. Phase 0 — Guardrails, logging, bootstrap (now)

**`guardrail.py`** (pure logic, Flask-free):
- Config: either scale factors (`limit_scale=2`, `warning_scale=1.8`, both centered on the marker area, converted to bounds plus per-axis margins) or raw `{xmin_mm, ymin_mm, xmax_mm, ymax_mm, margin_x_mm, margin_y_mm}`. `POST /api/guardrail/config` appends a new `area_versions` row; the latest row is active. Validate finite, `min < max`, `1 <= warning_scale <= limit_scale`. The limit area is **not** required to fit inside the marker area; bounds outside it are allowed but homography extrapolation there is less reliable.
- State: `DISARMED -> ARMED -> STOPPED` (latched). Arming requires confirmed calibration, loaded config, fresh valid pose.
- On every new pose (in `Processor.run` after line 397): outside rectangle, invalid/unreliable/predicted for > N frames, calibration cleared, or stream lost -> hard stop.
- Command choke point: manual, bootstrap, and future model commands all pass through the gate; only `ARMED` passes.
- Hard stop sends four zero-PWM commands, latches `STOPPED`, writes an event with timestamp, pose, last commands, and reason.
- Resume only via explicit `POST /api/guardrail/resume`.

**`termux_web.py` changes:**
- UI: numeric mm min/max + margin inputs, Arm/Stop/Resume, status, event list. No calibration picker.
- Endpoints: `GET/POST /api/guardrail/config`, `POST /api/guardrail/{arm,stop,resume}`, `GET /api/guardrail/events`. Manual calibration load remains only as a dev override in `cv_stream.py`, not in the normal phone flow.
- Draw the rectangle on the calibrated view in `_display_frame` (421-424).

**Automatic calibration matching:**
- After `configure_stream()` knows the active `camera_id` and `resolution`, query `calibration_versions` for an exact `(camera_id, resolution)` match and import it immediately. No user prompt, no name list.
- If several versions match, rank by: `marker_area_mm` equality, then smallest distance between stored `sources` (corner-marker pixel positions) and live detections, then newest `created_at`. Repoint the generated name to the chosen version.
- If no version matches, start provisional calibration; when the human confirms it, append a new version carrying `camera_id`, `resolution`, `marker_area_mm`, and auto-name it `cam-<camera_id>-<WxH>`.
- Any camera or resolution change appends a `camera_configs` row and re-runs matching; if nothing matches, calibration starts again.

**`motor_client.py`** (new shared module): extract `CommandHub` and PWM helpers from `commandhub_manual_control.py`; keep that tool's public names so its tests still pass.

**Bootstrap waypoint sweep:**
1. Probe phase: short +/- pulses per motor; log pose velocity to estimate a crude 2x2 PWM-to-(x,y) velocity map.
2. Serpentine waypoints inside the rectangle inset by `margin_mm`, tracked with a proportional controller using that map.
3. Abort on any guardrail event; never fight the stop state.

**Logging:** SQLite at `~/.config/visiongraph/visiongraph.db`, using stdlib `sqlite3` on the phone. Version rows are append-only; only name pointers may be repointed:

| Table | One row per | Key fields |
|---|---|---|
| `calibration_versions` | confirmed/loaded calibration | `id`, `created_at`, `camera_id`, `resolution`, `marker_area_mm`, `sources` (corner-marker pixel positions), `homography`, `output_size`; indexed on `(camera_id, resolution)` for auto-match |
| `calibration_names` | friendly name -> current version | `name` (normally auto-generated `cam-<camera_id>-<WxH>`), `calibration_id` (pointer only; renaming never rewrites a version) |
| `area_versions` | machine limit-rectangle definition | `id`, `xmin/ymin/xmax/ymax_mm`, `margin_mm`, `supersedes_id`; independent of `calibration_id`, may exceed the marker area |
| `camera_configs` | camera/resolution/FPS setting | `id`, `camera_id`, `resolution`, `fps` |
| `runs` | one logging session | `id`, `started_at`, `ended_at`, `calibration_id`, `area_id`, `camera_config_id`, `status`, `end_reason` |
| `pose_samples` | fresh carriage pose | `run_id`, `t`, `x_mm`, `y_mm`, `angle_deg`, `reliability`, `predicted`, `inside_area`, `corner_drift_px`, `valid_for_training` |
| `marker_pixels` | raw uncalibrated marker corners | `run_id`, `t`, `marker_id`, `corners_px` — survives calibration loss |
| `commands` | every issued PWM command | `run_id`, `t`, `u1`, `u2`, `source`, `guardrail_state` |
| `events` | guardrail/invalidation events | `run_id`, `t`, `type`, `detail`, `pose_snapshot`, `calibration_id` |

`calibration_store.save(name, ...)` currently overwrites a named profile (`calibration_store.py:77-83`). It changes to append a new version and repoint the name, while keeping the existing `load`/`delete` behavior for its tests.

Command and pose timestamps are stored in separate tables; the fitting step will estimate command-to-camera delay by cross-correlation.

**Run lifecycle on calibration loss:** `MarkerTracker._invalidate_if_moved` (`marker_tracking.py:596-634`) flips `calibration_confirmed` from true to false when corner markers move consistently. On that transition the phone hard-stops, closes the current run with `end_reason="corner_marker_moved"` tagged with the **old** calibration ID, appends an event of type `calibration_invalidated` carrying that ID, and disarms. Validity is derived from events, so no existing row is updated. The data stays; nothing is deleted. A new confirmation creates a new calibration version, and the next run references it. Gradual drift below the invalidation threshold is recorded per row as `corner_drift_px` (distance from live corner centres to `calibration_sources`, `marker_tracking.py:604-609`), with `valid_for_training=0` above a warning threshold.

**Tests:** new `tests/test_guardrail.py` for geometry, state transitions, fail-safe, events; new `tests/test_run_store.py` for append-only versions, auto-match ranking, run closure on invalidation, and drift flagging; extend `tests/test_termux_web.py` with a richer fake processor and startup auto-load cases.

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
- Auto-match picks a stale calibration after camera/resolution reuse -> check corner-source distance to live detections and fall back to provisional calibration.
- Pose gaps and stream reconnects -> split trajectories, do not interpolate.
- Rollout diverges quickly -> fix state definition or data coverage before adding autonomy.
- Cable slack/contact -> separate regimes rather than one global equation.

## 12. What to learn

Python (`numpy`, `scipy`, `pandas`) -> least squares and conditioning -> sampling/aliasing/filtering -> state-space and Euler/RK4 -> system ID (excitation, residual checks) -> PySINDy (SINDy with control) and PySR -> Gymnasium and PPO/SAC.

## 13. Open items

- Archival/retention policy for closed runs and events on the phone (no automatic deletion without approval).
