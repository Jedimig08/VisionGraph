# Mbps coupling findings 2026-12-31

> **Status 2027-01-01: superseded / historical.** Live truth: `docs/TRANSPORT_FINDINGS.md`, `docs/SHARED_BUILDER_PLAN.md`, `docs/OVERVIEW.md`. Kept for history; do not plan from this file.


Question (Jorge): for same precision, does higher Mbps lower decoded fps?
Answer: yes at top end. Cap Mbps; max bitrate causes lag.

## Galaxy GL @30 phone-local decode, PSNR vs raw reference (testing only)
1920x1440: 4/8/16/32 Mbps dec 29.94/29.94/29.90/29.94 flat.
2560x1920: 4/8/16 dec ~29.93, 32 Mbps dec 24.73 gap149ms. Coupling.
Precision PSNR ordering drift-noisy when raw captured before cells; use corner_analyze session.

## TCL mono 960x720 @20 torch on (POST /api/camera/control?torch=true), bright ~125-132
2/4/8 Mbps dec 19.34/19.28/19.90; 16 Mbps dec 15.15 gap225.9ms lag. Coupling.
Dark cells brightness<20 INVALID; guard required. Torch API route is /api/camera/control?torch=true.

## Crashes
Galaxy CommandHub LOW_MEMORY kills 15:07/15:28/15:44 during raw+32Mbps test; Termux same second 15:44. Background apps heavy. Baseline normal probe survived. Service-owner recovery fix CommandHub b7f838f partial.

## Shared config builder design
1. Grid mode x res x fps x Mbps, phone encode+decode, lag invalid first.
2. Precision vs raw reference recorded separately per res (raw allowed testing, not product; live geometric only), corner_analyze verdict min Mbps within noise floor.
3. Join cells: valid only if no lag, real gray spread<=2, bright>=20 lit, torchApplied/bright checked.
4. Score: prefer real gray, highest res, then fps, Mbps at precision knee (lowest within tolerance), never max Mbps.
5. Write per-camera config: camera_id, mode, res, fps, bitrate_mbps, evidence cells, date, phone.
6. Re-run triggers: phone/camera/app change, crash log entry.

## Priority
Coupling only at extreme Mbps (Galaxy 2560@32, TCL 960@16); normal range flat.
Not enough to be first criterion. Builder part 1: res/fps/mode no-lag + precision knee.
Mbps-lag coupling check is part 2 refinement, cap extreme Mbps meanwhile.

## Gap p95 limit: variable, simple
Stale harm is absolute ms, not fps-scaled. Limit from machine: max_stale_ms = allowed_error_mm / carriage_speed_mm_s.
Until rig speed measured: warn >100ms, invalid >150ms, store gap_p95 evidence per cell.
machine.json gets ONE field max_stale_ms (default 150); builder reads it, no other bloat.
When rig measured, set that one number; builder unchanged.
