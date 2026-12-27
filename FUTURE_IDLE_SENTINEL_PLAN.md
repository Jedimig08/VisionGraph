# Future plan: run the sentinel check in idle time

Status: idea, not implemented. Written 2026-12-27.

## The idea

Like a ROS executor: the frame callback (carriage detection, pose,
sending) is the high-priority work with a deadline, and the sentinel
corner check runs in the slack while waiting for the next frame,
instead of inside the real-time path.

## Why it fits

Live, a new frame arrives every ~33ms at 30fps (~37ms at the camera's
actual 27.2fps), and the whole geometric detection step takes ~2.6ms
at 1920x1080 (measured on zetoserver, 2026-12-27). The pipeline is
idle roughly 90% of the time waiting for the camera. A sentinel check
costs ~1.1ms, so it fits in that idle time without delaying the
carriage pose.

Today the sentinel runs inline every 15 frames
(`SENTINEL_CHECK_INTERVAL_FRAMES`), which already reduced its average
cost to ~0.07ms/frame. Moving it to idle time is therefore not mainly
a speed win at the current check strength. The real payoff is making
the idle check *stronger* (below).

## Design sketch

- The main loop only does the carriage: detect marker 4, refine its
  corners, estimate pose, send. It never blocks on corner markers.
- A background worker takes the latest frame — or just the corner
  crops, to avoid copying the whole image — and runs the sentinel
  check whenever it is free, rotating corners as today.
- The result goes into a mailbox tagged with the frame sequence number
  it belongs to. The main loop picks it up on a later frame:
  - all good: nothing changes;
  - board moved or sentinel missing: trigger the existing full-check
    and recalibration path.
- If a new frame arrives while a check is still running, the check
  either finishes slightly late or is dropped and restarted on the
  fresher frame. Sentinel results may be a frame or two stale; that is
  already true with the 15-frame interval.
- Backpressure: at most one check in flight, always on the newest
  frame available. Never queue old frames.

## The stronger idle check

With ~30ms of slack per frame, the idle worker could afford checks
that are too expensive for the real-time path:

- a full ArUco identity decode of a corner marker, verifying the
  marker really is the ID the prior claims;
- checking all four corners properly instead of one rotating sentinel;
- tighter movement thresholds than the current coarse
  `max(12px, 2% of diagonal)` trigger.

That would close geometric mode's known weakness — it assigns IDs by
position/prior and does not decode identity — without losing fps.
See `DETECTION_REVIEW_ISSUES.md` for that risk.

## Caveats

- Python threads share the GIL, so the Python parts of the sentinel
  still steal small slices from the main loop. OpenCV calls mostly
  release the GIL, so it should work, but isolation is not perfect
  like separate ROS nodes or processes.
- On the phone (Termux), core count and thermal limits are tighter
  than on zetoserver; the worker must stay low priority and be easy
  to disable.
- Frame handoff must not copy a full 4K frame every time; pass crops
  or a shared reference with a clear ownership rule.
- Replay/evaluate has no idle time (frames are processed as fast as
  possible), so this only helps the live camera path. Evaluate must
  keep working with the inline sentinel.

## When it is worth doing

- When live CommandHub camera testing starts and frame deadlines are
  real, or
- when the sentinel check is strengthened (identity decode, all four
  corners) and no longer fits inline.

Until then, the 15-frame inline interval is simpler and nearly free.

## Validation when implemented

- Unit tests: mailbox staleness, dropped/restarted checks, moved or
  missing sentinel still triggers full check and recalibration.
- Live timing: carriage step time and pose latency unchanged with the
  worker running; sentinel results arriving at the expected cadence.
- `python evaluate.py --mode geometric` still 16/16 PASS (inline path
  unchanged for replay).
