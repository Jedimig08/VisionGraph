# Future ESP Improvement

## The idea

I want to change how motor movement works on the ESP side.

Right now movement is basically latched: a command sets the PWM pins and the
carriage keeps moving until another command tells it to stop. That means
stopping depends on a stop command actually being sent and actually arriving.
If the controlling program crashes, the terminal closes, the laptop sleeps,
Wi-Fi or Bluetooth drops, or a request fails halfway through, the motors can
be left running.

The new system should work the other way around:

> **Movement needs a constant command to keep going. Silence means stop.**

Moving should be a short-lived lease, not a latch. The controller has to keep
renewing the movement command, and the ESP stops on its own the moment those
renewals stop arriving. It must be possible to stop at any time, and stopping
must not depend on everything else working correctly.

## How it should work

- While movement is wanted, the controller repeatedly sends the current drive
  command, for example every 100 ms.
- The ESP only keeps the motors running while the last valid command is
  fresh. Each command has a time-to-live (TTL), somewhere around 300-500 ms
  to start with, tuned later based on real connection jitter and how far the
  carriage travels in that time.
- If the TTL expires with no fresh command, the ESP zeroes all motor outputs
  by itself. No stop command needs to arrive for this to happen.
- An explicit stop command still exists and takes effect immediately, with
  priority over any drive command. Stop should be idempotent: sending it
  twice, or sending it when already stopped, is always safe.
- Releasing the key or button, closing the UI, the controller crashing, or
  the connection dropping must all end in the same place: renewals stop, the
  TTL expires, and the carriage stops.

## Command format

- One atomic command should describe the whole motor state (both motors,
  direction and speed together), instead of separate requests per pin. That
  avoids half-applied states, like one pin updated and the next one failing,
  or both H-bridge inputs being driven during a reversal.
- Commands should carry a sequence number so the ESP can ignore stale,
  duplicated, or out-of-order commands. A delayed drive command must never
  restart movement after a stop.
- The ESP should acknowledge commands with the state it actually applied, so
  the controller can tell the difference between "command sent" and "motors
  really stopped" instead of assuming success.
- Invalid or malformed commands are rejected and never extend the TTL.
- On boot, reset, or reconnect, outputs start at zero and stay there until a
  fresh, valid drive command arrives.

## Refresh must mean "still healthy"

The renewal must not be a blind background heartbeat that keeps the motors
alive even when the rest of the system is broken. Renewals should only be
sent while the control loop is actually healthy, for example:

- the operator is still actively holding the control (manual mode), or
- the planner is running and the camera pose it is using is fresh
  (automatic mode).

If pose data goes stale, tracking is lost, or the control loop hangs, the
renewals stop and the ESP stops the carriage. That makes the same mechanism
protect against software failures, not just connection failures.

## This does not replace other safety limits

The dead-man behaviour is one layer, not the whole safety story. Still needed:

- a sensible maximum speed, especially for manual jogging;
- ramping instead of instant full-speed starts and reversals;
- travel limits / endstops so the carriage cannot drive off the board;
- a decision on braking vs coasting when stopping;
- eventually, a physical emergency stop that does not depend on software.

## Testing checklist

Before trusting this with the real carriage, test at low speed that it stops
when:

- [ ] the stop command is sent mid-move;
- [ ] the key/button is released mid-move;
- [ ] the controlling program is killed mid-move;
- [ ] the terminal/UI is closed mid-move;
- [ ] Wi-Fi/Bluetooth is disconnected mid-move;
- [ ] the control loop is frozen but the process stays alive;
- [ ] camera pose stops updating during automatic movement;
- [ ] a delayed or duplicated drive command arrives after a stop;
- [ ] the ESP reboots while a drive command was active.

Measure the actual stopping time and distance in each case, then tune the
refresh rate and TTL: long enough to ride out normal jitter without
stuttering, short enough that the carriage cannot travel far on a dead
connection.

## Migration path

1. Add TTL/dead-man behaviour to the ESP firmware first, keeping the explicit
   stop command.
2. Update the manual control tool to renew commands only while a drive key is
   actively held, and to always honour stop.
3. Move to single atomic motor-state commands with sequence numbers and
   acknowledgements, replacing per-pin requests.
4. When the planner exists, tie renewals to fresh pose and a healthy control
   loop, never to a free-running heartbeat.

## Open questions

- What refresh rate and TTL feel smooth on the real link without letting the
  carriage run too far when the link dies?
- Does every command need an acknowledgement, or is a periodic state report
  from the ESP enough?
- Brake or coast on TTL expiry, and does the answer differ for an explicit
  stop vs a lost connection?
