# The arms' wobble

Minerva's arms wobble while teleoperated. This is what the sessions of 2026-12-17 (about 16 minutes of both arms following the
GELLO leaders, every joint at 400 Hz) show about it, what **Steady arms** does, and what is left to the hardware. Scripts and
data: `diag/wobble` on the development PC, outside this repository.

## What it is

- **It is set off by motion; the motors do not hunt.** With every command still, the joints read still too (0.1 to 0.2 mrad,
  the encoders' noise), at the gains in use (Kp 550/600/600/100/100/100, Kd 15/20/11/2/3/2).
- **The motors drive something flexible.** From the known drive law, command and position give the torque each joint needs at
  each frequency: its mechanics, whatever the gains. Each of J1 to J4 shows a resonance behind the motor at 3.0 to 4.5 Hz,
  damping 0.1 to 0.2; a rigid arm on a rigid stand shows none. Its frequency moves with the arms' pose.
- **Sideways (J1) it is shared.** One arm's J1 command moves the other arm's J1 by 0.3 to 0.65 of itself at 3.25 to 3.75 Hz, in
  every session looked at from October on (0.1 to 0.6). The arms share only the torso and the stand. The head camera's picture
  of the still table shifts sideways in the same band, with the J1s' acceleration: 0.7 mrad rms, 2.4 mrad at the 99th
  percentile, about 2 mm at the table.
- **Up and down (J2 to J4) it is within each arm.** The other arm's J2 moves by less than 0.1. Its shoulder's mount, its links or
  its gearboxes flex; the recordings cannot say which.
- **The leaders' motion sets it off; the leaders do not make it.** 1 to 14 % of each joint's commanded motion (by speed squared)
  lies between 2.5 and 5 Hz (J2: 3.5 %), falling away smoothly as a hand's motion does, with no peak there. The leader arms'
  servos are unpowered (only the triggers get current, for grip feedback), and a leader held still reads still. No leader sample
  was repeated, 99 % were under 18 ms old, and no velocity is fed forward. J2's motor follows that band at 0.7 to 0.9 of the
  leader; behind it, J2's apparent inertia turns negative between 3.5 and 3.75 Hz, where its losses peak: the arm's own mode.

At the gripper this is roughly 2 to 3 mm rms in each direction: an estimate, from a single flexible mode and rough lever arms.

## What gains do to it

Predictions from those mechanics were tried on the one session run at other gains (2026-10-17, right arm, Kp
150/220/215/50): J2, J3 and J4 came out within 0.05 to 0.1 of the measured response, where assuming no change is 0.45 to 0.6 off.
J1 was **not** predicted (0.3 to 0.5 off), so nothing here is a reason to change J1's gains; the left J1 also reports no torque.

- The profile's softer gains would sway less, but follow 75 to 125 ms late instead of 20 to 35.
- More Kd sways less and follows later; with velocity feed-forward it follows on time and sways as much as now.

So no gain removes it without the arms lagging.

## Steady arms

The Teleop tab's **Steady arms** (`teleop/steady.py`) takes the band round 3.7 Hz out of each arm joint's leader target, before the
lifecycle. Slower motion passes, delayed; faster motion passes. Every speed, acceleration, position and receiver limit comes
after it. Hold, Return and Disable do not pass through it, nor do the grippers, a policy, a replay or the headset.

| Level | Cut at 3.7 Hz | Added delay | Wobble left (estimate, the sessions' own motions) |
|---|---|---|---|
| Off | none | 0 | 100 % |
| Light | to 0.33 | 17 ms | about 70 % |
| Strong | to 0.17 | 43 ms | about 50 % |

Low-passes that leave 56 to 67 % of it at 3.5 Hz delay the arms 77 to 94 ms. The level is kept for later sessions and starts once the arms
follow nothing. Recordings hold the commands the arms were given, so the actions are the steadied ones: keep one level for a
whole set of demonstrations.

Its first live use (Light, 2026-12-20, `live-20261220T212357Z`) stopped the session after 3 minutes of following. A cycle
with no new GELLO sample reuses the last one, and the filter stepped on it anyway, so the target moved under the same sample
number, which the lifecycle refuses ("mapped source changed without a new source sequence"). Since then a joint whose sample
repeats gets the target it got before, and the filter waits for the next sample. Its effect on the wobble is not yet
measured on the robot.

## What is left to the hardware

A filter cannot stop the sway other motion sets off. A stiffer stand can: the same motions, with the sideways mode at 5, 7 or
10 Hz instead of 3.6, would sway it about two thirds, under half, and a third as much.

1. Motors off, push the mast sideways at shoulder height and let go. A slow rocking of 3 to 4 swings a second that the arms ride on
   is the sideways mode. The wrist cameras show Minerva on a furniture dolly: try it with the wheels off the floor.
2. Motors off, hold the mast and rock one arm up and down near its shoulder. Look at which part gives: the shoulder's bracket, J1's
   bearing, or the joint itself.
3. After a change, record a few minutes of both arms moving: the same analysis gives the new frequencies.
