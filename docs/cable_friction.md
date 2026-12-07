# Cable friction for SpiRob tendons (`spirob/cable_friction.py`)

MuJoCo transmits a tendon force to every joint the tendon crosses as if the
cable slid through its holes without friction. A printed SpiRob is different:
the cable rubs on the edge of every hole, so the tension that reaches a distal
unit depends on how much the cable is bent on the way and on which way it last
slid. Wang & Freris (RoboSoft 2024) use exactly this to make a two-cable SpiRob
reach in many directions.

## Model (stick-slip capstan)

The routed cable is the chain of straight segments between the sites of the
spatial tendon, ordered from the motor (base) to the tip. At every site the
cable turns by an angle α_k (measured each step from the site positions).
Coulomb friction on a curved contact bounds the tension ratio across it:

    T_{k-1}·e^{-μα_k}  ≤  T_k  ≤  T_{k-1}·e^{+μα_k}

Inside the bounds the cable sticks and keeps its tension; at a bound it slips.
Updating the segments in order from the motor gives a rate-independent law with
memory:

    T_0 = motor tension
    T_k = clip(T_k(previous step), T_{k-1}·e^{-μα_k}, T_{k-1}·e^{+μα_k})

| What the motor does | Result |
| --- | --- |
| pulls from rest | T_k = T_0·e^{-μΣα}: tension falls toward the tip |
| holds | nothing changes, the shape is held |
| releases | the bound flips: distal tension can stay above the motor tension |
| μ = 0 | every segment carries T_0: identical to a MuJoCo tendon |

Joint forces: a segment between sites on two adjacent units only depends on the
hinge between them, and its length gradient equals the tendon's moment arm
`ten_J` at that hinge, so `qfrc_j = -T_span(j) · ten_J[c, j]`.

Assumptions: one friction coefficient for every hole; no friction where the cable
is straight (α = 0); the base guide is lumped into the motor tension; the cable is
inextensible (tension changes travel instantly).

## Switch and coefficient

Friction is optional. You turn it on and off, and the coefficient is your own number
(set by hand, or fitted in system identification). The module assumes none.

```python
cf = CableFriction(m, mu=0.35, enabled=True)    # mu: one value, or one per cable
cf.enabled = False                              # exactly MuJoCo's ideal cable
cf.mu = [0.30, 0.42]                            # per-cable coefficients
cf.set(enabled=True, mu=0.25)
cf = CableFriction.from_config(m, {"enabled": True, "mu": 0.35, "max_tension": 30.0})
```

* Disabled means stock MuJoCo: `step()` and `apply()` write nothing, and the result is
  bit-identical to a run without the module (tested).
* mu = 0 gives a flat tension along the cable, which is also MuJoCo's ideal cable.
* Switching on mid-run continues from the flat tension without a jump. Switching off and
  on again forgets the old sliding history.
* mu must be finite and at least 0 (scalar, or one per cable); anything else raises.

## Use

MuJoCo, with cable actuators (the case for spirob-mjlab's position servos and the model's
motors). Use `step()`:

```python
from spirob.cable_friction import CableFriction
cf = CableFriction(m, mu=0.3, max_tension=None)
for k in range(n):
    d.ctrl[:] = command
    cf.step(d)            # mj_step1 -> friction correction -> mj_step2
cf.reset()                # at every episode reset
```

`step()` splits the MuJoCo step in two so that the correction uses the actuator force
predicted from the current state. Applying a correction computed from the previous
step's actuator force (the "lagged" form, `apply(d, correction=True)` after `mj_step`)
is unstable with stiff servos at dt >= 1e-3, because the correction is one step old
while the servo force changes within it. Use `step()`.

Force-controlled cables without actuators (the study set-up): `cf.apply(d, tension=[T0, T1])`
before `mj_step`, which writes `d.qfrc_applied`.

mjlab / MJWarp (GPU): MuJoCo C plugins cannot run there, so the model is array code.
`TorchCableFriction` is the batched version (torch, any device):

```python
tcf = TorchCableFriction(m_cpu, mu=0.3, enabled=True, max_tension=None)   # once, from the CPU model
sites = tcf.site_ids()                          # (C, S) gather indices
# every physics substep, after mjw.step1 and before mjw.step2:
tension = tcf.actuator_tension(ctrl, actuator_length, actuator_velocity)   # predicted cable pull
d.qfrc_applied[:, tcf.joint_dofs] = tcf(site_xpos[:, sites], tension, ten_J_joints, ideal_tension=tension)
tcf.reset(env_ids)                              # on reset
```

`ten_J` is dense in MuJoCo 3.x and stored as compressed rows in MuJoCo 4.x / MJWarp; the CPU
helper `tendon_jacobian(m, d)` handles both and `tools/check_cable_friction_gpu.py` shows
the gather for MJWarp.

## Stability

Friction is a bounded force (never more than mu times the normal force at any hole), and
the model never produced a NaN or a growing oscillation in any run. What it can do is
store tension while the cable sticks and release it suddenly, which shows up as a fast
snap of the distal units.

Peak joint speed (rad/s) on the 22.6 cm robot, kp 2500, dt 1e-3, over the viewer's 5.5 s
programme (pull cable 0, swap to cable 1, release, pull both, release):

| cable force limit | no friction | mu 0.3 | mu 0.6 |
|---|---|---|---|
| 10 N | 1.7 | 1.8 | 2.8 |
| 30 N | 2.3 | 3.8 | 50 |
| 100 N | 10.9 | 405 | 99 |
| 300 N or 1000 N | 21 | 164 | 600 to 1200 |

* Bound the cable force. Up to 30 N and mu 0.3, friction costs about 1.6 times the peak speed.
  Above that limit the snaps grow quickly, because the sticking cable can store more tension.
  Set the actuator `forcerange` near the real cable limit, or pass `max_tension` (a cap of 15 N
  with mu 0.6 gave 5.2 rad/s; a 30 N cap with mu 0.6 still gave 50).
* The size of the snap does not follow dt: mu 0.6 at 30 N gave 26, 38, 50 and 26 rad/s at dt
  2.5e-4, 5e-4, 1e-3 and 2e-3. So it is the model, not the integrator. Whether the real printed
  robot snaps like this at that mu is not known and is a question for system identification.
* mu of about 0.45 and above at 30 N is already in the snapping regime (25 rad/s).
* The lagged correction (`apply(correction=True)` after `mj_step`) is unstable with stiff servos
  at dt >= 1e-3; `step()` avoids it.

For training: start with friction off, then on at a small mu, and watch peak joint speed.
`tools/check_cable_friction_gpu.py` prints it for batches of worlds.

## Try it

```
python examples/cable_friction_viewer.py --xml build/spirob/spirob_physics_model.xml
```
Opens the MuJoCo viewer. F toggles friction while the robot moves, M and N change mu, R
restarts. The cable is coloured by the tension of each segment. `--record out.gif` renders
offscreen instead.

```
python tools/check_cable_friction_gpu.py --xml build/spirob/spirob_physics_model.xml --device cuda:0
```
Stage A compares `TorchCableFriction` with the CPU model step by step (float64 and float32).
Stage B (needs `mujoco_warp`) steps many worlds with friction on and off and reports NaNs,
peak joint speed, and the difference from the CPU model. It exits non-zero on failure.

## Tests and what is verified

`tests/test_cable_friction.py` (25 tests; 27 with torch): mu = 0 equals MuJoCo's tendon
exactly; the capstan profile when pulling from rest; holding keeps tensions; releasing obeys
the bounds; friction at every hole is at most mu times the normal force; the joint force
includes the redirect force (numerical check, error ~1e-15 N m); the disabled switch is
bit-identical to stock MuJoCo; per-cable mu; `step()` stays stable with motor and servo
actuators at several dt; torch equals numpy.

Checked in the development sandbox (CPU only): torch against the CPU model, agreement 1e-11
(float64) and 1e-3 (float32) of the peak force; 8 MJWarp worlds on the CPU device, no NaN, CPU
and MJWarp joint angles within 5e-6 rad over 0.2 s, friction-on peak speed 9.6 rad/s against
3.8 rad/s with friction off.

Not verified here: a real GPU run, the live viewer window, and training with friction on.
Run the two commands above on the GPU machine before relying on them.

Cost: about 50 microseconds per step for two 40-site cables in pure Python (CPU path).

## What it changes (taper/length study)

Friction does not make the body curl from the base when one cable is pulled from straight (the
tip still locks first), but it gives the body memory (large load-unload hysteresis), it stops the
body packing fully at mu >= 0.2, and it lets longer bodies wrap a 45 mm object in the
reach-then-wrap programme. The study lives on the `study/taper-selection` branch (PR #9).
