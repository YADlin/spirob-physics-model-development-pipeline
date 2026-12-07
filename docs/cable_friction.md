# Cable friction for SpiRob tendons (`spirob/cable_friction.py`)

MuJoCo transmits a tendon force to every joint the tendon crosses as if the
cable slid through its holes without friction. A printed SpiRob is different:
the cable rubs on the edge of every hole, so the tension that reaches a distal
unit depends on how much the cable is bent on the way and on which way it is
sliding. Wang & Freris (RoboSoft 2024) use exactly this to make a two-cable SpiRob
reach in many directions.

## Model (stick-slip capstan, slip-driven)

The routed cable is the chain of straight segments between the sites of the
spatial tendon, ordered from the motor (base) to the tip, where it is anchored.
At every hole the cable turns by an angle α_k (measured each step from the site
positions). Coulomb friction on a curved contact bounds the tension ratio across it:

    T_{k-1}·e^{-μα_k}  ≤  T_k  ≤  T_{k-1}·e^{+μα_k}

**Which bound applies is set by the direction the cable slides through the hole.**
The cable is inextensible and anchored at the tip, so that direction follows from the
geometry: if D_k, the cable length beyond hole k, grows, cable passes through the hole
toward the tip and the tip side is the tighter one; if D_k shrinks, the other way round.
Each hole keeps a slip state z_k ∈ [−1, 1] that follows the actual slip, with a short
pre-slip length δ (`slip_length`, default 1 mm):

    z_k ← clip(z_k + ΔD_k / δ, −1, 1)
    T_0 = motor tension,   T_k = T_{k-1}·e^{μ α_k z_k}

| What happens | Result |
| --- | --- |
| the body is pulled into a curl | z → −1: T_k = T_0·e^{-μΣα}, tension falls toward the tip (capstan) |
| nothing moves | z is kept: the hole sticks and the shape is held |
| the body unwinds (motor released) | z → +1: the distal tension can stay above the motor tension |
| μ = 0 | every segment carries T_0: identical to a MuJoCo tendon |

The friction force always opposes the cable's slip, so friction only ever removes energy.

Joint forces: a segment between sites on two adjacent units only depends on the
hinge between them, and its length gradient equals the tendon's moment arm
`ten_J` at that hinge, so `qfrc_j = -T_span(j) · ten_J[c, j]`.

Assumptions: one friction coefficient for every hole; no friction where the cable
is straight (α = 0); the base guide is lumped into the motor tension; the cable is
inextensible apart from the pre-slip length δ.

### Correction (7 Dec 2026): the first version made the robot hunt

The first version chose the bound from whether the *motor* tension was rising or
falling (T_k = clip(T_k_prev, bounds)). That is right while the motor drives the
motion, the case it was checked on, but not when the body moves for other reasons:
inertia, the other cable, or a position servo acting as a spring. Then it pushed in
the wrong direction about half the time and fed energy into the robot. Under a
constant command the robot never came to rest, and with a stiff servo the tip units
snapped. The slip-driven rule above fixes this. Same settings as spirob-mjlab
(dt 0.1 ms, Euler, 100 Hz control, servo kp 2500, kv 20, force limit 1000 N), 22.6 cm robot,
8 s programme (pull cable 0, swap to cable 1, release, pull both, release, hold):

| law | μ | peak joint speed | motion in the last 1 s | energy from friction |
|---|---|---|---|---|
| no friction | – | 21.2 rad/s | 0.001 rad/s | 0 |
| first version | 0.3 | 451 rad/s | 5.1 rad/s (never settles) | **+239 J (injected)** |
| slip-driven | 0.3 | 13.6 rad/s | 0.0003 rad/s (at rest) | −1.0 J (removed) |
| slip-driven | 0.6 | 18.2 rad/s | 0.0003 rad/s (at rest) | −0.57 J (removed) |

![tip motion, old and new law](media/cable_friction_old_vs_new.png)

## Switch and coefficients

Friction is optional. You turn it on and off, and the numbers are yours (set by hand,
or fitted in system identification). The module assumes none.

```python
cf = CableFriction(m, mu=0.35, enabled=True)    # mu: one value, or one per cable
cf.enabled = False                              # exactly MuJoCo's ideal cable
cf.mu = [0.30, 0.42]                            # per-cable coefficients
cf.slip_length = 1e-3                           # pre-slip length δ (m)
cf.set(enabled=True, mu=0.25)
cf = CableFriction.from_config(m, {"enabled": True, "mu": 0.35, "slip_length": 1e-3})
```

* Disabled means stock MuJoCo: `step()` writes nothing, and the result is bit-identical
  to a run without the module (tested).
* μ = 0 gives a flat tension along the cable, which is also MuJoCo's ideal cable.
* Switching on mid-run starts from the flat tension (no friction state), so there is no jump.
* μ must be finite and ≥ 0; δ must be > 0. Anything else raises.
* `max_tension` (optional, default off) caps the transmitted tension. With the slip-driven
  law it is no longer needed for stability.

### Two parameters to identify: μ and δ

μ sets how much tension is lost per radian of wrap. δ is how much cable must slide through
a hole before its friction is fully developed (micro-slip plus cable stretch between holes).
Both are system-identification parameters: μ from the tension ratio across the body while
sliding (load cell at the motor, known pose), δ from the width of the hysteresis loop near
the turning points.

δ is also numerical. Inside the pre-slip zone the friction acts like a stiff spring that is
evaluated explicitly, so a very small δ at a large time step can chatter:

| δ | stable on the 22.6 cm robot (μ up to 1) |
|---|---|
| 1 mm (default) | every time step tried, up to 5 ms |
| 0.5 mm | up to 2 ms |
| 0.2 mm | up to 1 ms |

A lighter robot is more sensitive: the 4-link test chain at 2 ms needs more than 1 mm. At
spirob-mjlab's 0.1 ms there is a wide margin. If a run chatters, raise δ or lower the step.

## Use

MuJoCo, with cable actuators (spirob-mjlab's position servos, or the model's motors). Use `step()`:

```python
from spirob.cable_friction import CableFriction
cf = CableFriction(m, mu=0.3)
for k in range(n):
    d.ctrl[:] = command
    cf.step(d)            # mj_step1 -> friction correction -> mj_step2
cf.reset()                # at every episode reset
```

`step()` splits the MuJoCo step in two so that the correction uses the actuator force of the
current state. Applying a correction computed from the previous step's actuator force
(`apply(d, correction=True)` after `mj_step`) is unstable with stiff servos at dt ≥ 1 ms.

Force-controlled cables without actuators (the study set-up): `cf.apply(d, tension=[T0, T1])`
before `mj_step`, which writes `d.qfrc_applied`.

mjlab / MJWarp (GPU): MuJoCo C plugins cannot run there, so the model is array code.
`TorchCableFriction` is the batched version (torch, any device), with the same law:

```python
tcf = TorchCableFriction(m_cpu, mu=0.3, slip_length=1e-3)   # once, from the CPU model
sites = tcf.site_ids()                          # (C, S) gather indices
# every physics substep, after mjw.step1 and before mjw.step2:
tension = tcf.actuator_tension(ctrl, actuator_length, actuator_velocity)   # predicted cable pull
d.qfrc_applied[:, tcf.joint_dofs] = tcf(site_xpos[:, sites], tension, ten_J_joints, ideal_tension=tension)
tcf.reset(env_ids)                              # on reset
```

`ten_J` is dense in MuJoCo 3.x and stored as compressed rows in MuJoCo 4.x / MJWarp; the CPU
helper `tendon_jacobian(m, d)` handles both and `tools/check_cable_friction_gpu.py` shows
the gather for MJWarp.

## Try it

```
python examples/cable_friction_viewer.py --xml build/spirob/spirob_physics_model.xml
```
Opens the MuJoCo viewer. F toggles friction while the robot moves, M and N change μ, R
restarts. The cable is coloured by the tension of each segment. `--record out.gif` renders
offscreen instead.

```
python tools/check_cable_friction_gpu.py --xml build/spirob/spirob_physics_model.xml --device cuda:0 --integrator euler --fmax 1000
```
Stage A compares `TorchCableFriction` with the CPU model step by step (float64 and float32).
Stage B (needs `mujoco_warp`) steps many worlds with friction on and off and reports NaNs,
peak joint speed, the difference from the CPU model, and the energy friction gave the robot
(must be ≤ 0). It exits non-zero on failure.

## Tests and what is verified

`tests/test_cable_friction.py` (32 tests; 34 with torch). The key ones:
- μ = 0 equals MuJoCo's tendon exactly.
- Pulling from rest gives the capstan profile at every hole the cable slid through.
- Holding keeps tensions and shape.
- Releasing makes the tension rise toward the tip, and the chain keeps more curl than a frictionless one.
- Every tension ratio stays within the capstan bounds.
- The friction step at each hole has the sign of the cable slip there.
- **Under a constant servo command the chain comes to rest and friction does no positive work.**
  This test fails on the first version in all 6 cases, so it guards against the bug.
- The disabled switch is bit-identical to stock MuJoCo.
- Per-cable μ, config validation, the predicted actuator force equals MuJoCo's, and torch equals numpy.

Checked in the development sandbox (CPU only): see the numbers above and the PR. Not verified
here: a real GPU run, the live viewer window, and training with friction on.

Cost: about 50 µs per step for two 40-site cables in Python (CPU path).

## What it changes (taper/length study)

The taper/length study (PR #9, branch `study/taper-selection`) was run with the first
version. Its pull-from-rest results use the motor-driven case, where both versions agree.
Its hysteresis, release and wrap results need to be re-run with this version before they
are used.
