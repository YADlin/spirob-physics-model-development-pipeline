# Cable friction for SpiRob tendons (`spirob/cable_friction.py`)

MuJoCo transmits a tendon force to every joint the tendon crosses as if the cable slid
through its holes without friction. On a printed SpiRob the cable rubs on the edge of every
hole, so the tension that reaches a distal unit depends on how much the cable is bent on the
way and on which way it is sliding. This module adds that friction, optionally, with a
coefficient you choose or identify.

## How it works

![pipeline](media/friction_pipeline.png)

Every physics step, `CableFriction.step(d)` does:

1. **`mj_step1`**: MuJoCo computes positions, the tendon Jacobian `ten_J` (moment arm of
   each cable at each joint) and the actuator length and velocity.
2. **Motor tension T0**: the force each cable actuator is about to apply, from its own law
   (servo: `kp (ctrl - length) - kv velocity`, clipped to the force range).
3. **Cable geometry**: the cable is the chain of straight segments between the tendon's sites
   (base → tip, anchored at the tip). Every interior site is a hole. From the site positions:
   the bend angle `alpha_k` at each hole, and `D_k`, the cable length beyond hole k.
4. **Slip state**: the cable is inextensible and anchored at the tip, so the change of `D_k`
   is exactly the cable that slid through hole k. Each hole keeps `z_k ∈ [−1, 1]`:
   `z_k ← clip(z_k + ΔD_k / δ, −1, 1)`. −1 means sliding toward the motor, +1 toward the tip,
   in between means stuck. δ (`slip_length`, default 1 mm) is the pre-slip length.
5. **Tensions and torques**: capstan friction across each hole gives
   `T_k = T_(k−1) · exp(μ α_k z_k)`, starting from T0. A segment between two units only
   changes length when the hinge between them turns, so joint j gets `τ_j = −T_seg(j) · ten_J[j]`.
6. **Correction and `mj_step2`**: MuJoCo's actuator already applies the ideal (uniform)
   tension, so the module writes only the difference `τ_friction − τ_ideal` into
   `qfrc_applied`, then MuJoCo finishes the step.

With μ = 0 every `T_k` equals T0 and the result is MuJoCo's own tendon, bit for bit.
`TorchCableFriction` does steps 2–6 batched on the GPU for MJWarp / mjlab.

## Validation, simplest case first

`studies/cable_friction_validation/` builds the cases, simulates them, and compares them with
the quasi-static equilibrium `k θ = Σ T_j(θ) r_j(θ)` solved by a root-finder with no
time-stepping. The bend angles and moment arms in that equilibrium come from MuJoCo kinematics.

**L1: one joint, one cable.** Pull to 2.5 N, then release.

![L1](media/friction_L1_hysteresis.png)

Pulling follows the reference pull branch (`exp(−μα)`) and releasing follows the release
branch (`exp(+μα)`) to 4 decimals. In between, the joint **sticks** while the tension drops.
That is the hysteresis loop Coulomb friction should give. This case is a test
(`test_one_joint_matches_the_quasi_static_capstan`).

**L2: 5-link chain, one cable. L3: the same chain with the other cable resisting.**

![L2 and L3](media/friction_L2_L3_chain.png)

- **L2:** without friction every joint bends the same. With friction the base bends most,
  because tension is lost at each hole on the way to the tip. Given the slip states the
  simulation ends in, the static equilibrium matches it to 1e-4 rad. The simulation sits
  0.02 rad off the full-slip curve because the chain relaxes slightly when the pull stops.
  That relaxation partly un-develops the friction, which Coulomb friction allows.
- **L3:** the pulled cable slides toward the motor, so its tension *falls* toward the tip.
  The resisting cable is dragged out by the bending body, so its tension *rises* toward the
  tip. Near the tip the two cancel, and the tip barely bends (0.013 rad at 2.5 N of
  resistance, against 0.27 rad at the base).

**L4: the SpiRob.** Cable 0 pulled 6 cm with a position servo, the other cable paid out or held.

![L4](media/friction_L4_spirob.png)

| opposite cable | μ | total bend | base / mid / tip third (rad) |
|---|---|---|---|
| paid out (slack) | 0 | 9.0 rad | 2.4 / 3.4 / 3.2 |
| paid out (slack) | 0.1 | 8.0 rad | 2.8 / 3.0 / 2.3 |
| paid out (slack) | 0.3 | 6.3 rad | 2.9 / 2.1 / 1.3 |
| held at rest length | 0 | 2.5 rad | 0.3 / 0.8 / 1.4 |
| held at rest length | 0.3 | 0.9 rad | 0.65 / 0.18 / 0.07 |

With the opposite cable slack, the SpiRob curls into a full spiral, and friction moves part
of the bending from the tip to the base. With the opposite cable **held** by its servo, the
two cables co-contract (30 N against 29 N): the robot barely curls even without friction,
and with friction the L3 cancellation removes the tip curl entirely. The body then swings
as a whole, as if the tip were pulled sideways.

## Validation against Wang & Freris (RoboSoft 2024)

`studies/wang_freris_2024/` builds the paper's spiral robot as its lumped model, with force-controlled
motors, and compares this dynamic model with the paper's quasi-static model (see its README).
- **Geometry:** MuJoCo's cable route equals the paper's eqs. 2–4 to 1e-11 m.
- **Single cable (tension, relax, tension, Fig. 4):** 0.74° mean joint error against the paper's
  rule, with the same friction directions and turning point.
- **Fig. 7 programme:** the spiral robot curls from the tip into a packed spiral, then uncurls from the
  base keeping a tip spiral. The error falls steadily as the programme is slowed (1.1° at the paper's
  speed, 0.23° 8× slower).
- **Training checks:** friction removed energy in all random force episodes, and every episode came
  to rest. This needs dt ≤ 0.5 ms with an inertia floor (armature 1e-6 kg m²) on the tiny tip units.

![Fig. 7 replication](media/wf_fig7_replication.png)

## Where the bottlenecks are

**Physics: co-contraction.** With two position servos, the bending torque is the
*difference* of two large tensions. Friction changes each by a few percent in opposite
directions toward the tip, so with co-contraction it decides the tip shape. This is real
physics, but it makes the result very sensitive to μ and to whether the controller pays out
the opposite cable. A policy trained in spirob-mjlab can co-contract freely (both cable
lengths are actions), so with friction on it will meet this.

**Model fidelity: sites stand in for holes.** The cable bends only at MuJoCo sites. A real
hole has a length and a rounded edge, so the true bend angles are spread out. One μ is used
for every hole, with no speed dependence.

**Unknown parameters: μ and δ.** Both are to be identified on the hardware. μ comes from
the motor-to-tip tension ratio while sliding. δ comes from the width of the hysteresis loop
near the turning points (L1 is the experiment).

**Numerical: δ against the time step.** Inside the pre-slip zone the friction acts like a
stiff spring evaluated explicitly. δ = 1 mm was stable on the 22.6 cm robot up to dt 5 ms,
0.5 mm up to 2 ms, and 0.2 mm up to 1 ms. Lighter robots are more sensitive. At
spirob-mjlab's 0.1 ms there is a wide margin.

**Speed.** On the CPU a step goes from 34 µs to 173 µs (5×), almost all of it Python and
numpy call overhead (the actuator prediction, angle computation and per-cable loops). On the
GPU the cost is the extra small torch operations in each of the 100 substeps per control
step. This is the throughput bottleneck for training. Fusing steps 2–6 into one Warp kernel,
or capturing them in a CUDA graph, would remove most of it. It has not been done yet.

## History

1. **First version (wrong):** it chose the friction direction from whether the motor tension
   was rising or falling. When the body moved for other reasons (inertia, the other cable, a
   servo acting as a spring), friction pushed the wrong way and added energy. At spirob-mjlab
   settings it gave 451 rad/s peaks and +239 J from friction, and the robot never settled.
   The slip-driven rule fixed this (−1.0 J, at rest).
   ![old vs new](media/cable_friction_old_vs_new.png)
2. **First viewer demo (misleading):** it held the opposite cable at its rest length, so the
   two servos co-contracted. The robot swung instead of curling, even without friction. The
   demo now pays the opposite cable out. `--hold-antagonist` shows the co-contracting case.

## Switch and parameters

```python
cf = CableFriction(m, mu=0.35, enabled=True)    # mu: one value, or one per cable
cf.enabled = False                              # exactly MuJoCo's ideal cable
cf.mu = [0.30, 0.42]                            # per-cable coefficients
cf.slip_length = 1e-3                           # pre-slip length δ (m)
cf = CableFriction.from_config(m, {"enabled": True, "mu": 0.35, "slip_length": 1e-3})
```

- **Disabled:** gives stock MuJoCo, bit-identical (tested).
- **Switching on mid-run:** starts from the uniform tension, so there is no jump.
- **Validation:** invalid μ or δ raises an error.
- **`max_tension`:** an optional cap on the transmitted tension, off by default and not needed for stability.

## Use

```python
cf = CableFriction(m, mu=0.3)
for k in range(n):
    d.ctrl[:] = command
    cf.step(d)            # mj_step1 -> friction correction -> mj_step2
cf.reset()                # at every episode reset
```

- **Force-controlled cables without actuators:** call `cf.apply(d, tension=[T0, T1])` before `mj_step`.
- **Correction from the previous step's actuator force** (`apply(correction=True)` after `mj_step`):
  unstable with stiff servos at dt ≥ 1 ms. Use `step()` instead.

**mjlab / MJWarp:**

```python
tcf = TorchCableFriction(m_cpu, mu=0.3, slip_length=1e-3)
sites = tcf.site_ids()
# every substep, after mjw.step1 and before mjw.step2:
tension = tcf.actuator_tension(ctrl, actuator_length, actuator_velocity)
d.qfrc_applied[:, tcf.joint_dofs] = tcf(site_xpos[:, sites], tension, ten_J_joints, ideal_tension=tension)
tcf.reset(env_ids)
```

`ten_J` is dense in MuJoCo 3.x and stored as compressed rows in MuJoCo 4.x / MJWarp.
`tendon_jacobian(m, d)` handles both on the CPU. `tools/check_cable_friction_gpu.py` shows
the gather for MJWarp.

## Try it

```
python examples/cable_friction_viewer.py --xml build/spirob/spirob_physics_model.xml
python examples/cable_friction_viewer.py --xml build/spirob/spirob_physics_model.xml --hold-antagonist
python tools/check_cable_friction_gpu.py --xml build/spirob/spirob_physics_model.xml --device cuda:0 --integrator euler --fmax 1000
python studies/cable_friction_validation/ladder.py && python studies/cable_friction_validation/figures.py
```

**Viewer keys:** F toggles friction, M and N change μ, P pauses, R restarts. The cable is
coloured by segment tension.

**GPU check:** Stage A compares the torch and CPU versions. Stage B steps many MJWarp worlds with
friction on and off. It reports NaNs, peak speed, the CPU/GPU difference, and the energy
friction gave the robot (this must be ≤ 0).

## Tests

`tests/test_cable_friction.py` has 33 tests (35 with torch):
- the one-joint hysteresis against the quasi-static reference;
- the capstan profile after a pull;
- hold and release;
- the tension bounds;
- friction opposing the slip;
- coming to rest under a constant servo command with no positive friction work (this fails on
  the first version in all 6 cases);
- bit-identical when off;
- torch equals numpy.

**Not verified here:** a real GPU run, the live viewer window, and training with friction on.

## Effect on PR #9 (taper study)

PR #9 was run with the first version. Its pull-from-rest results are the motor-driven case,
where both versions agree. Its hysteresis, release and wrap results must be re-run.
