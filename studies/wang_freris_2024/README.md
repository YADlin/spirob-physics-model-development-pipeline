# Cable friction, validated against Wang & Freris (RoboSoft 2024)

Z. Wang, N. M. Freris, *Exploiting Frictional Effects to Reproduce Octopus-Like Reaching Movements
with a Cable-driven Spiral Robot*, RoboSoft 2024, pp. 537–542.

The paper models cable friction quasi-statically. This study builds the paper's robot in MuJoCo and
drives it with force-controlled motors. Friction comes from `spirob/cable_friction.py`, which is a
dynamic model. The study checks that this model gives the paper's results in the quasi-static
limit, and that it is fit for RL training at speed.

## Files

| file | what it does |
|---|---|
| `robot.py` | The paper's lumped-parameter robot. It generates the MJCF (`wang_freris_spirob.xml`, and `wang_freris_constant_section.xml` for Fig. 7a, b). It also implements the paper's eqs. (1)–(4), written from the paper without MuJoCo. |
| `quasistatic.py` | Independent quasi-static reference that traces the paper's equilibrium along a force programme. Rule `paper` is the paper's single-cable friction-direction rule (Sec. III-B). Rule `slip` is the quasi-static limit of the dynamic model. Snap-throughs are followed by overdamped relaxation. |
| `sim.py` | Dynamic MuJoCo run with motors (force control) and `CableFriction.step`. |
| `exp_single.py` | Fig. 4 scenario (tension, relax, tension again) against the paper's rule. |
| `exp_fig7.py` | Fig. 7: constant-section and spiral robot, μ = 0 and 0.28, the paper's force programme. |
| `exp_rate.py` | The Fig. 7 programme played 1×, 2×, 4× and 8× slower: dynamics converge to the quasi-static model. |
| `exp_training.py` | Training checks: time step, random force episodes with randomised μ, μ sweep, cost. |
| `figures.py`, `animate.py`, `make_threejs.py` | Figures, GIFs and the interactive three.js view (written to `docs/media/wf_*`). |
| `run_all.sh` | Reproduces everything (about 40 CPU-minutes). |

## Parameters

| | value | source |
|---|---|---|
| Δθ, joint range | 30°, ±30° | paper |
| length | 45 cm | paper |
| k₁, stiffness ratio | 0.2 N·m/rad, kᵢ/kᵢ₊₁ = β³ | paper (eq. 6) |
| μ | 0.28 | paper |
| n, β | 25 joints, 1.07 | estimated from Fig. 3a |
| α | 55° | estimated from the unit shape in Fig. 3a |
| mass, damping | 114 g (TPU at 40 % effective density); cᵢ = 0.02 s · kᵢ | assumed (the paper's model is quasi-static) |
| gravity | off (planar robot on a table) | assumed |
| armature | 1×10⁻⁶ kg·m² per joint | numerical: an inertia floor for the tip units (see below) |
| joint limits | near-rigid (`solimp` 0.9999, `solref` 0.5 ms) | numerical: MuJoCo limits soften with the link mass |
| pre-slip length δ | 1 mm | module default |

**Armature.** The tip joint's own inertia is 3×10⁻⁹ kg·m², a million times smaller than the base's.
At a 0.1 ms step, the joint stops and the stick phase of friction ring on such a light link. A
1×10⁻⁶ kg·m² floor makes the 0.1 ms results converged: they match a 0.05 ms run. It does not change
any quasi-static result. It does slow the tip units' own dynamics to about 0.1 s.

## Reproduce

```
bash studies/wang_freris_2024/run_all.sh
python examples/cable_friction_viewer.py --xml studies/wang_freris_2024/wang_freris_spirob.xml \
    --actuator motor --mu 0.28 --elevation -90 --distance 0.55 --period 5
```
