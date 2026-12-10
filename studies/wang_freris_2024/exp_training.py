"""Virtual checks that the friction model is fit for RL training (mjlab-style use).

dt       Fig. 7 programme, spiral robot, mu 0.28, at physics steps 0.1 / 0.2 / 0.5 / 1 ms:
         tip-path difference from 0.1 ms, peak speed, NaN.
random   policy-like exploration: 100 Hz force commands, random targets every 0.3 s in [0, 15] N per
         cable, mu randomised in [0, 0.5] per episode (domain randomisation), then held for 2 s;
         'late' = peak joint speed in the last 0.3 s (settled or not).
         Same seeds with friction off. NaN, peak speed, friction work (must be <= 0), settling.
mu       final tip position of the Fig. 7 programme for mu = 0 ... 0.5 (is the outcome smooth in mu?).
cost     wall time per physics step, with and without friction.
"""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from quasistatic import forward_kinematics
from robot import SpiralRobot
from sim import FIG7_F1, FIG7_F2, simulate

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from spirob.cable_friction import CableFriction      # noqa: E402

OUT = Path(__file__).resolve().parent / "results"


def tip(r, Q):
    return np.array([forward_kinematics(r, q)[-1] for q in Q])


def exp_dt():
    rows, ref = [], None
    for dt in (1e-4, 2e-4, 5e-4, 1e-3):
        r = replace(SpiralRobot(), limit_timeconst=max(5e-4, 2 * dt))
        try:
            S = simulate(r, 0.28, FIG7_F1, FIG7_F2, 4.0, dt=dt, record_dt=0.01, settle=0.5)
            tp = tip(r, S["q"])
            if ref is None:
                ref = tp
            n = min(len(ref), len(tp))
            err = float(np.linalg.norm(tp[:n] - ref[:n], axis=1).mean() * 100)
            row = dict(dt=dt, ok=True, tip_err_cm=err, vmax=S["vmax"], work=S["work"], tip=tp[::4].tolist())
        except FloatingPointError as e:
            row = dict(dt=dt, ok=False, error=str(e))
        rows.append(row)
        print("dt", row, flush=True) if not row["ok"] else print(
            f"dt {dt:.0e}: mean tip distance from the 0.1 ms run {row['tip_err_cm']:.2f} cm, vmax {row['vmax']:.1f} rad/s, "
            f"friction work {row['work']:+.3f} J", flush=True)
    return rows


def episode(seed, friction, dt=1e-4, T=4.5, hold=2.0):
    rng = np.random.default_rng(seed)
    mu = float(rng.uniform(0, 0.5))
    r = SpiralRobot()
    m = r.model(dt)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cf = CableFriction(m, mu=mu, enabled=friction)
    sub = int(round(0.01 / dt))
    goal = cmd = np.zeros(2)
    vmax = work = late = 0.0
    n_ctrl = int(round(T / 0.01))
    for k in range(n_ctrl):
        if k % 30 == 0 and k * 0.01 < T - hold:
            goal = rng.uniform(0, 15, 2) * (rng.random(2) < 0.8)
        cmd = cmd + np.clip(goal - cmd, -1.5, 1.5)            # <= 150 N/s, like a rate-limited action
        for _ in range(sub):
            d.ctrl[:] = -cmd
            cf.step(d)
            v = float(np.abs(d.qvel).max())
            if not np.isfinite(v):
                return dict(seed=seed, mu=mu, nan=True)
            vmax = max(vmax, v)
            work += float(d.qfrc_applied @ d.qvel) * dt
            if k * 0.01 > T - 0.3:
                late = max(late, v)
    return dict(seed=seed, mu=mu, nan=False, vmax=vmax, work=work, late=late)


def exp_random(n=12):
    rows = []
    for seed in range(n):
        on, off = episode(seed, True), episode(seed, False)
        rows.append(dict(on=on, off=off))
        print(f"seed {seed}: mu {on['mu']:.2f}  on: vmax {on.get('vmax', float('nan')):.1f} work {on.get('work', float('nan')):+.3f} "
              f"late {on.get('late', float('nan')):.3f} | off: vmax {off.get('vmax', float('nan')):.1f} late {off.get('late', float('nan')):.3f}",
              flush=True)
    return rows


def exp_mu():
    rows = []
    r = SpiralRobot()
    for mu in np.round(np.arange(0.0, 0.51, 0.05), 2):
        S = simulate(r, float(mu), FIG7_F1, FIG7_F2, 4.0, dt=1e-4, record_dt=0.05, settle=0.5)
        tp = tip(r, S["q"][-1:])[0]
        rows.append(dict(mu=float(mu), tip=tp.tolist(), vmax=S["vmax"]))
        print(f"mu {mu:.2f}: final tip ({tp[0] * 100:.1f}, {tp[1] * 100:.1f}) cm, vmax {S['vmax']:.1f}", flush=True)
    return rows


def exp_cost(steps=4000):
    r = SpiralRobot()
    m = r.model(1e-4)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    d.ctrl[:] = [-3.0, 0.0]
    t0 = time.perf_counter()
    for _ in range(steps):
        mujoco.mj_step(m, d)
    base = (time.perf_counter() - t0) / steps
    cf = CableFriction(m, mu=0.28)
    t0 = time.perf_counter()
    for _ in range(steps):
        cf.step(d)
    fr = (time.perf_counter() - t0) / steps
    print(f"cost: mj_step {base * 1e6:.0f} us, with friction {fr * 1e6:.0f} us per step", flush=True)
    return dict(mj_step_us=base * 1e6, friction_step_us=fr * 1e6)


if __name__ == "__main__":
    for w in (sys.argv[1:] or ["dt", "random", "mu", "cost"]):
        (OUT / f"training_{w}.json").write_text(json.dumps(globals()[f"exp_{w}"]()))
