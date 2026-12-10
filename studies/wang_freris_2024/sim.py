"""Dynamic MuJoCo simulation of the paper robot with spirob.cable_friction (force-controlled motors)."""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from spirob.cable_friction import CableFriction            # noqa: E402

from robot import SpiralRobot                               # noqa: E402


def piecewise(points):
    """Piecewise-linear force programme from [(t, F), ...]."""
    t, f = np.array(points, dtype=float).T
    return lambda x: float(np.interp(x, t, f))


# Fig. 7e of the paper, read from the figure
FIG7_F1 = piecewise([(0, 0), (1, 10), (2, 10), (3, 5.7), (4, 1.4)])
FIG7_F2 = piecewise([(0, 0), (1, 0), (2, 10), (3, 15), (4, 15)])


def simulate(r: SpiralRobot, mu: float, f1, f2, T: float, dt: float = 1e-4, slip_length: float = 1e-3,
             record_dt: float = 0.01, time_scale: float = 1.0, settle: float = 0.0):
    """Run the programme f1(t), f2(t) (N) for T seconds, optionally stretched by time_scale.
    Returns a dict of time, q, tensions, slip states, peak speed and friction work."""
    m = r.model(dt)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cf = CableFriction(m, mu=mu, enabled=mu > 0, slip_length=slip_length)
    every = max(1, int(round(record_dt * time_scale / dt)))
    out = {k: [] for k in ("t", "q", "F1", "F2", "z1", "z2", "f0")}
    n = int(round((T * time_scale + settle) / dt))
    vmax = work = 0.0
    for k in range(n):
        tp = min(d.time / time_scale, T)                           # programme time
        a, b = f1(tp), f2(tp)
        d.ctrl[:] = [-a, -b]
        cf.step(d)
        v = float(np.abs(d.qvel).max())
        if not np.isfinite(v):
            raise FloatingPointError(f"NaN at t={d.time:.4f}")
        vmax = max(vmax, v)
        work += float(d.qfrc_applied @ d.qvel) * dt
        if k % every == 0 or k == n - 1:
            out["t"].append(tp); out["q"].append(d.qpos.copy()); out["f0"].append((a, b))
            tens = [cf.t_seg[c].copy() if mu > 0 else np.full(r.n, (a, b)[c]) for c in (0, 1)]
            out["F1"].append(tens[0]); out["F2"].append(tens[1])
            out["z1"].append(cf.z[0].copy()); out["z2"].append(cf.z[1].copy())
    res = {k: np.array(v) for k, v in out.items()}
    res.update(vmax=vmax, work=work, q_final=d.qpos.copy(), qvel_final=d.qvel.copy())
    return res
