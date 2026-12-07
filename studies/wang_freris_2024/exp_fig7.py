"""Fig. 7 of the paper: constant-section and spiral robot, mu = 0 and 0.28, the paper's force programme.

Dynamic MuJoCo (motors, force control) against the quasi-static reference (slip rule; the paper's own
tension-driven rule is also traced to show where it departs once the second cable acts).

    python exp_fig7.py [case ...]      cases: const_mu0 const_mu028 spiral_mu0 spiral_mu028
"""
import json
import sys
from pathlib import Path

import numpy as np

from quasistatic import QuasiStatic
from robot import SpiralRobot
from sim import FIG7_F1, FIG7_F2, simulate

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
CASES = {"const_mu0": ("const", 0.0), "const_mu028": ("const", 0.28),
         "spiral_mu0": ("spiral", 0.0), "spiral_mu028": ("spiral", 0.28)}


def run(case):
    kind, mu = CASES[case]
    r = SpiralRobot() if kind == "spiral" else SpiralRobot().constant_section()
    S = simulate(r, mu, FIG7_F1, FIG7_F2, 4.0, dt=1e-4, record_dt=0.01, settle=0.5)
    f1 = [FIG7_F1(t) for t in S["t"]]
    f2 = [FIG7_F2(t) for t in S["t"]]
    out = dict(case=case, mu=mu, t=S["t"].tolist(), q_dyn=S["q"].tolist(), z1=S["z1"].tolist(), z2=S["z2"].tolist(),
               F1=S["F1"].tolist(), F2=S["F2"].tolist(), vmax=S["vmax"], work=S["work"],
               qvel_final=float(np.abs(S["qvel_final"]).max()))
    for rule in ("slip", "paper"):
        if mu == 0 and rule == "paper":
            continue
        qs = QuasiStatic(r, mu, rule)
        Q, res, G1, G2 = qs.trace(f1, f2)
        out[f"q_qs_{rule}"] = Q.tolist(); out[f"res_{rule}"] = res
        out[f"g1_{rule}"] = G1.tolist(); out[f"g2_{rule}"] = G2.tolist()
    (OUT / f"fig7_{case}.json").write_text(json.dumps(out))
    qd, qq = np.array(out["q_dyn"]), np.array(out["q_qs_slip"])
    mae = np.degrees(np.abs(qd - qq).mean())
    print(f"{case}: dyn vs QS(slip) MAE over all joints and times {mae:.2f} deg, max {np.degrees(np.abs(qd - qq).max()):.1f} deg; "
          f"vmax {S['vmax']:.2f} rad/s; friction work {S['work']:+.3e} J; QS residual {out['res_slip']:.1e}, QS snaps {qs.snaps}", flush=True)


if __name__ == "__main__":
    for c in (sys.argv[1:] or list(CASES)):
        run(c)
