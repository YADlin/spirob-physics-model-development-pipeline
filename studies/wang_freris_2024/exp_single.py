"""Single-cable actuation, the paper's Sec. III-B / Fig. 4: tension, relax, tension again.

Dynamic MuJoCo (cable 1 motor, force control) against the paper's quasi-static rule.
Also: the slip rule in its quasi-static form, to show it is the paper's rule for one cable.
"""
import json
from pathlib import Path

import numpy as np

from quasistatic import QuasiStatic
from robot import SpiralRobot
from sim import piecewise, simulate

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
# T1: tension to 1.5 N; T2: relax to 0.4 N; T3: tension to 1.0 N (each ramp 2 s, then 1 s hold)
PROG = [(0, 0.0), (2, 1.5), (3, 1.5), (5, 0.4), (6, 0.4), (8, 1.0), (9, 1.0)]
CHECK = {"T1": 3.0, "T2": 6.0, "T3": 9.0}


def main(mu=0.28):
    r = SpiralRobot()
    f = piecewise(PROG)
    S = simulate(r, mu, f, lambda t: 0.0, 9.0, dt=1e-4, record_dt=0.02)
    fs = [f(t) for t in S["t"]]
    qp = QuasiStatic(r, mu, "paper")
    Qp, resp, Gp, _ = qp.trace(fs, [0.0] * len(fs))
    qsl = QuasiStatic(r, mu, "slip")
    Qs, ress, _, _ = qsl.trace(fs, [0.0] * len(fs))
    out = dict(mu=mu, prog=PROG, t=S["t"].tolist(), q_dyn=S["q"].tolist(), q_paper=Qp.tolist(), q_slip=Qs.tolist(),
               gamma_paper=Gp.tolist(), z_dyn=S["z1"].tolist(), F_dyn=S["F1"].tolist(), res=[resp, ress],
               vmax=S["vmax"], work=S["work"], summary={})
    # the paper's tension distribution at the check points, at the dynamic model's pose
    from robot import wrap_angles
    for name, tc in CHECK.items():
        i = int(np.argmin(np.abs(S["t"] - tc)))
        e = np.degrees(np.abs(S["q"][i] - Qp[i]))
        es = np.degrees(np.abs(Qs[i] - Qp[i]))
        out["summary"][name] = dict(t=tc, F0=f(tc), mae_dyn_vs_paper=float(e.mean()), max_dyn_vs_paper=float(e.max()),
                                    mae_slipqs_vs_paper=float(es.mean()), gamma_paper=Gp[i].tolist(),
                                    z_dyn=S["z1"][i].tolist(), F_dyn=S["F1"][i].tolist(),
                                    theta_paper=wrap_angles(r, Qp[i], 1).tolist(), q_paper=Qp[i].tolist(),
                                    q_dyn=S["q"][i].tolist(), F_paper=qp.F_hist[i][0].tolist())
        print(f"{name} (t={tc}s, F0={f(tc):.2f} N): dyn vs paper QS mean {e.mean():.2f} deg, max {e.max():.2f} deg; "
              f"slip-QS vs paper-QS mean {es.mean():.3f} deg", flush=True)
    allmae = np.degrees(np.abs(S["q"] - Qp)).mean()
    out["summary"]["all_times_mae"] = float(allmae)
    print(f"all times: dyn vs paper QS mean {allmae:.2f} deg; vmax {S['vmax']:.1f} rad/s; friction work {S['work']:+.3e} J; "
          f"QS residuals {resp:.1e} / {ress:.1e}")
    (OUT / "single_cable.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
