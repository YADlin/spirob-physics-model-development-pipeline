"""Dynamics vs the quasi-static limit: the Fig. 7 programme played 1x, 2x, 4x, 8x slower, and with
more damping. Error = mean |q_dyn - q_QS| over all joints and all programme times."""
import json, sys
from pathlib import Path
import numpy as np
from quasistatic import QuasiStatic
from robot import SpiralRobot
from sim import FIG7_F1, FIG7_F2, simulate
OUT = Path(__file__).resolve().parent / "results"

def qs_ref(r, mu, t):
    qs = QuasiStatic(r, mu, "slip")
    Q, res, _, _ = qs.trace([FIG7_F1(x) for x in t], [FIG7_F2(x) for x in t])
    return Q

def main(kind, mu):
    base = SpiralRobot() if kind == "spiral" else SpiralRobot().constant_section()
    rows = []
    ref = None
    for scale, dtime in ((1, 0.02), (2, 0.02), (4, 0.02), (8, 0.02), (1, 0.1), (2, 0.1)):
        from dataclasses import replace
        r = replace(base, damping_time=dtime)
        S = simulate(r, mu, FIG7_F1, FIG7_F2, 4.0, dt=1e-4, record_dt=0.01, time_scale=scale)
        if ref is None:
            ref = qs_ref(base, mu, S["t"])
        e = np.degrees(np.abs(S["q"] - ref))
        tt = S["t"]
        row = dict(scale=scale, damping_time=dtime, mae=float(e.mean()), mae_single=float(e[tt <= 1].mean()),
                   mae_antag=float(e[tt > 1].mean()), p95=float(np.percentile(e.mean(1), 95)), vmax=S["vmax"],
                   q=S["q"][::5].tolist())
        rows.append(row)
        print(f"{kind} mu {mu}: {scale}x slower, damping {dtime}s: mean err {row['mae']:.2f} deg "
              f"(0-1 s {row['mae_single']:.2f}, 1-4 s {row['mae_antag']:.2f}); vmax {S['vmax']:.1f}", flush=True)
    (OUT / f"rate_{kind}_{mu}.json").write_text(json.dumps(dict(rows=rows, t=S["t"][::5].tolist(), ref=ref[::5].tolist())))

if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]))
