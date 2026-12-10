"""L4: the real SpiRob model, one cable pulled 6 cm with the other paid out (slack) or held at its rest length.

    python studies/cable_friction_validation/spirob_level4.py build/spirob/spirob_physics_model.xml
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from spirob.cable_friction import CableFriction            # noqa: E402
import cable_friction_viewer as V                          # noqa: E402


def run(xml, mu, antagonist, fmax=30.0, dt=1e-3, T=1.4, stroke=0.06):
    m = V.make_model(xml, fmax, 2500.0, 20.0, dt)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cf = CableFriction(m, mu=mu, enabled=mu > 0)
    L0 = d.ten_length.copy()
    for _ in range(int(T / dt)):
        s = min(1.0, d.time / 0.6)
        other = L0[1] if antagonist == "held" else L0[1] + stroke * s
        d.ctrl[:] = [L0[0] - stroke * s, other]
        cf.step(d)
    q = d.qpos[1:]                     # dof 0 is the base mount
    return dict(q=q.tolist(), forces=(-d.actuator_force).tolist())


if __name__ == "__main__":
    xml = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "build/spirob/spirob_physics_model.xml")
    res = {}
    for ant in ("paid_out", "held"):
        for mu in (0.0, 0.1, 0.3):
            res[f"{ant}_mu{mu}"] = run(xml, mu, ant)
            q = np.array(res[f"{ant}_mu{mu}"]["q"]); n = len(q)
            print(f"{ant:8s} mu {mu}: total {q.sum():+.2f} rad, base/mid/tip third "
                  f"{q[:n//3].sum():+.2f}/{q[n//3:2*n//3].sum():+.2f}/{q[2*n//3:].sum():+.2f}, "
                  f"cable forces {np.round(res[f'{ant}_mu{mu}']['forces'], 1)} N", flush=True)
    out = Path(__file__).resolve().parent / "results.json"
    allres = json.loads(out.read_text()) if out.exists() else {}
    allres["L4"] = res
    out.write_text(json.dumps(allres, indent=1))
