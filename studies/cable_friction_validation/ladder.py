"""Cable friction, validated on a ladder of simple cases (simplest first).

L1  one joint, one cable: pull and release, joint angle vs motor tension (hysteresis loop)
L2  uniform N-link chain, one cable: how the bend is shared along the chain
L3  the same chain, two cables, one pulled and one held: the cancellation at the tip

Each case is simulated with CableFriction (force-controlled cables, slow ramps) and compared
with the quasi-static equilibrium solved independently of the dynamics:

    k_j theta_j = T_j(theta) r_j(theta)     (per cable, summed; r_j = tendon moment arm)
    T_j = T_0 exp(s mu A_j),  A_j = sum of the bend angles at the holes before segment j

with s = -1 for a cable sliding toward the motor (being pulled in), +1 for one being dragged
out. Geometry (bend angles, moment arms) comes from MuJoCo kinematics at the candidate pose;
there is no time stepping in the reference.

    python studies/cable_friction_validation/ladder.py      # writes results.json and figures
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from spirob.cable_friction import CableFriction, contact_angles_from_sites, tendon_jacobian   # noqa: E402

OUT = Path(__file__).resolve().parent
K_JOINT = 0.02          # N m / rad, joint stiffness
R_CABLE = 0.006         # m, cable offset from the centre line
LINK = 0.02             # m, link length
DT = 2.5e-4
SLIP = 2e-4             # m, pre-slip length used in the simple cases


def chain_xml(n_links: int, two_cables: bool = True) -> str:
    """Planar chain on a fixed base, hinges about y, no gravity, cables at x = -r (cable 0) and +r (cable 1)."""
    def sites(i):
        out = ""
        for c, x in enumerate((-R_CABLE, R_CABLE) if two_cables else (-R_CABLE,)):
            out += (f'<site name="c{c}_{i}_a" pos="{x} 0 0.005" size="0.001"/>'
                    f'<site name="c{c}_{i}_b" pos="{x} 0 {LINK - 0.005}" size="0.001"/>')
        return out
    body = ""
    for i in range(1, n_links + 1):
        body += (f'<body name="l{i}" pos="0 0 {LINK if i > 1 else LINK}">'
                 f'<joint name="j{i}" type="hinge" axis="0 1 0" stiffness="{K_JOINT}" damping="0.0004"/>'
                 f'<geom type="box" size="0.008 0.004 {LINK / 2 - 0.001}" pos="0 0 {LINK / 2}" mass="0.004"/>'
                 + sites(i))
    body += "</body>" * n_links
    base_sites = sites(0)
    tendons = ""
    for c in range(2 if two_cables else 1):
        path = "".join(f'<site site="c{c}_{i}_{e}"/>' for i in range(n_links + 1) for e in "ab")
        tendons += f'<spatial name="cable_{c}" width="0.0005">{path}</spatial>'
    return f"""<mujoco><option timestep="{DT}" gravity="0 0 0" integrator="implicitfast"><flag contact="disable"/></option>
<worldbody><body name="base"><geom type="box" size="0.008 0.004 0.01" pos="0 0 0.01"/>{base_sites}{body}</body></worldbody>
<tendon>{tendons}</tendon></mujoco>"""


def make(n_links, two_cables=True):
    m = mujoco.MjModel.from_xml_string(chain_xml(n_links, two_cables))
    return m, mujoco.MjData(m)


# ----------------------------------------------------------------- quasi-static reference
def cable_torque(m, d, q, tensions, signs, mu, routes):
    d.qpos[:] = q
    mujoco.mj_fwdPosition(m, d)
    J = tendon_jacobian(m, d)
    tau = np.zeros(m.nv)
    for r, t0, s in zip(routes, tensions, signs):
        alpha = contact_angles_from_sites(d.site_xpos[r.site_ids])
        t = t0 * np.exp(mu * np.cumsum(s * alpha))      # s: +-1, or the slip state z of every hole
        sel = r.seg_dof >= 0
        tau[r.seg_dof[sel]] += -t[sel] * J[r.tendon_id, r.seg_dof[sel]]
    return tau


def equilibrium(m, tensions, signs, mu, q0=None):
    """Solve k theta - tau_cable(theta) = 0 with a Newton root-finder (no dynamics).
    signs[c] = -1 (sliding toward the motor), +1 (dragged out), or an array: the slip state of every hole."""
    from scipy.optimize import root
    d = mujoco.MjData(m)
    routes = CableFriction(m, tendons=tuple(f"cable_{c}" for c in range(len(tensions))), mu=0.0).routes
    f = lambda q: K_JOINT * q - cable_torque(m, d, q, tensions, signs, mu, routes)
    q = np.zeros(m.nq) if q0 is None else q0.copy()
    for t_frac in np.linspace(0.1, 1.0, 10):          # continuation in tension from the straight pose
        sol = root(lambda x: K_JOINT * x - cable_torque(m, d, x, [t * t_frac for t in tensions], signs, mu, routes),
                   q, method="hybr")
        q = sol.x
    assert np.max(np.abs(f(q))) < 1e-9, np.max(np.abs(f(q)))
    return q


# ----------------------------------------------------------------------- simulation
def simulate(m, d, cf, schedule, settle_s=0.25):
    """schedule: list of tension pairs (or singles); hold each one for settle_s; return the angles at the end of each."""
    out = []
    n = int(settle_s / DT)
    for tens in schedule:
        for _ in range(n):
            cf.apply(d, tension=tens)
            mujoco.mj_step(m, d)
        out.append(d.qpos.copy())
    return np.array(out)


def level1(mu=0.3):
    m, d = make(1, two_cables=False)
    mujoco.mj_forward(m, d)
    up = np.linspace(0.0, 2.5, 11)
    down = np.linspace(2.5, 0.0, 11)[1:]
    sched = [(t,) for t in np.r_[up, down]]
    res = {}
    for mu_ in (0.0, mu):
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        cf = CableFriction(m, tendons=("cable_0",), mu=mu_, slip_length=SLIP)
        q = simulate(m, d, cf, sched)
        res[f"sim_mu{mu_}"] = q[:, 0].tolist()
    res["T"] = [s[0] for s in sched]
    # reference: frictionless, pull branch (s=-1), release branch (s=+1), and the stick plateau
    res["ref_mu0"] = [float(equilibrium(m, [t], [-1], 0.0)[0]) for t in up]
    res["ref_pull"] = [float(equilibrium(m, [t], [-1], mu)[0]) for t in up]
    res["ref_release"] = [float(equilibrium(m, [t], [+1], mu)[0]) for t in up]
    res["T_branch"] = up.tolist()
    res["mu"] = mu
    return res


def level2(n=5, mus=(0.0, 0.1, 0.3), T=3.0):
    m, d = make(n, two_cables=False)
    res = {"n": n, "T": T}
    for mu in mus:
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        cf = CableFriction(m, tendons=("cable_0",), mu=mu, slip_length=SLIP)
        sched = [(t,) for t in np.linspace(0, T, 13)[1:]] + [(T,)] * 4
        q = simulate(m, d, cf, sched)[-1]
        res[f"mu{mu}"] = dict(sim=q.tolist(), ref=equilibrium(m, [T], [-1], mu).tolist(),
                              ref_own_state=equilibrium(m, [T], [cf.z[0].copy()], mu, q0=q).tolist(),
                              z=cf.z[0].tolist())
    return res


def level3(n=5, mu=0.3, Ta=3.0, Tbs=(0.0, 1.5, 2.5)):
    """Cable 0 pulled to Ta while cable 1, dragged out by the bending body, resists with Tb (co-contraction)."""
    m, d = make(n, two_cables=True)
    res = {"n": n, "Ta": Ta, "mu": mu}
    for Tb in Tbs:
        row = {}
        for mu_ in (0.0, mu):
            mujoco.mj_resetData(m, d)
            mujoco.mj_forward(m, d)
            cf = CableFriction(m, mu=mu_, slip_length=SLIP)
            # both ramp together: a held cable's tension builds only as the body bends against it
            sched = [(t, t * Tb / Ta) for t in np.linspace(0, Ta, 25)[1:]] + [(Ta, Tb)] * 8
            q = simulate(m, d, cf, sched)[-1]
            row[f"mu{mu_}"] = dict(sim=q.tolist(), ref=equilibrium(m, [Ta, Tb], [-1, +1], mu_).tolist(),
                                   ref_own_state=equilibrium(m, [Ta, Tb], [cf.z[0].copy(), cf.z[1].copy()], mu_, q0=q).tolist(),
                                   z0=cf.z[0].tolist(), z1=cf.z[1].tolist())
        res[f"Tb{Tb}"] = row
    return res


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3"]
    path = OUT / "results.json"
    allres = json.loads(path.read_text()) if path.exists() else {}
    for w in which:
        r = {"1": level1, "2": level2, "3": level3}[w]()
        allres[f"L{w}"] = r
        print(f"L{w} done", flush=True)
    path.write_text(json.dumps(allres, indent=1))
