"""Experiment R - the redirect (normal) force and the pack-then-reach task of Wang & Freris.

R1  Redirect force. At every site a cable turns by alpha. The cable pulls the
    site with T_out * u_out - T_in * u_in. Its component across the cable is the
    normal force N (about T * alpha); its component along the cable is the
    friction force F_fr = T_out - T_in (|F_fr| <= mu * N). The joint torque
    from these site forces equals what MuJoCo applies (checked here, with and
    without friction).

R2  Pack-then-reach. The octopus-inspired programme of the SpiRobs paper and of
    Wang & Freris (RoboSoft 2024): the left cable curls the tip first (packing,
    force F1_0), then the right cable is pulled (F2 rises) while F1 stays
    fixed and the body uncurls and reaches. The segment tensions come from the
    stick-slip capstan model of spirob.cable_friction.

R3  Fan. The same programme for a range of F1_0, with and without friction.
"""
from __future__ import annotations

import json
import math

import mujoco
import numpy as np

from spirob.cable_friction import CableFriction

from . import model as M, sim
from .analytic import osr_full_design
from .designs import STUDY

OUT = STUDY / "results" / "reach"
PACK, REACH = 1, 0            # cable index that packs (left) and cable index that reaches (right)


def design():
    return osr_full_design()


def site_forces(m, d, cf: CableFriction, motor):
    """Force that each cable exerts on each of its sites, with the tension of each segment.

    Returns, per cable, dict with p (S,3), seg_T (S-1,), f (S,3) base -> tip.
    """
    out = []
    for i, r in enumerate(cf.routes):
        p = d.site_xpos[r.site_ids].copy()
        seg_T = np.concatenate([[max(float(motor[i]), 0.0)], cf.t_seg[i]])    # segment j: site j -> j+1
        u = p[1:] - p[:-1]
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
        f = np.zeros_like(p)
        f[:-1] += seg_T[:, None] * u
        f[1:] -= seg_T[:, None] * u
        out.append({"p": p, "T": seg_T, "f": f, "u": u})
    return out


def split_normal_friction(sf):
    """Per interior site: normal force N (across the cable) and friction force (along it), plan view (xy)."""
    p, T, u = sf["p"][:, :2], sf["T"], sf["u"][:, :2]
    f = sf["f"][:, :2]
    K = len(p) - 2
    n_vec = np.zeros((K, 2)); fr_vec = np.zeros((K, 2)); N = np.zeros(K); Fr = np.zeros(K)
    alpha = np.zeros(K)
    for k in range(1, K + 1):
        a, b = u[k - 1], u[k]
        t_hat = a + b
        nt = np.linalg.norm(t_hat)
        t_hat = t_hat / nt if nt > 1e-9 else a
        n_hat = np.array([-t_hat[1], t_hat[0]])
        fk = f[k]
        fn, ft = float(fk @ n_hat), float(fk @ t_hat)
        n_vec[k - 1] = fn * n_hat
        fr_vec[k - 1] = ft * t_hat
        N[k - 1], Fr[k - 1] = abs(fn), ft
        alpha[k - 1] = math.acos(float(np.clip(a @ b, -1, 1)))
    return {"N": N, "F": Fr, "n_vec": n_vec, "f_vec": fr_vec, "alpha": alpha, "p": p[1:-1]}


def explicit_qfrc(m, d, cf, sfs) -> np.ndarray:
    q = np.zeros(m.nv)
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
    for r, sf in zip(cf.routes, sfs):
        for s, f in zip(r.site_ids, sf["f"]):
            mujoco.mj_jacSite(m, d, jp, jr, int(s))
            q += jp.T @ f
    return q


def run(mu: float, f10: float, f2_end: float, *, t_pack=3.0, t_hold=0.5, t_reach=5.0, log_hz=20.0,
        sm=None, with_sites: bool = True, check: bool = False) -> dict:
    des = design()
    sm = sm or M.make(des, f_max=1e3, tag="reach")
    m, d = sm.load()
    mujoco.mj_forward(m, d)
    cf = CableFriction(m, mu=mu)
    qi = sim.qpos_index(m, sm)
    dt = m.opt.timestep
    n1, nh, n2 = int(t_pack / dt), int(t_hold / dt), int(t_reach / dt)
    every = int(round(1.0 / (log_hz * dt)))
    s_frac = sm.joint_s_m / sm.length_m
    log = {k: [] for k in ("t", "F1", "F2", "q", "tip", "line", "T_pack", "T_reach", "centroid", "turn", "phase")}
    if with_sites:
        log["sites"] = []
    worst = 0.0
    for k in range(n1 + nh + n2):
        if k < n1:
            F1, F2, ph = f10 * k / n1, 0.0, 0
        elif k < n1 + nh:
            F1, F2, ph = f10, 0.0, 1
        else:
            F1, F2, ph = f10, f2_end * (k - n1 - nh) / n2, 2
        motor = [0.0, 0.0]; motor[PACK] = F1; motor[REACH] = F2
        d.ctrl[:] = 0.0
        cf.apply(d, tension=motor)
        if check and k % (every * 4) == 0:
            sfs = site_forces(m, d, cf, motor)
            ex = explicit_qfrc(m, d, cf, sfs)
            ap = d.qfrc_applied.copy()
            worst = max(worst, float(np.abs(ex - ap).max()))
        logging = k % every == 0 or k == n1 + nh + n2 - 1
        if logging and with_sites:
            sfs_now = site_forces(m, d, cf, motor)          # geometry the tensions were computed on
        mujoco.mj_step(m, d)
        if logging:
            q = d.qpos[qi]
            w = np.abs(q)
            log["t"].append(d.time); log["F1"].append(F1); log["F2"].append(F2); log["phase"].append(ph)
            log["q"].append(q.copy()); log["tip"].append(d.site("tip").xpos[:2].copy())
            log["line"].append(sim.centerline(m, d, sm))
            log["T_pack"].append(cf.joint_tension(PACK).copy())
            log["T_reach"].append(cf.joint_tension(REACH).copy())
            log["centroid"].append(float((w * s_frac).sum() / max(w.sum(), 1e-12)))
            log["turn"].append(float(np.degrees(q.sum())))
            if with_sites:
                log["sites"].append([split_normal_friction(sf) | {"seg_T": sf["T"].copy(), "p_all": sf["p"][:, :2].copy()}
                                     for sf in sfs_now])
    out = {k: (np.asarray(v) if k != "sites" else v) for k, v in log.items()}
    out["mu"] = mu; out["f10"] = f10; out["f2_end"] = f2_end
    out["s_frac"] = s_frac; out["check_max_diff"] = worst
    return out


def f_pack() -> float:
    return sim.f_pack_estimate(M.make(design(), f_max=1e3, tag="reach"))


def _fan_one(args):
    mu, frac = args
    sm = M.make(design(), f_max=1e3, tag=f"reach_fan_{mu}_{frac}")
    fp = sim.f_pack_estimate(sm)
    r = run(mu, frac * fp, 1.6 * fp, sm=sm, with_sites=False, t_pack=2.5, t_reach=4.0, log_hz=20)
    return {"mu": mu, "frac": frac, "tip": r["tip"].tolist(), "t": r["t"].tolist(), "F2": r["F2"].tolist(),
            "turn": r["turn"].tolist()}


def main_fan(fracs=(0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 1.0), mus=(0.0, 0.2)):
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(mu, f) for mu in mus for f in fracs]
    with Pool(2) as p:
        res = p.map(_fan_one, jobs)
    (OUT / "fan.json").write_text(json.dumps(res))
    print("wrote", OUT / "fan.json", len(res))


def main_check():
    """R1: explicit site forces vs the force MuJoCo applies, with and without friction."""
    OUT.mkdir(parents=True, exist_ok=True)
    fp = f_pack()
    res = {}
    for mu in (0.0, 0.2):
        r = run(mu, 0.7 * fp, 1.2 * fp, with_sites=False, check=True, t_pack=2.0, t_hold=0.3, t_reach=3.0)
        res[str(mu)] = r["check_max_diff"]
        print("mu", mu, "largest |explicit - applied| joint torque", r["check_max_diff"])
    (OUT / "check.json").write_text(json.dumps(res))


if __name__ == "__main__":
    import sys
    {"fan": main_fan, "check": main_check}[sys.argv[1]]()
