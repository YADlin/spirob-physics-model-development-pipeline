"""Check the batched (GPU) cable friction against the CPU model, and look for instability.

Run it on the machine with the GPU::

    python tools/check_cable_friction_gpu.py --xml build/spirob/spirob_physics_model.xml --device cuda:0

Stage A needs torch only. It records a CPU MuJoCo rollout (the reference), replays
the same inputs through ``TorchCableFriction`` on the chosen device in float32 and
float64, and compares the joint forces step by step, with the friction memory
carried along.

Stage B also needs ``mujoco_warp`` (what mjlab runs on). It steps many worlds with
friction on and off, using the same command programme as the CPU reference, and
reports NaNs, peak joint speed and the difference from the CPU reference over the
first 0.2 s, and the energy friction gave the robot. Friction must only remove energy
(<= 0), and the friction-on motion should stay within a small multiple of the
friction-off motion; anything else means the friction is destabilising the motion.

The cable actuators are either the model's own motors (``--actuator motor``,
force in newtons) or position servos like spirob-mjlab's (``--actuator servo``,
kp 2.5 N/mm, kv 20 N s/m). ``--fmax`` is the cable force limit; with friction on,
keep it near the real cable limit (see docs/cable_friction.md).

Exit status 0 when every check passes.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spirob.cable_friction import CableFriction, TorchCableFriction, tendon_jacobian        # noqa: E402


# --------------------------------------------------------------------- model / programme
def load_model(xml: str, actuator: str, fmax: float, dt: float | None, kp: float, kv: float, integrator: str | None = None):
    m = mujoco.MjModel.from_xml_path(xml)
    if dt:
        m.opt.timestep = dt
    if integrator:
        m.opt.integrator = getattr(mujoco.mjtIntegrator, "mjINT_" + integrator.upper())
    for a in range(m.nu):
        if actuator == "servo":
            m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE
            m.actuator_gainprm[a, :3] = (kp, 0, 0)
            m.actuator_biasprm[a, :3] = (0, -kp, -kv)
            m.actuator_ctrllimited[a] = 1
            m.actuator_ctrlrange[a] = (0.0, 1.0)
        else:
            m.actuator_ctrlrange[a] = (-fmax, 0.0)
        m.actuator_forcelimited[a] = 1
        m.actuator_forcerange[a] = (-fmax, 0.0)
    return m


def programme(m, L0, actuator: str, seeds, seconds: float, ctrl_hz: float = 100.0, hold_s: float = 0.7):
    """Command per control step, (n_ctrl, n_worlds, 2): random goals, rate limited like spirob-mjlab."""
    n = int(round(seconds * ctrl_hz))
    out = np.zeros((n, len(seeds), 2))
    for w, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        cmd = L0.copy() if actuator == "servo" else np.zeros(2)
        goal = cmd.copy()
        for k in range(n):
            if k == 0:                                   # first goal: pull one cable only, so the robot bends
                pull = rng.uniform(0.04, 0.07) if actuator == "servo" else rng.uniform(5.0, 10.0)
                mask = np.eye(2)[rng.integers(2)]
                goal = (L0 - pull * mask) if actuator == "servo" else -pull * mask
            elif k % int(round(hold_s * ctrl_hz)) == 0:
                if actuator == "servo":
                    goal = L0 - rng.uniform(0, 0.07, 2) * (rng.random(2) < 0.8)
                else:
                    goal = -rng.uniform(0, 10.0, 2) * (rng.random(2) < 0.8)
            rate = (0.1 if actuator == "servo" else 50.0) / ctrl_hz          # m/s or N/s
            cmd = cmd + np.clip(goal - cmd, -rate, rate)
            out[k, w] = cmd
    return out


# ------------------------------------------------------------------------- stage A
def stage_a(m, args, seeds) -> bool:
    import torch
    print("\n== Stage A: batched friction vs the CPU model, same inputs ==")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    L0 = d.ten_length.copy()
    cf0 = CableFriction(m, mu=args.mu, max_tension=args.max_tension)
    tcf0 = TorchCableFriction(m, mu=args.mu)
    sites, dofs = tcf0.site_ids(), tcf0.joint_dofs
    tid = [r.tendon_id for r in cf0.routes]
    prog = programme(m, L0, args.actuator, seeds[:1], args.seconds_a)
    rec = {k: [] for k in ("ctrl", "L", "V", "xs", "J", "f")}
    cf = CableFriction(m, mu=args.mu, max_tension=args.max_tension)
    sub = int(round(0.01 / m.opt.timestep))
    steps = 0
    for k in range(len(prog)):
        for _ in range(sub):
            d.ctrl[:] = prog[k, 0]
            mujoco.mj_step1(m, d)
            rec["ctrl"].append(d.ctrl.copy()); rec["L"].append(d.actuator_length.copy()); rec["V"].append(d.actuator_velocity.copy())
            rec["xs"].append(d.site_xpos[sites].copy())
            rec["J"].append(tendon_jacobian(m, d)[tid][:, dofs].copy())
            cf.apply(d, correction=True, predict=True)
            rec["f"].append(d.qfrc_applied[dofs].copy())
            mujoco.mj_step2(m, d)
            steps += 1
    ok = True
    for name, dtype in (("float64", torch.float64), ("float32", torch.float32)):
        dev = torch.device(args.device)
        tcf = TorchCableFriction(m, mu=args.mu, max_tension=args.max_tension)
        err = scale = 0.0
        for i in range(steps):
            t = lambda a: torch.as_tensor(np.asarray(a)[None], dtype=dtype, device=dev)
            tension = tcf.actuator_tension(t(rec["ctrl"][i]), t(rec["L"][i]), t(rec["V"][i]))
            f = tcf(t(rec["xs"][i]), tension, t(rec["J"][i]), ideal_tension=tension)    # friction correction
            diff = f[0].cpu().numpy() - rec["f"][i]
            err = max(err, float(np.abs(diff).max()))
            scale = max(scale, float(np.abs(rec["f"][i]).max()))
        rel = err / max(scale, 1e-12)
        if scale < 1e-6:
            print(f"  {name}: the reference friction force is ~0 ({scale:.1e}); the cable never loaded, so this check says nothing")
            ok = False
            continue
        limit = 1e-9 if dtype == torch.float64 else 5e-3
        good = rel < limit
        ok &= good
        print(f"  {name} on {args.device}: largest joint-force difference {err:.3e} N m "
              f"({rel:.2e} of the peak force {scale:.3e})  {'PASS' if good else 'FAIL'}")
    return ok


# ------------------------------------------------------------------------- stage B
def stage_b(m, args, seeds) -> bool:
    try:
        import torch
        import warp as wp
        import mujoco_warp as mjw
    except Exception as e:                                           # noqa: BLE001
        print(f"\n== Stage B skipped: {type(e).__name__}: {e}")
        return True
    print("\n== Stage B: many worlds in MJWarp, friction on and off ==")
    dev = torch.device(args.device)
    wp.config.quiet = True
    wdev = "cpu" if dev.type == "cpu" else str(dev)
    n = len(seeds)
    d0 = mujoco.MjData(m)
    mujoco.mj_forward(m, d0)
    L0 = d0.ten_length.copy()
    prog = programme(m, L0, args.actuator, seeds, args.seconds)
    sub = int(round(0.01 / m.opt.timestep))
    ref_steps = int(0.2 / m.opt.timestep)
    results = {}
    for friction in (False, True):
        with wp.ScopedDevice(wdev):
            mm = mjw.put_model(m)
            dd = mjw.make_data(m, nworld=n, nconmax=args.nconmax, njmax=args.njmax)
            tcf = TorchCableFriction(m, mu=args.mu, enabled=friction, max_tension=args.max_tension)
            sites = torch.as_tensor(tcf.site_ids(), device=dev)
            tid = np.array([r.tendon_id for r in CableFriction(m).routes])
            dofs = torch.as_tensor(tcf.joint_dofs, device=dev)
            J_gather = _sparse_J_gather(mm, dd, tid, tcf.joint_dofs, dev)
            ctrl = wp.to_torch(dd.ctrl); qfrc = wp.to_torch(dd.qfrc_applied)
            qvel, qpos = wp.to_torch(dd.qvel), wp.to_torch(dd.qpos)
            site_x = wp.to_torch(dd.site_xpos)
            alen, avel = wp.to_torch(dd.actuator_length), wp.to_torch(dd.actuator_velocity)
            ten_J = wp.to_torch(dd.ten_J)
            progt = torch.as_tensor(prog, dtype=torch.float32, device=dev)
            vmax = torch.zeros(n, device=dev)
            work = torch.zeros(n, device=dev, dtype=torch.float64)
            traj = []
            t0 = time.time()
            step = 0
            for k in range(len(prog)):
                for _ in range(sub):
                    ctrl[:] = progt[k]
                    mjw.step1(mm, dd)
                    tension = tcf.actuator_tension(ctrl, alen, avel)
                    qfrc[:, dofs] = tcf(site_x[:, sites], tension, J_gather(ten_J), ideal_tension=tension)
                    mjw.step2(mm, dd)
                    vmax = torch.maximum(vmax, qvel.abs().amax(1))
                    work += (qfrc * qvel).sum(1).double() * m.opt.timestep     # energy friction gave the robot
                    step += 1
                    if step == ref_steps:
                        traj = qpos[:8].clone().cpu().numpy()
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            wall = time.time() - t0
            results[friction] = dict(
                nan=int((~torch.isfinite(qpos).all(1)).sum()), vmax=vmax, traj=traj, work=work.cpu().numpy(),
                sps=step * n / wall)
    # CPU reference for the first worlds
    ref = []
    for w in range(min(8, n)):
        mc = load_model(args.xml, args.actuator, args.fmax, args.dt, args.kp, args.kv, args.integrator)
        dc = mujoco.MjData(mc)
        cf = CableFriction(mc, mu=args.mu, max_tension=args.max_tension, enabled=True)
        for i in range(ref_steps):
            dc.ctrl[:] = prog[i // sub, w]
            cf.step(dc)
        ref.append(dc.qpos.copy())
    ref = np.array(ref)
    par = float(np.abs(results[True]["traj"][:len(ref)] - ref).max())
    v0, v1 = results[False]["vmax"].cpu().numpy(), results[True]["vmax"].cpu().numpy()
    print(f"  worlds {n}, {args.seconds:.1f} s each, actuator {args.actuator}, fmax {args.fmax} N, mu {args.mu}, "
          f"max tension {args.max_tension}")
    print(f"  NaN worlds        : friction off {results[False]['nan']}, on {results[True]['nan']}")
    print(f"  peak joint speed  : off median {np.median(v0):.1f} / max {v0.max():.1f} rad/s,"
          f"  on median {np.median(v1):.1f} / max {v1.max():.1f} rad/s")
    print(f"  CPU vs MJWarp, friction on, first 0.2 s, largest joint-angle difference: {par:.2e} rad")
    print(f"  speed             : {results[False]['sps']:.0f} (off) and {results[True]['sps']:.0f} (on) world-steps per second")
    w = results[True]["work"]
    print(f"  energy friction gave the robot (must be <= 0): max over worlds {w.max():+.2e} J, median {np.median(w):+.2e} J")
    good = (results[True]["nan"] == 0 and results[False]["nan"] == 0 and v1.max() < 5.0 * v0.max() + 5.0
            and par < 5e-2 and w.max() <= 1e-6)
    print("  " + ("PASS" if good else "FAIL: a NaN, friction-on motion over 5x friction-off, CPU and GPU disagree, "
                                 "or friction put energy into the robot"))
    return good


def _sparse_J_gather(mm, dd, tendon_ids, dof_ids, dev):
    """Return f(ten_J) -> (n, C, J): the tendon moment arms at the cable joints, for either layout of ten_J."""
    import torch
    import warp as wp
    if dd.ten_J.ndim == 3 or (hasattr(dd.ten_J, "shape") and len(dd.ten_J.shape) == 3):
        idx_t = torch.as_tensor(np.asarray(tendon_ids), device=dev)
        idx_d = torch.as_tensor(np.asarray(dof_ids), device=dev)
        return lambda tj: tj[:, idx_t][:, :, idx_d]
    rowadr, rownnz, colind = (wp.to_torch(getattr(mm, k)).cpu().numpy() for k in ("ten_J_rowadr", "ten_J_rownnz", "ten_J_colind"))
    pos = np.zeros((len(tendon_ids), len(dof_ids)), dtype=np.int64)
    for c, tid in enumerate(tendon_ids):
        cols = colind[rowadr[tid]:rowadr[tid] + rownnz[tid]]
        for j, dof in enumerate(dof_ids):
            hit = np.flatnonzero(cols == dof)
            pos[c, j] = rowadr[tid] + hit[0] if len(hit) else -1
    flat = torch.as_tensor(pos.reshape(-1).clip(0), device=dev)
    valid = torch.as_tensor((pos >= 0).reshape(-1), device=dev)
    shape = pos.shape
    return lambda tj: (tj.index_select(1, flat) * valid).reshape(tj.shape[0], *shape)


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", default="build/spirob/spirob_physics_model.xml", help="generated SpiRob model")
    ap.add_argument("--device", default="cuda:0" if _has_cuda() else "cpu")
    ap.add_argument("--actuator", choices=["motor", "servo"], default="servo")
    ap.add_argument("--mu", type=float, default=0.3, help="friction coefficient to test")
    ap.add_argument("--fmax", type=float, default=30.0, help="cable force limit (N)")
    ap.add_argument("--max-tension", type=float, default=None, help="optional cap on the transmitted tension (N)")
    ap.add_argument("--dt", type=float, default=None, help="physics time step (s); default: the model's")
    ap.add_argument("--integrator", default=None, help="euler, implicit or implicitfast; default: the model's (spirob-mjlab uses euler)")
    ap.add_argument("--kp", type=float, default=2500.0)
    ap.add_argument("--kv", type=float, default=20.0)
    ap.add_argument("--stage", choices=["a", "b", "both"], default="both")
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=5.0, help="stage B length")
    ap.add_argument("--seconds-a", type=float, default=2.0, help="stage A length")
    ap.add_argument("--nconmax", type=int, default=100)
    ap.add_argument("--njmax", type=int, default=400)
    args = ap.parse_args()
    m = load_model(args.xml, args.actuator, args.fmax, args.dt, args.kp, args.kv, args.integrator)
    seeds = list(range(args.n_envs))
    ok = stage_a(m, args, seeds) if args.stage in ("a", "both") else True
    if args.stage in ("b", "both"):
        ok &= stage_b(m, args, seeds)
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


def _has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:                                                # noqa: BLE001
        return False


if __name__ == "__main__":
    main()
