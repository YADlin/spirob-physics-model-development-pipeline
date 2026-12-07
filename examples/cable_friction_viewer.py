"""Watch cable friction in the MuJoCo viewer, and switch it on and off while the robot moves.

    python examples/cable_friction_viewer.py --xml build/spirob/spirob_physics_model.xml
    python examples/cable_friction_viewer.py --xml studies/wang_freris_2024/wang_freris_spirob.xml \
        --actuator motor --mu 0.28 --elevation -90 --distance 0.55 --period 5      # force control, paper robot

Keys (click the viewer window first):

    F   friction on / off          (off = MuJoCo's ideal cable, same as without this module)
    M   mu up by 0.05              N   mu down by 0.05
    P   pause / run the motion     R   restart the motion and clear the friction memory

The cable is drawn segment by segment, coloured by the tension it carries: blue is low and red is the
cable's own tension at the motor. With friction on, the colour fades toward the tip while pulling,
and a released cable can stay tense toward the tip while the motor end is slack.
The terminal prints the settings and the peak joint speed once a second, so you can see if
friction makes the motion jumpy.

Without a display (or with --record out.gif) it renders offscreen and writes a GIF instead.
Cable actuators are driven like spirob-mjlab: position servos with a force limit (--fmax).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spirob.cable_friction import CableFriction                 # noqa: E402


def make_model(xml, fmax, kp, kv, dt, actuator="servo"):
    m = mujoco.MjModel.from_xml_path(xml)
    if dt:
        m.opt.timestep = dt
    if actuator == "motor":                       # force control: keep the model's tendon motors, ctrl = -force
        for a in range(m.nu):
            m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_NONE
            m.actuator_gainprm[a, :3] = (1, 0, 0)
            m.actuator_ctrllimited[a] = 1
            m.actuator_ctrlrange[a] = (-fmax, 0.0)
            m.actuator_forcelimited[a] = 1
            m.actuator_forcerange[a] = (-fmax, 0.0)
        return m
    for a in range(m.nu):
        m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
        m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE
        m.actuator_gainprm[a, :3] = (kp, 0, 0)
        m.actuator_biasprm[a, :3] = (0, -kp, -kv)
        m.actuator_ctrllimited[a] = 1
        m.actuator_ctrlrange[a] = (0.0, 1.0)
        m.actuator_forcelimited[a] = 1
        m.actuator_forcerange[a] = (-fmax, 0.0)
    return m


def command(t, L0, stroke=0.06, hold_antagonist=False):
    """Pull cable 0 (paying cable 1 out), swap to cable 1, then release both.

    A cable that is pulled in on one side is lengthened on the other side by the bending
    body, so a real controller pays the opposite cable out. ``hold_antagonist=True`` keeps
    the opposite cable at its rest length instead: the two servos then fight
    (co-contraction), the robot barely curls even without friction, and with friction the
    two cables' tension gradients cancel toward the tip.
    """
    out = 0.0 if hold_antagonist else 1.0
    phases = [(0.0, (-1, out)), (2.0, (out, -1)), (4.0, (0, 0))]   # -1 pull in, 0 rest, +1 paid out
    target = np.zeros(2)
    for t0, tgt in phases:
        if t >= t0:
            target = np.array(tgt, float)
    return L0 + stroke * target


def force_programme(t, scale=1.0):
    """Force control: the programme of Wang & Freris (RoboSoft 2024), Fig. 7e. Cable 1 to 10 N in 1 s
    (curl), then cable 2 up to 15 N while cable 1 is let down (uncurl from the base, reach)."""
    f1 = np.interp(t, [0, 1, 2, 3, 4], [0, 10, 10, 5.7, 1.4])
    f2 = np.interp(t, [0, 1, 2, 3, 4], [0, 0, 10, 15, 15])
    return -scale * np.array([f1, f2])


class ForceMotion:
    def __init__(self, scale=1.0):
        self.scale = scale

    def __call__(self, t, dt):
        return force_programme(t, self.scale)

    def reset(self):
        pass


class Motion:
    """Rate-limited command so the servo target moves like a 100 Hz policy would."""
    def __init__(self, L0, rate=0.1, hold_antagonist=False):
        self.L0, self.rate, self.cmd, self.hold = L0.copy(), rate, L0.copy(), hold_antagonist

    def __call__(self, t, dt):
        goal = command(t, self.L0, hold_antagonist=self.hold)
        self.cmd = self.cmd + np.clip(goal - self.cmd, -self.rate * dt, self.rate * dt)
        return self.cmd

    def reset(self):
        self.cmd = self.L0.copy()


def tension_colour(frac):
    frac = float(np.clip(frac, 0.0, 1.0))
    return np.array([0.15 + 0.85 * frac, 0.25 * (1 - frac) + 0.1, 0.9 * (1 - frac) + 0.1, 1.0], dtype=np.float32)


def draw_cables(scn, cf, d, t_motor, tmax, clear=True):
    """Add one capsule per cable segment, coloured by its tension.
    ``clear`` empties the user scene first (the live viewer); the offscreen renderer keeps the model's geoms."""
    if clear:
        scn.ngeom = 0
    for ci, r in enumerate(cf.routes):
        pts = d.site_xpos[r.site_ids]
        seg_t = np.concatenate([[t_motor[ci]], cf.t_seg[ci]])        # base segment, then one per joint segment
        for k in range(len(pts) - 1):
            if scn.ngeom >= scn.maxgeom:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                tension_colour(abs(seg_t[min(k, len(seg_t) - 1)]) / tmax))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0018, pts[k], pts[k + 1])
            scn.ngeom += 1


def _look(m, d):
    """Camera target: the middle of the cable sites."""
    ids = [int(w) for w in m.wrap_objid[:m.nwrap]]
    return d.site_xpos[ids].mean(0)


def tendon_pull(m, d):
    """Motor-side cable tension (N): what the actuators pull with."""
    return np.array([-d.actuator_force[a] for a in range(m.nu)])


def stats_line(cf, t, vmax):
    return (f"t={t:5.2f}s  friction {'ON ' if cf.enabled else 'OFF'}  mu={cf.mu.mean():.2f}  "
            f"peak joint speed {vmax:6.2f} rad/s")


def run_viewer(args):
    import mujoco.viewer
    m = make_model(args.xml, args.fmax, args.kp, args.kv, args.dt, args.actuator)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cf = CableFriction(m, mu=args.mu, enabled=not args.start_off, max_tension=args.max_tension)
    motion = (ForceMotion(args.force_scale) if args.actuator == "motor"
              else Motion(d.ten_length.copy(), hold_antagonist=args.hold_antagonist))
    state = {"pause": False, "reset": False}

    def key(code):
        c = chr(code).upper() if 0 < code < 256 else ""
        if c == "F":
            cf.enabled = not cf.enabled
        elif c == "M":
            cf.mu = cf.mu + 0.05
        elif c == "N":
            cf.mu = np.maximum(cf.mu - 0.05, 0.0)
        elif c == "P":
            state["pause"] = not state["pause"]
        elif c == "R":
            state["reset"] = True
        else:
            return
        print(stats_line(cf, d.time, 0.0), flush=True)

    with mujoco.viewer.launch_passive(m, d, key_callback=key) as v:
        v.cam.lookat[:], v.cam.distance, v.cam.elevation, v.cam.azimuth = _look(m, d), args.distance, args.elevation, args.azimuth
        vmax, last = 0.0, time.time()
        tmax = args.fmax
        while v.is_running():
            tic = time.time()
            if state["reset"]:
                mujoco.mj_resetData(m, d)
                mujoco.mj_forward(m, d)
                cf.reset()
                motion.reset()
                state["reset"] = False
            if not state["pause"]:
                n = max(1, int(round(1 / 60 / m.opt.timestep)))
                for _ in range(n):
                    d.ctrl[:] = motion(d.time % args.period, m.opt.timestep)
                    cf.step(d)
                    vmax = max(vmax, float(np.abs(d.qvel).max()))
            with v.lock():
                draw_cables(v.user_scn, cf, d, tendon_pull(m, d), tmax)
            v.sync()
            if time.time() - last > 1.0:
                print(stats_line(cf, d.time, vmax), flush=True)
                vmax, last = 0.0, time.time()
            time.sleep(max(0.0, 1 / 60 - (time.time() - tic)))


def run_record(args):
    from PIL import Image
    m = make_model(args.xml, args.fmax, args.kp, args.kv, args.dt, args.actuator)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cf = CableFriction(m, mu=args.mu, enabled=not args.start_off, max_tension=args.max_tension)
    motion = (ForceMotion(args.force_scale) if args.actuator == "motor"
              else Motion(d.ten_length.copy(), hold_antagonist=args.hold_antagonist))
    rend = mujoco.Renderer(m, height=480, width=480)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(m, cam)
    cam.lookat[:], cam.distance, cam.elevation, cam.azimuth = _look(m, d), args.distance, args.elevation, args.azimuth
    scn_opt = mujoco.MjvOption()
    frames, fps, vmax = [], 25, 0.0
    sub = int(round(1 / fps / m.opt.timestep))
    for _ in range(int(args.seconds * fps)):
        for _ in range(sub):
            d.ctrl[:] = motion(d.time % args.period, m.opt.timestep)
            cf.step(d)
            vmax = max(vmax, float(np.abs(d.qvel).max()))
        rend.update_scene(d, cam, scn_opt)
        draw_cables(rend.scene, cf, d, tendon_pull(m, d), args.fmax, clear=False)
        frames.append(Image.fromarray(rend.render()))
    frames[0].save(args.record, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    print(f"wrote {args.record}  ({len(frames)} frames, friction {'on' if cf.enabled else 'off'}, "
          f"mu {cf.mu.mean():.2f}, peak joint speed {vmax:.2f} rad/s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", default="build/spirob/spirob_physics_model.xml")
    ap.add_argument("--mu", type=float, default=0.3, help="friction coefficient (your own number, or from system identification)")
    ap.add_argument("--start-off", action="store_true", help="start with friction switched off")
    ap.add_argument("--hold-antagonist", action="store_true",
                    help="hold the opposite cable at its rest length instead of paying it out (co-contraction)")
    ap.add_argument("--fmax", type=float, default=30.0, help="cable force limit (N); keep it near the real limit")
    ap.add_argument("--max-tension", type=float, default=None, help="optional extra cap on the transmitted tension (N)")
    ap.add_argument("--actuator", choices=["servo", "motor"], default="servo",
                    help="servo: cable-length control (spirob-mjlab); motor: force control with the paper's Fig. 7 programme")
    ap.add_argument("--force-scale", type=float, default=1.0, help="motor mode: scale of the force programme")
    ap.add_argument("--elevation", type=float, default=-15.0, help="camera elevation (deg); -90 looks down on a planar robot")
    ap.add_argument("--azimuth", type=float, default=90.0)
    ap.add_argument("--period", type=float, default=6.0, help="the programme repeats with this period (s)")
    ap.add_argument("--kp", type=float, default=2500.0)
    ap.add_argument("--kv", type=float, default=20.0)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--distance", type=float, default=0.7, help="camera distance (m)")
    ap.add_argument("--record", default=None, help="write a GIF here instead of opening a window")
    ap.add_argument("--seconds", type=float, default=6.0, help="length of the recording")
    args = ap.parse_args()
    run_record(args) if args.record else run_viewer(args)


if __name__ == "__main__":
    main()
