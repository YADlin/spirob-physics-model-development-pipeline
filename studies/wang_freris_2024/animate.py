"""Animations of the Fig. 7 programme (reads results/fig7_*.json).

paper2d   side by side mu = 0 and mu = 0.28, drawn like the paper (links as cross-bars, friction
          direction at each contact point), with the motor forces and the tension along both cables.
mujoco3d  the same motion rendered by MuJoCo (spiral robot, mu = 0.28), cables visible.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from figures import BLUE, PINK, draw_robot, tip_path
from robot import SpiralRobot
from sim import FIG7_F1, FIG7_F2

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
MEDIA = HERE.parents[1] / "docs" / "media"


def paper2d(kind="spiral", step=4):
    cases = [f"{kind}_mu0", f"{kind}_mu028"]
    R = [json.loads((RES / f"fig7_{c}.json").read_text()) for c in cases]
    r = SpiralRobot() if kind == "spiral" else SpiralRobot().constant_section()
    t = np.array(R[0]["t"])
    idx = np.arange(0, len(t), step)
    Q = [np.array(x["q_dyn"]) for x in R]
    tips = [tip_path(r, q) for q in Q]
    fig = plt.figure(figsize=(11, 6.2), dpi=90)
    gs = fig.add_gridspec(2, 3, height_ratios=[3.3, 1], width_ratios=[1, 1, 0.9])
    axr = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    axt = fig.add_subplot(gs[0, 2]); axf = fig.add_subplot(gs[1, :])
    tt = np.linspace(0, 4, 200)
    def frame(k):
        i = idx[k]
        for a, rr, q, tp, title in zip(axr, R, Q, tips, ("mu = 0 (MuJoCo tendon)", "mu = 0.28 (with cable friction)")):
            a.cla()
            z1 = np.array(rr["z1"][i]) if rr["mu"] > 0 else None
            z2 = np.array(rr["z2"][i]) if rr["mu"] > 0 else None
            draw_robot(a, r, q[i], z1, z2, color="#555", lw=1.3)
            a.plot(tp[:i + 1, 0], tp[:i + 1, 1], color="#2b6cb0" if t[i] > 1 else "#2f9e57", lw=1.6)
            a.set_xlim(-30, 30); a.set_ylim(-15, 50); a.set_aspect("equal"); a.set_title(title, fontsize=10)
            a.set_xticks([]); a.set_yticks([])
        axr[1].plot([], [], "o", color=PINK, label="gamma -1 (to motor)"); axr[1].plot([], [], "o", color=BLUE, label="gamma +1 (to tip)")
        axr[1].legend(frameon=False, fontsize=7, loc="lower left")
        axt.cla()
        rr = R[1]
        F1, F2 = np.array(rr["F1"][i]), np.array(rr["F2"][i])
        x = np.arange(1, r.n + 1)
        axt.plot(x, F1, color="#2f9e57", lw=2, label="cable 1 (left)"); axt.plot(x, F2, color="#2b6cb0", lw=2, label="cable 2 (right)")
        axt.axhline(FIG7_F1(t[i]), color="#2f9e57", ls=":", lw=1); axt.axhline(FIG7_F2(t[i]), color="#2b6cb0", ls=":", lw=1)
        axt.set_ylim(0, 16); axt.set_xlabel("joint (base -> tip)"); axt.set_ylabel("span tension (N)")
        axt.set_title("tension along each cable, mu = 0.28\n(dotted: motor force)", fontsize=9); axt.legend(frameon=False, fontsize=7)
        axf.cla()
        axf.plot(tt, [FIG7_F1(x) for x in tt], color="#2f9e57", ls=":", lw=2); axf.plot(tt, [FIG7_F2(x) for x in tt], color="#2b6cb0", lw=2)
        axf.axvline(t[i], color="#c0392b"); axf.set_xlim(0, 4.5); axf.set_ylim(0, 17)
        axf.set_xlabel("time (s)"); axf.set_ylabel("motor force (N)"); axf.text(t[i] + 0.03, 14, f"t = {t[i]:.2f} s", fontsize=9)
        return []
    anim = FuncAnimation(fig, frame, frames=len(idx), blit=False)
    fig.tight_layout()
    out = MEDIA / f"wf_{kind}_fig7.gif"
    anim.save(out, writer=PillowWriter(fps=20))
    print("wrote", out)


def mujoco3d(case="spiral_mu028", step=4):
    import mujoco
    from PIL import Image
    R = json.loads((RES / f"fig7_{case}.json").read_text())
    r = SpiralRobot() if case.startswith("spiral") else SpiralRobot().constant_section()
    m = r.model(); d = mujoco.MjData(m)
    m.vis.headlight.diffuse[:] = 0.45; m.vis.headlight.ambient[:] = 0.25; m.vis.headlight.specular[:] = 0.1
    m.tendon_width[:] = 0.0025
    rend = mujoco.Renderer(m, 480, 480)
    cam = mujoco.MjvCamera(); cam.lookat[:] = [0, 0.17, 0]; cam.distance = 0.52; cam.elevation = -90; cam.azimuth = 90
    frames = []
    for i in range(0, len(R["t"]), step):
        d.qpos[:] = R["q_dyn"][i]; mujoco.mj_forward(m, d)
        rend.update_scene(d, cam); frames.append(Image.fromarray(rend.render()))
    out = MEDIA / f"wf_{case}_mujoco.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=50, loop=0)
    print("wrote", out)


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["paper2d", "mujoco3d"]):
        globals()[name]()
