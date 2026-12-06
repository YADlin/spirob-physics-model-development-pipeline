"""Part 4 media - the redirect (normal) force and the pack-then-reach task with live segment tensions.

anim12_redirect_force.gif   one cable pulled with friction: normal and friction force at every site
anim13_reach_tension.gif    pack-then-reach, without and with friction, tension of every segment live
fig24_redirect_example.png  the worked example at one instant, with the torque check
fig25_reach_fan.png         the same task for many packing forces, with and without friction
"""
from __future__ import annotations

import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from . import exp_reach as R, model as M, sim
from .figures import INK, INK2, MUTED, GRID
from .media import FIG
from .media3 import _fig_to_array, _save, C_FORCE, C_POS

C_PACK, C_REACH = "#2a78d6", "#eb6834"       # left (packing) cable, right (reaching) cable
C_NORMAL, C_FRIC = "#1c1c1c", "#d62839"
EXT, CEN, PX = 0.56, (0.0, 0.215), 480
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.7})


ZOOM = ((0.045, 0.075), 0.27)      # packed body: centre (m), extent (m)


def _px(p, px=PX, cen=CEN, ext=EXT):
    p = np.atleast_2d(p)
    return ((p[:, 0] - cen[0]) / ext + 0.5) * px, (0.5 - (p[:, 1] - cen[1]) / ext) * px


class View:
    def __init__(self, m, px=PX, cen=CEN, ext=EXT, floor=False):
        self.tv = sim.TopView(m, px, px, center=cen, extent=ext)
        if not floor:
            self.tv.opt.geomgroup[0] = 0
        self.px, self.cen, self.ext = px, cen, ext

    def __call__(self, d):
        return self.tv(d)


def _setq(m, d, qi, q):
    d.qpos[qi] = q
    mujoco.mj_forward(m, d)


def _arrows(ax, site, k_n, k_f, view):
    x, y = _px(site["p"], view.px, view.cen, view.ext)
    for i in range(len(x)):
        nv, fv = site["n_vec"][i], site["f_vec"][i]
        if np.linalg.norm(nv) * k_n > 3:
            ax.annotate("", xy=(x[i] + nv[0] * k_n, y[i] - nv[1] * k_n), xytext=(x[i], y[i]),
                        arrowprops=dict(arrowstyle="-|>", color=C_NORMAL, lw=1.6, mutation_scale=9))
        if np.linalg.norm(fv) * k_f > 3:
            ax.annotate("", xy=(x[i] + fv[0] * k_f, y[i] - fv[1] * k_f), xytext=(x[i], y[i]),
                        arrowprops=dict(arrowstyle="-|>", color=C_FRIC, lw=1.6, mutation_scale=9))


# ------------------------------------------------------------------ anim 12
def run_pack(mu=0.2, frac=0.9, t_pack=4.0, t_hold=0.6):
    sm = M.make(R.design(), f_max=1e3, tag="anim12")
    fp = sim.f_pack_estimate(sm)
    r = R.run(mu, frac * fp, 0.0, t_pack=t_pack, t_hold=t_hold, t_reach=0.05, sm=sm, log_hz=20)
    return sm, r


def anim12_redirect_force(fps=10, stride=2):
    sim.gl_env()
    sm, r = run_pack()
    m, d = sm.load()
    qi = sim.qpos_index(m, sm)
    view = View(m, PX, *ZOOM)
    mu = r["mu"]
    n = int(np.searchsorted(r["t"], 4.6))
    frames = []
    for i in range(0, n, stride):
        _setq(m, d, qi, r["q"][i])
        img = view(d)
        s = r["sites"][i][R.PACK]
        fig = plt.figure(figsize=(10.6, 6.4), dpi=100)
        fig.text(0.02, 0.955, "The cable pushes sideways where it bends, and friction acts along it", fontsize=13,
                 color=INK, weight="bold")
        ax = fig.add_axes([0.0, 0.0, 0.50, 0.92]); ax.imshow(img); ax.axis("off")
        _arrows(ax, s, 3.5, 10.0, view)
        ax.plot([], [], color=C_NORMAL, lw=2, label="normal force N")
        ax.plot([], [], color=C_FRIC, lw=2, label="friction force (3.5× longer per N)")
        ax.legend(loc="lower left", fontsize=8.5, frameon=False)
        ax.text(0.03, 0.97, f"cable tension at the motor {r['F1'][i]:.0f} N", transform=ax.transAxes, fontsize=10,
                color=INK, va="top")
        x = np.arange(1, len(s["N"]) + 1)
        ax1 = fig.add_axes([0.58, 0.69, 0.39, 0.20])
        ax1.plot(np.arange(len(s["seg_T"])), s["seg_T"], color=C_PACK, lw=2)
        ax1.axhline(r["F1"][i], color=MUTED, lw=1, ls="--")
        ax1.set_ylim(0, 0.9 * r["F1"].max() * 1.15); ax1.set_xlim(0, len(s["seg_T"]) - 1)
        ax1.set_ylabel("tension (N)"); ax1.set_title("tension in each cable segment (dashed: motor)", fontsize=10, color=INK)
        ax2 = fig.add_axes([0.58, 0.40, 0.39, 0.20])
        ax2.bar(x, s["N"], color=C_NORMAL, width=0.8)
        ax2.set_xlim(0, len(x) + 1); ax2.set_ylim(0, 22)
        ax2.set_ylabel("normal force (N)"); ax2.set_title("normal force at each bend (base to tip)", fontsize=10, color=INK)
        ax3 = fig.add_axes([0.58, 0.09, 0.39, 0.20])
        ax3.bar(x, np.abs(s["F"]), color=C_FRIC, width=0.8)
        ax3.step(np.r_[x, x[-1] + 1] - 0.5, np.r_[mu * s["N"], mu * s["N"][-1]], where="post", color=INK, lw=1.2)
        ax3.set_xlim(0, len(x) + 1); ax3.set_ylim(0, 4.6)
        ax3.set_ylabel("friction (N)"); ax3.set_xlabel("bend number, base to tip")
        ax3.set_title(f"friction (red) never exceeds μ·N (line, μ = {mu})", fontsize=10, color=INK)
        frames.append(_fig_to_array(fig))
        plt.close(fig)
    _save(frames, "anim12_redirect_force", fps, hold_last=fps * 2)


# ------------------------------------------------------------------ anim 13
def reach_runs(frac=0.5, end=1.35, t_reach=5.0):
    sm = M.make(R.design(), f_max=1e3, tag="anim13")
    fp = sim.f_pack_estimate(sm)
    out = {}
    for mu in (0.0, 0.2):
        out[mu] = R.run(mu, frac * fp, end * frac * fp, t_reach=t_reach, sm=sm, with_sites=False, log_hz=20)
    return sm, out, frac * fp


def anim13_reach_tension(fps=10, stride=3):
    sim.gl_env()
    sm, runs, f1 = reach_runs()
    m, d = sm.load()
    qi = sim.qpos_index(m, sm)
    view = View(m, 440)
    t = runs[0.2]["t"]
    s = runs[0.2]["s_frac"]
    ymax = 1.15 * max(runs[0.2]["F2"].max(), f1)
    frames = []
    for i in range(0, len(t), stride):
        fig = plt.figure(figsize=(10.8, 7.8), dpi=100)
        fig.text(0.02, 0.972, "Pack with the left cable, then reach by pulling the right one", fontsize=13,
                 color=INK, weight="bold")
        for col, mu in enumerate((0.0, 0.2)):
            r = runs[mu]
            _setq(m, d, qi, r["q"][i])
            ax = fig.add_axes([0.02 + col * 0.49, 0.50, 0.46, 0.43]); ax.imshow(view(d)); ax.axis("off")
            x, y = _px(r["line"][i], 440) if False else (((r["line"][i][:, 0] - CEN[0]) / EXT + 0.5) * 440,
                                                       (0.5 - (r["line"][i][:, 1] - CEN[1]) / EXT) * 440)
            ax.set_title("no friction (μ = 0)" if mu == 0 else "with friction (μ = 0.2)", fontsize=11, color=INK)
            axt = fig.add_axes([0.08 + col * 0.49, 0.275, 0.40, 0.18])
            axt.fill_between(s, r["T_pack"][i], color=C_PACK, alpha=0.22, lw=0)
            axt.plot(s, r["T_pack"][i], color=C_PACK, lw=2, label="left cable (packs)")
            axt.fill_between(s, r["T_reach"][i], color=C_REACH, alpha=0.22, lw=0)
            axt.plot(s, r["T_reach"][i], color=C_REACH, lw=2, label="right cable (reaches)")
            axt.plot([0], [r["F1"][i]], "o", color=C_PACK, ms=6); axt.plot([0], [r["F2"][i]], "o", color=C_REACH, ms=6)
            axt.set_xlim(0, 1); axt.set_ylim(0, ymax)
            axt.set_xlabel("position along the body (0 = base, 1 = tip)")
            axt.set_ylabel("tension (N)")
            if col == 0:
                axt.legend(loc="upper right", fontsize=8, frameon=False)
            axt.set_title("tension in every segment (dot: motor)", fontsize=10, color=INK2)
        axp = fig.add_axes([0.08, 0.06, 0.89, 0.13])
        axp.plot(t, runs[0.2]["F1"], color=C_PACK, lw=2); axp.plot(t, runs[0.2]["F2"], color=C_REACH, lw=2)
        axp.axvline(t[i], color=MUTED, lw=1.0)
        axp.plot([t[i]], [runs[0.2]["F1"][i]], "o", color=C_PACK, ms=5); axp.plot([t[i]], [runs[0.2]["F2"][i]], "o", color=C_REACH, ms=5)
        axp.text(1.5, runs[0.2]["F1"].max() * 0.62, "packing: pull the left cable", color=INK2, fontsize=9, ha="center", va="bottom")
        axp.text(6.4, 1.5, "reaching: pull the right cable, hold the left", color=INK2, fontsize=9, ha="center", va="bottom")
        axp.set_xlim(0, t[-1]); axp.set_ylim(0, ymax); axp.set_ylabel("motor force (N)"); axp.set_xlabel("time (s)")
        frames.append(_fig_to_array(fig))
        plt.close(fig)
    _save(frames, "anim13_reach_tension", fps, hold_last=fps * 2)


# ------------------------------------------------------------------ fig 24
def fig24_redirect_example():
    sim.gl_env()
    sm, r = run_pack(t_pack=3.0, t_hold=0.4)
    m, d = sm.load()
    qi = sim.qpos_index(m, sm)
    i = len(r["t"]) - 2
    # torque check at that instant: both cables loaded
    from spirob.cable_friction import CableFriction
    fp = sim.f_pack_estimate(sm)
    pts = {}
    for mu in (0.0, 0.2):
        mm, dd = sm.load(); mujoco.mj_forward(mm, dd)
        cf = CableFriction(mm, mu=mu)
        q_ex = q_ap = None
        for k in range(int(3.0 / mm.opt.timestep)):
            F1 = 0.9 * fp * min(1, k / (2.5 / mm.opt.timestep)); F2 = 0.35 * fp * min(1, k / (3.0 / mm.opt.timestep))
            motor = [F2, F1]
            dd.ctrl[:] = 0; cf.apply(dd, tension=motor)
            if k == int(3.0 / mm.opt.timestep) - 1:
                sfs = R.site_forces(mm, dd, cf, motor)
                q_ex = R.explicit_qfrc(mm, dd, cf, sfs); q_ap = dd.qfrc_applied.copy()
            mujoco.mj_step(mm, dd)
        pts[mu] = (q_ap, q_ex)
    _setq(m, d, qi, r["q"][i])
    view = View(m, PX, *ZOOM)
    img = view(d)
    s = r["sites"][i][R.PACK]
    fig = plt.figure(figsize=(11.0, 7.4), dpi=130)
    fig.text(0.02, 0.96, "Worked example: where the sideways push comes from, and that the model includes it",
             fontsize=13, color=INK, weight="bold")
    ax = fig.add_axes([0.0, 0.05, 0.42, 0.85]); ax.imshow(img); ax.axis("off")
    _arrows(ax, s, 3.5, 10.0, view)
    ax.set_title("(a) authors' 45 cm body, left cable pulled\n(black: normal force, red: friction)", fontsize=10, color=INK)
    x = np.arange(1, len(s["N"]) + 1)
    axb = fig.add_axes([0.47, 0.64, 0.50, 0.26])
    axb.plot(np.arange(len(s["seg_T"])), s["seg_T"], color=C_PACK, lw=2, label="with friction (μ = 0.2)")
    k = np.arange(len(s["seg_T"]))
    axb.axhline(r["F1"][i], color=MUTED, lw=1.2, ls="--", label="no friction: same tension everywhere")
    axb.set_ylim(0, r["F1"][i] * 1.2); axb.set_xlim(0, len(k) - 1)
    axb.set_ylabel("tension (N)"); axb.set_xlabel("segment number, base to tip")
    axb.legend(loc="lower left", fontsize=8.5, frameon=False)
    axb.set_title("(b) tension in each segment", fontsize=10, color=INK)
    axc = fig.add_axes([0.47, 0.37, 0.50, 0.17])
    axc.bar(x - 0.2, s["N"], width=0.4, color=C_NORMAL, label="normal force N")
    axc.bar(x + 0.2, np.abs(s["F"]) / 0.2, width=0.4, color=C_FRIC, label="friction ÷ μ (equals N where it slips)")
    axc.set_xlim(0, len(x) + 1); axc.set_ylabel("force (N)"); axc.set_xlabel("bend number, base to tip")
    axc.legend(loc="upper right", fontsize=8.5, frameon=False)
    axc.set_title("(c) at every bend: friction ≤ μ·N", fontsize=10, color=INK)
    axd = fig.add_axes([0.50, 0.075, 0.20, 0.15])
    lim = 0
    for mu, c in ((0.0, C_FORCE), (0.2, C_POS)):
        qa, qe = pts[mu]
        axd.plot(qa, qe, "o", ms=3.5, color=c, alpha=0.8, label=f"μ = {mu}")
        lim = max(lim, np.abs(qa).max())
    axd.plot([-lim, lim], [-lim, lim], color=MUTED, lw=1)
    axd.set_xlabel("joint torque applied by the model (N·m)", fontsize=8.5)
    axd.set_ylabel("sum of site forces (N·m)", fontsize=8.5)
    axd.set_title("(d) torque check", fontsize=10, color=INK)
    axd.legend(fontsize=8, frameon=False, loc="upper left")
    worst = max(float(np.abs(pts[m_][0] - pts[m_][1]).max()) for m_ in pts)
    fig.text(0.74, 0.15, f"largest difference\n{worst:.0e} N·m", fontsize=9, color=INK2, va="center")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig24_redirect_example.png", facecolor="white")
    plt.close(fig)
    print("wrote fig24; worst diff", worst)


# ------------------------------------------------------------------ fig 25
def fig25_reach_fan():
    res = json.load(open(R.OUT / "fan.json"))
    fp = 42.357641
    fig = plt.figure(figsize=(11.0, 5.6), dpi=130)
    fig.text(0.02, 0.95, "The same pack-then-reach task for many packing forces", fontsize=13, color=INK, weight="bold")
    cmap = plt.get_cmap("Blues")
    fr = sorted({x["frac"] for x in res})
    for col, mu in enumerate((0.0, 0.2)):
        ax = fig.add_axes([0.03 + col * 0.26, 0.16, 0.24, 0.70])
        for x in res:
            if x["mu"] != mu:
                continue
            tip = np.array(x["tip"]) * 1e3; t = np.array(x["t"])
            i0 = int(np.searchsorted(t, 2.5))
            c = cmap(0.25 + 0.7 * (fr.index(x["frac"]) / (len(fr) - 1)))
            ax.plot(tip[i0:, 0], tip[i0:, 1], color=c, lw=1.7)
            ax.plot(tip[i0, 0], tip[i0, 1], "o", color=c, ms=4)
        ax.plot([0], [0], "s", color=INK, ms=6)
        ax.set_xlim(-230, 230); ax.set_ylim(-20, 480); ax.set_aspect("equal")
        ax.set_xlabel("x (mm)"); ax.set_title("(a) no friction" if mu == 0 else "(b) with friction (μ = 0.2)", fontsize=10.5, color=INK)
        if col == 0:
            ax.set_ylabel("y (mm)")
    fig.text(0.03, 0.05, "Each line is the tip path while the right cable is pulled; dot = tip when packed. Darker = larger packing force (15 % to 100 % of the full-pack force).",
             fontsize=8.5, color=INK2)
    # panel c: how far from the base the tip gets as F2 rises (F1_0 = 50 %)
    axc = fig.add_axes([0.62, 0.16, 0.35, 0.70])
    for mu, c, lab in ((0.0, C_FORCE, "no friction"), (0.2, C_POS, "friction μ = 0.2")):
        x = next(v for v in res if v["mu"] == mu and abs(v["frac"] - 0.5) < 1e-9)
        tip = np.array(x["tip"]) * 1e3; t = np.array(x["t"]); F2 = np.array(x["F2"])
        i0 = int(np.searchsorted(t, 3.0))
        reach = np.hypot(tip[:, 0], tip[:, 1])
        axc.plot(F2[i0:] / (0.5 * fp), reach[i0:], color=c, lw=2.2, label=lab)
    axc.axhline(250, color=MUTED, lw=1, ls="--")
    axc.text(3.15, 256, "250 mm", color=INK2, fontsize=8.5, ha="right")
    axc.set_xlim(0, 3.2); axc.set_xlabel("right-cable force ÷ left-cable force (packing force 50 %)")
    axc.set_ylabel("tip distance from the base (mm)")
    axc.set_title("(c) how far the tip reaches as the right cable is pulled", fontsize=10, color=INK)
    axc.legend(frameon=False, fontsize=9, loc="upper right")
    fig.savefig(FIG / "fig25_reach_fan.png", facecolor="white")
    plt.close(fig)
    print("wrote fig25")


if __name__ == "__main__":
    import sys
    for a in (sys.argv[1:] or ["fig24", "fig25", "anim12", "anim13"]):
        {"fig24": fig24_redirect_example, "fig25": fig25_reach_fan, "anim12": anim12_redirect_force,
         "anim13": anim13_reach_tension}[a]()
