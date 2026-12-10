"""Figures for the Wang & Freris replication study (reads results/*.json, writes ../../docs/media/wf_*.png)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quasistatic import forward_kinematics
from robot import SpiralRobot

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
MEDIA = HERE.parents[1] / "docs" / "media"
PINK, BLUE, GREY = "#d64f9a", "#3f7fd1", "#8a8f98"


def style(ax):
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def link_frames(r, q):
    """Joint points and the cable contact points of every link (world, cm), for drawing."""
    pts = forward_kinematics(r, q)
    ang = np.cumsum(np.r_[0.0, q])
    out = []
    for i in range(r.n + 1):
        u = np.array([-np.sin(ang[i]), np.cos(ang[i])])          # link axis
        nrm = np.array([np.cos(ang[i]), np.sin(ang[i])])         # +x side when straight
        mid = pts[i] + u * r.d[i] * np.cos(r.alpha)
        out.append((mid - nrm * r.offset[i], mid + nrm * r.offset[i]))   # cable 1 (-x), cable 2 (+x)
    return pts * 100, [(a * 100, b * 100) for a, b in out]


def draw_robot(ax, r, q, z1=None, z2=None, color=GREY, lw=1.0, alpha=1.0):
    pts, contacts = link_frames(r, q)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, alpha=alpha, zorder=2)
    for i, (a, b) in enumerate(contacts):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw * 0.8, alpha=alpha, zorder=2)
        for zz, p in ((z1, a), (z2, b)):
            if zz is not None and i < len(zz):
                c = PINK if zz[i] < -0.5 else (BLUE if zz[i] > 0.5 else "#cfcfcf")
                ax.plot(*p, "o", ms=2.6, color=c, zorder=3)


def tip_path(r, Q):
    return np.array([forward_kinematics(r, q)[-1] for q in Q]) * 100


def fig7():
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 10), dpi=130)
    titles = {"const_mu0": "(a) constant section, mu = 0", "const_mu028": "(b) constant section, mu = 0.28",
              "spiral_mu0": "(c) spiral robot, mu = 0", "spiral_mu028": "(d) spiral robot, mu = 0.28"}
    for ax, case in zip(axs.flat, titles):
        R = json.loads((RES / f"fig7_{case}.json").read_text())
        r = SpiralRobot() if case.startswith("spiral") else SpiralRobot().constant_section()
        t = np.array(R["t"]); Qd = np.array(R["q_dyn"]); Qs = np.array(R["q_qs_slip"])
        for tc in (0.0, 1.0, 2.0, 3.0, 4.0):
            i = int(np.argmin(np.abs(t - tc)))
            draw_robot(ax, r, Qd[i], np.array(R["z1"][i]) if R["mu"] > 0 else None,
                       np.array(R["z2"][i]) if R["mu"] > 0 else None, alpha=0.9)
        td, ts = tip_path(r, Qd), tip_path(r, Qs)
        k1 = t <= 1.0
        ax.plot(td[k1, 0], td[k1, 1], color="#2f9e57", lw=2.2, label="tip, dynamic MuJoCo (0-1 s single cable)")
        ax.plot(td[~k1, 0], td[~k1, 1], color="#2b6cb0", lw=2.2, label="tip, dynamic MuJoCo (1-4 s antagonistic)")
        ax.plot(ts[:, 0], ts[:, 1], color="#111", lw=1.0, ls="--", label="tip, quasi-static reference")
        ax.plot(*td[-1], "o", color="#c0392b", ms=5)
        ax.set_title(titles[case], fontsize=10); ax.set_aspect("equal"); ax.set_xlim(-40, 40); ax.set_ylim(-20, 60)
        ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)"); style(ax)
        if case == "const_mu0":
            ax.legend(frameon=False, fontsize=7.5, loc="lower left")
        if R["mu"] > 0:
            ax.plot([], [], "o", color=PINK, ms=4, label="gamma = -1 (slides to the motor)")
            ax.plot([], [], "o", color=BLUE, ms=4, label="gamma = +1 (slides to the tip)")
            ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.suptitle("Paper's Fig. 7 programme on the paper's robot, simulated with dynamics (snapshots at t = 0, 1, 2, 3, 4 s)", fontsize=10.5)
    fig.tight_layout(); fig.savefig(MEDIA / "wf_fig7_replication.png")


def programme():
    from sim import FIG7_F1, FIG7_F2
    t = np.linspace(0, 4, 401)
    fig, ax = plt.subplots(figsize=(7, 2.2), dpi=130)
    ax.plot(t, [FIG7_F1(x) for x in t], color="#2f9e57", lw=2, ls=":", label="F1 (cable 1, left)")
    ax.plot(t, [FIG7_F2(x) for x in t], color="#2b6cb0", lw=2, label="F2 (cable 2, right)")
    ax.axvspan(0, 1, color="#2f9e57", alpha=0.06); ax.axvspan(1, 4, color="#2b6cb0", alpha=0.05)
    ax.text(0.05, 17, "single tension (curling)", fontsize=8); ax.text(1.1, 17, "antagonistic tension (uncurling)", fontsize=8)
    ax.set_xlabel("time (s)"); ax.set_ylabel("motor force (N)"); ax.set_ylim(0, 20); ax.legend(frameon=False, fontsize=8, loc="center right"); style(ax)
    fig.tight_layout(); fig.savefig(MEDIA / "wf_programme.png")




def geometry():
    """Joint i, links i-1 and i, one cable: d, alpha, q, the span AB, moment arm r, wrap angle theta."""
    r = SpiralRobot()
    a, q = r.alpha, np.radians(18)
    d0, d1 = 1.0, 1.0 / 1.07
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), dpi=140, gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    O = np.zeros(2)
    down = np.array([0, -1.0])
    up = np.array([-np.sin(q), np.cos(q)])                       # link i axis, rotated by q toward cable 1
    rot = lambda v, t: np.array([np.cos(t) * v[0] - np.sin(t) * v[1], np.sin(t) * v[0] + np.cos(t) * v[1]])
    A = d0 * rot(down, -a)                                       # cable-1 contact on link i-1 (left, below)
    B = d1 * rot(up, a)                                          # cable-1 contact on link i (left, above)
    A2, B2 = d0 * rot(down, a), d1 * rot(up, -a)
    ax.plot([0, 0], [0, -1.35], color="#999", lw=2); ax.plot([0, up[0] * 1.3], [0, up[1] * 1.3], color="#999", lw=2)
    ax.plot([A[0], A2[0]], [A[1], A2[1]], color="#999", lw=2); ax.plot([B[0], B2[0]], [B[1], B2[1]], color="#999", lw=2)
    ax.text(0.05, -1.3, "link i-1", fontsize=9, color="#666"); ax.text(up[0] * 1.3 + 0.05, up[1] * 1.3, "link i", fontsize=9, color="#666")
    for P, lab in ((A, "A"), (B, "B")):
        ax.plot([0, P[0]], [0, P[1]], ls="--", color="#555", lw=1)
        ax.plot(*P, "o", color="#2f9e57", ms=9); ax.text(P[0] - 0.13, P[1], lab, fontsize=11, ha="right")
    ax.text(A[0] / 2 - 0.12, A[1] / 2, "$d_{i-1}$", fontsize=11); ax.text(B[0] / 2 - 0.1, B[1] / 2 + 0.05, "$d_i$", fontsize=11)
    # cable: incoming parallel-ish below A, span AB, outgoing above B
    ax.annotate("", xy=A, xytext=A + np.array([0.06, -0.9]), arrowprops=dict(arrowstyle="-", color="#2f9e57", lw=3))
    ax.plot([A[0], B[0]], [A[1], B[1]], color="#2f9e57", lw=3)
    ax.annotate("", xy=B + rot(up, 0.25) * 0.9, xytext=B, arrowprops=dict(arrowstyle="-", color="#2f9e57", lw=3))
    ax.text(A[0] + 0.1, A[1] - 0.75, "$F_{i-1}$", color="#2f9e57", fontsize=11)
    ax.text((A[0] + B[0]) / 2 - 0.32, (A[1] + B[1]) / 2, "$F_i$", color="#2f9e57", fontsize=12)
    # moment arm: foot of the perpendicular from O to AB
    u = (B - A) / np.linalg.norm(B - A)
    foot = A + u * np.dot(-A, u)
    ax.plot([0, foot[0]], [0, foot[1]], color="#c0392b", lw=1.8); ax.text(foot[0] / 2, foot[1] / 2 + 0.06, "$r_i$", color="#c0392b", fontsize=12)
    ax.plot(0, 0, "o", ms=12, mfc="white", mec="k", mew=2); ax.text(0.08, 0.05, "joint i (O)", fontsize=9)
    # angles
    from matplotlib.patches import Arc
    ax.add_patch(Arc((0, 0), 0.5, 0.5, theta1=270 - np.degrees(a), theta2=270, color="#333")); ax.text(-0.17, -0.38, r"$\alpha$", fontsize=11)
    ax.add_patch(Arc((0, 0), 0.6, 0.6, theta1=90, theta2=90 + np.degrees(q), color="#c0392b")); ax.text(-0.12, 0.36, "$q_i$", fontsize=11, color="#c0392b")
    ax.plot([0, 0], [0, 0.45], ls=":", color="#c0392b")
    ax.text(A[0] - 0.62, A[1] - 0.25, r"wrap $\theta_i$ at A", fontsize=9, color="#2f9e57")
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title("One joint of the lumped model (cable 1 shown)", fontsize=10)
    # right: capstan element
    ax = axs[1]
    t = np.linspace(np.radians(200), np.radians(340), 60)
    ax.add_patch(plt.Circle((0, 0), 1.0, color="#e5e7eb"))
    ax.plot(np.cos(t) * 1.04, np.sin(t) * 1.04, color="#2f9e57", lw=3)
    p0, p1 = np.array([np.cos(t[0]), np.sin(t[0])]) * 1.04, np.array([np.cos(t[-1]), np.sin(t[-1])]) * 1.04
    tan0 = np.array([np.sin(t[0]), -np.cos(t[0])]); tan1 = np.array([-np.sin(t[-1]), np.cos(t[-1])])
    ax.annotate("", xy=p0 + tan0 * 1.0, xytext=p0, arrowprops=dict(arrowstyle="-|>", color="#2f9e57", lw=2.5))
    ax.annotate("", xy=p1 + tan1 * 1.0, xytext=p1, arrowprops=dict(arrowstyle="-|>", color="#2f9e57", lw=2.5))
    ax.text(*(p0 + tan0 * 1.1 + np.array([-0.5, 0])), "$T_{i-1}$ (motor side)", fontsize=10, color="#2f9e57")
    ax.text(*(p1 + tan1 * 1.1 + np.array([0.0, 0])), "$T_i$ (tip side)", fontsize=10, color="#2f9e57")
    ax.text(-0.55, 0.15, r"$\frac{dT}{d\varphi} = \gamma\,\mu\,T$" + "\n" + r"$T_i = T_{i-1}\,e^{\gamma\mu\theta_i}$", fontsize=12)
    ax.text(-0.95, -1.55, r"$\gamma=-1$: cable slides toward the motor" + "\n" + r"$\gamma=+1$: cable slides toward the tip", fontsize=9)
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-1.9, 1.6); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Capstan friction at a contact point", fontsize=10)
    fig.tight_layout(); fig.savefig(MEDIA / "wf_geometry.png")


def single_cable():
    R = json.loads((RES / "single_cable.json").read_text())
    r = SpiralRobot()
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=135)
    ax = axs[0]
    cols = {"T1": "#2f9e57", "T2": "#e08a1e", "T3": "#7b4fb0"}
    for name, sm in R["summary"].items():
        if name == "all_times_mae":
            continue
        th = np.cumsum(sm["theta_paper"])
        Fd = np.array(sm["F_dyn"]) / sm["F0"]
        g = np.array(sm["gamma_paper"]); z = np.array(sm["z_dyn"])
        Fp = np.array(sm["F_paper"]) / sm["F0"]                  # the paper's rule, tensions it keeps
        ax.plot(th, Fp, color=cols[name], lw=2, label=f"{name}: paper's rule (F0 = {sm['F0']} N)")
        ax.plot(th, Fd, "o", color=cols[name], ms=4, mfc="white", label=f"{name}: dynamic model")
    ax.set_yscale("log"); ax.set_xlabel(r"cumulative wrap angle $\sum\theta$ (rad), base $\rightarrow$ tip")
    ax.set_ylabel(r"span tension $F_i / F_0$"); ax.legend(frameon=False, fontsize=7.5); style(ax)
    ax.set_title("Tension along cable 1 (cf. the paper's Fig. 4)", fontsize=10)
    ax = axs[1]
    t = np.array(R["t"]); Qd = np.degrees(np.array(R["q_dyn"])); Qp = np.degrees(np.array(R["q_paper"]))
    for j, c in ((0, "#1f3b73"), (6, "#2b6cb0"), (12, "#5b9bd5"), (18, "#9cc3e6"), (24, "#c8ddf0")):
        ax.plot(t, Qp[:, j], color=c, lw=2.2, label=f"joint {j + 1}")
        ax.plot(t, Qd[:, j], color="k", lw=0.8, ls="--")
    ax.plot([], [], color="k", lw=0.8, ls="--", label="dynamic model (dashed)")
    ax2 = ax.twinx(); ax2.plot(t, [np.interp(x, *np.array(R["prog"]).T) for x in t], color="#c0392b", lw=1); ax2.set_ylabel("motor force F0 (N)", color="#c0392b")
    ax.set_xlabel("time (s)"); ax.set_ylabel("joint angle (deg)"); ax.legend(frameon=False, fontsize=7.5, loc="center right"); style(ax)
    ax.set_title(f"Tension, relax, tension: mean error {R['summary']['all_times_mae']:.2f} deg", fontsize=10)
    fig.tight_layout(); fig.savefig(MEDIA / "wf_single_cable.png")


def rate():
    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=135)
    for kind, mu, c, lab in (("spiral", 0.28, "#2b6cb0", "spiral robot"), ("const", 0.28, "#e08a1e", "constant section")):
        p = RES / f"rate_{kind}_{mu}.json"
        if not p.exists():
            continue
        rows = [x for x in json.loads(p.read_text())["rows"] if x["damping_time"] == 0.02]
        s = np.array([x["scale"] for x in rows]); e = np.array([x["mae"] for x in rows])
        ax.loglog(4 * s, e, "o-", color=c, lw=2, label=lab)
        for x in json.loads(p.read_text())["rows"]:
            if x["damping_time"] != 0.02:
                ax.plot(4 * x["scale"], x["mae"], "s", color=c, mfc="white", ms=7)
    xs = np.array([4, 32]); ax.loglog(xs, 1.07 * 4 / xs, ls=":", color="#777", label="slope -1 (error ~ speed)")
    ax.plot([], [], "s", color="#555", mfc="white", label="5x more damping")
    ax.set_xlabel("programme duration (s)  [paper: 4 s]"); ax.set_ylabel("mean |q_dynamic - q_quasi-static| (deg)")
    ax.set_title("Dynamics converge to the paper's quasi-static model", fontsize=10); ax.legend(frameon=False, fontsize=8); style(ax)
    fig.tight_layout(); fig.savefig(MEDIA / "wf_convergence.png")


def training():
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), dpi=130)
    dtr = json.loads((RES / "training_dt.json").read_text())
    ax = axs[0]
    for i, row in enumerate(dtr):
        ok = row["ok"] and row["vmax"] < 200
        lab = f"{row['tip_err_cm']:.2f} cm" if row["ok"] else "NaN"
        ax.bar(i, row["tip_err_cm"] if row["ok"] else 0, color="#2b6cb0" if ok else "#c0392b")
        ax.text(i, (row["tip_err_cm"] if row["ok"] else 0) + 0.05, lab + ("" if ok else "\nunstable"), ha="center", fontsize=8)
    ax.set_xticks(range(len(dtr))); ax.set_xticklabels([f"{r['dt'] * 1e3:g} ms" for r in dtr])
    ax.set_ylabel("mean tip distance from the 0.1 ms run (cm)"); ax.set_title("Physics time step (Fig. 7 programme, mu 0.28)", fontsize=10); style(ax)
    rnd = json.loads((RES / "training_random.json").read_text())
    ax = axs[1]
    on = np.array([[x["on"]["vmax"], x["off"]["vmax"], x["on"]["mu"], x["on"]["work"], x["on"]["late"]] for x in rnd if not x["on"]["nan"]])
    sc = ax.scatter(on[:, 1], on[:, 0], c=on[:, 2], cmap="viridis", s=45, vmin=0, vmax=0.5)
    lim = [10, 2000]; ax.plot(lim, lim, ls=":", color="#777"); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    plt.colorbar(sc, ax=ax, label="mu (randomised)")
    ax.set_xlabel("peak joint speed, friction off (rad/s)"); ax.set_ylabel("peak joint speed, friction on (rad/s)")
    ax.set_title(f"{len(rnd)} random force episodes: friction work {on[:, 3].max():+.2f} J at most,\n"
                 f"speed after a 2 s hold {on[:, 4].max():.3f} rad/s at most", fontsize=9); style(ax)
    mu = json.loads((RES / "training_mu.json").read_text())
    ax = axs[2]
    m_ = np.array([x["mu"] for x in mu]); tp = np.array([x["tip"] for x in mu]) * 100; vm = np.array([x["vmax"] for x in mu])
    ax.plot(m_, tp[:, 0], "o-", color="#2f9e57", label="final tip x (cm)"); ax.plot(m_, tp[:, 1], "s-", color="#7b4fb0", label="final tip y (cm)")
    ax2 = ax.twinx(); ax2.plot(m_, vm, "^--", color="#c0392b", label="peak speed"); ax2.set_ylabel("peak joint speed (rad/s)", color="#c0392b")
    ax.set_xlabel("friction coefficient mu"); ax.set_ylabel("final tip position (cm)"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Fig. 7 programme across mu: speed falls smoothly,\nthe end pose jumps between snap branches", fontsize=9); style(ax)
    fig.tight_layout(); fig.savefig(MEDIA / "wf_training.png")


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["fig7", "programme", "geometry", "single_cable", "rate", "training"]):
        globals()[name]()
    print("done")
