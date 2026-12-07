"""Figures for the cable friction validation ladder (reads results.json)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MEDIA = HERE.parents[1] / "docs" / "media"
R = json.loads((HERE / "results.json").read_text())
INK, MUTED = "#222", "#777"
C0, C1, C3 = "#4a4a4a", "#2a7ab9", "#d9622b"


def style(ax):
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_l1():
    r = R["L1"]
    up = len(r["T_branch"])
    T = np.array(r["T"]); s0 = -np.array(r["sim_mu0.0"]); s = -np.array(r["sim_mu0.3"])
    tb = np.array(r["T_branch"])
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=140)
    ax.plot(tb, -np.array(r["ref_mu0"]), color=C0, lw=1.4, label="no friction (reference)")
    ax.plot(tb, -np.array(r["ref_pull"]), color=C1, lw=1.4, ls="--", label="pull branch, mu 0.3 (reference)")
    ax.plot(tb, -np.array(r["ref_release"]), color=C3, lw=1.4, ls="--", label="release branch, mu 0.3 (reference)")
    ax.plot(T[:up], s[:up], "o", color=C1, ms=6, label="simulation, pulling")
    ax.plot(T[up - 1:], s[up - 1:], "s", color=C3, ms=6, mfc="white", mew=1.6, label="simulation, releasing")
    ax.plot(T[:up], s0[:up], ".", color=C0, ms=7, label="simulation, no friction")
    ax.annotate("stick: the joint holds\nwhile the tension drops", xy=(2.08, 0.785), xytext=(1.75, 0.22),
                fontsize=8.5, color=MUTED, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.set_xlabel("motor tension T0 (N)"); ax.set_ylabel("joint bend (rad)")
    ax.set_title("L1: one joint, one cable. Pull to 2.5 N, then release", fontsize=10)
    ax.set_ylim(0, 1.2); ax.legend(frameon=False, fontsize=8, loc="upper left"); style(ax)
    fig.tight_layout(); fig.savefig(MEDIA / "friction_L1_hysteresis.png")


def fig_l2_l3():
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.0), dpi=140, sharey=True)
    r = R["L2"]; n = r["n"]; x = np.arange(1, n + 1)
    for k, c, lab in (("mu0.0", C0, "mu 0"), ("mu0.1", "#7aa6cf", "mu 0.1"), ("mu0.3", C1, "mu 0.3")):
        axs[0].plot(x, -np.array(r[k]["ref"]), color=c, lw=1.4, ls="--")
        axs[0].plot(x, -np.array(r[k]["sim"]), "o", color=c, ms=6, label=f"{lab}: simulation (dots), full-slip reference (dashed)")
    axs[0].set_title("L2: 5-link chain, one cable pulled to 3 N", fontsize=10)
    axs[0].set_xlabel("joint (1 = base)"); axs[0].set_ylabel("joint bend (rad)"); axs[0].set_xticks(x)
    axs[0].legend(frameon=False, fontsize=7.5, loc="upper right"); style(axs[0])
    r = R["L3"]
    for tb, c in (("Tb0.0", C0), ("Tb1.5", C1), ("Tb2.5", C3)):
        lab = f"other cable resists with {tb[2:]} N"
        axs[1].plot(x, -np.array(r[tb]["mu0.0"]["sim"]), color=c, lw=1.2, ls=":", marker=".", ms=6)
        axs[1].plot(x, -np.array(r[tb]["mu0.3"]["sim"]), color=c, lw=1.8, marker="o", ms=5, label=lab)
    axs[1].set_title("L3: pulled to 3 N against the other cable. Solid mu 0.3, dotted mu 0", fontsize=10)
    axs[1].set_xlabel("joint (1 = base)"); axs[1].set_xticks(x); axs[1].legend(frameon=False, fontsize=8, loc="upper right", ncol=1); style(axs[1])
    axs[1].set_ylim(-0.03, 1.55)
    fig.tight_layout(); fig.savefig(MEDIA / "friction_L2_L3_chain.png")


def fig_l4():
    r = R["L4"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), dpi=140, sharey=True)
    for ax, ant, title in ((axs[0], "paid_out", "opposite cable paid out (slack)"), (axs[1], "held", "opposite cable held at rest length")):
        for mu, c in ((0.0, C0), (0.1, "#7aa6cf"), (0.3, C1)):
            q = -np.array(r[f"{ant}_mu{mu}"]["q"])
            f = r[f"{ant}_mu{mu}"]["forces"]
            ax.plot(np.arange(1, len(q) + 1), q, color=c, lw=1.8, label=f"mu {mu}: total {q.sum():.1f} rad, cables {abs(f[0]):.0f} / {abs(f[1]):.0f} N")
        ax.set_title(f"L4 SpiRob, cable 0 pulled 6 cm, {title}", fontsize=9.5)
        ax.set_xlabel("joint (1 = base, 20 = tip)"); ax.set_xticks([1, 5, 10, 15, 20]); ax.legend(frameon=False, fontsize=8); style(ax)
    axs[0].set_ylabel("joint bend (rad)")
    fig.tight_layout(); fig.savefig(MEDIA / "friction_L4_spirob.png")


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11, 3.6), dpi=140)
    ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 3.6)
    boxes = [
        (0.1, "1. mj_step1", "positions, tendon\nJacobian ten_J,\nactuator length/velocity"),
        (1.9, "2. motor tension", "T0 from the servo law\n(the force MuJoCo is\nabout to apply)"),
        (3.7, "3. cable geometry", "site positions ->\nbend angle alpha_k,\nlength beyond hole D_k"),
        (5.5, "4. slip state", "z_k += dD_k / delta\nclip to [-1, 1]"),
        (7.3, "5. tensions + torques", "T_k = T0 exp(mu sum alpha z)\ntau_j = -T_seg(j) ten_J[j]"),
        (9.1, "6. correction + mj_step2", "qfrc_applied =\ntau_friction - tau_ideal"),
    ]
    for x, head, body in boxes:
        ax.add_patch(plt.Rectangle((x, 1.0), 1.7, 2.2, fc="#f4f6f9", ec="#9aa7b5", lw=1))
        ax.text(x + 0.85, 2.95, head, ha="center", va="center", fontsize=8.5, color=INK, fontweight="bold")
        ax.text(x + 0.85, 1.95, body, ha="center", va="center", fontsize=7.6, color=INK)
    for x, _, _ in boxes[:-1]:
        ax.annotate("", xy=(x + 1.88, 2.1), xytext=(x + 1.72, 2.1), arrowprops=dict(arrowstyle="-|>", color="#555"))
    notes = [(4.55, "modelling choice:\nsites = holes"), (6.35, "numerical limit:\ndelta vs time step"),
             (8.15, "physics limit: Coulomb\ncapstan, one mu")]
    for x, t in notes:
        ax.text(x, 0.45, t, ha="center", va="center", fontsize=7.6, color=C3)
    ax.set_title("What CableFriction.step(d) does every physics step", fontsize=10)
    fig.tight_layout(); fig.savefig(MEDIA / "friction_pipeline.png")


if __name__ == "__main__":
    fig_l1(); fig_l2_l3(); fig_l4(); fig_pipeline()
    print("figures written")
