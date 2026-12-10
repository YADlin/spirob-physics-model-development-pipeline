"""Quasi-static reference: the paper's equilibrium (eq. 1) traced along a force programme.

No time, no mass, no MuJoCo: at every load increment the joint angles q solve
    F^1_i(q) r^1_i(q) - F^2_i(q) r^2_i(q) - K_i(q_i) q_i = 0,   i = 1..n
with the tensions from the capstan recursion F_i = F_{i-1} exp(gamma_i mu theta_i(q)).

Two rules for the friction direction gamma:

"paper"  the single-cable rule of Sec. III-B (Fig. 4): a span keeps its previous tension unless that
         tension leaves the capstan bounds of the span before it; then it slides and takes the bound
             F_i = clip(F_i_prev, F_{i-1} e^{-mu theta_i}, F_{i-1} e^{+mu theta_i}),
         gamma_i = -1 / +1 when the lower / upper bound is active, kept otherwise (inherited).
         It is driven by the input force, so it covers single-cable actuation only.
"slip"   gamma from the cable's own slip: the cable is inextensible and knotted at the tip, so the
         cable length D_i beyond contact i changes exactly by the cable that slid through it.
             z_i = clip(z_i_prev + (D_i(q) - D_i(q_prev)) / delta, -1, 1),  gamma_i = z_i.
         This is the quasi-static limit of the dynamic model in spirob/cable_friction.py, solved
         implicitly. It covers antagonistic actuation, where the paper uses a dominance heuristic.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import root

from robot import SpiralRobot, joint_torque, moment_arm, wrap_angles


def span_lengths(r: SpiralRobot, q: np.ndarray, cable: int) -> np.ndarray:
    """|AB_i|: length of the cable span across joint i (denominator of eq. 2)."""
    d = r.d
    c = np.pi - 2 * r.alpha - (q if cable == 1 else -q)
    return np.sqrt(d[1:] ** 2 + d[:-1] ** 2 - 2 * d[1:] * d[:-1] * np.cos(c))


def distal_lengths(r: SpiralRobot, q: np.ndarray, cable: int) -> np.ndarray:
    """D_i: cable length beyond the contact point with wrap theta_i (i.e. spans i..n), i = 1..n."""
    span = span_lengths(r, q, cable)
    return np.cumsum(span[::-1])[::-1]


class QuasiStatic:
    def __init__(self, r: SpiralRobot, mu: float, rule: str = "paper", delta: float = 1e-3):
        self.r, self.mu, self.rule, self.delta = r, mu, rule, delta
        self.q = np.zeros(r.n)
        self.F = [np.zeros(r.n), np.zeros(r.n)]
        self.gamma = [np.zeros(r.n), np.zeros(r.n)]
        self.z = [np.zeros(r.n), np.zeros(r.n)]
        self.D = [distal_lengths(r, self.q, 1), distal_lengths(r, self.q, 2)]
        self.snaps = 0

    # tension distribution of one cable at pose q, given the stored state
    @np.errstate(over="ignore", invalid="ignore")   # relaxation may probe extreme poses; residual checks catch bad ones
    def _tension(self, q, f0, c):
        th = wrap_angles(self.r, q, c + 1)
        if self.mu == 0:
            return np.full(self.r.n, f0), np.zeros(self.r.n), self.z[c]
        if self.rule == "paper":
            F = np.empty(self.r.n)
            g = self.gamma[c].copy()
            prev = f0
            for i in range(self.r.n):
                lo, hi = prev * np.exp(-self.mu * th[i]), prev * np.exp(self.mu * th[i])
                F[i] = min(max(self.F[c][i], lo), hi)
                if F[i] <= lo:
                    g[i] = -1.0
                elif F[i] >= hi:
                    g[i] = 1.0
                prev = F[i]
            return F, g, self.z[c]
        z = np.clip(self.z[c] + (distal_lengths(self.r, q, c + 1) - self.D[c]) / self.delta, -1, 1)
        return f0 * np.exp(np.cumsum(self.mu * th * z)), z, z

    def residual(self, q, f1, f2):
        F1 = self._tension(q, f1, 0)[0]
        F2 = self._tension(q, f2, 1)[0]
        return joint_torque(self.r, q, F1, F2) / self.r.k        # scaled: rad-like units

    def step(self, f1: float, f2: float, q0=None):
        """Move to the equilibrium for motor forces (f1, f2), starting from the current state."""
        q_start = self.q if q0 is None else q0
        sol = root(self.residual, q_start, args=(f1, f2), method="hybr", options={"xtol": 1e-12})
        q = sol.x
        res = np.abs(self.residual(q, f1, f2)).max()
        if res > 1e-6:
            # The equilibrium branch ended (snap-through). Follow the overdamped flow dq/ds = residual(q)
            # (gradient-like relaxation with the friction state frozen at the increment's start) to the
            # next stable equilibrium, then polish with the root finder.
            from scipy.integrate import solve_ivp
            flow = solve_ivp(lambda s_, x: self.residual(x, f1, f2), (0.0, 50.0), q_start, method="BDF",
                             rtol=1e-8, atol=1e-10)
            sol = root(self.residual, flow.y[:, -1], args=(f1, f2), method="hybr", options={"xtol": 1e-12})
            q, res = sol.x, np.abs(self.residual(sol.x, f1, f2)).max()
            self.snaps += 1
        for c, f0 in enumerate((f1, f2)):
            F, g, z = self._tension(q, f0, c)
            self.F[c], self.gamma[c] = F, (g if self.rule == "paper" else np.sign(z))
            self.z[c] = z
            self.D[c] = distal_lengths(self.r, q, c + 1)
        self.q = q
        return q, res

    def trace(self, f1_seq, f2_seq):
        """Follow a force programme; returns q (T, n), max residual, gamma histories."""
        Q, G1, G2, worst = [], [], [], 0.0
        self.F_hist = []
        for f1, f2 in zip(f1_seq, f2_seq):
            q, res = self.step(f1, f2)
            worst = max(worst, res)
            Q.append(q.copy()); G1.append(self.gamma[0].copy()); G2.append(self.gamma[1].copy())
            self.F_hist.append((self.F[0].copy(), self.F[1].copy()))
        return np.array(Q), worst, np.array(G1), np.array(G2)


def forward_kinematics(r: SpiralRobot, q: np.ndarray):
    """Joint positions and tip position in the plane (base end at the origin, axis +y)."""
    s = r.spacing
    ang = np.cumsum(np.r_[0.0, q])                 # orientation of link 0..n
    pts = [np.zeros(2)]
    for i in range(r.n + 1):
        dirn = np.array([-np.sin(ang[i]), np.cos(ang[i])])
        pts.append(pts[-1] + s[i] * dirn)
    return np.array(pts)                           # base end, joints 1..n, tip end
