"""The spiral robot of Wang & Freris (RoboSoft 2024), as their lumped-parameter model, in MuJoCo.

Paper: Z. Wang, N. M. Freris, "Exploiting Frictional Effects to Reproduce Octopus-Like Reaching
Movements with a Cable-driven Spiral Robot", RoboSoft 2024, pp. 537-542.

What the paper gives, and what is estimated here
------------------------------------------------
given    discretised logarithmic spiral, Delta_theta = 30 deg; units shrink by beta = e^{b Delta_theta}
         from base to tip; total length 45 cm; joint stiffness k_1 = 0.2 N m/rad, k_i / k_{i+1} = beta^3
         (eq. 6); joint range [-Delta_theta, Delta_theta] (packed spiral at the limits, Fig. 3d);
         mu = 0.28; two cables, one contact point per link per cable (Fig. 3a, b); motors in torque mode.
estimated n = 25 joints and beta = 1.07 (Fig. 3a: about 25 joints, base unit about 5.6 x the tip unit);
         alpha = 55 deg (unit width / length about 1.7 in Fig. 3a, holes slightly inset);
         mass (TPU, 40 % effective density), joint damping (proportional to stiffness), no gravity
         (planar robot on a table) -- the paper's model is quasi-static and needs none of these.

Geometry (Fig. 3b)
------------------
Joint i sits on the centre line (the elastic layer). Link i touches each cable at one point, at
distance d_i from joint i and from joint i+1, at angle alpha from the link axis, so
    joint spacing  s_i = 2 d_i cos(alpha),   cable offset  h_i = d_i sin(alpha),   d_i = d_0 beta^{-i}.
Cable 1 is on the -x side; pulling it bends the robot toward -x (q > 0, counter-clockwise).
The cable enters the base parallel to the axis (psi_0 = alpha in the paper) and is knotted at the
tip contact point.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import mujoco
import numpy as np


@dataclass
class SpiralRobot:
    n: int = 25                         # joints (links 0..n, link 0 is the fixed base)
    beta: float = 1.07                  # size ratio of adjacent units
    length: float = 0.45                # m, from the base end to the tip end
    alpha: float = np.radians(55.0)     # contact-point angle (Fig. 3b)
    dtheta: float = np.radians(30.0)    # joint range and spiral discretisation
    k1: float = 0.2                     # N m / rad, stiffness of joint 1
    stiffness_ratio: float | None = None  # k_i / k_{i+1}; default beta^3 (eq. 6)
    damping_time: float = 0.02          # s, joint damping c_i = damping_time * k_i
    density: float = 480.0              # kg/m^3, TPU 1200 kg/m^3 at ~40 % effective fill
    depth_ratio: float = 0.6            # out-of-plane depth / unit width
    fmax: float = 30.0                  # N, motor force limit
    limit_timeconst: float = 0.0005     # s, solref of the joint limits (>= 2 x time step)
    limit_impedance: float = 0.9999     # solimp of the joint limits: near-rigid stop (Fig. 3d)
    armature: float = 1e-6              # kg m^2 per joint: inertia floor for the ~3e-9 kg m^2 tip units (see README)
    name: str = "wang_freris_spirob"

    # ---------------------------------------------------------------- derived geometry
    @property
    def k_ratio(self) -> float:
        return self.beta ** 3 if self.stiffness_ratio is None else self.stiffness_ratio

    @property
    def d(self) -> np.ndarray:
        """d_i, i = 0..n (m)."""
        g = self.beta ** -np.arange(self.n + 1)
        d0 = self.length / (2 * np.cos(self.alpha) * g.sum())
        return d0 * g

    @property
    def k(self) -> np.ndarray:
        """Joint stiffness k_i, i = 1..n (N m / rad)."""
        return self.k1 * self.k_ratio ** -np.arange(self.n)

    @property
    def spacing(self) -> np.ndarray:
        return 2 * self.d * np.cos(self.alpha)

    @property
    def offset(self) -> np.ndarray:
        return self.d * np.sin(self.alpha)

    def constant_section(self) -> "SpiralRobot":
        """The beta = 1 robot of Fig. 7a, b: every unit the size and stiffness of the base unit, n = 12
        joints (about the paper's length; 12 x 30 deg = one full circle when packed)."""
        n = 12
        return replace(self, n=n, beta=1.0, stiffness_ratio=1.0, length=2 * np.cos(self.alpha) * self.d[0] * (n + 1),
                       name="constant_section")

    # ---------------------------------------------------------------- MuJoCo model
    def mjcf(self) -> str:
        d, s, h, k = self.d, self.spacing, self.offset, self.k
        rng = np.degrees(self.dtheta)
        imp = self.limit_impedance
        # MuJoCo limits are soft in proportion to the link's effective mass; the tip units weigh ~0.1 g,
        # so a default limit lets 10 N of cable fold them far past the stop. A near-1 impedance makes it rigid.
        lim = f'solreflimit="{self.limit_timeconst} 1" solimplimit="{imp} {imp} 0.001 0.5 2"'
        bodies, close = [], []
        for i in range(self.n + 1):
            w = 2 * h[i] * 1.15                                      # unit width (holes slightly inset)
            depth = self.depth_ratio * w
            mass = self.density * s[i] * w * depth * 0.6              # hexagonal unit ~ 60 % of its box
            geom = (f'<geom type="box" size="{w / 2:.10f} {s[i] / 2 * 0.92:.10f} {depth / 2:.10f}" '
                    f'pos="0 {s[i] / 2:.10f} 0" mass="{mass:.6g}" rgba="0.55 0.62 0.72 1"/>')
            sites = "".join(f'<site name="c{c}_{i}" pos="{x:.10f} {d[i] * np.cos(self.alpha):.10f} 0" size="0.0015"/>'
                            for c, x in ((1, -h[i]), (2, h[i])))
            if i == 0:
                entry = "".join(f'<site name="c{c}_in" pos="{x:.10f} 0 0" size="0.0015"/>' for c, x in ((1, -h[0]), (2, h[0])))
                bodies.append(f'<body name="link0" pos="0 0 0">{geom}{entry}{sites}')
            else:
                bodies.append(f'<body name="link{i}" pos="0 {s[i - 1]:.10f} 0">'
                              f'<joint name="j{i}" type="hinge" axis="0 0 1" stiffness="{k[i - 1]:.6g}" '
                              f'damping="{self.damping_time * k[i - 1]:.6g}" armature="{self.armature:.6g}" range="{-rng} {rng}" limited="true" {lim}/>'
                              f'{geom}{sites}')
            close.append("</body>")
        tendons = ""
        for c in (1, 2):
            path = f'<site site="c{c}_in"/>' + "".join(f'<site site="c{c}_{i}"/>' for i in range(self.n + 1))
            tendons += f'<spatial name="cable_{c - 1}" width="0.001" rgba="{"0.2 0.6 0.2 1" if c == 1 else "0.2 0.4 0.9 1"}">{path}</spatial>'
        motors = "".join(f'<motor name="motor_{c - 1}" tendon="cable_{c - 1}" ctrlrange="{-self.fmax} 0" ctrllimited="true" '
                         f'forcerange="{-self.fmax} 0" forcelimited="true"/>' for c in (1, 2))
        return f"""<mujoco model="{self.name}">
  <compiler angle="degree"/>
  <option timestep="1e-4" gravity="0 0 0" integrator="Euler"><flag contact="disable"/></option>
  <visual><global offwidth="800" offheight="800"/></visual>
  <worldbody>
    <light pos="0 0.2 1" dir="0 0 -1"/>
    {''.join(bodies)}{''.join(close)}
  </worldbody>
  <tendon>{tendons}</tendon>
  <actuator>{motors}</actuator>
</mujoco>"""

    def model(self, timestep: float = 1e-4) -> mujoco.MjModel:
        m = mujoco.MjModel.from_xml_string(self.mjcf())
        m.opt.timestep = timestep
        return m


# ------------------------------------------------------------------------------------------
# The paper's quasi-static model (eqs. 1-5), written from the paper, independent of MuJoCo
# ------------------------------------------------------------------------------------------
def moment_arm(r: SpiralRobot, q: np.ndarray, cable: int) -> np.ndarray:
    """Eq. (2): r_i^j = d_i d_{i-1} sin(c) / |AB|, c = pi - 2 alpha -/+ q_i (cable 1: -, cable 2: +)."""
    d = r.d
    c = np.pi - 2 * r.alpha - (q if cable == 1 else -q)
    ab = np.sqrt(d[1:] ** 2 + d[:-1] ** 2 - 2 * d[1:] * d[:-1] * np.cos(c))
    return d[1:] * d[:-1] * np.sin(c) / ab


def wrap_angles(r: SpiralRobot, q: np.ndarray, cable: int) -> np.ndarray:
    """Eqs. (3)-(4): wrap angle theta_i^j at the contact point on link i-1 (between the spans of
    joints i-1 and i), i = 1..n. Magnitude of phi_i + psi_{i-1} - 2 alpha, with psi_0 = alpha."""
    d = r.d
    sgn = 1.0 if cable == 1 else -1.0
    c = np.pi - 2 * r.alpha - sgn * q
    ab = np.sqrt(d[1:] ** 2 + d[:-1] ** 2 - 2 * d[1:] * d[:-1] * np.cos(c))
    psi = np.arccos(np.clip((d[1:] - d[:-1] * np.cos(c)) / ab, -1, 1))       # angle at B (link i)
    phi = 2 * r.alpha + sgn * q - psi                                          # angle at A (link i-1)
    psi_prev = np.r_[r.alpha, psi[:-1]]
    return np.abs(phi + psi_prev - 2 * r.alpha)


def elastic_torque(r: SpiralRobot, q: np.ndarray, wall: float = 2000.0) -> np.ndarray:
    """K_i(q_i) q_i: linear k_i inside [-dtheta, dtheta], a steep wall outside (Fig. 3d)."""
    over = np.abs(q) - r.dtheta
    return r.k * q + wall * r.k * np.sign(q) * np.clip(over, 0, None)


def tensions(r: SpiralRobot, q, f0, gamma, mu, cable):
    """Capstan recursion F_i = F_{i-1} exp(gamma_i mu theta_i), F_0 = motor force. Returns F_1..F_n."""
    th = wrap_angles(r, q, cable)
    return f0 * np.exp(np.cumsum(gamma * mu * th))


def joint_torque(r: SpiralRobot, q, F1, F2):
    """Eq. (1) residual: F^1 r^1 - F^2 r^2 - K(q) q (cable 1 bends toward +q)."""
    return F1 * moment_arm(r, q, 1) - F2 * moment_arm(r, q, 2) - elastic_torque(r, q)
