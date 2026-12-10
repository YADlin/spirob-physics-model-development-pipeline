"""Cable-to-body friction for site-routed MuJoCo tendons (stick-slip capstan).

Why this exists
---------------
MuJoCo transmits a tendon force to every joint the tendon crosses as if the
cable slid through the holes without friction: the tension is the same along
the whole cable. In a printed SpiRob the cable rubs on the edge of every hole
it passes, so the tension that reaches a distal unit depends on how much the
cable is bent between it and the motor and on the direction the cable last
slid. Wang & Freris (RoboSoft 2024, "Exploiting frictional effects to
reproduce octopus-like reaching movements with a cable-driven spiral robot")
show that this is what lets a two-cable SpiRob bend from the base, reach in
many directions and hold a curl while the other cable moves.

Model
-----
The routed cable is a chain of straight segments between the sites of the
spatial tendon, ordered from the motor (base) to the tip, where the cable is
anchored. Every interior site is a hole where the cable changes direction by an
angle alpha_k. Coulomb friction on a curved contact (the capstan relation)
bounds the tension ratio across it:

    T_{k-1} exp(-mu alpha_k)  <=  T_k  <=  T_{k-1} exp(+mu alpha_k)

Which bound applies depends on the direction the cable slides through the hole,
and for an inextensible cable anchored at the tip that direction is fixed by
geometry: if D_k, the cable length beyond hole k, grows, cable must pass
through hole k toward the tip, and friction makes the tip side the tighter one
(upper bound); if D_k shrinks, the lower bound applies. Each hole keeps a slip
state z_k in [-1, 1] that follows the cable's actual slip, with a short
pre-slip length delta (``slip_length``):

    z_k <- clip(z_k + (D_k - D_k_previous) / delta, -1, 1)
    T_0 = motor tension,   T_k = T_{k-1} exp(mu alpha_k z_k)

|z_k| = 1 is sliding (full capstan ratio); inside, the hole sticks and keeps
its state, so a curl is held when nothing moves. The friction force therefore
always opposes the cable's slip, and friction removes energy from the robot, as
it must. Pulling the body into a curl gives the classic capstan profile
T_k = T_0 e^{-mu sum alpha} (tension falls toward the tip); letting it unwind
reverses it, so the distal tension can stay higher than the motor tension. With
mu = 0 every segment carries T_0 and the model is exactly MuJoCo's ideal tendon.

Note: an earlier version chose the bound from whether the motor tension was
rising or falling. That is right only while the motor drives the motion; when
the body moves for other reasons (inertia, the other cable, a servo spring) it
pushed in the wrong direction about half the time, put energy into the robot
and made it hunt under a constant command. The slip-based rule fixes that.

delta is both physical (micro-slip and cable stretch between holes, a
system-identification parameter) and numerical: inside the pre-slip zone the
friction acts as a stiff spring evaluated explicitly. The 1 mm default was
stable for mu up to 1 and time steps up to 5 ms on the 22.6 cm robot; 0.5 mm
needed dt <= 2 ms and 0.2 mm needed dt <= 1 ms.

The force on the joints is the sum over segments of tension times the
segment's length gradient. A segment between two sites on adjacent bodies
depends only on the joint between those bodies, and that derivative equals the
whole tendon's moment arm ten_J at that joint, so

    qfrc_j = -T_{k(j)} * ten_J[c, dof_j]

where k(j) is the segment spanning joint j. Segments inside one body carry no
moment.

Switch and coefficient
----------------------
Friction is an optional feature that the user turns on and off, and the
coefficient is the user's own number (set it by hand, or from system
identification). Nothing is assumed::

    cf = CableFriction(m, mu=0.35, enabled=True)   # mu: one value, or one per cable
    cf.enabled = False                             # exactly MuJoCo's ideal tendon
    cf.mu = [0.30, 0.42]                           # per-cable coefficients
    cf = CableFriction.from_config(m, {"enabled": True, "mu": 0.35})

While disabled, every call writes the ideal (uniform-tension) force, so the
simulation is identical to a model without this module. Switching on starts
from the uniform tension (no friction state), so there is no jump.

Use
---
MuJoCo (CPU), model with its own actuators on the cables (the generated SpiRob
model has a ``motor`` on each cable; spirob-mjlab uses position servos). Keep
the actuators as they are and step through the module::

    cf = CableFriction(m, mu=0.2)
    for each step:
        d.ctrl[:] = command                      # as before
        cf.step(d)                               # mj_step1, friction correction, mj_step2
    cf.reset()                                   # at every episode reset

The correction is the difference between the frictional and the ideal (uniform)
transmission of the tension each actuator is about to apply, written into
``d.qfrc_applied`` (zero while disabled).

MuJoCo, force-controlled cables with idle motors::

    cf = CableFriction(m, tendons=("cable_0", "cable_1"), mu=0.2)
    for each step:
        d.ctrl[:] = 0                            # motors on the cables stay idle
        cf.apply(d, tension=[T0_cable0, T0_cable1])   # writes d.qfrc_applied
        mujoco.mj_step(m, d)

mjlab / MJWarp (GPU, batched): MJWarp cannot load MuJoCo C plugins, so the
model is written as array code. :func:`slip_state_update`,
:func:`segment_tensions`, :func:`distal_lengths` and
:func:`contact_angles_from_sites` run unchanged on torch tensors of shape
(num_envs, ...); see ``TorchCableFriction`` for the batched wrapper.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["CableRoute", "CableFriction", "slip_state_update", "segment_tensions", "distal_lengths",
           "capstan_profile",
           "contact_angles_from_sites", "TorchCableFriction", "tendon_jacobian"]


# --------------------------------------------------------------------------- math
def _xp(a):
    """numpy, or torch for torch tensors (torch is never imported here)."""
    if type(a).__module__.startswith("torch"):
        import torch
        return torch
    return np


def distal_lengths(p):
    """Cable length beyond each interior site (hole), to the tip anchor.

    p : (..., S, 3) site positions base -> tip
    returns (..., S-2): D_k = sum of the segment lengths after hole k. numpy or torch.
    """
    xp = _xp(p)
    v = p[..., 1:, :] - p[..., :-1, :]
    if xp is np:
        ell = np.linalg.norm(v, axis=-1)[..., 1:]
        return np.flip(np.cumsum(np.flip(ell, -1), -1), -1)
    ell = v.norm(dim=-1)[..., 1:]
    return ell.flip(-1).cumsum(-1).flip(-1)


def slip_state_update(z, dD, slip_length):
    """Advance the slip state of every hole by the cable that passed through it.

    z  : (..., K) slip state in [-1, 1] (-1: sliding toward the motor, +1: toward the tip)
    dD : (..., K) change of the cable length beyond each hole since the last update (m)
    slip_length : pre-slip length (m) over which the friction builds from 0 to full
    """
    xp = _xp(z)
    w = z + dD / slip_length
    if xp is np:
        return np.clip(w, -1.0, 1.0)
    return w.clamp(-1.0, 1.0)


def segment_tensions(t0, alpha, z, mu):
    """Tension of segments 1..K: T_k = T_{k-1} exp(mu alpha_k z_k), T_0 = t0.

    t0 : (...,) motor tension; alpha, z : (..., K); mu scalar or broadcastable.
    """
    xp = _xp(alpha)
    if xp is np:
        return np.asarray(t0)[..., None] * np.exp(np.cumsum(mu * alpha * z, -1))
    return t0[..., None] * xp.exp(xp.cumsum(mu * alpha * z, -1))


def capstan_profile(t0: float, alpha: np.ndarray, mu: float, direction: int = +1) -> np.ndarray:
    """Memoryless sliding profile: direction +1 = cable pulled in (tension
    falls toward the tip), -1 = cable paid out (tension rises toward the tip)."""
    return t0 * np.exp(-direction * mu * np.cumsum(alpha, -1))


def contact_angles_from_sites(p):
    """Direction change at every interior site of a routed cable.

    p : (..., S, 3) site positions in path order (base -> tip)
    returns (..., S-2) angles in rad. numpy or torch.
    """
    xp = _xp(p)
    v = p[..., 1:, :] - p[..., :-1, :]
    if xp is np:
        v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
        c = np.clip((v[..., :-1, :] * v[..., 1:, :]).sum(-1), -1.0, 1.0)
        return np.arccos(c)
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    c = (v[..., :-1, :] * v[..., 1:, :]).sum(-1).clamp(-1.0, 1.0)
    return xp.arccos(c)


# --------------------------------------------------------------------- MuJoCo
@dataclass
class CableRoute:
    tendon_id: int
    site_ids: np.ndarray        # base -> tip
    seg_dof: np.ndarray         # (K,) dof spanned by segment k (k = 1..K), -1 if none
    rest_alpha: np.ndarray      # (K,) contact angle before segment k at q = 0


class CableFriction:
    """Stick-slip capstan friction for the spatial cable tendons of a model."""

    def __init__(self, m, tendons=("cable_0", "cable_1"), mu=0.2,
                 mode: str = "stick_slip", enabled: bool = True, max_tension: float | None = None,
                 slip_length: float = 1e-3):
        import mujoco
        if mode not in ("stick_slip", "pull"):
            raise ValueError(mode)
        self.m, self.mode = m, mode
        self.max_tension = max_tension
        self.slip_length = slip_length
        self.routes: list[CableRoute] = []
        self._n_cables = len(tendons)
        self._enabled = bool(enabled)
        self._mu = np.zeros(self._n_cables)
        self.mu = mu
        depth = _body_depth(m)
        for name in tendons:
            tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, name)
            if tid < 0:
                raise KeyError(name)
            adr, num = m.tendon_adr[tid], m.tendon_num[tid]
            sites = []
            for w in range(adr, adr + num):
                if m.wrap_type[w] != mujoco.mjtWrap.mjWRAP_SITE:
                    raise ValueError(f"{name}: only site-routed tendons are supported")
                sites.append(int(m.wrap_objid[w]))
            bodies = [int(m.site_bodyid[s]) for s in sites]
            if depth[bodies[0]] > depth[bodies[-1]]:      # make it base -> tip
                sites, bodies = sites[::-1], bodies[::-1]
            seg_dof = []
            for a, b in zip(bodies[:-1], bodies[1:]):
                if a == b:
                    seg_dof.append(-1)
                    continue
                child = b if m.body_parentid[b] == a else a
                if m.body_jntnum[child] != 1:
                    raise ValueError(f"{name}: body {child} must have exactly one hinge")
                seg_dof.append(int(m.jnt_dofadr[m.body_jntadr[child]]))
            self.routes.append(CableRoute(tid, np.array(sites), np.array(seg_dof[1:]), np.zeros(0)))
            if seg_dof[0] != -1:
                raise ValueError(f"{name}: the first segment must lie inside the base body")
        d0 = mujoco.MjData(m)
        mujoco.mj_forward(m, d0)
        for r in self.routes:
            r.rest_alpha = self.contact_angles(d0, r)
        self._dofs = np.unique(np.concatenate([r.seg_dof[r.seg_dof >= 0] for r in self.routes]))
        self.reset()

    @classmethod
    def from_config(cls, m, cfg: dict | None = None, **kw) -> "CableFriction":
        """Build from a plain dict, e.g. a section of a JSON or YAML file:
        ``{"enabled": true, "mu": 0.35, "tendons": ["cable_0", "cable_1"]}``.
        Missing keys use the defaults (enabled, mu = 0.2)."""
        cfg = dict(cfg or {})
        unknown = set(cfg) - {"enabled", "mu", "tendons", "mode", "max_tension", "slip_length"}
        if unknown:
            raise KeyError(f"unknown cable friction option(s): {sorted(unknown)}")
        args = {"enabled": cfg.get("enabled", True), "mu": cfg.get("mu", 0.2)}
        if "tendons" in cfg:
            args["tendons"] = tuple(cfg["tendons"])
        if "mode" in cfg:
            args["mode"] = cfg["mode"]
        for key in ("max_tension", "slip_length"):
            if key in cfg:
                args[key] = cfg[key]
        args.update(kw)
        return cls(m, **args)

    # -- switch and coefficient
    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool):
        self._enabled = bool(value)

    @property
    def max_tension(self) -> float | None:
        """Optional cap (N) on the motor tension that is transmitted along the cable.
        Leave ``None`` when the cable actuators already have a realistic force
        limit. With friction on, a stiff servo that is allowed hundreds of newtons
        on this robot makes the tip units snap (see docs/cable_friction.md); the
        cap bounds what reaches the joints without touching the actuator."""
        return self._max_tension

    @max_tension.setter
    def max_tension(self, value):
        if value is not None:
            value = float(value)
            if not np.isfinite(value) or value <= 0:
                raise ValueError("max_tension must be a positive number of newtons, or None")
        self._max_tension = value

    @property
    def slip_length(self) -> float:
        """Pre-slip length delta (m): cable slip over which a hole goes from sticking to
        full sliding friction. A system-identification parameter, and the numerical
        stiffness of the stick phase: keep it >= 1 mm at a 5 ms time step."""
        return self._slip_length

    @slip_length.setter
    def slip_length(self, value):
        value = float(value)
        if not np.isfinite(value) or value <= 0:
            raise ValueError("slip_length must be a positive length in metres")
        self._slip_length = value

    @property
    def mu(self) -> np.ndarray:
        """Friction coefficient of each cable (the value used when enabled)."""
        return self._mu.copy()

    @mu.setter
    def mu(self, value):
        self._mu = _check_mu(value, self._n_cables)

    def set(self, enabled: bool | None = None, mu=None):
        """Change the switch and/or the coefficient in one call."""
        if mu is not None:
            self.mu = mu
        if enabled is not None:
            self.enabled = enabled

    @property
    def mu_effective(self) -> np.ndarray:
        """Coefficient actually applied: ``mu`` when enabled, 0 when disabled."""
        return self._mu if self._enabled else np.zeros(self._n_cables)

    # -- state
    def reset(self):
        """Forget the friction state (call at every episode reset)."""
        self.t_seg = [np.zeros(len(r.seg_dof)) for r in self.routes]
        self.z = [np.zeros(len(r.seg_dof)) for r in self.routes]      # slip state per hole
        self._dist = [None] * len(self.routes)                        # D_k at the last update

    # -- geometry
    @staticmethod
    def contact_angles(d, route: CableRoute) -> np.ndarray:
        return contact_angles_from_sites(d.site_xpos[route.site_ids])   # (K,)

    # -- tension
    def update(self, d, tension) -> list[np.ndarray]:
        """Advance the friction state to the current geometry and return the segment
        tensions of every cable (segments 1..K, base -> tip). Call once per step."""
        out = []
        mus = self.mu_effective
        for i, (r, t0) in enumerate(zip(self.routes, tension)):
            t0 = float(t0)
            t0 = max(t0, 0.0) if np.isfinite(t0) else 0.0      # cables only pull
            if self._max_tension is not None:
                t0 = min(t0, self._max_tension)
            mu = float(mus[i])
            p = d.site_xpos[r.site_ids]
            alpha = contact_angles_from_sites(p)
            dist = distal_lengths(p)
            if mu == 0.0:
                self.z[i][:] = 0.0                             # no friction state while off
                t = np.full(len(alpha), t0)                    # ideal tendon, same tension everywhere
            elif self.mode == "pull":
                t = t0 * np.exp(-mu * np.cumsum(alpha))
            else:
                if self._dist[i] is not None:
                    self.z[i] = slip_state_update(self.z[i], dist - self._dist[i], self._slip_length)
                t = segment_tensions(t0, alpha, self.z[i], mu)
            self._dist[i] = dist
            self.t_seg[i] = t
            out.append(t)
        return out

    def generalized_force(self, d, tension) -> np.ndarray:
        tens = self.update(d, tension)
        nv = self.m.nv
        J = _tendon_jacobian(self.m, d)
        f = np.zeros(nv)
        for r, t in zip(self.routes, tens):
            sel = r.seg_dof >= 0
            dof = r.seg_dof[sel]
            f[dof] += -t[sel] * J[r.tendon_id, dof]
        return f

    def step(self, d):
        """Advance one physics step with the friction included (recommended).

        Equivalent to ``mj_step`` but it stops between the two halves of the
        step (``mj_step1`` / ``mj_step2``), where the cable geometry and the
        actuator forces belong to the *current* state, and adds the friction
        correction there. Set ``d.ctrl`` before calling. Every cable actuator
        is predicted from its own law, so the friction acts on the same tension
        the actuator is about to apply, with no one-step delay. A delayed
        correction on top of a stiff position servo is not stable at the usual
        time steps (see docs/cable_friction.md).
        """
        import mujoco
        mujoco.mj_step1(self.m, d)
        self.apply(d, correction=True, predict=True)
        mujoco.mj_step2(self.m, d)

    def apply(self, d, tension=None, correction: bool = False, predict: bool = False):
        """Call after mj_forward/mj_step so that site positions and ten_J are
        current (after mj_step they lag by one step, which is negligible).

        Write the cable forces into d.qfrc_applied (overwrites the joint
        dofs the cables span, leaves every other dof untouched).

        tension     : motor tension of each cable (N, >= 0). Required unless
                      correction=True.
        correction  : the model has actuators on the tendons that MuJoCo will
                      apply uniformly; read their forces and add only the
                      friction correction.
        predict     : with correction=True, compute the actuator forces of the
                      current state (valid after ``mj_step1`` or ``mj_forward``)
                      instead of reading last step's. Use :meth:`step`.
        """
        dofs = self._dofs
        force_of = _predicted_tendon_force if predict else _tendon_actuator_force
        if correction and not self._enabled:
            d.qfrc_applied[dofs] = 0.0                # ideal tendon: nothing to add
            act_f = force_of(self.m, d)
            self.update(d, [-act_f[r.tendon_id] for r in self.routes])   # track geometry for a later switch-on
            return np.zeros(self.m.nv)
        if correction:
            act_f = force_of(self.m, d)
            tension = [-act_f[r.tendon_id] for r in self.routes]
            f = self.generalized_force(d, tension)
            J = _tendon_jacobian(self.m, d)
            ideal = np.zeros(self.m.nv)
            for r, t0 in zip(self.routes, tension):
                ideal += -max(t0, 0.0) * J[r.tendon_id]
            d.qfrc_applied[dofs] = (f - ideal)[dofs]
        else:
            if tension is None:
                raise ValueError("tension is required when correction=False")
            f = self.generalized_force(d, tension)
            d.qfrc_applied[dofs] = f[dofs]
        return f

    def joint_tension(self, route_index: int) -> np.ndarray:
        """Tension of the segment spanning each joint, base -> tip."""
        r, t = self.routes[route_index], self.t_seg[route_index]
        return t[r.seg_dof >= 0]


def tendon_jacobian(m, d) -> np.ndarray:
    """Tendon moment arms as a dense (ntendon, nv) array, for either storage of ``ten_J``
    (dense in MuJoCo 3.x, compressed rows in MuJoCo 4.x)."""
    J = np.asarray(d.ten_J)
    if J.size == m.ntendon * m.nv:
        return J.reshape(m.ntendon, m.nv)
    out = np.zeros((m.ntendon, m.nv))
    for t in range(m.ntendon):
        a, n = int(m.ten_J_rowadr[t]), int(m.ten_J_rownnz[t])
        out[t, np.asarray(m.ten_J_colind)[a:a + n]] = J[a:a + n]
    return out


_tendon_jacobian = tendon_jacobian


def _check_mu(value, n: int) -> np.ndarray:
    """Friction coefficient(s) as an array of one value per cable; must be finite and >= 0."""
    mu = np.asarray(value, float)
    if mu.ndim == 0:
        mu = np.full(n, float(mu))
    if mu.shape != (n,):
        raise ValueError(f"mu must be one number or {n} numbers (one per cable), got shape {mu.shape}")
    if not np.all(np.isfinite(mu)) or np.any(mu < 0):
        raise ValueError(f"mu must be finite and >= 0, got {mu.tolist()}")
    return mu.copy()


def _body_depth(m) -> np.ndarray:
    depth = np.zeros(m.nbody, int)
    for b in range(1, m.nbody):
        depth[b] = depth[m.body_parentid[b]] + 1
    return depth


def _tendon_actuator_force(m, d) -> np.ndarray:
    import mujoco
    f = np.zeros(m.ntendon)
    for a in range(m.nu):
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON:
            f[m.actuator_trnid[a, 0]] += d.actuator_force[a] * m.actuator_gear[a, 0]
    return f


def _predicted_tendon_force(m, d) -> np.ndarray:
    """Force every tendon actuator is about to apply, from the current state.

    Valid after ``mj_step1`` / ``mj_forward`` (needs ``actuator_length`` and
    ``actuator_velocity``). Reproduces MuJoCo's own law for fixed or affine
    gain and bias, ``ctrllimited`` and ``forcelimited``. Actuators with
    activation dynamics are not supported.
    """
    import mujoco
    f = np.zeros(m.ntendon)
    for a in range(m.nu):
        if m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_TENDON:
            continue
        if m.actuator_dyntype[a] != mujoco.mjtDyn.mjDYN_NONE:
            raise NotImplementedError("cable actuators with activation dynamics are not supported")
        u = d.ctrl[a]
        if m.actuator_ctrllimited[a]:
            u = min(max(u, m.actuator_ctrlrange[a, 0]), m.actuator_ctrlrange[a, 1])
        L, V = d.actuator_length[a], d.actuator_velocity[a]
        g, b = m.actuator_gainprm[a], m.actuator_biasprm[a]
        gain = g[0] + (g[1] * L + g[2] * V if m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_AFFINE else 0.0)
        bias = (b[0] + b[1] * L + b[2] * V) if m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE else 0.0
        force = gain * u + bias
        if m.actuator_forcelimited[a]:
            force = min(max(force, m.actuator_forcerange[a, 0]), m.actuator_forcerange[a, 1])
        f[m.actuator_trnid[a, 0]] += force * m.actuator_gear[a, 0]
    return f


def _cable_actuator_constants(m, tendon_ids) -> dict:
    """Gain, bias and limits of the single actuator on each cable tendon (for the batched model)."""
    import mujoco
    rows = []
    for tid in tendon_ids:
        acts = [a for a in range(m.nu) if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON
                and m.actuator_trnid[a, 0] == tid]
        if len(acts) != 1:
            return {}
        a = acts[0]
        if m.actuator_dyntype[a] != mujoco.mjtDyn.mjDYN_NONE:
            return {}
        affine_g = m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_AFFINE
        affine_b = m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE
        rows.append(dict(idx=a, gear=m.actuator_gear[a, 0], ctrllimited=bool(m.actuator_ctrllimited[a]),
                         ctrlrange=m.actuator_ctrlrange[a].copy(), forcelimited=bool(m.actuator_forcelimited[a]),
                         forcerange=m.actuator_forcerange[a].copy(),
                         gain0=m.actuator_gainprm[a, 0], gain1=m.actuator_gainprm[a, 1] if affine_g else 0.0,
                         gain2=m.actuator_gainprm[a, 2] if affine_g else 0.0,
                         bias0=m.actuator_biasprm[a, 0] if affine_b else 0.0,
                         bias1=m.actuator_biasprm[a, 1] if affine_b else 0.0,
                         bias2=m.actuator_biasprm[a, 2] if affine_b else 0.0))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


# ---------------------------------------------------------------------- mjlab
class TorchCableFriction:
    """Batched version for mjlab / MJWarp (torch tensors, any device).

    Built once from a CPU ``mujoco.MjModel`` of the robot. Per step it needs,
    for every environment, the world positions of the cable sites (MJWarp
    computes ``site_xpos``), the motor tension of each cable and the tendon
    moment arms at the cable joints. It returns the generalised joint forces
    to add to ``qfrc_applied``.

        site_ids()                      -> (C, S) site indices to gather, base -> tip
        __call__(site_xpos, tension, ten_J_joints, ideal_tension=None)
            site_xpos     (n, C, S, 3)
            tension       (n, C)         motor tension (N, >= 0)
            ten_J_joints  (n, C, J)      ten_J at the joints spanned, base -> tip
            ideal_tension (n, C)         if the actuator already applies a uniform
                                         tension, pass it to get the correction only
        returns (n, J) joint forces, base -> tip (joint order = ``joint_dofs``)
    """

    def __init__(self, m, tendons=("cable_0", "cable_1"), mu=0.2, enabled: bool = True,
                 max_tension: float | None = None, slip_length: float = 1e-3):
        cf = CableFriction(m, tendons, mu, enabled=enabled, max_tension=max_tension, slip_length=slip_length)
        self.slip_length = cf.slip_length
        self._n_cables = len(tendons)
        self.enabled = bool(enabled)
        self.max_tension = cf.max_tension
        self.mu = mu
        self._sites = np.stack([r.site_ids for r in cf.routes])
        spans = [r.seg_dof[r.seg_dof >= 0] for r in cf.routes]
        if any(not np.array_equal(spans[0], s) for s in spans):
            raise ValueError("all cables must span the same joints")
        self.joint_dofs = spans[0]
        self._span = np.flatnonzero(cf.routes[0].seg_dof >= 0)
        self.t_seg = None
        self.z = None             # (n, C, K) slip state per hole
        self._dist = None         # (n, C, K) cable length beyond each hole at the last call
        self._act = _cable_actuator_constants(m, [r.tendon_id for r in cf.routes])

    @property
    def mu(self) -> np.ndarray:
        return self._mu.copy()

    @mu.setter
    def mu(self, value):
        """One number or one per cable. Takes effect on the next call."""
        self._mu = _check_mu(value, self._n_cables)

    def site_ids(self) -> np.ndarray:
        return self._sites

    def actuator_tension(self, ctrl, actuator_length, actuator_velocity):
        """Tension (N, >= 0, pull positive) each cable actuator is about to apply.

        Use it as ``tension`` and ``ideal_tension`` when the cables have the model's
        own actuators (motor, or position servo). Call it on the *current* state,
        between the position/velocity half and the actuation half of the step
        (``step1`` / ``step2``), so the friction acts on the tension the actuator
        is about to apply. ctrl, actuator_length, actuator_velocity are the
        usual (n, nu) arrays of all actuators.
        """
        import torch
        a = self._act
        if not a or "idx" not in a:
            raise ValueError("this model has no actuator on the cable tendons; pass the cable tension "
                             "yourself instead of calling actuator_tension()")
        idx = torch.as_tensor(a["idx"], device=ctrl.device)
        u = ctrl.index_select(-1, idx)
        lo = torch.as_tensor(a["ctrlrange"][:, 0], dtype=u.dtype, device=u.device)
        hi = torch.as_tensor(a["ctrlrange"][:, 1], dtype=u.dtype, device=u.device)
        u = torch.where(torch.as_tensor(a["ctrllimited"], device=u.device), torch.minimum(torch.maximum(u, lo), hi), u)
        L = actuator_length.index_select(-1, idx)
        V = actuator_velocity.index_select(-1, idx)
        c = lambda k: torch.as_tensor(a[k], dtype=u.dtype, device=u.device)
        force = (c("gain0") + c("gain1") * L + c("gain2") * V) * u + c("bias0") + c("bias1") * L + c("bias2") * V
        flo, fhi = c("forcerange")[:, 0], c("forcerange")[:, 1]
        force = torch.where(torch.as_tensor(a["forcelimited"], device=u.device),
                            torch.minimum(torch.maximum(force, flo), fhi), force)
        return (-force * c("gear")).clamp_min(0.0)

    def reset(self, env_ids=None):
        """Forget the friction state of the given environments (all if None)."""
        if self.z is None:
            return
        idx = slice(None) if env_ids is None else env_ids
        self.z[idx] = 0.0
        self.t_seg[idx] = 0.0
        self._dist[idx] = float("nan")        # the next call takes the geometry as the new reference

    def __call__(self, site_xpos, tension, ten_J_joints, ideal_tension=None):
        import torch
        alpha = contact_angles_from_sites(site_xpos)                      # (n, C, K)
        dist = distal_lengths(site_xpos)                                   # (n, C, K)
        if self.z is None or self.z.shape != alpha.shape:
            self.z = torch.zeros_like(alpha)
            self.t_seg = torch.zeros_like(alpha)
            self._dist = dist.clone()
        mu = self._mu if self.enabled else np.zeros(self._n_cables)
        mu = torch.as_tensor(mu, dtype=alpha.dtype, device=alpha.device).view(1, -1, 1)
        tension = torch.nan_to_num(tension, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        if self.max_tension is not None:
            tension = tension.clamp_max(self.max_tension)
        dD = torch.nan_to_num(dist - self._dist, nan=0.0)
        z = slip_state_update(self.z, dD, self.slip_length)
        self.z = torch.where(mu > 0, z, torch.zeros_like(z))
        self._dist = dist.clone()
        t = segment_tensions(tension, alpha, self.z, mu)
        self.t_seg = t
        span = torch.as_tensor(self._span, device=t.device)
        f = -(t.index_select(-1, span) * ten_J_joints).sum(1)
        if ideal_tension is not None:
            f = f + (ideal_tension.clamp_min(0.0)[..., None] * ten_J_joints).sum(1)
        return f
