"""Tests for spirob.cable_friction (stick-slip capstan cable friction)."""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from spirob.cable_friction import (CableFriction, capstan_profile, distal_lengths, segment_tensions,
                                   slip_state_update, tendon_jacobian)


def _chain_xml(n_links: int = 5, offset: float = 0.006, length: float = 0.02, actuator: str | None = None,
               fmax: float = 30.0, timestep: float = 5e-4) -> str:
    """Planar chain of hinged links, two holes per link, one cable each side."""
    bodies, close = [], []
    for i in range(n_links):
        pos = "0 0 0" if i == 0 else f"0 0 {length}"
        joint = "" if i == 0 else (
            '<joint name="j%d" type="hinge" axis="0 1 0" stiffness="0.05" damping="0.002" '
            'range="-0.5 0.5" limited="true"/>' % i)
        sites = "".join(
            f'<site name="c{c}_{i}_s{k}" pos="{sgn * offset} 0 {z}"/>'
            for c, sgn in ((0, -1), (1, 1)) for k, z in ((1, 0.004), (2, 0.016)))
        bodies.append(f'<body name="l{i}" pos="{pos}">{joint}'
                      f'<geom type="box" size="0.008 0.004 0.01" pos="0 0 0.01" contype="0" conaffinity="0"/>'
                      f'{sites}')
        close.append("</body>")
    tendons = "".join(
        f'<spatial name="cable_{c}">' + "".join(
            f'<site site="c{c}_{i}_s{k}"/>' for i in range(n_links - 1, -1, -1) for k in (2, 1)) + "</spatial>"
        for c in (0, 1))
    acts = ""
    if actuator == "motor":
        acts = "".join(f'<motor name="m{c}" tendon="cable_{c}" ctrllimited="true" ctrlrange="-{fmax} 0"/>' for c in (0, 1))
    elif actuator == "servo":      # same law as the spirob-mjlab cable servo: kp 2.5 N/mm, kv 20 N s/m
        acts = "".join(f'<position name="m{c}" tendon="cable_{c}" kp="2500" kv="20" ctrllimited="true" '
                       f'ctrlrange="0 1" forcelimited="true" forcerange="-{fmax} 0"/>' for c in (0, 1))
    acts = f"<actuator>{acts}</actuator>" if acts else ""
    return (f'<mujoco><compiler angle="radian"/><option gravity="0 0 0" timestep="{timestep}"/><worldbody>{"".join(bodies)}'
            f'{"".join(close)}</worldbody><tendon>{tendons}</tendon>{acts}</mujoco>')


@pytest.fixture()
def model():
    m = mujoco.MjModel.from_xml_string(_chain_xml())
    return m, mujoco.MjData(m)


def test_route_is_ordered_base_to_tip(model):
    m, _ = model
    cf = CableFriction(m)
    r = cf.routes[0]
    depth = [m.site_bodyid[s] for s in r.site_ids]
    assert depth == sorted(depth)
    assert len(r.seg_dof) == 2 * (m.nbody - 2)
    assert np.all(r.seg_dof[0::2] >= 0) and np.all(r.seg_dof[1::2] < 0)


def test_zero_friction_equals_mujoco_tendon(model):
    m, d = model
    cf = CableFriction(m, mu=0.0)
    d.qpos[:] = np.linspace(0.1, 0.4, m.nq)
    mujoco.mj_forward(m, d)
    f = cf.generalized_force(d, [0.0, 3.0])
    J = tendon_jacobian(m, d)
    np.testing.assert_allclose(f, -3.0 * J[1], atol=1e-12)


def _pull_chain(m, d, cf, t_end, steps=4000, t_start=0.0):
    """Force-controlled pull of cable 1, ramped over the first half, then held."""
    for k in range(steps):
        cf.apply(d, tension=[0.0, t_start + (t_end - t_start) * min(1.0, k / (steps / 2))])
        mujoco.mj_step(m, d)


def test_pull_from_rest_is_capstan(model):
    """Pulling the chain into a curl: every hole the cable slid through by more than the
    pre-slip length is at full friction, and the tension follows the capstan profile."""
    m, d = model
    mujoco.mj_forward(m, d)
    cf = CableFriction(m, mu=0.3)
    r = cf.routes[1]
    d_rest = distal_lengths(d.site_xpos[r.site_ids])
    _pull_chain(m, d, cf, 5.0)
    slid = np.abs(distal_lengths(d.site_xpos[r.site_ids]) - d_rest) > cf.slip_length
    assert slid[:4].all()                                  # the cable really slid at the proximal holes
    np.testing.assert_allclose(cf.z[1][slid], -1.0, atol=0.01)
    alpha = cf.contact_angles(d, r)
    n = np.argmin(slid) if not slid.all() else len(slid)  # the slid holes form a prefix from the base
    np.testing.assert_allclose(cf.t_seg[1][:n], capstan_profile(5.0, alpha[:n], 0.3), rtol=0.01)
    assert np.all(np.diff(cf.t_seg[1]) <= 1e-12)          # falls toward the tip


def test_hold_and_release_memory(model):
    m, d = model
    mujoco.mj_forward(m, d)
    cf = CableFriction(m, mu=0.3)
    _pull_chain(m, d, cf, 5.0)
    pulled, q_pulled = cf.t_seg[1].copy(), d.qpos.copy()
    _pull_chain(m, d, cf, 5.0, steps=2000, t_start=5.0)  # hold the motor: nothing changes
    np.testing.assert_allclose(cf.t_seg[1], pulled, atol=1e-6)
    np.testing.assert_allclose(d.qpos, q_pulled, atol=1e-6)
    _pull_chain(m, d, cf, 2.0, t_start=5.0)              # release to 2 N
    rel = cf.t_seg[1]
    assert rel.max() > 2.05                                # the tension now rises toward the tip
    assert np.all(rel <= pulled + 1e-9)
    alpha = cf.contact_angles(d, cf.routes[1])
    assert np.all(rel <= 2.0 * np.exp(0.3 * np.cumsum(alpha)) + 1e-9)
    # a frictionless chain at 2 N relaxes further than the chain released to 2 N with friction
    m0, d0 = mujoco.MjModel.from_xml_string(_chain_xml()), None
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)
    _pull_chain(m0, d0, CableFriction(m0, mu=0.0), 2.0)
    assert d.qpos.sum() > d0.qpos.sum() + 0.05


def test_tension_ratio_bounds_and_slip_state_property():
    rng = np.random.default_rng(1)
    for _ in range(50):
        K = 12
        alpha = rng.uniform(0, 0.6, K)
        z = slip_state_update(rng.uniform(-1, 1, K), rng.normal(0, 2e-3, K), 1e-3)
        assert np.all(np.abs(z) <= 1.0)
        t0 = rng.uniform(0, 10)
        t = segment_tensions(t0, alpha, z, 0.25)
        prev = np.r_[t0, t[:-1]]
        assert np.all(t >= prev * np.exp(-0.25 * alpha) - 1e-12)
        assert np.all(t <= prev * np.exp(0.25 * alpha) + 1e-12)


def test_friction_opposes_the_cable_slip(model):
    """The friction force at every hole points against the cable's slip there:
    the tension step across hole k has the sign of the change of the cable length beyond it."""
    m, d = model
    mujoco.mj_forward(m, d)
    cf = CableFriction(m, mu=0.4, slip_length=1e-4)
    rng = np.random.default_rng(3)
    r = cf.routes[1]
    cf.update(d, [0.0, 4.0])                               # the first call only records the geometry
    for _ in range(30):
        before = distal_lengths(d.site_xpos[r.site_ids])
        d.qpos[:] = np.clip(d.qpos + rng.normal(0, 0.05, m.nq), -0.5, 0.5)
        mujoco.mj_forward(m, d)
        t = cf.update(d, [0.0, 4.0])[1]
        dD = distal_lengths(d.site_xpos[r.site_ids]) - before
        step = np.diff(np.r_[4.0, t])
        alpha = cf.contact_angles(d, r)
        moved = (np.abs(dD) > 2e-4) & (alpha > 1e-3)      # slid past the pre-slip length, at a bend
        assert np.all(np.sign(step[moved]) == np.sign(dD[moved]))


def test_correction_mode_matches_direct(model):
    m, d = model
    xml = _chain_xml().replace("</mujoco>", '<actuator><motor tendon="cable_1" gear="1"/></actuator></mujoco>')
    m2 = mujoco.MjModel.from_xml_string(xml)
    d2 = mujoco.MjData(m2)
    d2.ctrl[0] = -4.0
    cf2 = CableFriction(m2, mu=0.2)
    cf = CableFriction(m, mu=0.2)
    for q in (0.1, 0.25):                         # bend further between calls so the cable slips
        d2.qpos[:] = q
        mujoco.mj_forward(m2, d2)
        cf2.apply(d2, correction=True)
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        direct = cf.generalized_force(d, [0.0, 4.0])
    total = d2.qfrc_applied + d2.qfrc_actuator
    assert not np.allclose(direct, -4.0 * tendon_jacobian(m, d)[1], atol=1e-6)    # friction acted
    np.testing.assert_allclose(total, direct, atol=1e-10)


def test_friction_bends_base_first(model):
    """With friction the base joint bends more than the tip joint under the
    same small pull; without it the (equally stiff) joints bend equally."""
    m, d = model
    out = {}
    for mu in (0.0, 0.4):
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        cf = CableFriction(m, mu=mu)
        for k in range(4000):
            cf.apply(d, tension=[0.0, 2.0 * min(1.0, k / 2000)])
            mujoco.mj_step(m, d)
        out[mu] = np.abs(d.qpos.copy())
    assert np.ptp(out[0.0]) < 0.05 * out[0.0].mean()
    assert out[0.4][0] > 1.2 * out[0.4][-1]


def test_torch_batch_matches_numpy(model):
    torch = pytest.importorskip("torch")
    from spirob.cable_friction import TorchCableFriction
    m, d = model
    cf = CableFriction(m, mu=0.25)
    tcf = TorchCableFriction(m, mu=0.25)
    sites = tcf.site_ids()
    dofs = tcf.joint_dofs
    forces_np, forces_t = [], []
    for q, t1 in ((0.2, 3.0), (0.35, 3.0), (0.35, 1.0)):     # pull, bend further, release
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        forces_np.append(cf.generalized_force(d, [0.5, t1])[dofs])
        J = tendon_jacobian(m, d)
        tid = [r.tendon_id for r in cf.routes]
        xs = torch.tensor(d.site_xpos[sites][None], dtype=torch.float64).repeat(3, 1, 1, 1)
        ft = tcf(xs, torch.tensor([[0.5, t1]] * 3, dtype=torch.float64),
                 torch.tensor(J[tid][:, dofs][None], dtype=torch.float64).repeat(3, 1, 1))
        forces_t.append(ft[1].numpy())
    np.testing.assert_allclose(np.array(forces_t), np.array(forces_np), rtol=1e-9, atol=1e-12)


# ----------------------------------------------------------------- switch and coefficient
def _servo_model(timestep: float = 5e-4, fmax: float = 30.0, actuator: str = "servo"):
    m = mujoco.MjModel.from_xml_string(_chain_xml(actuator=actuator, fmax=fmax, timestep=timestep))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d, d.ten_length.copy()


def _targets(actuator, L0, k, dt):
    """A rough programme: both cables pulled, released, pulled harder, every 0.3 s."""
    phase = int(k * dt / 0.3) % 4
    pull = (0.0, 0.6, 0.2, 1.0)[phase]
    if actuator == "motor":
        return np.array([-20.0 * pull, -10.0 * pull])
    return L0 - np.array([0.012 * pull, 0.008 * pull])


@pytest.mark.parametrize("actuator", ["motor", "servo"])
def test_disabled_is_exactly_stock_mujoco(actuator):
    """Friction switched off: the simulation is bit-for-bit the one without the module."""
    m, d, L0 = _servo_model(actuator=actuator)
    m2, d2, _ = _servo_model(actuator=actuator)
    cf = CableFriction(m, mu=0.5, enabled=False)
    for k in range(1500):
        d.ctrl[:] = d2.ctrl[:] = _targets(actuator, L0, k, m.opt.timestep)
        cf.step(d)                                  # friction module, disabled
        mujoco.mj_step(m2, d2)                      # stock MuJoCo
    np.testing.assert_array_equal(d.qpos, d2.qpos)
    np.testing.assert_array_equal(d.qvel, d2.qvel)
    assert not np.allclose(d.qpos, 0.0)             # the test really moved the chain


def test_disabled_tension_mode_is_the_ideal_tendon(model):
    m, d = model
    d.qpos[:] = np.linspace(0.1, 0.4, m.nq)
    mujoco.mj_forward(m, d)
    cf = CableFriction(m, mu=0.6, enabled=False)
    f = cf.generalized_force(d, [2.0, 3.0])
    J = tendon_jacobian(m, d)
    np.testing.assert_allclose(f, -2.0 * J[0] - 3.0 * J[1], atol=1e-12)
    cf.enabled = True
    np.testing.assert_allclose(cf.generalized_force(d, [2.0, 3.0]), f, atol=1e-12)    # no jump at switch-on
    d.qpos[:] = np.linspace(0.2, 0.5, m.nq)                                           # the cable slips
    mujoco.mj_forward(m, d)
    moved = cf.generalized_force(d, [2.0, 3.0])
    J = tendon_jacobian(m, d)
    assert not np.allclose(moved, -2.0 * J[0] - 3.0 * J[1], atol=1e-6)


def test_switching_on_midrun_has_no_jump(model):
    m, d = model
    d.qpos[:] = 0.3
    mujoco.mj_forward(m, d)
    cf = CableFriction(m, mu=0.4, enabled=False)
    off = cf.generalized_force(d, [0.0, 4.0])
    cf.enabled = True
    on_first = cf.generalized_force(d, [0.0, 4.0])      # the cable is still at its flat tension: nothing changes
    np.testing.assert_allclose(on_first, off, atol=1e-12)
    d.qpos[:] = 0.45                                     # friction acts once the cable slips
    mujoco.mj_forward(m, d)
    pulled = cf.generalized_force(d, [0.0, 4.0])
    assert not np.allclose(pulled, -4.0 * tendon_jacobian(m, d)[1], atol=1e-6)


def test_coefficient_is_validated_and_per_cable(model):
    m, _ = model
    cf = CableFriction(m, mu=[0.1, 0.4])
    np.testing.assert_array_equal(cf.mu, [0.1, 0.4])
    cf.mu = 0.3
    np.testing.assert_array_equal(cf.mu, [0.3, 0.3])
    cf.mu[0] = 99.0                                      # the returned array is a copy
    np.testing.assert_array_equal(cf.mu, [0.3, 0.3])
    for bad in (-0.1, float("nan"), float("inf"), [0.1, 0.2, 0.3]):
        with pytest.raises(ValueError):
            cf.mu = bad
    cf.set(enabled=False)
    np.testing.assert_array_equal(cf.mu_effective, [0.0, 0.0])
    cf.set(enabled=True, mu=0.25)
    np.testing.assert_array_equal(cf.mu_effective, [0.25, 0.25])


def test_per_cable_coefficient_changes_only_that_cable(model):
    m, d = model
    cf = CableFriction(m, mu=[0.0, 0.5])
    for q in (0.1, 0.4):                                 # both cables slip
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        t = cf.update(d, [5.0, 5.0])
    np.testing.assert_allclose(t[0], 5.0)
    assert t[1][-1] < 5.0


def test_from_config(model):
    m, _ = model
    cf = CableFriction.from_config(m, {"enabled": False, "mu": 0.35, "max_tension": 25.0, "slip_length": 5e-4})
    assert not cf.enabled and cf.max_tension == 25.0 and cf.slip_length == 5e-4
    for bad in (0.0, -1e-3, float("nan")):
        with pytest.raises(ValueError):
            cf.slip_length = bad
    np.testing.assert_array_equal(cf.mu, [0.35, 0.35])
    assert CableFriction.from_config(m).enabled and CableFriction.from_config(m, None).mu[0] == 0.2
    with pytest.raises(KeyError):
        CableFriction.from_config(m, {"coefficient": 0.3})


def test_max_tension_bounds_what_reaches_the_joints(model):
    m, d = model
    d.qpos[:] = 0.3
    mujoco.mj_forward(m, d)
    cf = CableFriction(m, mu=0.2, max_tension=10.0)
    t = cf.update(d, [0.0, 500.0])[1]
    assert t.max() <= 10.0 + 1e-12
    with pytest.raises(ValueError):
        cf.max_tension = 0.0
    cf.max_tension = None
    assert cf.update(d, [0.0, 500.0])[1].max() > 100.0


# ------------------------------------------------------------------ actuator prediction
@pytest.mark.parametrize("actuator", ["motor", "servo"])
def test_predicted_actuator_force_equals_mujocos(actuator):
    from spirob.cable_friction import _predicted_tendon_force
    m, d, L0 = _servo_model(actuator=actuator)
    rng = np.random.default_rng(3)
    for k in range(60):
        d.ctrl[:] = _targets(actuator, L0, k * 200, m.opt.timestep) * rng.uniform(0.5, 3.0)   # includes clipped values
        mujoco.mj_step1(m, d)
        pred = _predicted_tendon_force(m, d)
        mujoco.mj_step2(m, d)
        actual = np.zeros(m.ntendon)
        for a in range(m.nu):
            actual[m.actuator_trnid[a, 0]] += d.actuator_force[a]
        np.testing.assert_allclose(pred, actual, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------- stability
@pytest.mark.parametrize("timestep", [2.5e-4, 1e-3, 2e-3])
@pytest.mark.parametrize("mu", [0.2, 0.8])
def test_friction_does_not_destabilise_a_servo_driven_chain(timestep, mu):
    """Position servos with a realistic force limit (30 N), with friction on: the motion
    stays finite and within a small multiple of the frictionless motion at every step size."""
    peaks = {}
    for coeff in (0.0, mu):
        m, d, L0 = _servo_model(timestep=timestep, actuator="servo")
        cf = CableFriction(m, mu=coeff)
        vmax = 0.0
        for k in range(int(1.5 / timestep)):
            d.ctrl[:] = _targets("servo", L0, k, timestep)
            cf.step(d)
            vmax = max(vmax, float(np.abs(d.qvel).max()))
        assert np.all(np.isfinite(d.qpos)) and d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number == 0
        peaks[coeff] = vmax
    assert peaks[mu] < 5.0 * peaks[0.0] + 5.0, peaks


@pytest.mark.parametrize("timestep", [1e-4, 5e-4])
@pytest.mark.parametrize("mu", [0.05, 0.3, 0.8])
def test_comes_to_rest_under_a_constant_command(timestep, mu):
    """Move, then hold the servo command constant: with friction on the chain must come
    to rest like the frictionless one, and friction must never add energy.
    (The first version of the module failed this: it chose the friction direction from
    the motor tension, put energy in and made the robot hunt under a constant command.)"""
    m, d, L0 = _servo_model(timestep=timestep, actuator="servo")
    cf = CableFriction(m, mu=mu)
    work, late = 0.0, 0.0
    n = int(3.5 / timestep)
    for k in range(n):
        d.ctrl[:] = L0 - np.array([0.014, 0.0]) * min(1.0, k * timestep / 0.3)
        cf.step(d)
        work += float(d.qfrc_applied @ d.qvel) * timestep
        if k > n - int(0.5 / timestep):
            late = max(late, float(np.abs(d.qvel).max()))
    assert late < 1e-3, late                     # at rest during the last 0.5 s
    assert work <= 1e-9, work                    # friction only removes energy


def test_toggling_every_step_block_stays_bounded():
    m, d, L0 = _servo_model(timestep=1e-3, actuator="servo")
    cf = CableFriction(m, mu=0.6)
    vmax = 0.0
    for k in range(2000):
        if k % 100 == 0:
            cf.enabled = not cf.enabled
        d.ctrl[:] = _targets("servo", L0, k, 1e-3)
        cf.step(d)
        vmax = max(vmax, float(np.abs(d.qvel).max()))
    assert np.all(np.isfinite(d.qpos)) and vmax < 200.0


def test_max_tension_rescues_an_unlimited_servo():
    """A servo that may pull with a huge force, friction on: the cap keeps the motion bounded."""
    m, d, L0 = _servo_model(timestep=1e-3, fmax=1000.0, actuator="servo")
    cf = CableFriction(m, mu=0.5, max_tension=30.0)
    vmax = 0.0
    for k in range(1500):
        d.ctrl[:] = L0 - 0.05 * np.array([1.0, 0.7]) * (int(k * 1e-3 / 0.3) % 2)     # 50 mm steps
        cf.step(d)
        vmax = max(vmax, float(np.abs(d.qvel).max()))
    assert np.all(np.isfinite(d.qpos)) and d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number == 0
    assert vmax < 500.0


# ------------------------------------------------------------------------- torch
def test_torch_switch_cap_and_actuator_law(model):
    torch = pytest.importorskip("torch")
    from spirob.cable_friction import TorchCableFriction, _predicted_tendon_force
    m, d, L0 = _servo_model(actuator="servo")
    tcf = TorchCableFriction(m, mu=[0.2, 0.4])
    cf = CableFriction(m, mu=[0.2, 0.4])
    sites, dofs = tcf.site_ids(), tcf.joint_dofs
    tid = [r.tendon_id for r in cf.routes]
    rng = np.random.default_rng(0)
    for k in range(40):                                           # a short trajectory, switching on the way
        d.ctrl[:] = L0 - rng.uniform(0, 0.015, 2)
        mujoco.mj_step1(m, d)
        pred = -_predicted_tendon_force(m, d)[tid]
        ctrl = torch.tensor(d.ctrl[None], dtype=torch.float64)
        act = tcf.actuator_tension(ctrl, torch.tensor(d.actuator_length[None]), torch.tensor(d.actuator_velocity[None]))
        np.testing.assert_allclose(act.numpy()[0], pred, rtol=1e-9, atol=1e-9)
        if k == 20:
            cf.enabled = tcf.enabled = False
        if k == 30:
            cf.enabled = tcf.enabled = True
        f_np = cf.generalized_force(d, pred)[dofs]
        J = tendon_jacobian(m, d)[tid][:, dofs]
        xs = torch.tensor(d.site_xpos[sites][None], dtype=torch.float64)
        f_t = tcf(xs, act, torch.tensor(J[None], dtype=torch.float64))[0].numpy()
        np.testing.assert_allclose(f_t, f_np, rtol=1e-8, atol=1e-10)
        mujoco.mj_step2(m, d)


def test_one_joint_matches_the_quasi_static_capstan():
    """Simplest case: one joint, one cable. Pulling slowly must follow the quasi-static
    pull branch k*theta = T0*exp(-mu*A(theta))*r(theta) (solved without dynamics), and
    releasing must first stick, then follow the release branch (exp(+mu*A))."""
    pytest.importorskip("scipy")
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "studies" / "cable_friction_validation" / "ladder.py"
    spec = importlib.util.spec_from_file_location("friction_ladder", path)
    L = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(L)
    m, d = L.make(1, two_cables=False)
    mujoco.mj_forward(m, d)
    cf = CableFriction(m, tendons=("cable_0",), mu=0.3, slip_length=L.SLIP)
    up = [(t,) for t in np.linspace(0.0, 2.0, 5)]
    q_up = L.simulate(m, d, cf, up)[:, 0]
    ref_up = [L.equilibrium(m, [t[0]], [-1], 0.3)[0] for t in up]
    np.testing.assert_allclose(q_up, ref_up, atol=2e-3)
    q_hold = L.simulate(m, d, cf, [(1.8,)])[0, 0]          # inside the stick band: barely moves
    assert abs(q_hold - q_up[-1]) < 0.05 * abs(q_up[-1])
    q_low = L.simulate(m, d, cf, [(1.4,), (1.0,)])[-1, 0]   # past the band: on the release branch
    np.testing.assert_allclose(q_low, L.equilibrium(m, [1.0], [+1], 0.3)[0], atol=2e-3)
