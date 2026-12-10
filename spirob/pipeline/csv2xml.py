# MJCF writer with "safe preset" to avoid NaNs during bring-up

import csv, math, os
from typing import List, Dict, Tuple
import numpy as np
import argparse
from dataclasses import dataclass
from typing import Tuple
import json
import xml.etree.ElementTree as ET
from spirob.mesh_assets import mesh_assets as source_mesh_assets
from spirob.collision import rounded_flat_primitives, convex_stl_vertices

# TENDON_INWARD_SHIFT and PHI_DEG are now passed explicitly via MJCFConfig
# (read from params.json in build.py / the caller) so there is no top-level
# file read here that could crash on import.


@dataclass
class MJCFConfig:
    safe: bool = False
    physics_mode: str = "mesh"
    joint_type: str = "ball"
    disable_contacts: bool = False
    hinge_axis_local: Tuple[float, float, float] = (0, 1, 0)
    hinge_range_deg: float = 180.0

    # Defaults
    geom_density: float = 1200.0
    geom_margin: float = 0.001
    geom_rgba: Tuple[float, float, float, float] = (0.20, 0.35, 0.65, 1.0)
    friction: Tuple[float, float, float] = (0.6, 0.01, 0.001)
    site_size: float = 0.001
    joint_damping: float = 0.01
    joint_stiffness: float = 0.2
    beta: float = 1.03   # beta > 1 → decreasing stiffness/damping along chain
    motor_gear: float = 1.0
    ctrl_range: Tuple[float, float] = (-10.0, 0.0)
    tendon_width: float = 0.0006
    tendon_inward_shift: float = 0.0015
    phi_deg: float = 5.7
    integrator: str = "implicit"
    timestep: float = 0.002
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81)
    capsule_radius_scale: float = 0.25
    capsule_radius_min: float = 8e-4
    mesh_scale_attr: str = None
    mesh_layout: str = "individual"
    collision_corner_radius_ratio: float = 0.04
    collision_margin_m: float = None
    flat_section: str = 'rectangular'
    flat_thickness_ratio: float = 0.3
    thickness_profile: str = 'stepped'  # Direct API compatibility; CLI reads matching params.
    arena_memory_mib: int = None

    # Post-generation overrides (populated from params.json "post_gen" block)
    post_gen: dict = None
    # {cable: [(s1_xyz, s2_xyz), ...]} in the CSV frame, base->tip; None keeps inward shift.
    cable_site_override: dict = None

    def __post_init__(self):
        if self.post_gen is None:
            self.post_gen = {}

    # =========================
    # Presets
    # =========================
    @classmethod
    def safe_mode(cls):
        """Stable simulation: small timestep, capsules, high damping."""
        return cls(
            safe=True,
            physics_mode="capsule",
            hinge_range_deg=15.0,
            geom_margin=0.0002,
            joint_damping=0.2,
            joint_stiffness=0.2,
            ctrl_range=(-5.0, 5.0),
            tendon_width=0.0004,
            timestep=0.001,
            integrator="implicit"
        )

    @classmethod
    def fast_mode(cls):
        """Lightweight simulation: larger timestep, low damping."""
        return cls(
            safe=False,
            physics_mode="mesh",
            hinge_range_deg=180.0,
            geom_margin=0.002,          # looser margin
            joint_damping=0.001,        # almost no damping
            joint_stiffness=0.01,       # soft
            ctrl_range=(-10.0, 10.0),   # wide control
            tendon_width=0.0008,
            timestep=0.005,             # big timestep
            integrator="implicit"       # implicit is still robust
        )

    @classmethod
    def high_fidelity_mode(cls):
        """Accurate simulation: fine timestep, RK4 integrator, full mesh physics."""
        return cls(
            safe=False,
            physics_mode="mesh",        # meshes for contact realism
            hinge_range_deg=180.0,
            geom_margin=0.0005,         # tighter margin
            joint_damping=0.02,         # realistic damping
            joint_stiffness=0.1,        # stiffer response
            ctrl_range=(-5.0, 5.0),
            tendon_width=0.0005,
            timestep=0.0005,            # very fine timestep
            integrator="RK4"            # high accuracy
        )

# ============================================================
# HELPERS
# ============================================================
def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v

def _frame_from_segment(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    z = _unit(p1 - p0)
    fallback = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = _unit(np.cross(fallback, z))
    if np.linalg.norm(x) < 1e-12:
        fallback = np.array([0.0, 1.0, 0.0])
        x = _unit(np.cross(fallback, z))
    y = np.cross(z, x)
    return np.column_stack([x, y, z])

def _mat_to_quat_wxyz(R: np.ndarray) -> Tuple[float, float, float, float]:
    m = R; t = m[0,0]+m[1,1]+m[2,2]
    if t > 0:
        s = math.sqrt(t+1.0)*2.0; w=0.25*s
        x=(m[2,1]-m[1,2])/s; y=(m[0,2]-m[2,0])/s; z=(m[1,0]-m[0,1])/s
    else:
        if m[0,0] > m[1,1] and m[0,0] > m[2,2]:
            s = math.sqrt(1.0+m[0,0]-m[1,1]-m[2,2])*2.0
            w=(m[2,1]-m[1,2])/s; x=0.25*s; y=(m[0,1]+m[1,0])/s; z=(m[0,2]+m[2,0])/s
        elif m[1,1] > m[2,2]:
            s = math.sqrt(1.0+m[1,1]-m[0,0]-m[2,2])*2.0
            w=(m[0,2]-m[2,0])/s; x=(m[0,1]+m[1,0])/s; y=0.25*s; z=(m[1,2]+m[2,1])/s
        else:
            s = math.sqrt(1.0+m[2,2]-m[0,0]-m[1,1])*2.0
            w=(m[1,0]-m[0,1])/s; x=(m[0,2]+m[2,0])/s; y=(m[1,2]+m[2,1])/s; z=0.25*s
    q = np.array([w,x,y,z], float); q /= (np.linalg.norm(q)+1e-15); return tuple(q.tolist())

def _world_to_local(Rp: np.ndarray, pp: np.ndarray, pw: np.ndarray) -> np.ndarray:
    return Rp.T @ (pw - pp)

def _relative_pose(Rp: np.ndarray, pp: np.ndarray, Rc: np.ndarray, pc: np.ndarray):
    pos_rel = Rp.T @ (pc - pp); R_rel = Rp.T @ Rc; return pos_rel, _mat_to_quat_wxyz(R_rel)

def _parse_sites_csv(csv_path: str):
    with open(csv_path, "r", newline="") as f:
        reader = csv.reader(f); header = next(reader); rows = list(reader)
    # infer n_cables
    cable_ids = []
    for name in header:
        if name.startswith("c") and "_s1_x" in name:
            try: cable_ids.append(int(name[1:name.index("_")]))
            except: pass
    n_cables = (max(cable_ids)+1) if cable_ids else 1
    def idx(n): return header.index(n)
    elements = []
    for r in rows:
        i = int(float(r[idx("elem")]))
        A0 = np.array([float(r[idx("joint_s1_x")]), float(r[idx("joint_s1_y")]), float(r[idx("joint_s1_z")])])
        A1 = np.array([float(r[idx("joint_s2_x")]), float(r[idx("joint_s2_y")]), float(r[idx("joint_s2_z")])])
        sites = {}
        for c in range(n_cables):
            s1 = np.array([float(r[idx(f"c{c}_s1_x")]), float(r[idx(f"c{c}_s1_y")]), float(r[idx(f"c{c}_s1_z")])])
            s2 = np.array([float(r[idx(f"c{c}_s2_x")]), float(r[idx(f"c{c}_s2_y")]), float(r[idx(f"c{c}_s2_z")])])
            sites[c] = {"s1": s1, "s2": s2}
        elements.append(dict(idx=i, p0=A0, p1=A1, sites=sites))
    elements.sort(key=lambda d: d["idx"]); return elements, n_cables

# ============================================================
# MAIN WRITER FUNCTION
# ============================================================
def write_mjcf_from_sites_csv(
    csv_path: str,
    out_xml_path: str = "spirob_mujoco.xml",
    mesh_dir: str = "meshes",
    digits: int = 3,
    config: MJCFConfig = MJCFConfig(),
    geometry=None,
    plain: bool = False,
) -> str:
    elements, n_cables = _parse_sites_csv(csv_path)
    if not elements: raise ValueError("CSV has no elements.")
    if config.physics_mode not in ('mesh', 'capsule', 'compound', 'convex'):
        raise ValueError('Unknown collision mode: '+config.physics_mode)
    if config.physics_mode == 'convex' and (plain or n_cables < 2):
        raise ValueError('Convex collision requires n_cables >= 2 with a flat or n-lobe section (without --plain)')
    if not math.isfinite(config.timestep) or config.timestep <= 0:
        raise ValueError('timestep must be finite and positive')
    if config.flat_section not in ('rectangular', 'hex'):
        raise ValueError('flat_section must be rectangular or hex')
    if config.thickness_profile not in ('linear', 'constant', 'stepped'):
        raise ValueError('thickness_profile must be linear, constant or stepped')
    if config.flat_section == 'hex' and (plain or n_cables != 2):
        raise ValueError('hex section requires n_cables=2 without plain')
    if config.flat_section == 'hex' and config.physics_mode == 'compound':
        raise ValueError('Hex-section compound colliders are not implemented; use convex collision')
    if config.thickness_profile != 'stepped' and config.physics_mode == 'compound':
        raise ValueError('Compound colliders for linear/constant profiles are not implemented; use legacy stepped thickness or use convex collision for linear/constant profiles')
    margin = config.collision_margin_m
    if margin is None:
        margin = 0.0 if config.physics_mode in ('compound', 'convex') else config.geom_margin
    if not math.isfinite(margin) or margin < 0:
        raise ValueError('collision margin must be nonnegative and finite')
    arena = config.arena_memory_mib
    if arena is None and config.physics_mode == 'compound':
        arena = 128
    if arena is not None and (isinstance(arena, bool) or not isinstance(arena, int) or not 1 <= arena <= 4096):
        raise ValueError('arena memory must be an integer from 1 to 4096 MiB')
    size_xml = f'  <size memory="{arena}M"/>\n' if arena is not None else ''
    if geometry is None and (config.mesh_layout == 'shared' or config.physics_mode == 'compound'):
        raise ValueError('Shared meshes and compound collision require canonical geometry (--params)')
    if config.physics_mode == 'compound' and (plain or n_cables != 2):
        raise ValueError('Compound box/cylinder collision requires the two-cable flat section (without --plain)')
    if geometry is not None:
        # Prevent proxies and asset scales being built for a different CSV.
        from spirob.pipeline.csv2geom_nlobe import build_unit_inputs
        import pandas as pd
        build_unit_inputs(pd.read_csv(csv_path), geometry)

    # Use config values for tendon placement (no more module-level constants)
    TENDON_INWARD_SHIFT = config.tendon_inward_shift
    HALF_PHI = math.radians(config.phi_deg / 2)

    # frames & local site coords
    frames = []
    for e in elements:
        p0, p1 = e["p0"], e["p1"]
        R = _frame_from_segment(p0, p1); q = _mat_to_quat_wxyz(R)
        L = float(np.linalg.norm(p1 - p0))
        if L <= 1e-9: raise ValueError(f"Element {e['idx']} has ~zero length; check joint_s1/s2.")
        # check that the two tendon sites are not identical (zero segment)
        for c, ss in e["sites"].items():
            if np.linalg.norm(ss["s1"] - ss["s2"]) < 1e-9:
                raise ValueError(f"Tendon site s1==s2 for element {e['idx']}, cable {c}.")
        # sites_local = {c: {"s1": _world_to_local(R, p0, ss["s1"]),
        #                    "s2": _world_to_local(R, p0, ss["s2"])}
        #                for c, ss in e["sites"].items()}
        # --- BEGIN: tendon radius corrected placement ---
        sites_local = {}

        for c, ss in e["sites"].items():

            # world → local
            s1_local = _world_to_local(R, p0, ss["s1"]).astype(float)
            s2_local = _world_to_local(R, p0, ss["s2"]).astype(float)

            # r_old = radius of s1 (your chosen rule)
            r1_old = float(np.linalg.norm(s1_local[:2]))

            # safe fallback if s1 is on the axis
            if r1_old < 1e-12:
                unit_r = np.array([1.0, 0.0])
                r1_old = 1e-3
            else:
                unit_r = s1_local[:2] / r1_old

            # axial separation
            dz = float(s2_local[2] - s1_local[2])

            # new radii
            r1_new = max(r1_old - TENDON_INWARD_SHIFT, 1e-6)
            r2_new = max(r1_old - TENDON_INWARD_SHIFT - dz * math.tan(HALF_PHI), 1e-6)

            # apply new positions
            s1_local[:2] = unit_r * r1_new
            s2_local[:2] = unit_r * r2_new

            # store
            sites_local[c] = {"s1": s1_local, "s2": s2_local}
        # --- END: tendon radius corrected placement ---
        # Cable sites written to the MJCF. Hole-based routing replaces only these;
        # capsule colliders keep the inward-shift radii above.
        sites_xml = sites_local
        override = config.cable_site_override
        if override is not None:
            k = len(frames)
            sites_xml = {}
            for c, ss in e["sites"].items():
                s1w, s2w = (np.asarray(v, float) for v in override[c][k])
                if abs(s1w[2] - ss["s1"][2]) > 1e-9 or abs(s2w[2] - ss["s2"][2]) > 1e-9:
                    raise ValueError(f'Hole site for cable {c}, link {k+1} does not match the CSV attachment')
                sites_xml[c] = {"s1": _world_to_local(R, p0, s1w).astype(float),
                                "s2": _world_to_local(R, p0, s2w).astype(float)}
        frames.append(dict(p0=p0, p1=p1, R=R, quat=q, L=L, sites_local=sites_local, sites_xml=sites_xml))
    # relative poses for nesting
    rel = []
    for i in range(len(frames)):
        if i == 0: pos, qt = frames[i]["p0"], frames[i]["quat"]
        else: pos, qt = _relative_pose(frames[i-1]["R"], frames[i-1]["p0"], frames[i]["R"], frames[i]["p0"])
        rel.append((pos, qt))

    # asset meshes
    mesh_assets = []
    hull_cache = {}
    sources = source_mesh_assets(geometry, config.mesh_layout) if geometry is not None else None
    for i in range(len(frames)):
        mesh_name = f"link_{i+1:0{digits}d}"
        mesh_file = os.path.join(mesh_dir, sources[i].filename if sources else f"{mesh_name}.stl")
        if not os.path.exists(mesh_file):
            raise FileNotFoundError(f'Mesh not found: {mesh_file}')
        scale = np.array([float(v) for v in config.mesh_scale_attr.split()]) if config.mesh_scale_attr else np.ones(3)
        if scale.shape != (3,) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError('mesh scale must contain three positive finite values')
        if config.physics_mode == 'compound' and not np.all(scale == 1):
            raise ValueError('Compound collision requires native metre-scale meshes; change geometry parameters to resize')
        scale *= sources[i].scale if sources else 1.0
        if sources and n_cables == 2 and not plain and config.thickness_profile == 'constant':
            # Shared links scale in X/Z only: every source already has the full Y thickness.
            scale[1] /= sources[i].scale
        if config.physics_mode == 'convex':
            source_path = os.path.abspath(mesh_file)
            if source_path not in hull_cache:
                hull_cache[source_path] = convex_stl_vertices(source_path)
            vertices = hull_cache[source_path]
            mesh_assets.append(ET.tostring(ET.Element(
                'mesh', name=f'collision_mesh_{i+1:0{digits}d}',
                vertex=' '.join(format(v, '.17g') for v in vertices.ravel()),
                scale=' '.join(format(v, '.17g') for v in scale)), encoding='unicode'))
        # Resolve the caller's mesh directory, then make paths relative to XML.
        mesh_file = os.path.relpath(os.path.abspath(mesh_file), os.path.dirname(os.path.abspath(out_xml_path)))
        mesh_assets.append(ET.tostring(ET.Element('mesh', name=mesh_name, file=mesh_file,
                                                scale=' '.join(format(v, '.17g') for v in scale)), encoding='unicode'))

    # header & defaults
    # Multi-point surface support avoids forcing a broad face contact through
    # one arbitrary point. This is global in MuJoCo; zero margins use native CCD.
    flags = '<flag nativeccd="enable" multiccd="enable"/>' if config.physics_mode == 'convex' else ''
    header = f'''<mujoco model="SpiRob">
  <compiler angle="radian" inertiafromgeom="true" inertiagrouprange="1 1" autolimits="true"/>
{size_xml}  <option timestep="{config.timestep}" gravity="{config.gravity[0]} {config.gravity[1]} {config.gravity[2]}" integrator="{config.integrator}">{flags}</option>
  <visual>
    <quality shadowsize="4096"/>
    <map znear="0.01" zfar="20"/>
    <scale connect="0"/>
  </visual>

  <!-- ===== DEFAULTS: edit these to tune global behavior ===== -->
  <default>
    <geom density="{config.geom_density}" margin="{margin}"
          rgba="{config.geom_rgba[0]} {config.geom_rgba[1]} {config.geom_rgba[2]} {config.geom_rgba[3]}"
          friction="{config.friction[0]} {config.friction[1]} {config.friction[2]}"/>
    <site size="{config.site_size}"/>
    <joint damping="{config.joint_damping}" stiffness="{config.joint_stiffness}" limited="{str(config.joint_type=='hinge').lower()}"/>
    <default class="cable_motor">
        <motor ctrllimited="true" ctrlrange="{config.ctrl_range[0]} {config.ctrl_range[1]}" gear="{config.motor_gear}"/>
    </default>
  </default>

  <asset>
{os.linesep.join(mesh_assets)}
  </asset>

  <worldbody>
    <light name="light1" diffuse="1 1 1" active="true" pos="0 -0.5 0.01" dir="0 1 0"/>
    <light name="light2" diffuse="1 1 1" active="true" pos="-0.01 -0.5 0.5" dir="0 0 -1"/>
    <light name="light3" diffuse="1 1 1" active="true" pos="0 -0.1 1.5" dir="0 0 -1"/>
    <geom type="plane" size="2 2 0.05" rgba="0.9 0.9 0.9 1"/>
'''
    # ── post_gen overrides (from params.json "post_gen" block) ─────────────
    post = config.post_gen   # dict, may be empty

    # Body placement — override where link_001 sits in the world
    robot_pos  = post.get("robot_pos")   # [x, y, z]  or None → keep computed
    robot_quat = post.get("robot_quat")  # [w, x, y, z] or None → keep computed

    # Optional tip reference site
    tip_site_pos    = post.get("tip_site_pos")     # [x, y, z] in last body frame

    from spirob.joint_gains import resolve_gains
    gains = resolve_gains(post, len(frames), config.joint_stiffness,
                          config.joint_damping, config.beta)
    joint_stiffness, joint_damping = gains['stiffness'], gains['damping']

    # Apply robot placement overrides to the root body
    if robot_pos is not None:
        rel[0] = (np.array(robot_pos, float), rel[0][1])
    if robot_quat is not None:
        rel[0] = (rel[0][0], tuple(float(v) for v in robot_quat))
    body_xml = []
    for i, fr in enumerate(frames):
        name   = f"link_{i+1:0{digits}d}"
        L      = fr["L"]
        pos,qt = rel[i]
        pos_str = f'{pos[0]} {pos[1]} {pos[2]}'
        qt_str  = f'{qt[0]} {qt[1]} {qt[2]} {qt[3]}'

        # joint
        if config.joint_type == "hinge":
            jtag = (
                f'<joint name="j_{i+1:0{digits}d}" type="hinge" '
                f'axis="{config.hinge_axis_local[0]} {config.hinge_axis_local[1]} {config.hinge_axis_local[2]}" '
                f'range="-{math.radians(config.hinge_range_deg)} {math.radians(config.hinge_range_deg)}" '
                f'damping="{joint_damping[i]}" stiffness="{joint_stiffness[i]}" />'
            )
        else:
            jtag = (
                f'<joint name="j_{i+1:0{digits}d}" type="ball" '
                f'damping="{joint_damping[i]}" stiffness="{joint_stiffness[i]}" />'
            )

        # geoms
        geoms = []
        contact = '0' if config.disable_contacts else '1'
        collision_attrs = dict(mass='0', density='0', group='3', contype=contact, conaffinity=contact,
                               rgba='0.95 0.45 0.08 0.45')
        if config.physics_mode == "capsule":
            # physics by capsule; mesh visual-only
            s0 = fr["sites_local"][0]["s1"]; s1 = fr["sites_local"][0]["s2"]
            r0 = float(np.linalg.norm(s0[:2])); r1 = float(np.linalg.norm(s1[:2]))
            cap_r = max(config.capsule_radius_min, config.capsule_radius_scale*max(r0, r1))
            geoms.append(ET.tostring(ET.Element('geom', name=f'collision_{i+1:0{digits}d}_capsule',
                         type='capsule', fromto=f'0 0 0 0 0 {L}', size=str(cap_r), **collision_attrs), encoding='unicode'))
        elif config.physics_mode == 'convex':
            geoms.append(ET.tostring(ET.Element('geom', name=f'collision_{i+1:0{digits}d}_hull',
                type='mesh', mesh=f'collision_mesh_{i+1:0{digits}d}', **collision_attrs), encoding='unicode'))
        elif config.physics_mode == 'compound':
            for j, shape in enumerate(rounded_flat_primitives(geometry, i, config.flat_thickness_ratio,
                                                             config.collision_corner_radius_ratio)):
                geoms.append(ET.tostring(ET.Element('geom', name=f'collision_{i+1:0{digits}d}_{j:02d}',
                                                     **shape, **collision_attrs), encoding='unicode'))
        mesh_contact = contact if config.physics_mode == 'mesh' else '0'
        geoms.append(f'<geom name="gmesh_{i+1:0{digits}d}" type="mesh" mesh="{name}" '
                     f'contype="{mesh_contact}" conaffinity="{mesh_contact}" group="1"/>')

        # sites
        sites = []
        for c in range(len(fr["sites_xml"])):
            s1loc = fr["sites_xml"][c]["s1"]; s2loc = fr["sites_xml"][c]["s2"]
            sites.append(f'<site name="c{c}_{i+1:0{digits}d}_s1" pos="{s1loc[0]} {s1loc[1]} {s1loc[2]}"/>')
            sites.append(f'<site name="c{c}_{i+1:0{digits}d}_s2" pos="{s2loc[0]} {s2loc[1]} {s2loc[2]}"/>')

        block = f'''    <body name="{name}" pos="{pos_str}" quat="{qt_str}">
      {jtag}
      {' '.join(geoms)}
      {' '.join(sites)}
    </body>'''
        body_xml.append(block)

    # Optional tip site attached to the last (tip) body
    tip_site_xml = ""
    if tip_site_pos is not None:
        p = tip_site_pos
        tip_site_xml = (f'      <site name="tip_site" type="sphere" size="0.001" '
                        f'rgba="0 1 0 1" pos="{p[0]} {p[1]} {p[2]}"/>')

    # Inject tip_site into last body block before its closing </body>
    if tip_site_xml:
        body_xml[-1] = body_xml[-1].replace("    </body>",
                                            f"      {tip_site_xml}\n    </body>", 1)

    # nest parent→child
    nested = body_xml[-1]
    for k in range(len(body_xml)-2, -1, -1):
        insert_at = body_xml[k].rfind("    </body>")
        body_xml[k] = body_xml[k][:insert_at] + "\n" + nested + "\n" + body_xml[k][insert_at:]
        nested = body_xml[k]

    # tendons
    tendon_xml = []
    n_cables = len(frames[0]["sites_local"])
    for c in range(n_cables):
        path = []
        path.append(f'      <site site="c{c}_{len(frames):03d}_s2"/>')
        path.append(f'      <site site="c{c}_{len(frames):03d}_s1"/>')
        for i in range(len(frames)-1, 0, -1):
            path.append(f'      <site site="c{c}_{i:03d}_s2"/>')
            path.append(f'      <site site="c{c}_{i:03d}_s1"/>')
        tendon_xml.append(f'''    <spatial name="cable_{c}" width="{config.tendon_width}">
{os.linesep.join(path)}
    </spatial>''')

    # actuators
    actuator_xml = []
    for c in range(n_cables):
        actuator_xml.append(f'    <motor class="cable_motor" name="motor_c{c}" tendon="cable_{c}"/>')

    # assemble
    xml = header + nested + "\n  </worldbody>\n  <tendon>\n" + \
          (os.linesep.join(tendon_xml)) + "\n  </tendon>\n  <actuator>\n" + \
          (os.linesep.join(actuator_xml)) + "\n  </actuator>\n</mujoco>\n"

    os.makedirs(os.path.dirname(out_xml_path) or ".", exist_ok=True)
    with open(out_xml_path, "w") as f: f.write(xml)
    freeze_mesh_inertias(out_xml_path)
    return out_xml_path


def freeze_mesh_inertias(xml_path):
    """Bake the mesh-derived body inertias into portable, editable MJCF.

    The initial compiler pass includes only group 1 meshes. Proxies have zero
    mass and belong to group 3. The delivered XML respects explicit inertias,
    so adding or resizing contact geoms cannot change these body properties.
    New task objects can still infer their own inertias from their geoms.
    """
    import mujoco
    model = mujoco.MjModel.from_xml_path(os.path.abspath(xml_path))
    tree = ET.parse(xml_path)
    root = tree.getroot()
    root.find('compiler').set('inertiafromgeom', 'auto')
    root.find('compiler').attrib.pop('inertiagrouprange', None)
    fmt = lambda values: ' '.join(format(float(v), '.17g') for v in values)
    for body in root.findall('.//body'):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body.get('name'))
        inertial = ET.Element('inertial', mass=format(model.body_mass[bid], '.17g'),
                              pos=fmt(model.body_ipos[bid]), quat=fmt(model.body_iquat[bid]),
                              diaginertia=fmt(model.body_inertia[bid]))
        body.insert(0, inertial)
    root.insert(0, ET.Comment(' Body inertias are derived from CAD meshes at generation time. '
                              'Collision geoms have zero mass. Regenerate after changing geometry or density. '))
    ET.indent(tree, space='  ')
    tree.write(xml_path, encoding='unicode')
    mujoco.MjModel.from_xml_path(os.path.abspath(xml_path))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Spirob CSV to MJCF XML")
    parser.add_argument("--in", dest="input", required=True, help="Input CSV file")
    parser.add_argument("--out", dest="output", default="spirob_physics_model.xml", help="Output XML file")
    parser.add_argument("--meshdir", default="meshes", help="Directory containing STL meshes")
    parser.add_argument('--mesh-layout', choices=['shared', 'individual'], default=None, help='shared reuses complete-link STL; individual requires one STL per link')
    parser.add_argument('--collision-mode', choices=['mesh', 'capsule', 'compound', 'convex'],
                        help='convex: one massless hull per flat or n-lobe link, native multi-point contacts')
    parser.add_argument('--collision-corner-radius-ratio', type=float, default=0.04,
                        help='Compound corner radius / link half-width (default: 0.04)')
    parser.add_argument('--collision-margin-m', type=float,
                        help='Contact margin in metres; default 0 for compound/convex, otherwise the selected preset')
    parser.add_argument('--arena-memory-mib', type=int,
                        help='Native MuJoCo arena MiB; default 128 for compound, otherwise compiler default')
    parser.add_argument('--plain', action='store_true', help='Use a circular revolved section without flat/n-lobe cuts')
    parser.add_argument('--timestep', type=float, help='Timestep in seconds; overrides preset/params')
    from spirob.sections import section_arguments, resolve_section_params
    section_arguments(parser)
    parser.add_argument("--safe", action="store_true", help="Enable safe preset mode")
    parser.add_argument("--fast", action="store_true", help="Enable fast preset mode")
    parser.add_argument("--high", action="store_true", help="Enable high-fidelity preset mode")
    parser.add_argument("--digits", type=int, default=3, help="Zero-padding for link names")
    parser.add_argument("--tendon-shift", type=float, default=0.0015,
                        help="Tendon inward shift in metres (default: 0.0015)")
    parser.add_argument("--phi-deg", type=float, default=5.7,
                        help="Taper angle phi in degrees (default: 5.7)")
    parser.add_argument("--hinge", action="store_true",
                        help="Use hinge joints instead of ball joints (n_cables <= 2)")
    parser.add_argument("--params", default=None,
                        help="Path to params.json (reads post_gen block for overrides)")
    args = parser.parse_args()

    # config selection
    if args.safe:
        config = MJCFConfig.safe_mode()
    elif args.fast:
        config = MJCFConfig.fast_mode()
    elif args.high:
        config = MJCFConfig.high_fidelity_mode()
    else:
        config = MJCFConfig()

    # Apply user-supplied params (override dataclass defaults)
    config.tendon_inward_shift = args.tendon_shift
    config.phi_deg             = args.phi_deg
    config.mesh_layout = args.mesh_layout or ('shared' if os.path.exists(os.path.join(args.meshdir, 'link_template.stl')) else 'individual')
    config.collision_corner_radius_ratio = args.collision_corner_radius_ratio
    config.collision_margin_m = args.collision_margin_m
    config.arena_memory_mib = args.arena_memory_mib
    if args.collision_mode:
        config.physics_mode = args.collision_mode
    if args.hinge:
        config.joint_type = "hinge"

    # Load post_gen block from params.json if --params was supplied
    geometry = None
    if args.params:
        with open(args.params) as f:
            raw = resolve_section_params(json.load(f), hex_section=args.hex_section,
                                         hex_edge_ratio=args.hex_edge_ratio, base_thickness_mm=args.base_thickness_mm, thickness_profile=args.thickness_profile, plain=args.plain)
        config.post_gen = raw.get("post_gen", {})
        config.flat_section = raw.get("flat_section", "rectangular")
        config.thickness_profile = raw.get('thickness_profile', 'linear')
        config.timestep = config.post_gen.get("timestep", config.timestep)
        if raw['n_cables'] == 2 and not args.plain:
            from spirob.sections import resolve_flat_thickness_ratio
            config.flat_thickness_ratio = resolve_flat_thickness_ratio(raw)
        from spirob.geometry import from_params
        geometry = from_params(raw)
        from spirob.cable_holes import hole_site_points
        config.cable_site_override = hole_site_points(geometry, raw)

    if (args.hex_section or args.hex_edge_ratio is not None or args.base_thickness_mm is not None or args.thickness_profile is not None) and not args.params:
        parser.error('Section/thickness overrides require --params and matching regenerated meshes')
    if args.timestep is not None:
        config.timestep = args.timestep

    out_xml = write_mjcf_from_sites_csv(
        csv_path=args.input,
        out_xml_path=args.output,
        mesh_dir=args.meshdir,
        digits=args.digits,
        config=config,
        geometry=geometry,
        plain=args.plain,
    )
    print(f"Wrote {out_xml}")
