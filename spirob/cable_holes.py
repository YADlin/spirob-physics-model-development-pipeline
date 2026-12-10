"""Tapered, positionable cable holes, shared by the CAD export and the MJCF sites.

Two bore modes exist (``build.cable_hole_mode``):

``straight`` (default)
    The existing behaviour: one constant-diameter straight bore per cable
    (``build.cable_hole_diameter_mm``), along the line through the first and
    last simulation routing sites. MJCF sites keep ``tendon_inward_shift``.

``tapered``
    The four-knob hole of the original SpiRobs design tool (Zhanchi Wang,
    OpenSpiRobs): a straight hole per cable whose centre sits at
    ``tip_hole_position_pct`` / ``base_hole_position_pct`` of the local
    half-width from the centreline, and whose diameter tapers linearly from
    ``tip_hole_diameter_mm`` to ``base_hole_diameter_mm``. The half-width
    reference is each end link's widest section, as in that tool.
    Clean-room implementation on this repo's geometry; no upstream code.

Either mode may use a teardrop section (``build.teardrop_holes``): the circle
plus a 45-degree apex at sqrt(2)*r, so the hole roof prints without support.
``build.teardrop_up`` names the print-up direction the apex points to:
``thickness`` (+Y, the robot printed lying flat; the upstream default) or
``width`` (+X, the bending plane printed vertically).

MJCF sites (``build.cable_sites``): ``auto`` keeps the inward-shift sites for
straight bores and puts them on the hole centreline for tapered holes.
``hole_spine_wall`` instead puts the cable centre against the centreline-side
wall (hole radius minus cable radius), where a tensioned cable bears.

All lengths here are metres in the canonical CSV frame unless named ``_mm``.
"""
from __future__ import annotations

import math

import numpy as np

HOLE_DEFAULTS = dict(
    cable_hole_mode='straight',
    tip_hole_diameter_mm=1.4,
    base_hole_diameter_mm=3.0,
    tip_hole_position_pct=50.0,
    base_hole_position_pct=90.0,
    teardrop_holes=False,
    teardrop_up='thickness',
    cable_sites='auto',
    cable_diameter_mm=0.44,
)
HOLE_KEYS = tuple(HOLE_DEFAULTS)
_UP = {'thickness': (0.0, 1.0, 0.0), 'width': (1.0, 0.0, 0.0)}


def hole_settings(params):
    """Resolved hole settings; raises ValueError on inconsistent input."""
    build = (params or {}).get('build', {}) or {}
    s = {k: build.get(k) if build.get(k) is not None else v for k, v in HOLE_DEFAULTS.items()}
    s['straight_diameter_mm'] = float(build.get('cable_hole_diameter_mm') or 0.0)
    if s['cable_hole_mode'] not in ('straight', 'tapered'):
        raise ValueError('cable_hole_mode must be straight or tapered')
    if s['teardrop_up'] not in _UP:
        raise ValueError('teardrop_up must be thickness or width')
    if s['cable_sites'] not in ('auto', 'inward_shift', 'hole_axis', 'hole_spine_wall'):
        raise ValueError('cable_sites must be auto, inward_shift, hole_axis or hole_spine_wall')
    for key in ('tip_hole_diameter_mm', 'base_hole_diameter_mm', 'cable_diameter_mm'):
        v = float(s[key])
        if not math.isfinite(v) or v <= 0:
            raise ValueError(f'{key} must be finite and positive')
        s[key] = v
    for key in ('tip_hole_position_pct', 'base_hole_position_pct'):
        v = float(s[key])
        if not math.isfinite(v) or not 0 <= v <= 100:
            raise ValueError(f'{key} must be between 0 and 100 (% of the local half-width)')
        s[key] = v
    tapered = s['cable_hole_mode'] == 'tapered'
    if tapered and s['straight_diameter_mm'] > 0:
        raise ValueError('Tapered holes use tip/base hole diameters; set cable_hole_diameter_mm to 0')
    if s['cable_sites'] == 'auto':
        s['cable_sites'] = 'hole_axis' if tapered else 'inward_shift'
    if s['cable_sites'] in ('hole_axis', 'hole_spine_wall') and not tapered:
        raise ValueError('Hole-based cable sites require cable_hole_mode = tapered')
    if s['cable_sites'] == 'hole_spine_wall' and s['cable_diameter_mm'] >= min(
            s['tip_hole_diameter_mm'], s['base_hole_diameter_mm']):
        raise ValueError('cable_diameter_mm must be smaller than both hole diameters')
    s['teardrop_holes'] = bool(s['teardrop_holes'])
    return s


def _end_planes(geometry):
    return (float(geometry.units[0].local_frame_origin_m[2]),
            float(geometry.units[-1].slit_reference_m[2]))


def _half_width(quad):
    """Widest half-section of one straight link (its base end)."""
    return max(abs(float(quad[2][0])), abs(float(quad[3][0])))


def _cable_direction(path):
    a = np.asarray(path.points[0].attachment_m, float)
    xy = a[:2] / np.linalg.norm(a[:2])
    return np.array([xy[0], xy[1], 0.0])


def tapered_axes(geometry, settings):
    """Per-cable hole centreline from the base plane to the tip plane."""
    z_base, z_tip = _end_planes(geometry)
    quads = geometry.inverted_quads()
    r_base = settings['base_hole_position_pct'] / 100 * _half_width(quads[0])
    r_tip = settings['tip_hole_position_pct'] / 100 * _half_width(quads[-1])
    axes = []
    for path in geometry.tendon_paths:
        u = _cable_direction(path)
        axes.append(dict(cable_index=path.cable_index,
                         base_m=(u * r_base + [0, 0, z_base]).tolist(),
                         tip_m=(u * r_tip + [0, 0, z_tip]).tolist()))
    return axes


def bore_specs(geometry, params, straight_diameter_mm=None):
    """Every bore the fabrication CAD must cut; empty when nothing is drilled.

    ``straight_diameter_mm`` overrides ``build.cable_hole_diameter_mm`` (CLI).
    """
    s = hole_settings(params)
    if straight_diameter_mm is not None:
        s['straight_diameter_mm'] = float(straight_diameter_mm or 0.0)
    up = list(_UP[s['teardrop_up']])
    if s['cable_hole_mode'] == 'tapered':
        if s['straight_diameter_mm'] > 0:
            raise ValueError('Tapered holes use tip/base hole diameters; set cable_hole_diameter_mm to 0')
        return [dict(axis, mode='tapered', base_diameter_mm=s['base_hole_diameter_mm'],
                     tip_diameter_mm=s['tip_hole_diameter_mm'],
                     teardrop=s['teardrop_holes'], teardrop_up=up)
                for axis in tapered_axes(geometry, s)]
    d = s['straight_diameter_mm']
    if d <= 0:
        return []
    from spirob.fabrication_routes import cable_hole_axes
    return [dict(axis, mode='straight', base_diameter_mm=d, tip_diameter_mm=d,
                 teardrop=s['teardrop_holes'], teardrop_up=up)
            for axis in cable_hole_axes(geometry)]


def _point_and_diameter(spec, z):
    a, b = np.asarray(spec['base_m'], float), np.asarray(spec['tip_m'], float)
    t = (z - a[2]) / (b[2] - a[2])
    d = spec['base_diameter_mm'] + (spec['tip_diameter_mm'] - spec['base_diameter_mm']) * t
    return a + (b - a) * t, d / 1000.0


def _teardrop_frame(spec):
    a, b = np.asarray(spec['base_m'], float), np.asarray(spec['tip_m'], float)
    d = (b - a) / np.linalg.norm(b - a)
    up = np.asarray(spec['teardrop_up'], float)
    up = up - np.dot(up, d) * d
    if np.linalg.norm(up) < 1e-6:
        raise ValueError('teardrop_up is parallel to the hole axis')
    up /= np.linalg.norm(up)
    return d, up, np.cross(d, up)


def extent(spec, direction, radius):
    """Furthest reach of the hole section from its centre along ``direction``."""
    if not spec['teardrop']:
        return radius
    _, up, _ = _teardrop_frame(spec)
    return max(radius, math.sqrt(2.0) * radius * float(np.dot(up, direction)))


def hole_site_points(geometry, params):
    """MJCF site positions (CSV frame) per cable and link, or None for inward shift.

    Returns ``{cable: [(s1_xyz, s2_xyz), ...]}`` base->tip. Each site keeps the
    axial position of its surface attachment; only its radial position moves
    onto the hole centreline (or the spine-side wall).
    """
    s = hole_settings(params)
    if s['cable_sites'] == 'inward_shift':
        return None
    specs = {sp['cable_index']: sp for sp in bore_specs(geometry, params)}
    out = {}
    for path in geometry.tendon_paths:
        spec, u = specs[path.cable_index], _cable_direction(path)
        by_link = {}
        for pt in path.points:
            z = float(pt.attachment_m[2])
            centre, d = _point_and_diameter(spec, z)
            r = float(np.dot(centre, u))
            if s['cable_sites'] == 'hole_spine_wall':
                r -= extent(spec, -u, d / 2) - s['cable_diameter_mm'] / 2000.0
            if r <= 0:
                raise ValueError(f'Cable {path.cable_index}: hole site crosses the centreline')
            by_link.setdefault(pt.unit_index_base_to_tip, {})[pt.slot] = (u * r + [0, 0, z]).tolist()
        out[path.cable_index] = [(v['s1'], v['s2']) for _, v in sorted(by_link.items())]
    return out


def hole_clearances(geometry, params, specs, core_half_width_at=None, half_thickness_at=None):
    """Smallest wall left around each hole, sampled at every link end (metres).

    ``wall`` is outer surface minus hole edge along the cable direction;
    ``core`` is hole edge minus the elastic core half-width; ``thickness`` is
    the out-of-plane wall (two cables only). Negative means the hole breaks out.
    """
    result = []
    for spec in specs:
        path = geometry.tendon_paths[spec['cable_index']]
        u = _cable_direction(path)
        worst = dict(cable_index=spec['cable_index'], wall_m=math.inf, core_m=math.inf,
                     thickness_m=math.inf)
        for pt in path.points:
            z = float(pt.attachment_m[2])
            centre, d = _point_and_diameter(spec, z)
            r, rad = float(np.dot(centre, u)), d / 2
            worst['wall_m'] = min(worst['wall_m'], pt.surface_radius_m - r - extent(spec, u, rad))
            if core_half_width_at is not None:
                worst['core_m'] = min(worst['core_m'], r - extent(spec, -u, rad) - core_half_width_at(z))
            if half_thickness_at is not None:
                side = np.cross([0, 0, 1.0], u)
                reach = max(extent(spec, side, rad), extent(spec, -side, rad))
                local = half_thickness_at(z, r + extent(spec, u, rad), pt.surface_radius_m)
                worst['thickness_m'] = min(worst['thickness_m'], local - reach)
        result.append({k: (None if v == math.inf else v) for k, v in worst.items()})
    return result


def cutter_for_bore(spec, z_origin_m=0.0, scale=1.0, clearance_mm=None):
    """CadQuery cutter in millimetres. Straight round bores reuse the legacy cylinder."""
    from spirob.fabrication_routes import cylinder_for_axis
    if spec['mode'] == 'straight' and not spec['teardrop']:
        return cylinder_for_axis(spec, spec['base_diameter_mm'] * scale, z_origin_m, clearance_mm)
    import cadquery as cq
    a = np.asarray(spec['base_m'], float) * 1000
    b = np.asarray(spec['tip_m'], float) * 1000
    a[2] -= z_origin_m * 1000
    b[2] -= z_origin_m * 1000
    length = float(np.linalg.norm(b - a))
    rb, rt = spec['base_diameter_mm'] / 2 * scale, spec['tip_diameter_mm'] / 2 * scale
    ext = max(2 * max(rb, rt), .1) if clearance_mm is None else clearance_mm
    d, up, side = _teardrop_frame(spec) if spec['teardrop'] else ((b - a) / length, None, None)
    # Extend both ends along the same line and taper so the openings stay clean.
    r0 = max(rb - (rt - rb) * ext / length, 1e-3)
    r1 = max(rt + (rt - rb) * ext / length, 1e-3)
    p0, p1 = a - d * ext, b + d * ext
    if not spec['teardrop']:
        return cq.Solid.makeCone(r0, r1, float(np.linalg.norm(p1 - p0)), cq.Vector(*p0), cq.Vector(*d))

    def wire(c, r):
        t = r / math.sqrt(2.0)
        pts = [c + side * x + up * y for x, y in [(t, t), (0, -r), (-t, t), (0, math.sqrt(2.0) * r)]]
        v = [cq.Vector(*p) for p in pts]
        return cq.Wire.assembleEdges([cq.Edge.makeThreePointArc(v[0], v[1], v[2]),
                                      cq.Edge.makeLine(v[2], v[3]), cq.Edge.makeLine(v[3], v[0])])
    solid = cq.Solid.makeLoft([wire(p0, r0), wire(p1, r1)], True)
    if not solid.isValid() or solid.Volume() <= 0:
        raise ValueError(f"Cable {spec['cable_index']}: invalid teardrop cutter")
    return solid


def hole_report(geometry, params, specs, clearances=None):
    s = hole_settings(params)
    return dict(
        cable_hole_mode=s['cable_hole_mode'],
        tip_hole_diameter_mm=specs[0]['tip_diameter_mm'] if specs else None,
        base_hole_diameter_mm=specs[0]['base_diameter_mm'] if specs else None,
        tip_hole_position_pct=s['tip_hole_position_pct'] if s['cable_hole_mode'] == 'tapered' else None,
        base_hole_position_pct=s['base_hole_position_pct'] if s['cable_hole_mode'] == 'tapered' else None,
        position_reference='percent of the widest half-section of the tip / base link, from the centreline',
        teardrop_holes=s['teardrop_holes'],
        teardrop_up=s['teardrop_up'] if s['teardrop_holes'] else None,
        cable_sites=s['cable_sites'],
        axes_csv_frame=[{k: sp[k] for k in ('cable_index', 'base_m', 'tip_m')} for sp in specs],
        min_clearance_mm=[{(k[:-2] + '_mm' if k.endswith('_m') else k): (v * 1000 if isinstance(v, float) else v)
                           for k, v in c.items()} for c in (clearances or [])],
    )
