"""Tapered, positionable cable holes (OpenSpiRobs four-knob style) and teardrop sections.

Checks the hole definition against the upstream tool's, browser/Python parity,
that defaults leave every output alone, that MJCF sites follow the hole, and
that fabrication CAD exports open, unobstructed tapered/teardrop holes.
"""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from spirob.cable_holes import (HOLE_DEFAULTS, bore_specs, hole_clearances, hole_settings,
                                hole_site_points)
from spirob.geometry import from_params

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = {2: 'params-two-cable.json', 3: 'params-three-cable.json', 4: 'params-four-cable.json'}


def make(n=2, policy=None, **build):
    p = json.loads((ROOT / 'examples' / EXAMPLE[n]).read_text())
    if policy:
        p['terminal_unit_policy'] = policy
    p['build'].update(build)
    return p


def half_width(quad):
    return max(abs(quad[2][0]), abs(quad[3][0]))


def test_defaults_match_upstream_and_leave_outputs_alone():
    assert (HOLE_DEFAULTS['tip_hole_diameter_mm'], HOLE_DEFAULTS['base_hole_diameter_mm'],
            HOLE_DEFAULTS['tip_hole_position_pct'], HOLE_DEFAULTS['base_hole_position_pct']) == (1.4, 3.0, 50.0, 90.0)
    p = make()
    g = from_params(p)
    s = hole_settings(p)
    assert s['cable_hole_mode'] == 'straight' and s['cable_sites'] == 'inward_shift'
    assert bore_specs(g, p) == [] and hole_site_points(g, p) is None


@pytest.mark.parametrize('n', [2, 3, 4])
def test_tapered_axis_is_the_upstream_definition(n):
    p = make(n, cable_hole_mode='tapered', tip_hole_position_pct=40, base_hole_position_pct=70,
             tip_hole_diameter_mm=1.2, base_hole_diameter_mm=2.5)
    g = from_params(p)
    q = g.inverted_quads()
    specs = bore_specs(g, p)
    assert len(specs) == n
    for spec, path in zip(specs, g.tendon_paths):
        base, tip = np.array(spec['base_m']), np.array(spec['tip_m'])
        assert np.hypot(*base[:2]) == pytest.approx(.70 * half_width(q[0]), abs=1e-15)
        assert np.hypot(*tip[:2]) == pytest.approx(.40 * half_width(q[-1]), abs=1e-15)
        assert base[2] == g.units[0].local_frame_origin_m[2] and tip[2] == g.units[-1].slit_reference_m[2]
        # Same azimuth as the cable's surface attachment.
        a = np.array(path.points[0].attachment_m[:2])
        assert a[0]*base[1] - a[1]*base[0] == pytest.approx(0, abs=1e-15) and a @ base[:2] > 0
        assert (spec['tip_diameter_mm'], spec['base_diameter_mm']) == (1.2, 2.5)


def browser(p):
    script = """import fs from 'node:fs';
import {derive} from './site/geometry.mjs';
import {boreSpecs, holeWalls} from './site/holes.mjs';
const p=JSON.parse(fs.readFileSync(0,'utf8')); const g=derive(p);
console.log(JSON.stringify({specs:boreSpecs(g,p), sites:g.units.map(u=>u.cable), walls:holeWalls(g,p)}));"""
    r = subprocess.run(['node', '--input-type=module', '-e', script], cwd=ROOT, input=json.dumps(p),
                       text=True, capture_output=True, check=True)
    return json.loads(r.stdout)


@pytest.mark.parametrize('n', [2, 3, 4])
@pytest.mark.parametrize('policy', ['exact_requested_length', 'whole_units'])
@pytest.mark.parametrize('sites,teardrop,up', [('auto', False, 'thickness'),
                                               ('hole_spine_wall', True, 'thickness'),
                                               ('hole_axis', True, 'width')])
def test_browser_matches_python(n, policy, sites, teardrop, up):
    p = make(n, policy, cable_hole_mode='tapered', cable_sites=sites, teardrop_holes=teardrop,
             teardrop_up=up, base_hole_position_pct=80)
    g = from_params(p)
    js = browser(p)
    for a, b in zip(bore_specs(g, p), js['specs']):
        np.testing.assert_allclose([a['base_m'], a['tip_m']], [b['base'], b['tip']], atol=1e-13)
        assert (a['base_diameter_mm'], a['tip_diameter_mm'], a['teardrop']) == \
               (b['base_diameter_mm'], b['tip_diameter_mm'], b['teardrop'])
    py_sites = hole_site_points(g, p)
    for c, links in py_sites.items():
        for i, pair in enumerate(links):
            np.testing.assert_allclose(pair, js['sites'][i][c], atol=1e-13)
    walls = hole_clearances(g, p, bore_specs(g, p))
    assert min(w['wall_m'] for w in walls) == pytest.approx(js['walls']['wall'], abs=1e-13)


def test_straight_bores_and_sites_unchanged_in_browser():
    """Straight mode keeps the inward-shift sites the existing parity test pins."""
    p = make(cable_hole_diameter_mm=1.6)
    g = from_params(p)
    js = browser(p)
    for c, path in enumerate(g.tendon_paths):
        for i in range(len(g.units)):
            pair = [pt.routed_m for pt in path.points if pt.unit_index_base_to_tip == i]
            np.testing.assert_allclose(pair, js['sites'][i][c], atol=1e-13)
    assert js['walls'] is None


@pytest.mark.parametrize('build,message', [
    (dict(cable_hole_mode='tapered', cable_hole_diameter_mm=1.6), 'set cable_hole_diameter_mm to 0'),
    (dict(cable_sites='hole_axis'), 'require cable_hole_mode = tapered'),
    (dict(cable_hole_mode='tapered', base_hole_position_pct=120), 'between 0 and 100'),
    (dict(cable_hole_mode='tapered', tip_hole_diameter_mm=0), 'finite and positive'),
    (dict(cable_hole_mode='tapered', cable_sites='hole_spine_wall', cable_diameter_mm=1.5), 'smaller than both'),
    (dict(cable_hole_mode='round'), 'straight or tapered'),
])
def test_invalid_settings_are_rejected(build, message):
    with pytest.raises(ValueError, match=message):
        hole_settings(make(**build))


def test_spine_wall_sites_touch_the_centreline_side_wall():
    p = make(cable_hole_mode='tapered', cable_sites='hole_spine_wall', cable_diameter_mm=0.44)
    g = from_params(p)
    spec = bore_specs(g, p)[0]
    base, tip = np.array(spec['base_m']), np.array(spec['tip_m'])
    for s1, s2 in hole_site_points(g, p)[0]:
        for s in (np.array(s1), np.array(s2)):
            t = (s[2] - base[2]) / (tip[2] - base[2])
            axis_r = np.hypot(*(base + (tip - base) * t)[:2])
            d = (spec['base_diameter_mm'] + (spec['tip_diameter_mm'] - spec['base_diameter_mm']) * t) / 1000
            assert np.hypot(*s[:2]) == pytest.approx(axis_r - (d / 2 - 0.22e-3), abs=1e-15)


def test_upstream_defaults_break_out_of_the_default_geometry_and_are_measured():
    g = from_params(make())
    def wall(pct):
        p = make(cable_hole_mode='tapered', base_hole_position_pct=pct)
        return min(c['wall_m'] for c in hole_clearances(g, p, bore_specs(g, p)))
    assert wall(90) == pytest.approx(-0.3229e-3, abs=1e-7)   # 3 mm at 90%: 0.32 mm through link 2
    assert wall(85) > 0.4e-3                                  # one 0.4 mm nozzle line of wall


def build(tmp_path, p, name='model'):
    src = tmp_path / f'{name}.json'
    src.write_text(json.dumps(p))
    out = tmp_path / name
    r = subprocess.run([sys.executable, str(ROOT / 'build.py'), '--params', str(src), '--no-preview',
                        '--output-dir', str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return out, r.stdout


@pytest.mark.parametrize('sites', ['auto', 'hole_spine_wall'])
def test_mjcf_sites_lie_on_the_hole(tmp_path, sites):
    import mujoco
    p = make(cable_hole_mode='tapered', cable_sites=sites)
    out, _ = build(tmp_path, p)
    g = from_params(p)
    expected = hole_site_points(g, p)
    model = mujoco.MjModel.from_xml_path(str(out / 'spirob_physics_model.xml'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    a = data.body('link_001').xpos.copy()
    axis = data.body(f'link_{len(g.units):03d}').xpos - a
    axis /= np.linalg.norm(axis)
    for c, links in expected.items():
        for i, (s1, s2) in enumerate(links):
            for slot, s in (('s1', s1), ('s2', s2)):
                w = data.site(f'c{c}_{i+1:03d}_{slot}').xpos - a
                radius = np.linalg.norm(w - (w @ axis) * axis)
                assert radius == pytest.approx(np.hypot(*s[:2]), abs=1e-12)


def test_tapered_sites_change_only_site_positions(tmp_path):
    import xml.etree.ElementTree as ET
    base, _ = build(tmp_path, make(), 'default')
    holes, _ = build(tmp_path, make(cable_hole_mode='tapered', base_hole_position_pct=80), 'tapered')
    a = ET.parse(base / 'spirob_physics_model.xml').getroot()
    b = ET.parse(holes / 'spirob_physics_model.xml').getroot()
    ea, eb = list(a.iter()), list(b.iter())
    assert [e.tag for e in ea] == [e.tag for e in eb]
    changed = {(x.tag, k) for x, y in zip(ea, eb) for k in set(x.attrib) | set(y.attrib)
               if x.attrib.get(k) != y.attrib.get(k)}
    assert changed == {('site', 'pos')}


# A 60 mm robot (6.4 mm base half-width) needs holes scaled to it; the last
# case keeps the upstream 3 mm / 90% base hole to check the breakout warning.
SMALL = dict(base_hole_diameter_mm=2.0, tip_hole_diameter_mm=1.0, base_hole_position_pct=70,
             tip_hole_position_pct=45)


@pytest.mark.parametrize('example,extra,breaks_out', [
    ('params-two-cable.json', dict(SMALL, teardrop_holes=True), False),
    ('params-two-cable-hex.json', dict(SMALL, teardrop_holes=True, teardrop_up='width'), False),
    ('params-three-cable.json', dict(SMALL), False),
    ('params-two-cable.json', dict(), True)])
def test_fabrication_cad_has_open_tapered_holes(tmp_path, example, extra, breaks_out):
    import cadquery as cq
    import trimesh
    from spirob.cable_holes import cutter_for_bore
    p = json.loads((ROOT / 'examples' / example).read_text())
    p['L'] = .06
    p['build'].update(cad=True, iges=p['n_cables'] == 2, cable_hole_mode='tapered', **extra)
    out, log = build(tmp_path, p)
    report = json.loads((out / 'cad/spirob_cad_report.json').read_text())
    holes = report['cable_holes']
    assert report['solid_count'] == 1 and report['removed_hole_volume_mm3'] > 0
    assert max(report['bore_check']['residual_volumes_mm3']) < 1e-6 and report['stl_bore_check']['passed']
    assert holes['cable_hole_mode'] == 'tapered' and holes['teardrop_holes'] == extra.get('teardrop_holes', False)
    assert all(w['core_mm'] > 0 for w in holes['min_clearance_mm'])
    if breaks_out:
        assert all(w['wall_mm'] < 0 for w in holes['min_clearance_mm'])
        assert len(holes['warnings']) == 2 and log.count('WARNING: Cable') == 2
    else:
        assert all(w['wall_mm'] > 0 for w in holes['min_clearance_mm'])
        assert holes['warnings'] == [] and 'WARNING' not in log
    mesh = trimesh.load(out / 'cad/spirob.stl', force='mesh')
    assert mesh.is_volume and len(mesh.split()) == 1
    step = cq.importers.importStep(str(out / 'cad/spirob.step')).val()
    g = from_params(p)
    for spec in bore_specs(g, p):
        # The full hole, slightly shrunk, holds no material; a slightly larger one does.
        assert step.intersect(cutter_for_bore(spec, g.units[0].local_frame_origin_m[2], scale=.999)).Volume() < 1e-6
        assert step.intersect(cutter_for_bore(spec, g.units[0].local_frame_origin_m[2], scale=1.2)).Volume() > 1e-3
