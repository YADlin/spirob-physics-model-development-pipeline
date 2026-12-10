// Manufacturing bores. Straight bores follow the simulation route; tapered
// holes (OpenSpiRobs four-knob style) also move the simulation sites.
// Mirrors spirob/cable_holes.py; tests/test_tapered_holes.py checks parity.
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const sub=(a,b)=>a.map((v,i)=>v-b[i]);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const unit=(a)=>a.map(v=>v/Math.hypot(...a));
export function boreAxes(g) {
  return g.units[0].cable.map((_,i)=>{
    const a=g.units[0].cable[i][0],b=g.units.at(-1).cable[i][1];
    const at=(z)=>a.map((v,j)=>v+(b[j]-v)*(z-a[2])/(b[2]-a[2]));
    return {base:at(g.origin),tip:at(g.origin+g.length)};
  });
}
export function boreEllipse(axis,radius,face,samples=48) {
  const raw=cross(sub(face[1],face[0]),sub(face[2],face[0]));
  if(Math.hypot(...raw)<1e-20)return [];
  const n=unit(raw),d=unit(sub(axis.tip,axis.base)),nd=dot(n,d);
  // Parallel wall: a plane/cylinder section is not an ellipse.
  if(Math.abs(nd)<1e-8)return [];
  const t=dot(n,sub(face[0],axis.base))/nd;
  const centre=axis.base.map((v,i)=>v+t*d[i]);
  const tangent=d.map((v,i)=>v-nd*n[i]);
  const e1=unit(Math.hypot(...tangent)<1e-8?sub(face[1],face[0]):tangent),e2=cross(n,e1);
  return Array.from({length:samples},(_,j)=>{
    const angle=2*Math.PI*j/samples;
    return centre.map((v,i)=>v+radius*(e1[i]*Math.cos(angle)/Math.abs(nd)+e2[i]*Math.sin(angle)));
  });
}

export const HOLE_DEFAULTS={cable_hole_mode:"straight",tip_hole_diameter_mm:1.4,base_hole_diameter_mm:3,
  tip_hole_position_pct:50,base_hole_position_pct:90,teardrop_holes:false,teardrop_up:"thickness",
  cable_sites:"auto",cable_diameter_mm:0.44};
const UP={thickness:[0,1,0],width:[1,0,0]};
export function holeSettings(p) {
  const b=p.build ?? {}, s={};
  for (const [k,v] of Object.entries(HOLE_DEFAULTS)) s[k]=b[k] ?? v;
  s.straight_diameter_mm=b.cable_hole_diameter_mm ?? 0;
  if (!["straight","tapered"].includes(s.cable_hole_mode)) throw Error("Cable hole type must be straight or tapered.");
  if (!(s.teardrop_up in UP)) throw Error("Teardrop direction must be thickness or width.");
  for (const k of ["tip_hole_diameter_mm","base_hole_diameter_mm","cable_diameter_mm"])
    if (!Number.isFinite(s[k]) || s[k]<=0) throw Error(`${k.replaceAll("_"," ")} must be positive.`);
  for (const k of ["tip_hole_position_pct","base_hole_position_pct"])
    if (!Number.isFinite(s[k]) || s[k]<0 || s[k]>100) throw Error(`${k.replaceAll("_"," ")} must be between 0 and 100 %.`);
  const tapered=s.cable_hole_mode==="tapered";
  if (tapered && s.straight_diameter_mm>0) throw Error("Tapered holes use tip/base diameters; set the straight channel diameter to 0.");
  if (s.cable_sites==="auto") s.cable_sites=tapered?"hole_axis":"inward_shift";
  if (s.cable_sites!=="inward_shift" && !tapered) throw Error("Hole-based cable sites require tapered holes.");
  if (s.cable_sites==="hole_spine_wall" && s.cable_diameter_mm>=Math.min(s.tip_hole_diameter_mm,s.base_hole_diameter_mm))
    throw Error("Cable diameter must be smaller than both hole diameters.");
  return s;
}
const halfWidth=(q)=>Math.max(Math.abs(q[2][0]),Math.abs(q[3][0]));
const cableDir=(g,c)=>{const a=g.units[0].cable[c][0],r=Math.hypot(a[0],a[1]);return [a[0]/r,a[1]/r,0];};
// Tapered axes need only the straight quads: computed before any site override.
export function taperedAxes(g,s) {
  const rb=s.base_hole_position_pct/100*halfWidth(g.quads[0]),
    rt=s.tip_hole_position_pct/100*halfWidth(g.quads.at(-1));
  return g.units[0].cable.map((_,c)=>{const u=cableDir(g,c);
    return {base:[u[0]*rb,u[1]*rb,g.origin],tip:[u[0]*rt,u[1]*rt,g.origin+g.length]};});
}
// Every bore the CAD cuts (metres, CSV frame), with diameters in mm. [] = undrilled.
export function boreSpecs(g,p) {
  const s=holeSettings(p), up=UP[s.teardrop_up];
  if (s.cable_hole_mode==="tapered")
    return taperedAxes(g,s).map(a=>({...a,mode:"tapered",base_diameter_mm:s.base_hole_diameter_mm,
      tip_diameter_mm:s.tip_hole_diameter_mm,teardrop:!!s.teardrop_holes,teardrop_up:up}));
  if (!(s.straight_diameter_mm>0)) return [];
  return boreAxes(g).map(a=>({...a,mode:"straight",base_diameter_mm:s.straight_diameter_mm,
    tip_diameter_mm:s.straight_diameter_mm,teardrop:!!s.teardrop_holes,teardrop_up:up}));
}
export function boreAt(spec,z) {
  const t=(z-spec.base[2])/(spec.tip[2]-spec.base[2]);
  return {centre:spec.base.map((v,i)=>v+(spec.tip[i]-v)*t),
          diameter:(spec.base_diameter_mm+(spec.tip_diameter_mm-spec.base_diameter_mm)*t)/1000};
}
function frame(spec) {
  const d=unit(sub(spec.tip,spec.base)), up0=spec.teardrop_up;
  const up=unit(up0.map((v,i)=>v-dot(up0,d)*d[i]));
  return {d,up,side:cross(d,up)};
}
function reach(spec,dir,r) {
  return spec.teardrop?Math.max(r,Math.SQRT2*r*dot(frame(spec).up,dir)):r;
}
// Replace simulation sites by hole-centreline (or spine-wall) points; z kept.
export function applyHoleSites(g,p) {
  const s=holeSettings(p);
  if (s.cable_sites==="inward_shift") return;
  g.holeSites=s.cable_sites;
  const specs=boreSpecs(g,p);
  const dirs=specs.map((_,c)=>cableDir(g,c));
  for (const u of g.units) u.cable=u.cable.map((pair,c)=>pair.map(pt=>{
    const {centre,diameter}=boreAt(specs[c],pt[2]),dir=dirs[c];
    let r=dot(centre,dir);
    if (s.cable_sites==="hole_spine_wall") r-=reach(specs[c],dir.map(v=>-v),diameter/2)-s.cable_diameter_mm/2000;
    if (!(r>0)) throw Error(`Cable ${c}: hole site crosses the centreline.`);
    return [dir[0]*r,dir[1]*r,pt[2]];
  }));
}
// Hole opening on a planar face (or the z = const section), any mode/section.
export function boreOutline(spec,face,samples=48) {
  if (spec.mode==="straight" && !spec.teardrop) return boreEllipse(spec,spec.base_diameter_mm/2000,face,samples);
  const raw=cross(sub(face[1],face[0]),sub(face[2],face[0]));
  if(Math.hypot(...raw)<1e-20)return [];
  const n=unit(raw),d=unit(sub(spec.tip,spec.base)),nd=dot(n,d);
  if(Math.abs(nd)<1e-8)return [];
  const t=dot(n,sub(face[0],spec.base))/nd;
  const c=spec.base.map((v,i)=>v+t*d[i]);
  const {diameter}=boreAt(spec,c[2]),r=diameter/2;
  const f=spec.teardrop?frame(spec):(()=>{const e=unit(cross(d,Math.abs(d[1])<.9?[0,1,0]:[1,0,0]));return {up:cross(e,d),side:e};})();
  // Teardrop: circle from +45 degrees clockwise to +135 degrees, then the apex.
  const local=spec.teardrop
    ? [...Array.from({length:samples},(_,k)=>{const a=Math.PI/4-k*1.5*Math.PI/(samples-1);return [r*Math.cos(a),r*Math.sin(a)];}),[0,Math.SQRT2*r]]
    : Array.from({length:samples},(_,k)=>{const a=2*Math.PI*k/samples;return [r*Math.cos(a),r*Math.sin(a)];});
  // Project each section point along the axis onto the face plane.
  return local.map(([x,y])=>{
    const q=c.map((v,i)=>v+x*f.side[i]+y*f.up[i]);
    const s=dot(n,sub(face[0],q))/nd;
    return q.map((v,i)=>v+s*d[i]);
  });
}
// Smallest outer wall left around tapered/teardrop holes, sampled at every
// link-end surface corner (Python: spirob.cable_holes.hole_clearances).
export function holeWalls(g,p) {
  const specs=boreSpecs(g,p);
  if (!specs.length || specs.every(s=>s.mode==="straight" && !s.teardrop)) return null;
  let worst={wall:Infinity};
  specs.forEach((spec,c)=>{
    const u=cableDir(g,c);
    g.quads.forEach((q,i)=>{
      for (const [slot,corner] of [["s1",q[3]],["s2",q[2]]]) {
        const {centre,diameter}=boreAt(spec,corner[1]);
        const wall=Math.abs(corner[0])-dot(centre,u)-reach(spec,u,diameter/2);
        if (wall<worst.wall) worst={wall,link:i+1,cable:c,slot};
      }
    });
  });
  return worst;
}
