"""Interactive three.js view of the Fig. 7 programme (spiral robot, mu = 0 and mu = 0.28, side by side).
Writes ../../docs/media/wf_spirob_threejs.html (self-contained apart from three.js from cdnjs)."""
import json
from pathlib import Path

import numpy as np

from robot import SpiralRobot

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE.parents[1] / "docs" / "media" / "wf_spirob_threejs.html"


def pack(case, step=2):
    R = json.loads((RES / f"fig7_{case}.json").read_text())
    k = slice(None, None, step)
    q = np.round(np.array(R["q_dyn"])[k], 4)
    z1 = np.sign(np.round(np.array(R["z1"])[k])).astype(int)
    z2 = np.sign(np.round(np.array(R["z2"])[k])).astype(int)
    F1 = np.round(np.array(R["F1"])[k], 2); F2 = np.round(np.array(R["F2"])[k], 2)
    return dict(t=np.round(np.array(R["t"])[k], 3).tolist(), q=q.tolist(), z1=z1.tolist(), z2=z2.tolist(),
                F1=F1.tolist(), F2=F2.tolist(), mu=R["mu"])


def main():
    r = SpiralRobot()
    geo = dict(n=r.n, d=r.d.tolist(), s=r.spacing.tolist(), h=r.offset.tolist(), alpha=r.alpha,
               depth=(r.depth_ratio * 2 * r.offset * 1.15).tolist())
    data = dict(geo=geo, cases=[pack("spiral_mu0"), pack("spiral_mu028")])
    html = TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    OUT.write_text(html)
    print("wrote", OUT, f"{len(html) / 1e3:.0f} kB")


TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>SpiRob cable friction: paper robot, Fig. 7 programme</title>
<style>
 body{margin:0;font-family:system-ui,-apple-system,Segoe UI,sans-serif;background:#f7f8fa;color:#222}
 #bar{display:flex;gap:12px;align-items:center;padding:8px 12px;flex-wrap:wrap;font-size:13px}
 #bar button{padding:4px 12px;border:1px solid #bbb;border-radius:6px;background:#fff;cursor:pointer}
 #slider{flex:1;min-width:200px} #c{display:block;width:100%;height:520px}
 .lab{font-size:12px;color:#555} .key{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 4px 0 10px;vertical-align:middle}
</style></head><body>
<div id="bar"><button id="play">Pause</button><input id="slider" type="range" min="0" value="0">
<span id="time">t = 0.00 s</span><span id="forces" class="lab"></span></div>
<div class="lab" style="padding:0 12px 6px">Left: mu = 0 (MuJoCo's ideal tendon). Right: mu = 0.28 (cable friction).
Cables coloured by span tension (light = low, dark = high). Contact points:
<span class="key" style="background:#d64f9a"></span>cable sliding toward the motor
<span class="key" style="background:#3f7fd1"></span>toward the tip. Drag to rotate, scroll to zoom.</div>
<canvas id="c"></canvas>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
const D = __DATA__;
const G = D.geo, N = G.n;
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({canvas, antialias:true});
renderer.setPixelRatio(window.devicePixelRatio);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0xf7f8fa);
const camera = new THREE.PerspectiveCamera(35, 2, 0.01, 10);
scene.add(new THREE.AmbientLight(0xffffff, 0.55));
const sun = new THREE.DirectionalLight(0xffffff, 0.7); sun.position.set(0.3, 0.6, 1.0); scene.add(sun);
function resize(){const w=canvas.clientWidth,h=canvas.clientHeight;renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();}
window.addEventListener('resize', resize);

function hexShape(len, half){                 // unit outline: wide at the cable holes, narrow at the joints
  const s = new THREE.Shape(), w = half*1.15, n = half*0.35;
  s.moveTo(-n,0); s.lineTo(-w,len*0.5); s.lineTo(-n,len); s.lineTo(n,len); s.lineTo(w,len*0.5); s.lineTo(n,0); s.lineTo(-n,0);
  return s;
}
function makeRobot(xoff){
  const root = new THREE.Group(); root.position.x = xoff; scene.add(root);
  const links = [];
  for(let i=0;i<=N;i++){
    const g = new THREE.Group();
    const geom = new THREE.ExtrudeGeometry(hexShape(G.s[i]*0.94, G.h[i]), {depth:G.depth[i], bevelEnabled:false});
    geom.translate(0, G.s[i]*0.03, -G.depth[i]/2);
    const shade = 0.55 + 0.35*i/N;
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial({color:new THREE.Color(0.55*shade,0.62*shade,0.75*shade), roughness:0.7}));
    g.add(mesh); links.push(g);
  }
  const cables = [0,1].map(c=>{
    const segs=[]; for(let i=0;i<N;i++){const geo=new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(),new THREE.Vector3()]);
      const l=new THREE.Line(geo,new THREE.LineBasicMaterial({color:0x2f9e57,linewidth:2})); root.add(l); segs.push(l);} return segs;});
  const dots = [0,1].map(c=>{const a=[];for(let i=0;i<N;i++){const m=new THREE.Mesh(new THREE.SphereGeometry(0.0022,10,10),new THREE.MeshBasicMaterial({color:0xcccccc}));root.add(m);a.push(m);}return a;});
  links.forEach(l=>root.add(l));
  return {root,links,cables,dots};
}
const robots = [makeRobot(-0.2), makeRobot(0.2)];
const T = D.cases[0].t.length;
const slider = document.getElementById('slider'); slider.max = T-1;

function pose(rb, cs, k){
  const q = cs.q[k]; let ang = 0, x = 0, y = 0; const pts=[[],[]];
  for(let i=0;i<=N;i++){
    if(i>0) ang += q[i-1];
    const ux=-Math.sin(ang), uy=Math.cos(ang), nx=Math.cos(ang), ny=Math.sin(ang);
    rb.links[i].position.set(x, y, 0); rb.links[i].rotation.z = ang;
    const mx = x + ux*G.d[i]*Math.cos(G.alpha), my = y + uy*G.d[i]*Math.cos(G.alpha);
    pts[0].push([mx - nx*G.h[i], my - ny*G.h[i]]); pts[1].push([mx + nx*G.h[i], my + ny*G.h[i]]);
    x += ux*G.s[i]; y += uy*G.s[i];
  }
  for(let c=0;c<2;c++){
    const F = c===0 ? cs.F1[k] : cs.F2[k], z = c===0 ? cs.z1[k] : cs.z2[k];
    for(let i=0;i<N;i++){
      const a=pts[c][i], b=pts[c][i+1], line=rb.cables[c][i];
      line.geometry.setFromPoints([new THREE.Vector3(a[0],a[1],G.depth[i]*0.55),new THREE.Vector3(b[0],b[1],G.depth[i]*0.55)]);
      const f=Math.min(1,F[i]/15); line.material.color.setRGB(c===0?0.75-0.6*f:0.7-0.6*f, c===0?0.9-0.4*f:0.8-0.5*f, c===0?0.75-0.6*f:1.0-0.2*f);
      const dot=rb.dots[c][i]; dot.position.set(a[0],a[1],G.depth[i]*0.6);
      dot.material.color.set(cs.mu>0 ? (z[i]<0?0xd64f9a:(z[i]>0?0x3f7fd1:0xcccccc)) : 0xcccccc);
    }
  }
}
let k=0, playing=true, yaw=0, pitch=0, dist=1.15;
function place(){camera.position.set(dist*Math.sin(yaw)*Math.cos(pitch), 0.16+dist*Math.sin(pitch), dist*Math.cos(yaw)*Math.cos(pitch)); camera.lookAt(0,0.16,0);}
let drag=null; canvas.addEventListener('pointerdown',e=>drag=[e.clientX,e.clientY,yaw,pitch]);
window.addEventListener('pointerup',()=>drag=null);
window.addEventListener('pointermove',e=>{if(!drag)return;yaw=drag[2]-(e.clientX-drag[0])*0.006;pitch=Math.max(-1.2,Math.min(1.2,drag[3]+(e.clientY-drag[1])*0.006));});
canvas.addEventListener('wheel',e=>{e.preventDefault();dist=Math.max(0.4,Math.min(3,dist*(1+e.deltaY*0.001)));},{passive:false});
document.getElementById('play').onclick=()=>{playing=!playing;document.getElementById('play').textContent=playing?'Pause':'Play';};
slider.oninput=()=>{k=+slider.value;};
function F1(t){return interp(t,[0,1,2,3,4],[0,10,10,5.7,1.4]);} function F2(t){return interp(t,[0,1,2,3,4],[0,0,10,15,15]);}
function interp(x,xs,ys){if(x<=xs[0])return ys[0];for(let i=1;i<xs.length;i++){if(x<=xs[i]){const a=(x-xs[i-1])/(xs[i]-xs[i-1]);return ys[i-1]+a*(ys[i]-ys[i-1]);}}return ys[ys.length-1];}
let last=0;
function loop(ts){
  if(playing && ts-last>40){k=(k+1)%T; slider.value=k; last=ts;}
  pose(robots[0], D.cases[0], k); pose(robots[1], D.cases[1], k);
  const t=D.cases[0].t[k]; document.getElementById('time').textContent='t = '+t.toFixed(2)+' s';
  document.getElementById('forces').textContent='motor forces: F1 = '+F1(t).toFixed(1)+' N, F2 = '+F2(t).toFixed(1)+' N';
  place(); renderer.render(scene,camera); requestAnimationFrame(loop);
}
resize(); requestAnimationFrame(loop);
</script></body></html>
"""

if __name__ == "__main__":
    main()
