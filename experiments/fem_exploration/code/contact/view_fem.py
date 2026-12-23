"""Replay actual 3-D FEM states, with scientific plots and offline HTML export.

Every nonzero frame is a separate equilibrium solution. Animation time is a
playback index, not physical time. The HTML includes a draggable 3-D mesh and
Matplotlib-rendered sections/curves; no server or external scripts are needed.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import time
import webbrowser

import numpy as np
import yaml

from contact.fem import FEMTissue
from contact.verification import homogeneous_scene
from haptic.contracts import Inclusion, PressCommand
from perception.baseline import make_dome_mesh


def fingerprint(config: dict) -> str:
    source = Path(__file__).with_name("fem.py").read_bytes()
    return hashlib.sha256(source + json.dumps(config, sort_keys=True).encode()).hexdigest()


def generate(config: dict) -> dict:
    """Solve a controlled demo; gt fields are not used for computing force."""
    n = int(config["surface_n"])
    if n < 3 or n % 2 != 1 or int(config["frames"]) < 3:
        raise ValueError("Use odd surface_n >= 3 and frames >= 3")
    mesh = make_dome_mesh(size_m=config["size_m"], n=n,
                          curvature_radius_m=config["curvature_radius_m"],
                          seed=config["seed"])
    scene = homogeneous_scene(mesh, config["background_E_Pa"])
    scene.seed = config["seed"]
    inc = config.get("inclusion")
    if inc:
        scene.inclusions = [Inclusion(np.array(inc["center_m"], dtype=float),
                                      inc["radius_m"], float(np.log10(inc["E_Pa"])))]
    # Central normal is +z. This viewer deliberately uses a y=0 cut plane.
    vertex = n * n // 2
    fem = FEMTissue(**{**config["fem"], "n_samples": 2, "seed": config["seed"]})
    fem.reset(scene, mesh)
    displacements, contacts, depths, forces = [], [], [0.], [0.]
    started = time.perf_counter()
    for depth in np.linspace(0, config["max_depth_m"], int(config["frames"]))[1:]:
        result = fem.press(PressCommand(scene.scene_id, vertex, float(depth), config["max_force_N"]))
        state = fem.last_solution
        displacements.append(state["displacement_m"].copy())
        contacts.append(state["contact_force_N"].copy())
        depths.append(float(result.depth_m[-1]))
        forces.append(float(result.force_N[-1]))
        print(f"FEM frame {len(depths)-1}/{config['frames']-1}: "
              f"depth={depths[-1]*1000:.3f} mm, force={forces[-1]*1000:.3f} mN", flush=True)
        if fem.diagnostics["force_limited"]:
            break
    # With gravity off, the undeformed reference is exactly the zero-load state.
    return {
        "vertices_m": state["vertices_m"], "tetrahedra": state["tetrahedra"],
        "element_E_Pa": state["element_E_Pa"],
        "contact_points_m": state["contact_points_m"],
        "displacement_m": np.stack([np.zeros_like(displacements[0]), *displacements]),
        "contact_force_N": np.stack([np.zeros_like(contacts[0]), *contacts]),
        "depth_m": np.array(depths), "force_N": np.array(forces),
        "metadata": np.array(json.dumps({"config": config, "fingerprint": fingerprint(config),
                                          "solve_seconds": time.perf_counter()-started,
                                          "diagnostics": fem.diagnostics})),
    }


def load_or_generate(config: dict, folder: Path, rerun: bool = False) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "states.npz"
    if path.exists() and not rerun:
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        if json.loads(str(data["metadata"]))["fingerprint"] == fingerprint(config):
            print(f"Replaying cached FEM states: {path}", flush=True)
            return data
    data = generate(config)
    np.savez_compressed(path, **data)
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return data


def boundary_faces(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boundary triangles and their parent indices in cells (no internal faces)."""
    faces = cells[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
    _, first, count = np.unique(np.sort(faces, axis=1), axis=0,
                                 return_index=True, return_counts=True)
    first = first[count == 1]
    return faces[first], first // 4


def geometry(data: dict) -> dict:
    v, t = data["vertices_m"], data["tetrahedra"]
    half = v[t].mean(axis=1)[:, 1] >= -1e-12
    faces, parent = boundary_faces(t[half])
    material = data["element_E_Pa"][half][parent]
    section = np.all(np.abs(v[faces, 1]) < 1e-10, axis=1)
    if not section.any():
        raise ValueError("The viewer requires a central y=0 mesh plane")
    cfg = json.loads(str(data["metadata"]))["config"]
    stiff = half & (data["element_E_Pa"] > cfg["background_E_Pa"] * (1+1e-8))
    inclusion, _ = boundary_faces(t[stiff]) if stiff.any() else (np.empty((0, 3), int), None)
    return {"faces": faces, "face_E": material, "section": faces[section], "section_E": material[section],
            "inclusion": inclusion}


class Viewer:
    """Matplotlib view; only display geometry can be amplified, never mechanics."""

    def __init__(self, data: dict, controls: bool = False):
        import matplotlib.pyplot as plt
        from matplotlib import colors
        from matplotlib.collections import PolyCollection
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        self.data, self.geo = data, geometry(data)
        self.cfg = json.loads(str(data["metadata"]))["config"]
        self.index, self.scale = 0, 1.
        self.fig = plt.figure(figsize=(13, 8.5), layout=None)
        self.fig.subplots_adjust(left=.07, right=.94, bottom=.20 if controls else .13,
                                 top=.87, wspace=.34, hspace=.48)
        self.fig.suptitle("HAPTIC | 3-D FEM indentation", fontsize=17, weight="bold", y=.98)
        c, g, v = self.cfg, self.geo, data["vertices_m"]*1000
        self.ax3 = self.fig.add_subplot(221, projection="3d")
        self.ax3.view_init(elev=24, azim=-64)
        self.body = Poly3DCollection(v[g["faces"]], linewidths=.08, edgecolors="#36556655")
        from matplotlib.cm import ScalarMappable
        self.displacement_colors = ScalarMappable(norm=colors.Normalize(0, max(float(np.linalg.norm(data["displacement_m"], axis=2).max()*1000), .001)), cmap="viridis")
        self.ax3.add_collection3d(self.body)
        self.axis, = self.ax3.plot([], [], [], color="crimson", lw=3, marker="o", markersize=4)
        for name, lo, hi in zip("xyz", v.min(axis=0), v.max(axis=0)):
            getattr(self.ax3, f"set_{name}lim")(lo, max(hi, 8) if name == "z" else hi)
            getattr(self.ax3, f"set_{name}label")(f"{name} [mm]", labelpad=2)
        self.ax3.set_box_aspect((1, .6, .8))
        self.fig.colorbar(self.displacement_colors, ax=self.ax3, shrink=.65, pad=.12, label="Actual |u| [mm]")

        self.axs = self.fig.add_subplot(222)
        section = v[g["section"]][:, :, [0, 2]]
        norm = colors.Normalize(vmin=c["background_E_Pa"]/1000,
                                vmax=max(float(data["element_E_Pa"].max()/1000), c["background_E_Pa"]/1000+.1))
        self.slice = PolyCollection(section, array=g["section_E"]/1000, cmap="YlOrRd", norm=norm,
                                    edgecolors="#44220040", linewidths=.15)
        self.axs.add_collection(self.slice)
        from matplotlib.patches import Circle
        self.sphere = Circle((0, c["fem"]["probe_radius_m"]*1000), c["fem"]["probe_radius_m"]*1000,
                             facecolor="#9ab7d7", edgecolor="#31587b", alpha=.85)
        self.axs.add_patch(self.sphere)
        # Original centerline top profile, at real scale.
        row = np.abs(v[:, 1]) < 1e-7
        xs = np.unique(v[row, 0])
        zs = [v[row & np.isclose(v[:, 0], x), 2].max() for x in xs]
        self.axs.plot(xs, zs, "--", color="#437e9f", lw=1, label="Undeformed surface")
        self.axs.set(xlim=(-13, 13), ylim=(-21, 8), aspect="equal", xlabel="x [mm]", ylabel="z [mm]",
                     title="Central material section | true scale 1x")
        self.axs.legend(loc="lower right", fontsize=7)
        self.fig.colorbar(self.slice, ax=self.axs, shrink=.8, pad=.03, label="Assigned E [kPa]")

        self.axf = self.fig.add_subplot(223)
        self.axf.plot(data["depth_m"]*1000, data["force_N"]*1000, "o-", ms=3, label="FEM, with inclusion" if c.get("inclusion") else "FEM")
        d = data["depth_m"]
        reference = 4/3*c["background_E_Pa"]/(1-c["fem"]["poisson_ratio"]**2)*np.sqrt(c["fem"]["probe_radius_m"])*d**1.5
        self.axf.plot(d*1000, reference*1000, "--", color="gray", label="Hertz: homogeneous background reference")
        self.dot, = self.axf.plot([], [], "o", color="crimson", ms=8)
        self.axf.set(xlabel="Indentation depth [mm]", ylabel="Probe force [mN]", title="Force-depth | independent FEM equilibria")
        self.axf.grid(alpha=.2)
        self.axf.legend(fontsize=7)
        self.axc = self.fig.add_subplot(224)
        p = data["contact_points_m"]*1000
        self.row = np.isclose(p[:, 1], p[np.abs(p[:, 1]).argmin(), 1])
        x = p[self.row, 0]
        width = min(float(np.diff(np.unique(x)).min())*.8, 1.) if len(x) > 1 else .5
        self.bars = self.axc.bar(x, np.zeros(len(x)), width=width, color="#258eab")
        self.axc.set(xlim=(-5.5, 5.5), ylim=(0, max(float(data["contact_force_N"].max()*1100), .01)),
                     xlabel="Candidate node x [mm] (y=0 row)", ylabel="Nodal contact force [mN]",
                     title="Contact forces | nodal forces, not pressure")
        self.axc.grid(axis="y", alpha=.2)
        self.readout = self.fig.text(.5, .923, "", ha="center", fontsize=10)
        self.fig.text(.5, .025, "Small-strain linear elasticity; fixed base; synthetic inclusion. "
                      "Replay steps are not physical time.\nOrange 3-D facets: assigned stiff elements. "
                      "The section and force plots always use actual FEM values.", ha="center", fontsize=8, color="#444444")
        if controls:
            from matplotlib.widgets import Slider, Button
            self.slider = Slider(self.fig.add_axes((.15, .076, .49, .02)), "Step", 0, len(d)-1, valinit=0, valstep=1)
            self.gain = Slider(self.fig.add_axes((.15, .106, .49, .02)), "3-D gain", 1, 15, valinit=1, valstep=1)
            self.slider.on_changed(lambda i: self.update(int(i), self.gain.val))
            self.gain.on_changed(lambda s: self.update(int(self.slider.val), s))
            self.button = Button(self.fig.add_axes((.75, .074, .12, .045)), "Play / Pause")
            self.playing = False
            self.timer = self.fig.canvas.new_timer(interval=180)
            self.timer.add_callback(lambda: self.slider.set_val((int(self.slider.val)+1) % len(d)))
            self.button.on_clicked(self.toggle)
        self.update(0)

    def toggle(self, _event):
        self.playing = not self.playing
        (self.timer.start if self.playing else self.timer.stop)()

    def update(self, index: int, scale: float = 1.):
        self.index, self.scale = index, scale
        d, g = self.data, self.geo
        u = d["displacement_m"][index]
        warped = (d["vertices_m"] + scale*u)*1000
        self.body.set_verts(warped[g["faces"]])
        colors = self.displacement_colors.to_rgba(np.linalg.norm(u[g["faces"]], axis=2).mean(axis=1)*1000)
        colors[g["face_E"] > self.cfg["background_E_Pa"]*(1+1e-8)] = [0.93, .44, .21, 1]
        self.body.set_facecolors(colors)
        depth, force = d["depth_m"][index], d["force_N"][index]
        self.axis.set_data_3d([0, 0], [0, 0], [-depth*1000*scale, 8])
        self.ax3.set_title(f"Half-body cutaway | display displacement {scale:g}x", fontsize=10)
        actual = (d["vertices_m"] + u)*1000
        self.slice.set_verts(actual[g["section"]][:, :, [0, 2]])
        self.sphere.center = (0, (self.cfg["fem"]["probe_radius_m"]-depth)*1000)
        self.dot.set_data([depth*1000], [force*1000])
        for bar, value in zip(self.bars, d["contact_force_N"][index, self.row]*1000):
            bar.set_height(value)
        self.readout.set_text(f"Step {index}/{len(d['depth_m'])-1}   |   depth {depth*1000:.3f} mm   |   force {force*1000:.3f} mN"
                              f"   |   background {self.cfg['background_E_Pa']/1000:g} kPa")
        self.fig.canvas.draw_idle()


def export(data: dict, folder: Path, html: bool = False, gif: bool = False) -> None:
    import matplotlib.pyplot as plt
    from PIL import Image

    view = Viewer(data)
    frames = []
    for i in range(len(data["depth_m"])) if (html or gif) else [len(data["depth_m"])-1]:
        view.update(i)
        buffer = io.BytesIO()
        view.fig.savefig(buffer, format="png", dpi=95, facecolor="white")
        frames.append(buffer.getvalue())
    view.fig.savefig(folder / "fem_view.png", dpi=150, facecolor="white")
    if gif:
        images = [Image.open(io.BytesIO(f)).convert("RGB") for f in frames]
        images[0].save(folder / "fem_view.gif", save_all=True, append_images=images[1:]+images[-2:0:-1],
                       duration=160, loop=0)
    if html:
        write_html(data, view.geo, frames, folder / "fem_view.html")
    plt.close(view.fig)


def write_html(data: dict, geo: dict, frames: list[bytes], path: Path) -> None:
    # Only boundary vertices are sent to the draggable browser view.
    faces = geo["faces"]
    ids, inverse = np.unique(faces, return_inverse=True)
    v = data["vertices_m"][ids]*1000
    center = (v.max(axis=0)+v.min(axis=0))/2
    extent = float(np.ptp(v, axis=0).max())
    v = v-center
    origin = data.get("probe_origin_m", np.zeros(3))*1000-center
    normal = data.get("probe_normal", np.array([0., 0., 1.]))
    cfg = json.loads(str(data["metadata"]))["config"]
    payload = {"frames": [base64.b64encode(f).decode() for f in frames],
               "depth": (data["depth_m"]*1000).tolist(), "force": (data["force_N"]*1000).tolist(),
               "v": v.round(5).tolist(), "u": (data["displacement_m"][:, ids]*1000).round(7).tolist(),
               "faces": inverse.reshape(-1, 3).tolist(),
               "origin": origin.tolist(), "normal": normal.tolist(), "zoom": 400/max(extent, 1),
               "probeLength": max(15., cfg["fem"]["probe_radius_m"]*3000),
               "stiff": (geo["face_E"] > json.loads(str(data["metadata"]))["config"]["background_E_Pa"]*(1+1e-8)).tolist(),
               "umax": float(np.linalg.norm(data["displacement_m"], axis=2).max()*1000)}
    template = '''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>HAPTIC FEM viewer</title>
<style>body{margin:0;background:#eef2f6;color:#182536;font:16px system-ui}main{max-width:1280px;margin:auto;padding:20px}
h1{margin:0 0 8px}p{line-height:1.55;margin:8px 0}section{background:white;padding:16px;border-radius:12px;margin-top:16px}
button{padding:8px 16px;cursor:pointer;margin:4px}input{vertical-align:middle;width:44%}img{width:100%;height:auto}
canvas{width:100%;height:auto;aspect-ratio:1200/430;touch-action:none;cursor:grab;background:#f7fafc;border:1px solid #d8e1ea}
small{color:#526479}output{font-variant-numeric:tabular-nums}</style>
<main><h1>HAPTIC · 실제 3D FEM 결과</h1>
<p>깊이 슬라이더로 누르는 과정을 확인하세요. 각 단계는 따로 계산한 정적 평형입니다. 재생 속도는 물리적 시간이 아닙니다.</p>
<section><button id="play">▶ 재생</button><button id="prev">이전</button><button id="next">다음</button>
<input id="step" aria-label="압입 단계" type="range" min="0" value="0" step="1"><output id="readout"></output></section>
<section><b>3D 절개 보기</b> · 마우스로 드래그해 회전 / 휠로 확대
<p>3D 변위 표시 배율 <input id="gain" aria-label="3D 변위 표시 배율" type="range" min="1" max="15" value="1" step="1"><output id="gainlabel">1×</output></p>
<canvas id="mesh" width="1200" height="430" aria-label="회전 가능한 FEM 절개 메시"></canvas>
<small>주황: 실제 단단한 요소의 경계. 파랑→보라: 실제 변위 크기. 3D 배율은 표시만 바꾸며 아래 단면과 힘은 항상 실제 값입니다. 프로브 축은 빨간 선입니다.</small></section>
<section><img id="plot" alt="FEM 변형, 실제 배율 중앙 단면, 힘-변위 곡선, 절점 접촉력">
<p><b>읽는 법:</b> 위 왼쪽은 반쪽 절개, 위 오른쪽은 중앙 단면과 구형 압자입니다. 아래 왼쪽은 계산된 힘–변위 곡선, 아래 오른쪽은 중앙 절점의 접촉력(mN)입니다.</p>
<small>3D 선형 탄성 FEM · 바닥 고정 · 합성 곡면과 내포물. Hertz 점선은 균질 배경 참고식이며 내포물 장면의 정답 곡선이 아닙니다. 주황/빨강 단면은 입력한 재료 강성이지 추정 지도 결과가 아닙니다. 내포물의 각진 경계는 요소 중심 재료 배정으로 생긴 실제 FEM 근사 형상입니다.</small></section></main>
<script>const D=__DATA__;
const step=document.getElementById('step'), gain=document.getElementById('gain'), cv=document.getElementById('mesh'),ctx=cv.getContext('2d');
let index=0,timer=null,yaw=-0.6,pitch=0.48,zoom=D.zoom,drag=null;step.max=D.depth.length-1;
function project(p){let x=Math.cos(yaw)*p[0]-Math.sin(yaw)*p[1],y=Math.sin(yaw)*p[0]+Math.cos(yaw)*p[1];
return [cv.width/2+zoom*x,cv.height*.53-zoom*(Math.cos(pitch)*p[2]+Math.sin(pitch)*y),Math.cos(pitch)*y-Math.sin(pitch)*p[2]];}
function draw(){let u=D.u[index],s=Number(gain.value),v=D.v.map((p,k)=>project(p.map((q,j)=>q+s*u[k][j])));
let maxu=Math.max(...u.map(p=>Math.hypot(...p)));ctx.clearRect(0,0,cv.width,cv.height);
let order=D.faces.map((f,k)=>[k,f.reduce((a,j)=>a+v[j][2],0)/3]).sort((a,b)=>b[1]-a[1]);
for(let [k] of order){let f=D.faces[k];ctx.beginPath();f.forEach((j,n)=>n?ctx.lineTo(v[j][0],v[j][1]):ctx.moveTo(v[j][0],v[j][1]));ctx.closePath();
let m=f.reduce((a,j)=>a+Math.hypot(...u[j]),0)/3/Math.max(D.umax,.00001);ctx.fillStyle=D.stiff[k]?'#ee7135':`hsl(${195+70*m} 55% ${85-38*m}%)`;
ctx.fill();ctx.strokeStyle=D.stiff[k]?'#a73f1750':'#28496035';ctx.lineWidth=.35;ctx.stroke();}
let a=project(D.origin.map((p,j)=>p-D.depth[index]*s*D.normal[j])),b=project(D.origin.map((p,j)=>p+D.probeLength*D.normal[j]));ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.strokeStyle='crimson';ctx.lineWidth=4;ctx.stroke();
ctx.fillStyle='#27394c';ctx.font='16px system-ui';ctx.fillText(`x, y, z: mm | actual max |u| = ${maxu.toFixed(3)} mm | display ${s}x`,16,25);}
function update(i){index=(i+D.depth.length)%D.depth.length;step.value=index;document.getElementById('plot').src='data:image/png;base64,'+D.frames[index];
document.getElementById('readout').textContent=` ${D.depth[index].toFixed(3)} mm / ${D.force[index].toFixed(3)} mN`;draw();}
document.getElementById('play').onclick=()=>{if(timer){clearInterval(timer);timer=null}else timer=setInterval(()=>update(index+1),180);
document.getElementById('play').textContent=timer?'⏸ 정지':'▶ 재생'};
step.oninput=()=>update(Number(step.value));gain.oninput=()=>{document.getElementById('gainlabel').textContent=gain.value+'×';draw()};
document.getElementById('prev').onclick=()=>update(index-1);document.getElementById('next').onclick=()=>update(index+1);
cv.onpointerdown=e=>{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)};
cv.onpointermove=e=>{if(drag){yaw+=(e.clientX-drag[0])*.008;pitch=Math.max(-1.4,Math.min(1.4,pitch+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];draw()}};
cv.onpointerup=cv.onpointercancel=()=>drag=null;cv.onwheel=e=>{e.preventDefault();zoom=Math.max(D.zoom*.3,Math.min(D.zoom*6,zoom*Math.exp(-e.deltaY*.001)));draw()};update(0);
</script></html>'''
    if cfg.get("view_kind") == "organ":
        template = template.replace("위 왼쪽은 반쪽 절개, 위 오른쪽은 중앙 단면과 구형 압자입니다. 아래 왼쪽은 계산된 힘–변위 곡선, 아래 오른쪽은 중앙 절점의 접촉력(mN)입니다.",
                                    "위 왼쪽은 원본 장기 형상의 FEM 절개 보기, 위 오른쪽은 프로브 축을 지나는 재료 단면과 구형 압자입니다. 아래는 힘–변위 곡선과 접촉 절점별 힘입니다.")
        template = template.replace("3D 선형 탄성 FEM · 바닥 고정 · 합성 곡면과 내포물.",
                                    "AMOS CT 기반 원본 표면 + Gmsh 사면체 FEM · 아래쪽 표면 일부 고정 · 내부 재료/내포물은 B에서 지정한 합성 조건. 3D 절개는 사면체 중심으로 반쪽을 선택해 경계가 계단 모양일 수 있습니다.")
    path.write_text(template.replace("__DATA__", json.dumps(payload, separators=(",", ":"))), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/contact_view.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/contact_view"))
    parser.add_argument("--rerun", action="store_true", help="Recompute all equilibria instead of replaying")
    parser.add_argument("--gif", action="store_true")
    parser.add_argument("--html", action="store_true")
    parser.add_argument("--open", action="store_true", help="Export and open offline HTML in the default browser")
    parser.add_argument("--show", action="store_true", help="Optional native Matplotlib GUI (requires working Tk/Qt)")
    args = parser.parse_args()
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data = load_or_generate(config, args.out, args.rerun)
    export(data, args.out, html=args.html or args.open, gif=args.gif)
    print(f"Saved to {args.out.resolve()}", flush=True)
    if args.open:
        webbrowser.open((args.out / "fem_view.html").resolve().as_uri())
    if args.show:
        import matplotlib.pyplot as plt
        view = Viewer(data, controls=True)
        plt.show()
        del view


if __name__ == "__main__":
    main()
