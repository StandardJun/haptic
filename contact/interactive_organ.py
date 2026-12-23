"""Loopback-only click simulator. python -m contact.interactive_organ --open"""
from __future__ import annotations

import argparse
import errno
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import threading
import time
from urllib.parse import parse_qs
from uuid import uuid4
import webbrowser

from contact.runtime import configure_cli_math_threads, configure_cpu_policy, MATH_THREAD_VARIABLES

if __name__ == "__main__":
    configure_cli_math_threads()  # before numerical libraries create thread pools

import numpy as np
import yaml

from contact.mock import hertz_force
from contact.picking import pick_triangle, original_vertex
from contact.run_organ import build_press_tissue, run, setup
from contact.view_fem import boundary_faces
from contact.inclusion_view import inclusion_surface


class PressSession:
    """One fixed scene and one bounded-memory FEM system across user clicks."""

    def __init__(self, config, folder):
        self.config = deepcopy(config)
        self.folder = Path(folder)
        self.mesh, self.scene, self.initial_vertex = setup(self.config)
        if self.scene.inclusions:
            self.config["inclusion"]["center_m"] = self.scene.inclusions[0].center.tolist()
        self.allowed = np.ones(self.mesh.n_vertices, dtype=bool)
        if self.config.get("region_path"):
            with np.load(self.config["region_path"], allow_pickle=False) as data:
                self.allowed &= data["allowed_vertices"]
        axis = self.config["fem"].get("support_axis", 2)
        frac = self.config["fem"].get("support_fraction", .1)
        coords = self.mesh.vertices[:, axis]
        self.allowed &= coords > coords.min()+frac*np.ptp(coords)
        self.tissue = build_press_tissue(self.config)
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "session_config.yaml").write_text(yaml.safe_dump(self.config, sort_keys=False), encoding="utf-8")
        v = self.mesh.vertices*1000
        self.center = (v.max(axis=0)+v.min(axis=0))/2
        self.radius = float(np.linalg.norm(v-self.center, axis=1).max())

    def validate_press(self, vertex, depth_m):
        if isinstance(vertex, bool) or not isinstance(vertex, (int, np.integer)) or not 0 <= vertex < self.mesh.n_vertices:
            raise ValueError("원본 표면 지점 번호가 올바르지 않습니다.")
        if not self.allowed[vertex]:
            raise ValueError("이 지점은 고정 영역이거나 접촉 허용 영역 밖입니다.")
        if not np.isfinite(depth_m) or not 0 < depth_m <= self.config["max_depth_m"]:
            raise ValueError("누르는 깊이가 설정된 범위 밖입니다.")

    def press(self, vertex, depth_m, progress=None):
        self.validate_press(vertex, depth_m)
        config = {**self.config, "vertex_id": int(vertex), "max_depth_m": float(depth_m)}
        folder = self.folder / f"v{vertex:05d}_d{round(depth_m*1e9):d}nm"
        return run(config, folder, tissue=self.tissue, on_progress=progress)

    def scene_payload(self):
        return {"vertices_mm": (self.mesh.vertices*1000).tolist(), "faces": self.mesh.faces.tolist(),
                "inclusion_render": inclusion_surface(self.scene.inclusions),
                "allowed": self.allowed.tolist(), "center_mm": self.center.tolist(), "radius_mm": self.radius,
                "depth_limit_mm": self.config["max_depth_m"]*1000,
                "inclusions": [{"center_mm": (inc.center*1000).tolist(), "radius_mm": inc.radius*1000,
                                 "E_kPa": float(10**inc.logE/1000),
                                 "ratio": float(10**(inc.logE-self.scene.background_logE))}
                                for inc in self.scene.inclusions],
                "initial_vertex": self.initial_vertex, "organ": self.config["organ"]}

    def selection(self, vertex):
        return {"vertex_id": int(vertex), "position_mm": (self.mesh.vertices[vertex]*1000).tolist(),
                "normal": self.mesh.normals[vertex].tolist()}


def display_mesh(data):
    faces, _ = boundary_faces(data["tetrahedra"])
    return display_faces(data, faces)


def display_faces(data, faces):
    ids, inverse = np.unique(faces, return_inverse=True)
    return {"vertices_mm": (data["vertices_m"][ids]*1000).tolist(),
            "faces": inverse.reshape(-1, 3).tolist(),
            "u_mm": (data["displacement_m"][:, ids]*1000).tolist(),
            "original_ids": ids.tolist()}


def material_mesh(data, background_E_Pa):
    """Boundary of actually stiff FEM cells; no smooth/synthetic replacement."""
    stiff = data["element_E_Pa"] > background_E_Pa*(1+1e-8)
    faces, _ = boundary_faces(data["tetrahedra"][stiff])
    return display_faces(data, faces)


def project(vertices_mm, camera, center, radius):
    """Orthographic projection shared with interactive.mjs (CSS pixels)."""
    w, h, yaw, pitch, zoom = (float(camera[k]) for k in ("width", "height", "yaw", "pitch", "zoom"))
    if not np.isfinite([w, h, yaw, pitch, zoom]).all() or not (50 <= w <= 6000 and 50 <= h <= 6000 and .2 <= zoom <= 8 and -1.45 <= pitch <= 1.45):
        raise ValueError("화면 좌표가 올바르지 않습니다.")
    target = np.asarray(camera.get("target_mm", center), dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all() or np.linalg.norm(target-center) > 2*radius:
        raise ValueError("확대 중심 좌표가 올바르지 않습니다.")
    p = vertices_mm-target
    x = np.cos(yaw)*p[:, 0]-np.sin(yaw)*p[:, 1]
    y = np.sin(yaw)*p[:, 0]+np.cos(yaw)*p[:, 1]
    scale = min(w, h)*.43/radius*zoom
    return np.column_stack((w/2+scale*x, h*.53-scale*(np.cos(pitch)*p[:, 2]+np.sin(pitch)*y),
                            np.cos(pitch)*y-np.sin(pitch)*p[:, 2]))


class Simulator:
    def __init__(self, session, cpu_runtime=None):
        self.session = session
        self.cpu_runtime = cpu_runtime or {"policy": "system", "status": "system", "reason": "library_call"}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="haptic-fem")
        self.lock = threading.RLock()
        self.jobs = {}
        self.active = None

    def start(self, request):
        with self.lock:
            if self.active:
                raise RuntimeError("계산 중입니다. 완료 후 다른 지점을 선택하세요.")
            depth = float(request["depth_mm"])/1000
            distance = 0.
            if "vertex_id" in request:
                vertex = request["vertex_id"]
            else:
                display_id = request.get("display_id")
                if display_id is None:
                    reference = self.session.mesh.vertices*1000
                    positions = reference
                    faces = self.session.mesh.faces
                else:
                    previous = self.jobs.get(display_id)
                    if previous is None or previous["status"] != "done":
                        raise ValueError("이전 표시 결과가 만료되었습니다. 초기 표면으로 돌아가세요.")
                    render = previous["result"]["render"]
                    reference = np.asarray(render["vertices_mm"])
                    motion = np.asarray(render["u_mm"])
                    frame = request["frame"]
                    gain = float(request["gain"])
                    if isinstance(frame, bool) or not isinstance(frame, int) or not 0 <= frame < len(motion) or not np.isfinite(gain) or not 1 <= gain <= 15:
                        raise ValueError("재생 단계 또는 표시 배율이 올바르지 않습니다.")
                    positions = reference+gain*motion[frame]
                    faces = np.asarray(render["faces"])
                xy = np.asarray(request["xy"], dtype=float)
                if xy.shape != (2,) or not np.isfinite(xy).all():
                    raise ValueError("클릭 좌표가 올바르지 않습니다.")
                projected = project(positions, request["camera"], self.session.center, self.session.radius)
                hit = pick_triangle(xy, projected, faces)
                if hit is None:
                    return {"status": "miss"}
                face, bary = hit
                point = (bary @ reference[faces[face]])/1000
                vertex, distance = original_vertex(point, self.session.mesh.vertices, self.session.mesh.faces)
            self.session.validate_press(vertex, depth)
            job_id = uuid4().hex
            selection = {**self.session.selection(vertex), "snap_mm": distance*1000}
            self.jobs[job_id] = {"id": job_id, "status": "running", "progress": [0, self.session.config["frames"]-1],
                                 "selection": selection, "result": None, "error": None}
            self.active = job_id
            self.pool.submit(self._solve, job_id, vertex, depth)
            return {"status": "running", "id": job_id, "selection": selection}

    def _solve(self, job_id, vertex, depth):
        started = time.perf_counter()
        def progress(i, n):
            with self.lock:
                self.jobs[job_id]["progress"] = [i, n]
        try:
            data = self.session.press(vertex, depth, progress)
            metadata = json.loads(str(data["metadata"]))
            render = display_mesh(data)
            node = int(data["surface_to_volume_vertex"][vertex])
            apparent_E = 10**metadata["observation"]["logE_hat"]
            sd_logE = metadata["observation"]["sd_logE"]
            fit_depth = np.linspace(0., float(data["depth_m"].max()), 129)
            radius = metadata.get("probe_radius_m", self.session.tissue.probe_radius_m)
            fit_force = hertz_force(apparent_E, fit_depth, radius, self.session.tissue.poisson_ratio)
            result = {"render": render,
                      "inclusion_render": inclusion_surface(self.session.scene.inclusions, data),
                      "material_render": material_mesh(data, metadata["config"]["background_E_Pa"]),
                      "depth_mm": (data["depth_m"]*1000).tolist(),
                      "force_mN": (data["force_N"]*1000).tolist(), "peak_force_mN": float(data["force_N"].max()*1000),
                      "probe_radius_mm": radius*1000,
                      "hertz_fit": {"depth_mm": (fit_depth*1000).tolist(),
                                    "force_mN": (fit_force*1000).tolist(),
                                    "force_lower_mN": (fit_force*10**(-sd_logE)*1000).tolist(),
                                    "force_upper_mN": (fit_force*10**sd_logE*1000).tolist(),
                                    "sd_logE": sd_logE},
                      "apparent_E_kPa": apparent_E/1000,
                      "elapsed_s": time.perf_counter()-started,
                      "selected_display_index": render["original_ids"].index(node),
                      "max_u_mm": float(np.linalg.norm(data["displacement_m"], axis=2).max()*1000)}
            with self.lock:
                self.jobs[job_id].update(status="done", result=result)
        except Exception as exc:
            error = str(exc)
            if "intersects the undeformed" in error:
                error = "이 곡면에서는 프로브가 누르기 전에 주변 표면과 겹칩니다. 다른 지점을 선택하세요."
            elif "fixed support" in error:
                error = "프로브가 고정 영역과 겹칩니다. 다른 지점을 선택하세요."
            with self.lock:
                self.jobs[job_id].update(status="error", error=error)
        finally:
            with self.lock:
                self.active = None
                while len(self.jobs) > 12:
                    del self.jobs[next(iter(self.jobs))]

    def job(self, job_id):
        with self.lock:
            return dict(self.jobs[job_id])

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


class LocalHTTPServer(ThreadingHTTPServer):
    # HTTPServer enables SO_REUSEADDR by default, which permits two Windows
    # processes to listen on the same address and send requests to the old one.
    allow_reuse_address = os.name != "nt"
    allow_reuse_port = False

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_server(simulator, port=8767, *, auto=False, pipeline=False):
    root = Path(__file__).parent
    explore = auto or pipeline
    mode = "pipeline" if pipeline else "auto" if auto else "manual"
    page = "explore" if explore else "interactive"
    assets = {"/": (f"{page}.html", "text/html; charset=utf-8"),
              f"/{page}.mjs": (f"{page}.mjs", "text/javascript; charset=utf-8")}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, value, content_type="application/json; charset=utf-8"):
            blob = json.dumps(value, ensure_ascii=False, allow_nan=False).encode() if content_type.startswith("application/json") else value
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(blob)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(blob)

        def local_request(self):
            host = f"127.0.0.1:{self.server.server_port}"
            origin = self.headers.get("Origin")
            return self.headers.get("Host") == host and (origin is None or origin == "http://"+host)

        def do_GET(self):
            if not self.local_request():
                return self.reply(403, {"error": "이 PC의 로컬 주소로만 접속할 수 있습니다."})
            simulator = self.server.simulator
            path, _, query = self.path.partition("?")
            if path in assets:
                name, mime = assets[path]
                return self.reply(200, (root/name).read_bytes(), mime)
            if path == "/api/scene":
                return self.reply(200, simulator.scene_payload() if explore else simulator.session.scene_payload())
            if path == "/api/status":
                with simulator.lock:
                    return self.reply(200, {"application": "haptic.contact.interactive_organ", "pid": os.getpid(),
                        "mode": mode,
                        "active_job": simulator.active, "cpu": simulator.cpu_runtime,
                        "math_threads": {name: os.environ.get(name) for name in MATH_THREAD_VARIABLES}})
            if path.startswith("/api/jobs/"):
                job_id = path.removeprefix("/api/jobs/")
                try:
                    if explore:
                        after = int(parse_qs(query).get("after", ["0"])[0])
                        if after < 0:
                            raise ValueError("after는 0 이상이어야 합니다.")
                        return self.reply(200, simulator.job(job_id, after))
                    return self.reply(200, simulator.job(job_id))
                except KeyError:
                    return self.reply(404, {"error": "결과가 만료되었습니다."})
                except ValueError as exc:
                    return self.reply(400, {"error": str(exc)})
            self.reply(404, {"error": "없는 경로입니다."})

        def do_POST(self):
            if not self.local_request():
                return self.reply(403, {"error": "다른 사이트나 PC에서의 계산 요청은 허용하지 않습니다."})
            paths = ("/api/explore", "/api/reset") if explore else ("/api/press",)
            select_surface = getattr(self.server.simulator, "select_surface", None)
            if select_surface is not None:
                paths += ("/api/surface",)
            if self.path not in paths:
                return self.reply(404, {"error": "없는 경로입니다."})
            try:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("JSON 요청이 필요합니다.")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError("요청 크기가 올바르지 않습니다.")
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("요청 형식이 올바르지 않습니다.")
                if self.path == "/api/surface":
                    if request.keys() != {"surface"} or not isinstance(request["surface"], str):
                        raise ValueError("표면을 선택해 주세요.")
                    return self.reply(200, select_surface(request["surface"]))
                if self.path == "/api/reset":
                    if request:
                        raise ValueError("초기화에는 별도 설정이 필요하지 않습니다.")
                    self.server.simulator.reset()
                    return self.reply(200, {"status": "ready"})
                result = self.server.simulator.start(request)
                self.reply(200 if result["status"] == "miss" else 202, result)
            except RuntimeError as exc:
                self.reply(409, {"error": str(exc)})
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                self.reply(400, {"error": str(exc)})
    server = LocalHTTPServer(("127.0.0.1", port), Handler)
    server.simulator = simulator
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--auto", action="store_true", help="Show automatic automatic exploration with the live stiffness map")
    modes.add_argument("--pipeline", action="store_true", help="Run the main experiment's pipeline condition on the synthetic dome")
    modes.add_argument("--surfaces", action="store_true", help="Explore selectable closed organ meshes with Perception priors")
    parser.add_argument("--config", type=Path, help="Override the default experiment settings for the chosen mode")
    parser.add_argument("--out", type=Path, default=Path("results/contact_interactive"))
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--cpu-policy", choices=("auto", "system"), default="auto",
                        help="auto: use available performance cores on Windows hybrid CPUs; system: keep OS scheduling")
    args = parser.parse_args()
    # Reserve the address before writing session_config.yaml or opening a tab.
    try:
        server = make_server(None, args.port, auto=args.auto, pipeline=args.pipeline or args.surfaces)
    except OSError as exc:
        if exc.errno in (errno.EADDRINUSE, errno.EACCES) or getattr(exc, "winerror", None) in (10048, 10013):
            parser.exit(1, f"Port {args.port} is already in use or unavailable. Stop the existing server or choose --port.\n")
        raise
    simulator = None
    try:
        cpu_runtime = configure_cpu_policy(args.cpu_policy)
        default_config = ("contact_surfaces" if args.surfaces else "pipeline" if args.pipeline
                          else "contact_explore_smoke" if args.auto else "contact_organ")
        config_path = args.config or Path(f"configs/{default_config}.yaml")
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if args.surfaces:
            from contact.interactive_explore import SurfacePipelineSimulator

            simulator = SurfacePipelineSimulator(config, cpu_runtime)
        elif args.pipeline:
            from contact.interactive_explore import PipelineSimulator

            simulator = PipelineSimulator(config, cpu_runtime, demo=args.config is None)
        elif args.auto:
            from contact.interactive_explore import ExplorationSimulator

            simulator = ExplorationSimulator(config, cpu_runtime)
        else:
            simulator = Simulator(PressSession(config, args.out), cpu_runtime)
        server.simulator = simulator
        url = f"http://127.0.0.1:{server.server_port}/"
        view = ("organ surface pipeline" if args.surfaces else "dome pipeline" if args.pipeline
                else "automatic exploration" if args.auto else "click simulator")
        print(f"HAPTIC {view}: {url}\nPID {os.getpid()} | CPU {json.dumps(cpu_runtime)}\n"
              "Local PC only. Ctrl+C stops the server.", flush=True)
        if args.open:
            webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if simulator is not None:
            simulator.close()


if __name__ == "__main__":
    main()
