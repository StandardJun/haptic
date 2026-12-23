"""One live exploration episode for the local browser viewer."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from threading import RLock
from uuid import uuid4

import numpy as np

from contact.inclusion_view import inclusion_surface
from contact.mock import hertz_force, ray_hits_inclusion
from contact.verification import homogeneous_scene
from explore.fem_reference_map import FEMReferenceMap
from explore.fem_surface_truth import load_surface_truth
from explore.metrics import dice, logE_rmse
from explore.regions import NoContactCandidate
from explore.run_episode import Episode
from haptic import registry
from haptic.contracts import Inclusion, PressCommand


def map_payload(smap):
    return {
        "mean_logE": smap.mean_logE.tolist(),
        "sd_logE": smap.sd_logE.tolist(),
        "p_abnormal": smap.p_abnormal.tolist(),
        "background_logE": float(smap.background_logE[0]),
        "observed_vertices": [int(vertex) for vertex in smap.observed_vertices],
    }


class ExplorationSimulator:
    def __init__(self, config, cpu_runtime):
        self.config = config
        self.cpu_runtime = cpu_runtime
        self.scene = self._describe_episode(self._episode())
        self.lock = RLock()
        self.active = None
        self.run = None
        self.paused_episode = None
        self.worker = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="haptic-explore")

    def _describe_episode(self, episode):
        vertices = episode.mesh.vertices * 1000
        center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
        return {
            "vertices_mm": vertices.tolist(),
            "faces": episode.mesh.faces.tolist(),
            "inclusion_render": inclusion_surface(episode.scene.inclusions),
            "center_mm": center.tolist(),
            "radius_mm": float(np.linalg.norm(vertices - center, axis=1).max()),
            "budget": episode.budget,
            "depth_mm": episode.max_depth_m * 1000,
            "initial_map": self._map(episode),
        }

    def _episode(self):
        episode = Episode(self.config)
        if len(episode.scenes) != 1 or episode.budget < 1 or episode.tissue.backend != "fem_organ":
            raise ValueError("자동 탐색 보기에는 단일 장면, 양수 접촉 횟수, fem_organ 설정이 필요합니다.")
        episode.reset(episode.scenes[0])
        return episode

    def _map(self, episode):
        return map_payload(episode.smap)

    def _surface_motion(self, episode, state):
        if "surface_to_volume_vertex" in state:
            return state["displacement_m"][state["surface_to_volume_vertex"]]

        from scipy.interpolate import RegularGridInterpolator

        # Display the refined FEM top displacement on the common surface mesh.
        nodes = state["vertices_m"]
        top = np.isclose(nodes[:, 2], episode.tissue.height(nodes[:, :2]), rtol=0, atol=1e-10)
        xy = nodes[top, :2]
        x, ix = np.unique(xy[:, 0], return_inverse=True)
        y, iy = np.unique(xy[:, 1], return_inverse=True)
        values = np.empty((len(x), len(y), 3))
        values[ix, iy] = state["displacement_m"][top]
        return RegularGridInterpolator((x, y), values)(episode.mesh.vertices[:, :2])

    def scene_payload(self):
        with self.lock:
            return {**self.scene, "job_id": self.run["id"] if self.run else None}

    def start(self, request):
        mode = request.get("mode", "all")
        if request.keys() - {"mode"} or mode not in ("step", "all"):
            raise ValueError("실행 모드는 step 또는 all이어야 합니다.")
        with self.lock:
            if self.active:
                raise RuntimeError("탐색이 이미 진행 중입니다.")
            if self.paused_episode is None:
                self.run = {"id": uuid4().hex, "status": "running", "vertex_id": None, "steps": [],
                            "rejected": [], "error": None}
            else:
                self.run["status"] = "running"
            job_id = self.run["id"]
            self.active = job_id
            self.worker = self.pool.submit(self._solve, self.run, mode)
            return {"id": job_id, "status": "running"}

    def reset(self):
        with self.lock:
            if self.worker is not None:
                self.worker.cancel()
            self.worker = None
            self.run = None
            self.active = None
            self.paused_episode = None

    def _solve(self, run, mode):
        def on_attempt(vertex):
            with self.lock:
                if run is not self.run:
                    raise CancelledError
                run["vertex_id"] = vertex

        def on_rejected(vertex, reason):
            with self.lock:
                if run is not self.run:
                    raise CancelledError
                run["rejected"].append({"vertex_id": vertex, "reason": reason})
                run["vertex_id"] = None

        try:
            with self.lock:
                if run is not self.run:
                    return
                episode = self.paused_episode
                next_step = len(run["steps"]) + 1
            if episode is None:
                episode = self._episode()
            last_step = next_step if mode == "step" else episode.budget
            stop_reason = None
            for step in range(next_step, last_step + 1):
                try:
                    result, observation = episode.next_contact(episode.budget - step + 1,
                                                               on_attempt=on_attempt, on_rejected=on_rejected)
                except NoContactCandidate as exc:
                    stop_reason = exc.reason
                    break
                vertex = result.command.vertex_id
                state = episode.tissue.last_solution
                surface_motion = self._surface_motion(episode, state)
                inclusion = inclusion_surface(episode.scene.inclusions,
                                              {**state, "displacement_m": state["displacement_m"][None]})
                apparent_E = 10**observation.logE_hat
                fit_depth = np.linspace(result.depth_m[0], result.depth_m[-1], 129)
                fit_force = hertz_force(apparent_E, fit_depth, result.probe_radius_m, result.poisson_ratio)
                snapshot = {
                    "step": step,
                    "vertex_id": vertex,
                    "displacement_mm": (surface_motion * 1000).tolist(),
                    "inclusion_displacement_mm": inclusion["u_mm"][0],
                    "depth_mm": (result.depth_m * 1000).tolist(),
                    "force_mN": (result.force_N * 1000).tolist(),
                    "peak_force_mN": result.peak_force_N * 1000,
                    "probe_radius_mm": result.probe_radius_m * 1000,
                    "initial_probe_backoff_mm": state["initial_probe_backoff_m"] * 1000,
                    "apparent_E_kPa": apparent_E / 1000,
                    "hertz_fit": {"depth_mm": (fit_depth * 1000).tolist(), "force_mN": (fit_force * 1000).tolist()},
                    "map": self._map(episode),
                }
                with self.lock:
                    if run is not self.run:
                        return
                    run["steps"].append(snapshot)
                    run["vertex_id"] = None
        except CancelledError:
            return
        except Exception as exc:
            with self.lock:
                if run is not self.run:
                    return
                run.update(status="error", error=str(exc))
                self.paused_episode = None
                self.active = None
                self.worker = None
        else:
            with self.lock:
                if run is not self.run:
                    return
                done = stop_reason is not None or last_step == episode.budget
                if stop_reason is not None:
                    run["termination_reason"] = stop_reason
                run["status"] = "done" if done else "paused"
                self.paused_episode = None if done else episode
                self.active = None
                self.worker = None

    def job(self, job_id, after=0):
        with self.lock:
            if not self.run or job_id != self.run["id"]:
                raise KeyError(job_id)
            return {**self.run, "steps": self.run["steps"][after:], "rejected": self.run["rejected"][:],
                    "completed": len(self.run["steps"])}

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


class SurfacePipelineSimulator(ExplorationSimulator):
    """Selectable organ surfaces and FEM blocks in their original mesh units."""

    def __init__(self, config, cpu_runtime):
        self.base_config = config["base"]
        self.surfaces = config["surfaces"]
        self.surface = next(iter(self.surfaces))
        super().__init__(self._surface_config(self.surface), cpu_runtime)

    def _surface_config(self, surface):
        return deepcopy({**self.base_config, **self.surfaces[surface]["override"]})

    def _episode(self, config=None):
        config = self.config if config is None else config
        episode = Episode(config)
        index = config.get("scene_index", 0)
        backend = episode.tissue.backend
        if not 0 <= index < len(episode.scenes) or episode.budget < 1 or backend not in {"fem", "fem_organ"}:
            raise ValueError("표면 보기에는 FEM 백엔드, 유효한 장면과 접촉 횟수가 필요합니다.")
        if backend == "fem_organ" and episode.region_spec is None:
            raise ValueError("장기 표면 보기에는 접촉 영역이 필요합니다.")
        scene = episode.scenes[index]
        placements = config.get("synthetic_inclusions")
        if placements is None:
            placement = config.get("synthetic_inclusion")
            placements = [placement] if placement else []
        if placements:
            mesh = episode.mesh
            inclusions = []
            affected = np.zeros(mesh.n_vertices, dtype=bool)
            gt_logE = np.full(mesh.n_vertices, scene.background_logE)
            for placement in placements:
                vertex = placement["anchor_vertex"]
                radius = placement["radius_m"]
                depth = placement["surface_depth_m"]
                center = mesh.vertices[vertex] - mesh.normals[vertex] * (depth + radius)
                logE = float(scene.background_logE + np.log10(placement["stiffness_ratio"]))
                inclusion = Inclusion(center, radius, logE)
                inclusions.append(inclusion)
                hits = ray_hits_inclusion(mesh, inclusion, max_dist_m=.025)
                affected |= hits
                gt_logE[hits] = np.maximum(gt_logE[hits], inclusion.logE)
            scene = replace(scene, inclusions=inclusions, gt_abnormal=affected, gt_logE=gt_logE)
        episode.reset(scene)
        if apparent_ratio := config.get("reconstruction_apparent_ratio"):
            mapper = deepcopy(config["mapper"])
            scale = np.log(apparent_ratio) / np.log(episode.prior.abnormal_ratio)
            mapper.setdefault("params", {})["apparent_contrast_scale"] = float(scale)
            episode.head = FEMReferenceMap(episode.mesh, config["tissue"], mapper, episode.estimator)
        truth_path = config.get("surface_truth")
        episode.surface_truth = load_surface_truth(truth_path, episode, config) if truth_path else None
        return episode

    def _describe_episode(self, episode):
        payload = super()._describe_episode(episode)
        candidates = int(episode.region.allowed_vertices.sum()) if episode.region else episode.mesh.n_vertices
        payload.update(pipeline=True, n_inclusions=len(episode.scene.inclusions), n_contact_candidates=candidates,
                       lengthscale_mm=episode.mapper.info["effective_lengthscale_m"] * 1000,
                       calibrated_report="detection" in payload["initial_map"],
                       geometry_calibrated=isinstance(episode.head, FEMReferenceMap))
        vertices = episode.mesh.vertices * 1000
        if episode.tissue.backend == "fem":
            from perception.hamlyn_block import closed_block

            shell, faces = closed_block(episode.mesh, episode.tissue.thickness_m)
            vertices = shell * 1000
            center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
            payload["body_render"] = {"vertices_mm": vertices.tolist(), "faces": faces.tolist(),
                                      "center_mm": center.tolist(),
                                      "radius_mm": float(np.linalg.norm(vertices - center, axis=1).max())}
        else:
            payload["organ_probabilities"] = episode.prior.organ_probs
        payload["extent_mm"] = np.ptp(vertices, axis=0).tolist()
        return payload

    def _map(self, episode):
        report = episode.report_map()
        payload = {**map_payload(episode.smap), "dice": dice(report.p_abnormal > .5, episode.scene.gt_abnormal)}
        if episode.surface_truth is None:
            payload["rmse"] = logE_rmse(report, episode.scene)
        else:
            measurable = np.isfinite(episode.surface_truth)
            errors = report.mean_logE[measurable] - episode.surface_truth[measurable]
            payload.update(rmse=float(np.sqrt(np.mean(errors**2))),
                           surface_truth_vertices=int(measurable.sum()))
        if episode.head is not None:
            payload.update(detection=report.p_abnormal.tolist(), corrected_logE=report.mean_logE.tolist(),
                           calibrated_contacts=report.n_obs)
        return payload

    def scene_payload(self):
        with self.lock:
            return {**super().scene_payload(), "surface": self.surface,
                    "surfaces": {key: item["label"] for key, item in self.surfaces.items()}}

    def select_surface(self, surface):
        with self.lock:
            if self.active is not None:
                raise RuntimeError("진행 중인 탐색을 초기화한 뒤 표면을 바꿀 수 있습니다.")
            if surface not in self.surfaces:
                raise ValueError("선택한 표면이 없습니다.")
            if surface != self.surface:
                config = self._surface_config(surface)
                scene = self._describe_episode(self._episode(config))
                self.reset()
                self.config, self.scene, self.surface = config, scene, surface
            return self.scene_payload()


class PipelineSimulator(ExplorationSimulator):
    """The main experiment's pipeline condition, using one synthetic dome scene."""

    def __init__(self, config, cpu_runtime, *, demo=False):
        without_perception = next(item["override"] for item in config["priors"] if item["name"] == "no_a")
        episode_config = deepcopy({**config["base"], **without_perception})
        # Keep the same prefix as the experiment so scene generation matches the CLI.
        scene_count = min(3, int(episode_config["n_scenes"]))
        if scene_count < 1 or episode_config["budget"] < 1:
            raise ValueError("통합 보기에는 장면과 양수 접촉 횟수가 필요합니다.")
        episode_config.update(n_scenes=scene_count, seed=config["seeds"][0], scene_seed=config["scene_seed"])
        if demo:
            episode_config["policy"].setdefault("params", {}).update(
                uncertainty_top_fraction=.10, boundary_top_fraction=.10,
                boundary_min_probability=.20, exclude_last_neighbors=True, boundary_prioritize_abnormal=True)
            episode_config.pop("contact_region", None)
            episode_config["tissue"].setdefault("params", {}).update(fixed_support="sides",
                                                                    tetrahedralization="checkerboard")
            episode_config["prediction_head"]["subset_mapper"] = deepcopy(episode_config["mapper"])
            episode_config["boundary_from_report"] = "probability_only"
            episode_config["press"]["retry_infeasible_contacts"] = True
        self.demo = demo
        self._reference_bias = {}
        super().__init__(episode_config, cpu_runtime)
        self.scene.update(pipeline=True, scene_id=self.scene_id, n_inclusions=self.n_inclusions,
                          n_contact_candidates=self.n_contact_candidates,
                          fixed_rim=demo,
                          calibrated_report="detection" in self.scene["initial_map"])

    def _episode(self):
        episode = Episode(self.config)
        scene = episode.scenes[-1]
        if self.demo:
            scene = self._demo_scene(episode.mesh, scene)
        self.scene_id = scene.scene_id
        self.n_inclusions = len(scene.inclusions)
        episode.reset(scene)
        if self.demo:
            self.n_contact_candidates = len(episode.policy.contact_candidates(episode.smap, episode.mesh))
            self._set_reference_calibration(episode)
        else:
            self.n_contact_candidates = int(episode.region.allowed_vertices.sum()) if episode.region else episode.mesh.n_vertices
        return episode

    def _set_reference_calibration(self, episode):
        reference = homogeneous_scene(episode.mesh)
        tissue = registry.build("tissue", self.config["tissue"], seed=self.config["seed"])
        tissue.reset(reference, episode.mesh)

        def reference_observation(vertex):
            result = tissue.press(PressCommand(reference.scene_id, vertex, episode.max_depth_m, episode.max_force_N))
            estimate = episode.estimator(result)
            shape = np.log(result.force_N[1:3] / result.force_N[3])
            return estimate.logE_hat - reference.background_logE, shape

        episode.head.use_reference_calibration(reference_observation, self._reference_bias)

    @staticmethod
    def _demo_scene(mesh, scene):
        # Place the three spheres away from the fixed side walls.
        # Each row is vertex ID, radius (m), depth to sphere top (m), and stiffness ratio.
        placements = [(64, .0055, .0035, 5), (145, .0050, .0035, 6)]
        gt_logE = np.full(mesh.n_vertices, scene.background_logE)
        gt_abnormal = np.zeros(mesh.n_vertices, dtype=bool)
        inclusions = []
        for vertex, radius, depth, ratio in placements:
            center = mesh.vertices[vertex] - mesh.normals[vertex] * (depth + radius)
            inclusion = Inclusion(center, radius, float(scene.background_logE + np.log10(ratio)))
            inclusions.append(inclusion)
            affected = ray_hits_inclusion(mesh, inclusion, max_dist_m=.025)
            gt_abnormal |= affected
            gt_logE[affected] = np.maximum(gt_logE[affected], inclusion.logE)
        # The benchmark uses 12000–12099. Use a new ID for the GUI geometry.
        return replace(scene, scene_id=12102, inclusions=inclusions, gt_abnormal=gt_abnormal, gt_logE=gt_logE)

    def _map(self, episode):
        report = episode.report_map()
        payload = {
            **map_payload(episode.smap),
            "dice": dice(report.p_abnormal > 0.5, episode.scene.gt_abnormal),
            "rmse": logE_rmse(report, episode.scene),
        }
        if episode.head is not None:
            payload.update(detection=report.p_abnormal.tolist(), corrected_logE=report.mean_logE.tolist())
            if episode.head.calibrated_count is not None:
                payload["calibrated_contacts"] = episode.head.calibrated_count
        return payload
