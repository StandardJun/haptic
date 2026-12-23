"""Run one calibrated AMOS RGB frame through A's mask and B's organ FEM."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter
import zipfile

import numpy as np
from PIL import Image
import yaml

from perception.camera import PinholeCamera
from perception.compare_fem_reconstruction import B_REF, OUTPUT, RENDER, SAMPLE, save_inputs, write_json
from perception.projection import mesh_visibility
from perception.render_organ_rgb import load_mesh
from perception.vision_cache import sha256


FROZEN = Path("results/perception_detection/dense_seed311/final_comparison/frozen.json")
DEMO_OUTPUT = OUTPUT.parent / "demo_rgb_to_fem"
FEM_DEPENDENCIES = OUTPUT.parent / "dependencies"


def predict(rgb, device_name):
    import torch

    from perception.organ_detector import FullFrameOrgans, MAX_BOXES, SCORE_THRESHOLD

    lock = json.loads(FROZEN.read_text(encoding="utf-8"))
    if (lock["test_used_for_selection"] or lock["max_candidates"] != MAX_BOXES
            or lock["score_threshold"] != SCORE_THRESHOLD):
        raise ValueError("The model selection does not match the frozen demo settings")
    selected = lock["candidates"][lock["selected"]]
    # The selection record was saved on Windows; the paths are repository-relative.
    detector, segmenter = (Path(value.replace("\\", "/"))
                           for value in (selected["detector"], lock["fixed_segmenter"]))
    if sha256(detector) != selected["sha256"]:
        raise ValueError(f"Detector checksum mismatch: {detector}")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device_name == "auto" else device_name
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Run with --device cpu")
    torch.set_num_threads(2)
    model = FullFrameOrgans(detector, segmenter, device, combine_class_evidence=selected["fused"])
    if model.segmenter_sha != lock["fixed_segmenter_sha256"]:
        raise ValueError(f"Segmenter checksum mismatch: {segmenter}")
    inference_started = perf_counter()
    predictions = model.predict(rgb)
    elapsed = perf_counter() - inference_started
    if not predictions or predictions[0]["label"] != "liver" or not predictions[0]["mask"].any():
        label = predictions[0]["label"] if predictions else "no detection"
        raise ValueError(f"Expected a nonempty liver mask in the first candidate; got {label}")
    return predictions[0], {
        "device": device, "inference_seconds": elapsed, "detector": lock["selected"],
        "detector_sha256": selected["sha256"], "segmenter_sha256": model.segmenter_sha,
        "proposals": len(predictions), "torch_version": str(torch.__version__),
    }


def fem_environment(dependencies):
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    if dependencies is not None:
        inherited = env.get("PYTHONPATH")
        env["PYTHONPATH"] = os.pathsep.join([str(dependencies), *([inherited] if inherited else [])])
    return env


def run_b(out, vertex, interpreter, dependencies):
    """Give the demo's files to the team's pinned B implementation in a child process."""
    commit = subprocess.check_output(["git", "rev-parse", B_REF], text=True).strip()
    settings = yaml.safe_load(subprocess.check_output(
        ["git", "show", f"{commit}:configs/contact_organ.yaml"]))
    settings.update(mesh_path=str(out / "mesh.npz"), region_path=str(out / "region.npz"),
                    organ="liver", vertex_id=vertex, background_E_Pa=5720., prior_path=None, inclusion=None)
    config = out / "b_input.yaml"
    config.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    src = ("contact", "haptic", "perception/__init__.py", "perception/mock.py")
    archive = subprocess.check_output(["git", "archive", "--format=zip", commit, *src])
    env = fem_environment(dependencies)
    worker = """
import sys
from pathlib import Path
import yaml
from contact.run_organ import run

settings = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
run(settings, Path(sys.argv[2]), rerun=True)
"""
    log = out / "b_solve.log"
    with TemporaryDirectory(prefix="haptic-demo-b-") as tmp:
        with zipfile.ZipFile(io.BytesIO(archive)) as extracted:
            extracted.extractall(tmp)
        with log.open("w", encoding="utf-8") as file:
            status = subprocess.run([str(interpreter), "-c", worker, str(config), str(out / "B")],
                                    cwd=tmp, env=env, stdout=file, stderr=subprocess.STDOUT)
    if status.returncode:
        raise RuntimeError(f"B FEM failed with exit code {status.returncode}. Details: {log}")
    return commit


def run_episode(out, organ, budget, interpreter, dependencies):
    """Run the checkout's D policy, B contact model, and C mapper on A's export."""
    root = Path(__file__).resolve().parents[1]
    contact = yaml.safe_load((root / "configs/contact_organ.yaml").read_text(encoding="utf-8"))
    config = {
        "name": "rgb_to_organ_fem",
        "seed": contact["seed"],
        "n_scenes": 1,
        "budget": budget,
        "validate": True,
        "mesh": {"name": "organ_npz", "params": {"path": str(out / "mesh.npz")}},
        "contact_region": {"path": str(out / "region.npz")},
        "prior": {"name": "segformer_prior", "params": {"domain": "sim"}},
        "scenes": {"name": "mock_scenes", "params": {
            "organs": [organ], "max_inclusions": 0, "atypical_frac": 0.0, "table_sd_scale": 0.0,
        }},
        "tissue": {"name": "fem_organ", "params": {
            **contact["fem"], **contact["contact_probe"], "n_samples": contact["frames"],
        }},
        "estimator": "hertz_ls",
        "mapper": {"name": "graph_gp", "params": {"n_modes": 60}},
        "policy": "gp_straddle",
        "press": {key: contact[key] for key in ("max_depth_m", "max_force_N")},
    }
    config_path = out / "episode_input.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    subprocess.run(
        [str(interpreter), "-m", "explore.run_episode", "--config", str(config_path),
         "--out", str(out / "episode")],
        cwd=root, env=fem_environment(dependencies), check=True,
    )


def plot(out, rgb, detection, mesh, uv, view_depth, allowed, vertex, depth, force):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
    image, mask_view, contact_view, curve = axes
    image.imshow(rgb)
    image.set_title("Generated RGB")

    mask_view.imshow(rgb)
    mask = detection["mask"]
    tint = np.zeros((*mask.shape, 4))
    tint[mask] = (.16, .86, .72, .41)
    mask_view.imshow(tint)
    x0, y0, x1, y1 = detection["box"]
    mask_view.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1, ec="#82f4dd"))
    mask_view.set_title(f"A | Predicted {detection['label']} mask")

    faces = mesh.faces[np.all(view_depth[mesh.faces] > 0, axis=1)]
    faces = faces[np.argsort(-view_depth[faces].mean(axis=1))]
    contact_view.add_collection(PolyCollection(uv[faces], facecolors="#e5e9ed", edgecolors="#a4afb9", linewidths=.2))
    contact_view.scatter(*uv[allowed].T, s=4, color="#008f84", label=f"{allowed.sum()} allowed")
    contact_view.scatter(*uv[vertex], s=98, color="#ffbd57", edgecolor="#263238", lw=1.,
                         marker="*", zorder=4, label=f"Vertex {vertex}")
    contact_view.set_title("A | Contact on AMOS mesh")
    contact_view.set(xlim=(-.5, rgb.width - .5), ylim=(rgb.height - .5, -.5), aspect="equal")
    contact_view.legend(loc="lower right", fontsize=8, markerscale=1.1)

    curve.plot(depth * 1000, force * 1000, marker="o", ms=4, color="#17729c")
    curve.set(title="B | FEM force response", xlabel="Indentation (mm)", ylabel="Force (mN)")
    curve.grid(alpha=.23)
    curve.text(.05, .95, f"{depth[-1]*1000:.2f} mm → {force[-1]*1000:.3f} mN",
               transform=curve.transAxes, va="top")
    for ax in (image, mask_view, contact_view):
        ax.set_axis_off()
    fig.suptitle("HAPTIC · RGB-guided simulation on an existing AMOS liver surface", fontsize=14)
    fig.savefig(out / "demo.png", dpi=170)
    plt.close(fig)


def demo(out, device, interpreter, dependencies, *, episode_contacts=None):
    started = perf_counter()
    manifest = json.loads((RENDER / "manifest.json").read_text(encoding="utf-8"))["rows"]
    scene = next(row for row in manifest if row["sample"] == SAMPLE)
    if scene["organ"] != "liver" or scene["occluded"]:
        raise ValueError("The fixed demonstration expects the unobstructed AMOS liver frame")
    rgb_path, mesh_path = RENDER / scene["rgb"], RENDER / scene["mesh"]
    with Image.open(rgb_path) as image:
        rgb = image.convert("RGB")
    rgb.save(out / "input_rgb.png")
    print("A: running full-frame organ inference", flush=True)
    detection, vision = predict(rgb, device)
    print("A: mapping the predicted mask to visible AMOS vertices", flush=True)
    mesh = load_mesh(mesh_path)
    with np.load(RENDER / scene["geometry"], allow_pickle=False) as calibration:
        camera = PinholeCamera(rgb.width, rgb.height, calibration["K"], calibration["T_cw"])
    visibility = mesh_visibility(mesh, camera)
    allowed = visibility.project_mask(detection["mask"]).allowed_vertices
    vertices = np.flatnonzero(allowed)
    if not len(vertices):
        raise ValueError("No visible mesh vertex is inside A's predicted liver mask")
    vertex = int(vertices[np.argmax(mesh.vertices[vertices, 2])])
    Image.fromarray(detection["mask"].astype(np.uint8) * 255).save(out / "predicted_mask.png")
    save_inputs(out, mesh, allowed)
    write_json(out / "prediction.json", {
        **{name: value for name, value in detection.items() if name != "mask"}, **vision,
        "sample": SAMPLE, "input_rgb_sha256": sha256(rgb_path), "amos_mesh_sha256": sha256(mesh_path),
        "mesh_id": mesh.mesh_id, "visible_vertices": int(visibility.visible.sum()),
        "allowed_vertices": int(allowed.sum()), "selected_vertex": vertex,
        "selection_rule": "highest world-Z among visible points inside the predicted mask",
        "selected_xyz_m": mesh.vertices[vertex].tolist(), "selected_pixel_uv": visibility.uv[vertex].tolist(),
    })
    if episode_contacts is not None:
        run_episode(out, detection["label"], episode_contacts, interpreter, dependencies)
        return
    print(f"B: solving vertex {vertex} from {len(vertices)} allowed contact points", flush=True)
    b_commit = run_b(out, vertex, interpreter, dependencies)
    b = json.loads((out / "B/summary.json").read_text(encoding="utf-8"))
    depth, force = np.loadtxt(out / "B/curve.csv", delimiter=",", skiprows=1, ndmin=2).T
    if (b["config"]["vertex_id"] != vertex or not np.isfinite(depth).all() or not np.isfinite(force).all()
            or not np.all(np.diff(depth) > 0) or force[-1] <= 0):
        raise ValueError("B did not return a valid force-displacement curve for A's target")
    plot(out, rgb, detection, mesh, visibility.uv, visibility.depth, allowed, vertex, depth, force)
    write_json(out / "summary.json", {
        "sample": SAMPLE, "organ": detection["label"], "allowed_vertices": int(allowed.sum()),
        "selected_vertex": vertex, "b_commit": b_commit, "depth_samples": len(depth),
        "final_depth_mm": float(depth[-1] * 1000), "final_force_mN": float(force[-1] * 1000),
        "apparent_E_kPa": 10 ** b["observation"]["logE_hat"] / 1000,
        "detector_device": vision["device"], "model_inference_seconds": vision["inference_seconds"],
        "b_solve_seconds": b["solve_seconds"], "total_seconds": perf_counter() - started,
    })
    print(f"Success: {depth[-1]*1000:.3f} mm, {force[-1]*1000:.3f} mN", flush=True)
    print(f"Figure: {out / 'demo.png'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEMO_OUTPUT, help="Parent directory for fresh demo runs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--fem-python", type=Path,
                        help="Interpreter with the team's B requirements")
    parser.add_argument("--fem-dependencies", type=Path)
    parser.add_argument("--episode-contacts", type=int,
                        help="Run the checkout's FEM, graph GP, and region-aware policy with this contact budget")
    args = parser.parse_args()
    if args.episode_contacts is not None and args.episode_contacts < 1:
        parser.error("--episode-contacts must be positive")
    interpreter = (args.fem_python or Path(sys.executable)).expanduser().absolute()
    dependencies = args.fem_dependencies
    if dependencies is None and args.fem_python is None and FEM_DEPENDENCIES.is_dir():
        dependencies = FEM_DEPENDENCIES
    if dependencies is not None:
        dependencies = dependencies.expanduser().resolve()
    if dependencies is not None and not dependencies.is_dir():
        parser.error(f"FEM dependency directory does not exist: {dependencies}")
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(prefix="run-", dir=args.out.resolve()))
    print(f"Run directory: {out}", flush=True)
    try:
        demo(out, args.device, interpreter, dependencies, episode_contacts=args.episode_contacts)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        write_json(out / "failure.json", {"error": str(exc)})
        parser.exit(1, f"{exc}\nRun directory: {out}\n")


if __name__ == "__main__":
    main()
