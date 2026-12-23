"""Render public AMOS label-map surfaces in the HAPTIC pinhole simulator."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from haptic.contracts import SurfaceMesh
from perception.amos_assets import ROOT, SEED
from perception.camera import PinholeCamera
from perception.demo_projection import make_occluder
from perception.dsad_data import target_label
from perception.mock import adjacency_from_faces
from perception.raycast import render_scene

ORGANS = ("liver", "spleen", "pancreas", "stomach")
VIEWS = ((0.30, 1.0, 0.48), (-0.48, 0.83, 0.78))  # directions in patient RAS
NOVEL_VIEWS = ((0.70, 0.64, 0.26), (-0.05, 0.64, 0.84))
LIGHTS = {"front": (0.06, -0.20, -1.0), "side": (-0.75, -0.25, -0.63)}
WIDTH, HEIGHT, FOCAL = 416, 320, 370.0


def load_mesh(path):
    with np.load(path) as data:
        faces = data["faces"]
        vertices = data["vertices"]
        return SurfaceMesh(path.stem, vertices, faces, data["normals"],
                           adjacency_from_faces(faces, len(vertices)))


def extract_mesh(labels, bounds, value, affine, path):
    """Low-pass an organ in voxel coordinates, extract its surface and preserve SI scale."""
    from nibabel.affines import apply_affine, voxel_sizes
    from skimage.measure import marching_cubes

    spacing = voxel_sizes(affine)
    offset = np.array([s.start for s in bounds])
    organ = labels[bounds] == value
    # Around 28 samples along the longest dimension before triangulation.
    cell_mm = max(3.0, max(np.array(organ.shape) * spacing) / 28)
    stride = np.maximum(1, np.rint(cell_mm / spacing).astype(int))
    pad = 2 * stride
    padded = np.pad(organ.astype(np.float32), [(int(p), int(p)) for p in pad])
    smooth = ndimage.gaussian_filter(padded, sigma=stride * 0.42)
    coarse = smooth[tuple(slice(None, None, int(step)) for step in stride)]
    points, faces, _, _ = marching_cubes(coarse, level=0.5, allow_degenerate=False)
    world = apply_affine(affine, points * stride + offset - pad) / 1000.0
    centre = (world.max(axis=0) + world.min(axis=0)) / 2
    vertices = world - centre
    faces = np.array(faces, dtype=np.int64)
    triangles = vertices[faces]
    face_normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    if np.einsum("ij,ij->", triangles[:, 0], face_normals) < 0:
        faces = faces[:, ::-1].copy()
        face_normals *= -1
    normals = np.zeros_like(vertices)
    for column in faces.T:
        np.add.at(normals, column, face_normals)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    np.savez_compressed(path, vertices=vertices, faces=faces, normals=normals,
                        centre_ras_m=centre, nifti_affine_mm=affine, voxel_stride=stride)
    mesh = load_mesh(path)
    mesh.validate()
    return mesh


def shade(mesh, camera, hit, seed, light_name, *, albedo_gain=1.0, specular_gain=1.0,
          background_gain=1.0):
    """Use smooth mesh normals, continuous surface grain, a wet highlight and tissue backdrop.

    Material/lighting draws are shared across organ classes. RGB contains no class,
    stiffness, vertex labels, bounding box or highlighted target edges.
    """
    rng = np.random.default_rng(seed)
    y, x = np.indices(hit.depth_m.shape)
    u, v = (x-camera.K[0, 2])/camera.width, (y-camera.K[1, 2])/camera.height
    phases = rng.uniform(0, 2*np.pi, 5)
    grain = np.sin(8*u + 9*v + phases[0]) * np.cos(14*v + phases[1])
    folds = np.cos(19*v + 5*np.sin(6*u + phases[2]))
    background = 0.78 + 0.12*grain + 0.06*folds
    rgb = background[..., None] * np.array([147., 78., 70.]) * background_gain
    selected = hit.geometry_id == 0
    uv = np.column_stack([x[selected], y[selected]])
    xyz_camera = camera.ray_directions(uv) * hit.depth_m[selected, None]
    rotation, translation = camera.T_cw[:3, :3], camera.T_cw[:3, 3]
    xyz = (xyz_camera - translation) @ rotation
    faces = mesh.faces[hit.face_id[selected]]
    a, b, c = mesh.vertices[faces].transpose(1, 0, 2)
    e1, e2, delta = b-a, c-a, xyz-a
    dot = lambda p, q: np.einsum("ij,ij->i", p, q)
    d11, d22, d12 = dot(e1, e1), dot(e2, e2), dot(e1, e2)
    det = d11*d22 - d12*d12
    wb = (d22*dot(delta, e1) - d12*dot(delta, e2)) / det
    wc = (d11*dot(delta, e2) - d12*dot(delta, e1)) / det
    weights = np.column_stack([1-wb-wc, wb, wc])
    normals = np.einsum("ij,ijk->ik", weights, mesh.normals[faces])
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
    light = np.array(LIGHTS[light_name]) @ rotation
    light /= np.linalg.norm(light)
    half = light + (camera.centre_world - xyz) / np.linalg.norm(camera.centre_world - xyz, axis=1, keepdims=True)
    half /= np.linalg.norm(half, axis=1, keepdims=True)
    diffuse = 0.51 + 0.56*np.maximum(0, normals @ light)
    specular = 100*np.maximum(0, dot(normals, half))**30
    sx, sy, sz = xyz.T
    grain = (1 + 0.05*np.sin(250*sx + 90*sz + phases[3]) * np.cos(180*sy)
             + 0.03*np.sin(600*sy + 240*sz + phases[4]))
    albedo = rng.uniform([145, 59, 55], [183, 84, 77])
    rgb[selected] = (diffuse*grain)[:, None] * (albedo * albedo_gain) + specular[:, None] * specular_gain
    plate = hit.geometry_id == 1
    rgb[plate] = np.array([118, 113, 108]) * (0.84 + 0.18*np.cos(35*u[plate]))[:, None]
    vignette = np.clip(1.04 - 0.50*(u*u + v*v), 0.65, 1)
    return np.clip(rgb*vignette[..., None] + rng.normal(0, 1.4, (camera.height, camera.width, 1)), 0, 255).astype(np.uint8)


def render_asset(out, split, subject, organ, mesh, seed, *, views=VIEWS, distance_factor=1.45):
    rows = []
    mesh_path = f"meshes/{mesh.mesh_id}.npz"
    extent = np.linalg.norm(np.ptp(mesh.vertices, axis=0))
    for view, direction in enumerate(views):
        eye = np.asarray(direction) / np.linalg.norm(direction) * (distance_factor * extent)
        camera = PinholeCamera.look_at(eye, np.zeros(3), width=WIDTH, height=HEIGHT, focal_px=FOCAL)
        clear_pixels = None
        for blocked in (False, True):
            surfaces = [mesh, make_occluder(camera)] if blocked else [mesh]
            ray = render_scene(surfaces, camera)
            target = ray.geometry_id == 0
            count = int(target.sum())
            if not blocked:
                clear_pixels = count
            if count == 0 or (blocked and count >= clear_pixels):
                raise ValueError(f"Invalid visibility condition for {mesh.mesh_id}, view {view}")
            stem = f"{mesh.mesh_id}_v{view}_{'occluded' if blocked else 'clear'}"
            geometry = f"frames/{stem}.npz"
            mask_path = f"frames/{stem}_mask.png"
            np.savez_compressed(out / geometry, depth_m=ray.depth_m.astype(np.float32),
                                geometry_id=ray.geometry_id.astype(np.int8), face_id=ray.face_id.astype(np.int32),
                                K=camera.K, T_cw=camera.T_cw)
            Image.fromarray(target.astype(np.uint8)*255).save(out / mask_path)
            for light in LIGHTS:
                rgb = shade(mesh, camera, ray, seed, light)
                sample = f"{stem}_{light}"
                rgb_path = f"frames/{sample}.png"
                Image.fromarray(rgb).save(out / rgb_path)
                rows.append(dict(sample=sample, split=split, subject=subject, organ=organ,
                                 label=target_label(organ), view=view, light=light, occluded=blocked,
                                 occluded_fraction=1-count/clear_pixels, rgb=rgb_path, mask=mask_path,
                                 geometry=geometry, mesh=mesh_path, material_seed=seed))
    return rows


def generate(root=ROOT, out=None, *, training=False, novel_views=False, testing=False):
    import nibabel as nib

    root = Path(root)
    if training and (novel_views or testing):
        raise ValueError("Independent evaluation conditions cannot be used for training")
    default_dir = "rendered_train" if training else "rendered_novel_views" if novel_views else "rendered"
    if testing:
        default_dir = "rendered_test_novel_views" if novel_views else "rendered_test"
    out = Path(out or root / default_dir)
    reserved = {"rendered_train", "rendered_novel_views", "rendered", "rendered_test", "rendered_test_novel_views"} - {default_dir}
    if out.resolve() in {(root / name).resolve() for name in reserved}:
        raise ValueError("Use separate output directories for each render configuration")
    for folder in ("frames", "meshes"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "splits.json").read_text())
    sources = json.loads((root / ("test_sources.json" if testing else "train_sources.json" if training else "sources.json")).read_text())
    meta = json.loads((root / "dataset.json").read_text())
    values = {organ: int(key) for key, organ in meta["labels"].items()}
    ids = [s for group in plan["splits"].values() for s in group]
    if len(ids) != len(set(ids)):
        raise ValueError("Overlapping AMOS splits")
    rows = []
    splits = ("train",) if training else ("validation",) if novel_views else ("development", "validation")
    if testing:
        splits = ("test",)
    views, distance, seed_offset = (NOVEL_VIEWS, 1.20, 10000) if novel_views else (VIEWS, 1.45, 0)
    for split in splits:
        for subject in plan["splits"][split]:
            path = root / f"{subject}.nii.gz"
            if hashlib.sha256(path.read_bytes()).hexdigest() != sources[path.name]["sha256"]:
                raise ValueError(f"AMOS source hash mismatch: {subject}")
            image = nib.load(path)
            if image.header.get_xyzt_units()[0] != "mm":
                raise ValueError("Expected AMOS affine in millimetres")
            labels = np.asanyarray(image.dataobj)
            bounds = ndimage.find_objects(labels)
            for organ in (("liver",) if split == "development" else ORGANS):
                value = values[organ]
                mesh = extract_mesh(labels, bounds[value-1], value, image.affine,
                                    out / "meshes" / f"{subject}_{organ}.npz")
                rows.extend(render_asset(out, split, subject, organ, mesh, SEED + seed_offset + int(subject[-4:]),
                                         views=views, distance_factor=distance))
            print(subject, len(rows), flush=True)
    manifest = {"seed": SEED, "source": plan, "sources": sources, "source_licence": meta["licence"],
                "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "rows": rows}
    if novel_views:
        manifest["novel_camera"] = {"directions_ras": views, "distance_over_mesh_extent": distance,
                                    "material_seed_offset": seed_offset}
    tmp = out / "manifest.tmp"
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(out / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train", action="store_true", help="Render the independently reserved training cases")
    group.add_argument("--novel-views", action="store_true", help="Render unseen directions and distance on validation shapes")
    parser.add_argument("--test", action="store_true", help="Render the four held-out patients")
    args = parser.parse_args()
    generate(args.root, args.out, training=args.train, novel_views=args.novel_views, testing=args.test)
