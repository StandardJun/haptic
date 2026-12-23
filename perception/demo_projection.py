"""Ground-truth 2D mask -> existing dome-mesh candidates, with an occluder.

Run: py -3.11 -X utf8 -m perception.demo_projection
Outputs: results/perception_projection/{projection.png,projection.npz,config.yaml,summary.json}
No trained vision model, Open3D, contract edits, or changes to the other modules are needed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from haptic.contracts import SurfaceMesh
from perception.baseline import make_dome_mesh
from perception.camera import MaskTransform, PinholeCamera
from perception.mock import adjacency_from_faces
from perception.projection import map_mask_to_mesh
from perception.raycast import render_scene


def make_occluder(camera):
    """A rectangular camera-facing plate, closer than the target dome."""
    w, h = camera.width, camera.height
    pixels = np.array([[0.53 * w, 0.28 * h], [0.69 * w, 0.28 * h],
                       [0.69 * w, 0.75 * h], [0.53 * w, 0.75 * h]])
    z = 0.70 * np.linalg.norm(camera.centre_world - np.array([0.0, 0.0, -0.004]))
    xyz = camera.ray_directions(pixels) * z
    R, t = camera.T_cw[:3, :3], camera.T_cw[:3, 3]
    vertices = (xyz - t) @ R
    faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
    normals = np.tile(-R[2], (4, 1))
    return SurfaceMesh("projection_occluder", vertices.astype(np.float64), faces,
                       normals, adjacency_from_faces(faces, 4))


def _plot(out, mesh, occluder, camera, rendered, mask, transform, region):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    rgb = np.full((*rendered.depth_m.shape, 3), 0.94)
    light = np.array([0.2, -0.3, 1.0])
    light /= np.linalg.norm(light)
    for gid, surface, colour in ((0, mesh, [0.82, 0.30, 0.27]), (1, occluder, [0.20, 0.36, 0.65])):
        triangles = surface.vertices[surface.faces]
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        shade = 0.65 + 0.35 * np.clip(normal @ light, 0, 1)
        hit = rendered.geometry_id == gid
        rgb[hit] = np.asarray(colour) * shade[rendered.face_id[hit], None]

    fig = plt.figure(figsize=(14.4, 4.9), layout="constrained")
    ax = fig.add_subplot(131)
    ax.imshow(rgb)
    ids = region.vertex_ids
    ax.scatter(region.uv[ids, 0], region.uv[ids, 1], s=5, c="#25d275", label="Allowed vertices")
    x0, y0, x1, y1 = transform.crop_xyxy
    ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, ec="#00bcd4", lw=1.6, label="Input ROI"))
    ax.set(title="1. Synthetic RGB + projected candidates", xlabel="u [px]", ylabel="v [px]")
    ax.legend(loc="lower left", fontsize=8)

    ax = fig.add_subplot(132)
    ax.imshow(mask, cmap="gray", vmin=0, vmax=1)
    ax.scatter(region.mask_uv[ids, 0], region.mask_uv[ids, 1], s=5, c="#25b96b")
    ax.set(title="2. GT mask after crop / resize / padding", xlabel="mask u [px]", ylabel="mask v [px]")

    ax = fig.add_subplot(133, projection="3d")
    V = mesh.vertices * 1000
    surface = Poly3DCollection(V[mesh.faces], facecolor="#d8d9dc", edgecolor="#777777", linewidth=0.15, alpha=0.20)
    ax.add_collection3d(surface)
    for select, colour, label in ((~region.visible, "#8d97a7", "Hidden / outside view"),
                                  (region.visible & ~region.allowed_vertices, "#e8a032", "Visible / outside mask"),
                                  (region.allowed_vertices, "#14965b", "Allowed")):
        ax.scatter(*V[select].T, s=7, c=colour, label=label, depthshade=False)
    ax.auto_scale_xyz(V[:, 0], V[:, 1], V[:, 2])
    ax.set_box_aspect(np.maximum(np.ptp(V, axis=0), 1.0), zoom=0.85)
    ax.view_init(elev=35, azim=-55)
    ax.set(title=f"3. Original mesh IDs: {len(ids)} / {len(V)} allowed", xlabel="X [mm]", ylabel="Y [mm]")
    # 3D axis-label extents can escape Matplotlib's tight bbox; anchor Z inside.
    ax.text2D(0.93, 0.53, "Z [mm]", transform=ax.transAxes, rotation=90, fontsize=9,
              ha="center", va="center")
    ax.set_zticks([-15, -10, -5, 0])
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper left", fontsize=7)
    fig.suptitle("Geometry validation only: ground-truth mask, fixed camera, no learned model", fontsize=12)
    fig.savefig(out / "projection.png", dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def run_demo(out_dir=Path("results/perception_projection"), *, n=31, width=400, height=320):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mesh = make_dome_mesh(n=n)
    original_vertices, original_faces = mesh.vertices.copy(), mesh.faces.copy()
    camera = PinholeCamera.look_at([0.045, -0.065, 0.11], [0, 0, -0.004],
                                   width=width, height=height, focal_px=1.3 * width)
    occluder = make_occluder(camera)
    rendered = render_scene((mesh, occluder), camera)
    source_mask = rendered.geometry_id == 0
    transform = MaskTransform((height, width),
                              (int(0.16 * width), int(0.12 * height), int(0.87 * width), int(0.90 * height)),
                              (192, 224), (16, 12, 16, 12))
    mask = transform.apply_nearest(source_mask)
    region = map_mask_to_mesh(mesh, camera, mask, transform=transform, occluders=(occluder,))
    take = region.in_frame & region.in_mask
    restored = transform.mask_to_source(region.mask_uv[take])
    roundtrip_error = float(np.max(np.abs(restored - region.uv[take]))) if take.any() else 0.0
    depth_error = float(np.max(np.abs(region.first_hit_depth_m[region.visible] - region.camera_depth_m[region.visible]))) if region.visible.any() else 0.0
    assert np.array_equal(mesh.vertices, original_vertices) and np.array_equal(mesh.faces, original_faces)
    assert not np.any(region.allowed_vertices & ~region.visible)
    assert roundtrip_error < 1e-9

    summary = {
        "status": region.status, "mesh_id": mesh.mesh_id, "n_vertices": mesh.n_vertices,
        "in_frame": int(region.in_frame.sum()), "visible_vertices": int(region.visible.sum()),
        "allowed_vertices": int(region.allowed_vertices.sum()),
        "visible_but_excluded": int((region.visible & ~region.allowed_vertices).sum()),
        "visible_outside_roi": int((region.visible & ~region.in_mask).sum()),
        "occluded_in_frame": int((region.in_frame & ~region.visible).sum()),
        "hidden_or_outside_view": int((~region.visible).sum()),
        "max_coordinate_roundtrip_error_px": roundtrip_error,
        "max_visible_depth_error_m": depth_error,
        "mesh_indices_preserved": True, "learned_model_used": False,
    }
    config = {
        "seed": 0, "geometry_only": True, "mesh": {"name": "dome", "n": n, "size_m": 0.06, "curvature_radius_m": 0.06},
        "camera": {"width": width, "height": height, "K": camera.K.tolist(), "T_cw": camera.T_cw.tolist(),
                   "pixel_convention": "integer pixel centres; camera +X right, +Y down, +Z forward", "depth_unit": "optical Z in metres"},
        "transform": {"crop_xyxy": list(transform.crop_xyxy), "resized_shape": list(transform.resized_shape), "padding_ltrb": list(transform.padding)},
        "mask_source": "first-hit geometry_id == 0", "threshold": 0.5, "visibility_tolerance_m": 1e-6,
        "occluder": {"screen_rect_fraction": [0.53, 0.28, 0.69, 0.75], "depth_fraction": 0.70},
        "versions": {"numpy": np.__version__, "pyyaml": yaml.__version__},
    }
    np.savez_compressed(out / "projection.npz", mesh_id=np.array(mesh.mesh_id),
                        vertex_id=np.arange(mesh.n_vertices), vertices=mesh.vertices,
                        faces=mesh.faces, normals=mesh.normals, K=camera.K, T_cw=camera.T_cw,
                        occluder_vertices=occluder.vertices, occluder_faces=occluder.faces,
                        source_mask=source_mask, mask=mask,
                        rendered_depth_m=rendered.depth_m, rendered_geometry_id=rendered.geometry_id,
                        uv=region.uv, mask_uv=region.mask_uv, camera_depth_m=region.camera_depth_m,
                        first_hit_depth_m=region.first_hit_depth_m, in_frame=region.in_frame,
                        in_mask=region.in_mask, visible=region.visible,
                        probability=region.probability, allowed_vertices=region.allowed_vertices)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot(out, mesh, occluder, camera, rendered, mask, transform, region)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/perception_projection"))
    parser.add_argument("--n", type=int, default=31)
    parser.add_argument("--width", type=int, default=400)
    parser.add_argument("--height", type=int, default=320)
    args = parser.parse_args()
    summary = run_demo(args.out, n=args.n, width=args.width, height=args.height)
    print(json.dumps(summary, indent=2))
    print(f"Output: {args.out.resolve()}")


if __name__ == "__main__":
    main()
