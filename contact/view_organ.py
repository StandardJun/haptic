"""Actual imported-organ FEM snapshots: cutaway, material section and forces."""
from __future__ import annotations

import io
import json
from pathlib import Path
import numpy as np

from contact.fem import _frame
from contact.mock import hertz_force
from contact.view_fem import boundary_faces, write_html


def section_polygons(vertices, cells, displacement, origin, frame):
    """Exact intersections with the REFERENCE probe x-z plane, P1 interpolation."""
    local = (vertices-origin) @ frame
    polygons, motion, parents = [], [], []
    xyz = local[cells]
    selected = np.flatnonzero((xyz[:, :, 1].min(axis=1) < 0) & (xyz[:, :, 1].max(axis=1) >= 0))
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    for parent in selected:
        tet = cells[parent]
        points, u = [], []
        for i, j in edges:
            a, b = local[tet[i]], local[tet[j]]
            if (a[1] < 0) == (b[1] < 0):
                continue
            t = -a[1]/(b[1]-a[1])
            points.append((1-t)*a+t*b)
            u.append(((1-t)*displacement[:, tet[i]]+t*displacement[:, tet[j]]) @ frame)
        points, u = np.asarray(points), np.stack(u, axis=1)
        _, ids = np.unique(np.round(points, 13), axis=0, return_index=True)
        if len(ids) < 3:
            continue
        points, u = points[ids], u[:, ids]
        center = points.mean(axis=0)
        order = np.argsort(np.arctan2(points[:, 2]-center[2], points[:, 0]-center[0]))
        polygons.append(points[order][:, [0, 2]]*1000)
        motion.append(u[:, order][:, :, [0, 2]]*1000)
        parents.append(parent)
    return polygons, motion, np.array(parents)


def export(data, folder, html=False, gif=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Circle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from PIL import Image

    folder = Path(folder)
    metadata = json.loads(str(data["metadata"]))
    cfg = metadata["config"]
    vertices, cells, us = data["vertices_m"], data["tetrahedra"], data["displacement_m"]
    origin, normal = data["probe_origin_m"], data["probe_normal"]
    Q = _frame(normal)
    local = (vertices-origin) @ Q
    half = local[cells].mean(axis=1)[:, 1] >= 0
    faces, parent = boundary_faces(cells[half])
    face_E = data["element_E_Pa"][half][parent]
    section, motion, parents = section_polygons(vertices, cells, us, origin, Q)
    fig = plt.figure(figsize=(13, 8.5))
    fig.subplots_adjust(left=.07, right=.94, top=.87, bottom=.13, wspace=.32, hspace=.48)
    fig.suptitle("HAPTIC | A's CT organ mesh -> tetrahedral FEM", y=.98, fontsize=16, weight="bold")
    readout = fig.text(.5, .927, "", ha="center", fontsize=10)
    fig.text(.5, .025, f"Original surface vertex {cfg['vertex_id']} preserved | grey points: fixed lower surface patch | "
             "small-strain linear elasticity\nCT supplies geometry only. Background and inclusion are assigned simulation materials. "
             "Hertz is an apparent-modulus fit, not an organ validation.", ha="center", fontsize=8, color="#444444")
    ax = fig.add_subplot(221, projection="3d")
    ax.view_init(elev=24, azim=-64)
    body = Poly3DCollection(vertices[faces]*1000, edgecolors="#30485835", linewidths=.1)
    ax.add_collection3d(body)
    fixed = data["fixed_points_m"]*1000
    ax.scatter(*fixed.T, s=2, c="gray", alpha=.5)
    probe, = ax.plot([], [], [], color="crimson", lw=3, marker="o", markersize=3)
    allpoints = np.vstack((vertices, origin+normal*.015))*1000
    for i, axis in enumerate("xyz"):
        getattr(ax, f"set_{axis}lim")(allpoints[:, i].min(), allpoints[:, i].max())
        getattr(ax, f"set_{axis}label")(f"{axis} [mm]", labelpad=1)
    ax.set_box_aspect(np.ptp(allpoints, axis=0))
    ax.set_title("Original organ cutaway | displacement 1x", fontsize=10)
    mapper = ScalarMappable(norm=colors.Normalize(0, max(float(np.linalg.norm(us, axis=2).max()*1000), .001)), cmap="viridis")
    fig.colorbar(mapper, ax=ax, shrink=.6, pad=.1, label="Actual |u| [mm]")
    axs = fig.add_subplot(222)
    material = data["element_E_Pa"][parents]/1000
    collection = PolyCollection(section, array=material, cmap="YlOrRd",
                                norm=colors.Normalize(cfg["background_E_Pa"]/1000, max(float(material.max()), cfg["background_E_Pa"]/1000+.1)),
                                edgecolors="#44220035", linewidths=.12)
    axs.add_collection(collection)
    R = metadata.get("probe_radius_m", cfg["fem"]["probe_radius_m"])*1000
    sphere = Circle((0, R), R, facecolor="#9ab7d7", edgecolor="#31587b", alpha=.85)
    axs.add_patch(sphere)
    axs.set(xlim=(-16, 16), ylim=(-27, 9), aspect="equal", xlabel="Probe-frame x [mm]", ylabel="Probe-frame z [mm]",
            title="Probe-plane material section | true scale 1x")
    fig.colorbar(collection, ax=axs, shrink=.8, pad=.03, label="Assigned E [kPa]")
    axf = fig.add_subplot(223)
    axf.plot(data["depth_m"]*1000, data["force_N"]*1000, "o-", ms=3, label="Computed organ FEM")
    axf.plot(data["depth_m"]*1000, hertz_force(cfg["background_E_Pa"], data["depth_m"], R/1000, cfg["fem"]["poisson_ratio"])*1000,
             "--", color="gray", label="Homogeneous Hertz reference")
    dot, = axf.plot([], [], "o", color="crimson", ms=8)
    axf.set(xlabel="Indentation depth [mm]", ylabel="Probe force [mN]", title="Force-depth | independent FEM equilibria")
    axf.legend(fontsize=8); axf.grid(alpha=.2)
    axc = fig.add_subplot(224)
    xy = ((data["contact_points_m"]-origin) @ Q)[:, :2]*1000
    nodal_max = max(float(data["contact_force_N"].max()*1000), .001)
    contact = axc.scatter(*xy.T, c=np.zeros(len(xy)), vmin=0, vmax=nodal_max, cmap="magma", s=25, edgecolors="#666666", linewidths=.2)
    axc.add_patch(Circle((0, 0), R, fill=False, linestyle="--", color="gray"))
    axc.set(xlim=(-R*1.1, R*1.1), ylim=(-R*1.1, R*1.1), aspect="equal", xlabel="Probe-frame x [mm]", ylabel="Probe-frame y [mm]",
            title="Nodal contact forces | not pressure")
    fig.colorbar(contact, ax=axc, shrink=.8, label="Nodal force [mN]")
    frames = []
    for index in range(len(us)) if (html or gif) else [len(us)-1]:
        actual = vertices+us[index]
        body.set_verts(actual[faces]*1000)
        rgba = mapper.to_rgba(np.linalg.norm(us[index][faces], axis=2).mean(axis=1)*1000)
        rgba[face_E > cfg["background_E_Pa"]*(1+1e-8)] = [.93, .44, .21, 1]
        body.set_facecolors(rgba)
        depth, force = data["depth_m"][index], data["force_N"][index]
        endpoints = np.array([origin-normal*depth, origin+normal*.015])*1000
        probe.set_data_3d(*endpoints.T)
        collection.set_verts([p+u[index] for p, u in zip(section, motion)])
        sphere.center = (0, R-depth*1000)
        dot.set_data([depth*1000], [force*1000])
        contact.set_array(data["contact_force_N"][index]*1000)
        readout.set_text(f"{cfg['organ']} | original vertex {cfg['vertex_id']} | depth {depth*1000:.3f} mm | "
                         f"force {force*1000:.3f} mN | background {cfg['background_E_Pa']/1000:.2f} kPa")
        buffer = io.BytesIO(); fig.savefig(buffer, format="png", dpi=95, facecolor="white"); frames.append(buffer.getvalue())
    fig.savefig(folder / "fem_view.png", dpi=150, facecolor="white")
    if gif:
        images = [Image.open(io.BytesIO(f)).convert("RGB") for f in frames]
        images[0].save(folder / "fem_view.gif", save_all=True, append_images=images[1:]+images[-2:0:-1], duration=180, loop=0)
    if html:
        write_html(data, {"faces": faces, "face_E": face_E}, frames, folder / "fem_view.html")
    plt.close(fig)
