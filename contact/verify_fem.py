"""Reproducible FEM/Hertz verification; never rescales FEM to match theory.

python -X utf8 -m contact.verify_fem --config configs/contact_hertz.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import sys
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import yaml

from contact.fem import FEMTissue
from contact.mock import HertzLSEstimator, hertz_force
from contact.verification import flat_surface, homogeneous_scene
from haptic.contracts import PressCommand


def run(cfg: dict, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    mesh = flat_surface(float(cfg["size_m"]))
    center = int(np.linalg.norm(mesh.vertices, axis=1).argmin())
    estimator = HertzLSEstimator()
    rows, curves, saved = [], [], {}
    for h in cfg["mesh_sizes_m"]:
        backend = FEMTissue(mesh_size_m=float(h), **cfg["fem"])
        for E in cfg["E_Pa"]:
            backend.reset(homogeneous_scene(mesh, E), mesh)
            started = time.perf_counter()
            result = backend.press(PressCommand(0, center, cfg["max_depth_m"], cfg["max_force_N"]))
            elapsed = time.perf_counter() - started
            obs = estimator(result)
            fit = result.depth_m >= cfg["fit_min_depth_m"]
            if fit.sum() < 3:
                raise ValueError("Not enough force samples in the selected Hertz comparison interval")
            slope = float(np.polyfit(np.log(result.depth_m[fit]), np.log(result.force_N[fit]), 1)[0])
            row = {"mesh_size_m": h, "E_Pa": E, "E_hat_Pa": 10**obs.logE_hat,
                   "E_relative_error": 10**obs.logE_hat / E - 1, "slope": slope,
                   "force_N": float(result.force_N[-1]), "press_seconds": elapsed,
                   **backend.diagnostics}
            rows.append(row)
            truth = hertz_force(E, result.depth_m, backend.probe_radius_m, backend.poisson_ratio)
            for d, f, t in zip(result.depth_m, result.force_N, truth):
                curves.append({"mesh_size_m": h, "E_Pa": E, "depth_m": d, "fem_force_N": f,
                               "hertz_force_N": t})
            saved[(h, E)] = (result.depth_m, result.force_N, truth)
            print(f"h={h*1000:.3f} mm E={E/1000:.1f} kPa: "
                  f"E error={row['E_relative_error']:+.2%}, slope={slope:.4f}, "
                  f"{elapsed:.2f} s, {row['dofs']} DOFs", flush=True)
        backend.save_last_solution(out / f"solution_h{h*1000:.3f}mm.npz")
    fine_h = min(cfg["mesh_sizes_m"])
    sizes = sorted(set(cfg["mesh_sizes_m"]), reverse=True)
    if len(sizes) < 2:
        raise ValueError("At least two mesh sizes are needed for convergence verification")
    fine = [r for r in rows if r["mesh_size_m"] == fine_h]
    changes = []
    for E in cfg["E_Pa"]:
        pair = [next(r["force_N"] for r in rows if r["mesh_size_m"] == h and r["E_Pa"] == E)
                for h in sizes[-2:]]
        changes.append(abs(pair[1] / pair[0] - 1))
    limits = cfg["limits"]
    checks = {"E_error": all(abs(r["E_relative_error"]) <= limits["E_relative_error"] for r in fine),
              "slope": all(abs(r["slope"] - 1.5) <= limits["slope_error"] for r in fine),
              "mesh_convergence": max(changes) <= limits["refinement_force_change"]}
    import skfem, scipy
    summary = {"passed": all(checks.values()), "checks": checks, "finest_mesh_m": fine_h,
               "refinement_force_change": max(changes), "rows": rows,
               "environment": {"python": sys.version, "platform": platform.platform(),
                               "numpy": np.__version__, "scipy": scipy.__version__, "scikit_fem": skfem.__version__},
               "model": "3D tetrahedral linear elasticity, fixed base, free sides, linearized axial sphere contact",
               "limitations": ["height-field surfaces only", "small-strain constitutive/contact approximation",
                               "P1/P2 accuracy and finite boundaries must be checked", "no viscoelasticity"]}
    for name, data in (("metrics.csv", rows), ("curves.csv", curves)):
        with (out / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot(cfg, rows, saved, out)
    return summary


def _plot(cfg, rows, saved, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    fine = min(cfg["mesh_sizes_m"])
    for E in cfg["E_Pa"]:
        d, f, theory = saved[(fine, E)]
        line, = axes[0].plot(d*1000, f*1000, "o-", ms=3, label=f"FEM {E/1000:g} kPa")
        axes[0].plot(d*1000, theory*1000, "--", color=line.get_color())
    axes[0].set(xlabel="indentation [mm]", ylabel="reaction [mN]", title="FEM (solid) vs Hertz (dashed)")
    axes[0].legend(fontsize=8)
    for E in cfg["E_Pa"]:
        rr = [r for r in rows if r["E_Pa"] == E]
        axes[1].plot([r["mesh_size_m"]*1000 for r in rr], [r["E_relative_error"]*100 for r in rr],
                     "o-", label=f"{E/1000:g} kPa")
    limit = cfg["limits"]["E_relative_error"]*100
    axes[1].axhspan(-limit, limit, alpha=.08, color="green")
    axes[1].axhline(0, lw=.7, color="0.4")
    axes[1].set(xlabel="mesh spacing near probe [mm]", ylabel="estimated E error [%]", title="Hertz inverse estimate")
    E = cfg["E_Pa"][0]
    for h in cfg["mesh_sizes_m"]:
        d, f, theory = saved[(h, E)]
        axes[2].plot(d*1000, f*1000, "o-", ms=3, label=f"h={h*1000:g} mm")
    axes[2].plot(d*1000, theory*1000, "k--", label="Hertz")
    axes[2].set(xlabel="indentation [mm]", ylabel="reaction [mN]", title=f"Mesh refinement ({E/1000:g} kPa)")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(out / "hertz_verification.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/contact_hertz.yaml")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out or Path("results") / cfg["name"])
    summary = run(cfg, out)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()
