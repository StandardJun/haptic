"""Controlled P1/P2 organ study, retaining complete quadratic solution fields.

The production organ backend remains P1. Same-vertex constraints separate the
elastic space change from P2's additional contact DOFs. Native P2 is a second,
explicitly separate contact-resolution experiment.
"""
from __future__ import annotations
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import inspect
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name,"1")

import numpy as np
import yaml
from skfem import Basis

from contact.diagnose_contact import probe_volume_points, canonical_points
from contact.organ_mesh import refine_boundary, tetrahedralize, contains_point, surface_distance
from contact.verify_organ import FixedMeshOrganFEM, array_hash, save_table
from contact.run_organ import setup
from contact.mock import HertzLSEstimator
from haptic.contracts import Inclusion, PressCommand, PressResult


class ElementOrderStudyFEM(FixedMeshOrganFEM):
    """Explicitly experimental quadratic support; never selected by the UI."""
    supported_element_orders=(1,2)

    def __init__(self,volume,contact_mode="vertices",**kwargs):
        super().__init__(volume,**kwargs)
        if contact_mode not in ("vertices","all"):raise ValueError("Invalid contact_mode")
        self.contact_mode=contact_mode

    def _contact_candidates(self,basis,dofs,xyz):
        self.all_candidate_dofs=dofs.copy()
        if self.contact_mode=="vertices":
            keep=np.isin(dofs,basis.nodal_dofs[2])
            return dofs[keep],xyz[:,keep]
        return dofs,xyz

    def _snapshot(self,system,pressure,gaps):
        super()._snapshot(system,pressure,gaps)
        rhs=np.zeros(len(system.free));rhs[system.contact_free]=-pressure
        u=np.zeros(system.basis.N);u[system.free]=system.factor.solve(rhs)
        # Include vertices as well as assembly quadrature samples. P2 strain is
        # affine inside a straight tetrahedron; determinants are only SAMPLED.
        if getattr(self,"_sample_basis_parent",None) is not system.basis:
            X=np.column_stack((np.zeros(3),np.eye(3)))
            self._sample_basis=Basis(system.basis.mesh,system.basis.elem,quadrature=(X,np.ones(4)))
            self._sample_basis_parent=system.basis
        gq=system.basis.interpolate(u).grad
        gv=self._sample_basis.interpolate(u).grad
        strain=[];jac=[]
        for grad in (gq,gv):
            strain.append(np.linalg.norm((grad+grad.transpose(1,0,2,3))/2,axis=(0,1)))
            jac.append(np.linalg.det(np.eye(3)[None,None]+grad.transpose(2,3,0,1)))
        full_gaps=(self._full_candidate_gap(system,u))
        self.last_solution.update(fe_coefficients_local_m=u,fe_element_dofs=system.basis.element_dofs.copy(),
                                  fe_dof_coordinates_local_m=system.basis.doflocs.T.copy(),
                                  fe_frame=system.frame.copy(),fe_origin_m=system.origin.copy(),
                                  max_sampled_strain=np.array(max(x.max() for x in strain)),
                                  min_sampled_volume_ratio=np.array(min(x.min() for x in jac)),
                                  all_candidate_min_gap_m=np.array(full_gaps.min()))
        self.diagnostics.update(fixed_facets_sha256=array_hash(system.basis.mesh.facets[:,self._study_fixed_facets]),
                                all_candidate_nodes=len(self.all_candidate_dofs),
                                sampled_strain_max=float(self.last_solution["max_sampled_strain"]),
                                sampled_min_J=float(self.last_solution["min_sampled_volume_ratio"]))

    def _full_candidate_gap(self,system,u):
        coords=system.basis.doflocs[:,self.all_candidate_dofs]
        rad2=np.sum(coords[:2]**2,axis=0)
        depth=self._study_depth_m
        return self.probe_radius_m-np.sqrt(self.probe_radius_m**2-rad2)-coords[2]-depth-u[self.all_candidate_dofs]

    def _assemble_system(self,m,points,Q,p,top_facets,base_facets,start,key):
        self._study_fixed_facets=base_facets.copy()
        return super()._assemble_system(m,points,Q,p,top_facets,base_facets,start,key)


def physics_fingerprint():
    digest=hashlib.sha256(inspect.getsource(ElementOrderStudyFEM).encode())
    for name in ("fem.py","organ_fem.py","organ_mesh.py","mock.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def solve_case(base,volume,material,comparison,folder):
    folder.mkdir(parents=True,exist_ok=True)
    cfg=deepcopy(base)
    cfg["comparison"]=comparison
    cfg["verification_mesh_sha256"]=array_hash(*volume)
    cfg["inclusion"]=({"center_m":material.center.tolist(),"radius_m":material.radius,
                       "stiffness_ratio":float(10**material.logE/base["background_E_Pa"])} if material else None)
    fingerprint=physics_fingerprint()
    if (folder/"states.npz").exists() and (folder/"metrics.json").exists():
        saved=json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
        with np.load(folder/"states.npz",allow_pickle=False) as archive:
            metadata=json.loads(str(archive["metadata"]))
        if saved.get("physics_sha256")==fingerprint and metadata["config"]==cfg:
            saved["cache_hit"]=True
            print(f"{folder.name}: REPLAYED",flush=True)
            return saved
    mesh,scene,vertex=setup(cfg)
    tissue=ElementOrderStudyFEM(volume,contact_mode=comparison["contact_mode"],
                                **{**cfg["fem"],"element_order":comparison["element_order"],"n_samples":2,"seed":cfg["seed"]})
    tissue.reset(scene,mesh)
    (folder/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf-8")
    depth=[0.];force=[0.];coeff=[];vertex_u=[];nodal_f=[];strain=[0.];minJ=[1.];allgap=[]
    start=time.perf_counter();reason="";state=None
    with (folder/"solve.log").open("w",encoding="utf-8") as log,redirect_stdout(log):
        for d in np.linspace(0,cfg["max_depth_m"],cfg["frames"])[1:]:
            tissue._study_depth_m=float(d)
            curve=tissue.press(PressCommand(scene.scene_id,vertex,float(d),cfg["max_force_N"]))
            state=tissue.last_solution
            depth.append(float(curve.depth_m[-1]));force.append(float(curve.force_N[-1]))
            coeff.append(state["fe_coefficients_local_m"].copy());vertex_u.append(state["displacement_m"].copy());nodal_f.append(state["contact_force_N"].copy())
            strain.append(float(state["max_sampled_strain"]));minJ.append(float(state["min_sampled_volume_ratio"]));allgap.append(float(state["all_candidate_min_gap_m"]))
            print(f"depth={d*1000:.4f} mm F={force[-1]*1000:.5f} mN sampled J={minJ[-1]:.5f}",flush=True)
            if not np.isfinite(coeff[-1]).all() or not np.isfinite([strain[-1],minJ[-1]]).all() or minJ[-1]<=0:
                reason="Nonfinite displacement or nonpositive sampled deformation determinant; excluded as previously authorized."
                break
    elapsed=time.perf_counter()-start
    final_curve=PressResult(curve.command,np.array(depth),np.array(force),True,max(force),tissue.probe_radius_m,tissue.poisson_ratio,tissue.backend)
    obs=HertzLSEstimator()(final_curve)
    row={"valid":not bool(reason),"exclusion_reason":reason,"element_order":comparison["element_order"],
         "physics_sha256":fingerprint,"cache_hit":False,
         "contact_mode":comparison["contact_mode"],"comparison":comparison["name"],
         "force_N":force[-1],"E_app_Pa":10**obs.logE_hat,"sd_logE":obs.sd_logE,
         "solve_seconds":elapsed,"setup_seconds":tissue.diagnostics["setup_seconds"],
         "factor_seconds":tissue.diagnostics["factor_seconds"],"compliance_seconds":tissue.diagnostics["compliance_seconds"],
         "dofs":tissue.diagnostics["dofs"],"elements":len(state["tetrahedra"]),
         "candidate_nodes":len(state["contact_points_m"]),"active_nodes":tissue.diagnostics["contact_nodes"],
         "all_candidate_nodes":tissue.diagnostics["all_candidate_nodes"],"max_sampled_strain":max(strain),
         "min_sampled_J":min(minJ),"all_candidate_penetration_mm":max(0.,-min(allgap))*1000,
         "force_balance_relative_error":abs(tissue.diagnostics["support_force_N"]-force[-1])/force[-1],
         "contact_sha256":array_hash(canonical_points(state["contact_points_m"])),
         "mesh_sha256":array_hash(state["vertices_m"],np.sort(state["tetrahedra"],axis=1)),
         "material_sha256":array_hash(state["element_E_Pa"]),
         "fixed_facets_sha256":tissue.diagnostics["fixed_facets_sha256"]}
    metadata={"config":cfg,"metrics":row,"runtime":{p:version(p) for p in ("numpy","scipy","scikit-fem","gmsh")}}
    archive={**state,"depth_m":np.array(depth),"force_N":np.array(force),
             "fe_coefficients_local_m":np.stack([np.zeros_like(coeff[0]),*coeff]),
             "displacement_m":np.stack([np.zeros_like(vertex_u[0]),*vertex_u]),
             "contact_force_N":np.stack([np.zeros_like(nodal_f[0]),*nodal_f]),
             "max_sampled_strain_by_frame":np.array(strain),"min_sampled_J_by_frame":np.array(minJ),
             "metadata":np.array(json.dumps(metadata))}
    np.savez_compressed(folder/"states.npz",**archive)
    (folder/"metrics.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
    np.savetxt(folder/"curve.csv",np.column_stack((depth,force)),delimiter=",",header="depth_m,force_N",comments="")
    print(f"{folder.name}: {'VALID' if row['valid'] else 'EXCLUDED'} F={row['force_N']*1000:.5f} mN "
          f"E={row['E_app_Pa']/1000:.4f} kPa {row['dofs']} DOFs, {elapsed:.1f}s",flush=True)
    return row


def run(cfg,out):
    out.mkdir(parents=True,exist_ok=True)
    (out/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf-8")
    base=yaml.safe_load(Path(cfg["base_config"]).read_text(encoding="utf-8"));base.update(seed=cfg["seed"],vertex_id=cfg["vertex_id"])
    mesh,scene,vertex=setup(base);base["background_E_Pa"]=10**scene.background_logE
    base["fem"].update(mesh_size_m=cfg["surface_spacing_m"],coarse_size_m=cfg["volume_coarse_size_m"],
                        inclusion_divisions=cfg["inclusion_divisions"],max_dofs=cfg["max_dofs"])
    p,n=mesh.vertices[vertex],mesh.normals[vertex]
    inc=Inclusion(p-n*cfg["reference_center_depth_m"],cfg["reference_radius_m"],scene.background_logE+np.log10(cfg["reference_stiffness_ratio"]))
    if not contains_point(mesh,inc.center) or surface_distance(mesh,inc.center)<=inc.radius:raise ValueError("Invalid reference inclusion")
    boundary=refine_boundary(mesh.vertices,mesh.faces,p,cfg["surface_spacing_m"],cfg["surface_radius_m"])
    rows=[]
    for spacing in cfg["probe_volume_spacings_m"]:
        extra=probe_volume_points(mesh,p,n,spacing,cfg["probe_volume_radius_m"],cfg["probe_volume_depth_m"])
        volume=tetrahedralize(mesh,p,cfg["surface_spacing_m"],cfg["surface_radius_m"],cfg["volume_coarse_size_m"],cfg["max_dofs"],
                              [inc],inclusion_divisions=cfg["inclusion_divisions"],boundary=boundary,volume_points_m=extra)
        t=volume[1].T
        edges=np.unique(np.sort(t[:,[[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]]].reshape(-1,2),axis=1),axis=0)
        print(f"Volume spacing {spacing*1000:g} mm: {len(t)} tets, P2 DOFs={3*(volume[0].shape[1]+len(edges))}",flush=True)
        (out/"meshes").mkdir(exist_ok=True);np.savez_compressed(out/"meshes"/f"v{spacing*1000:g}mm.npz",points_m=volume[0],tetrahedra=volume[1],original_map=volume[2])
        materials=[("normal",None)]+([("inclusion",inc)] if spacing==cfg["reference_volume_spacing_m"] else [])
        for material_name,material in materials:
            group=[]
            for comparison in cfg["comparisons"]:
                tag=f"v{spacing*1000:g}_{material_name}_{comparison['name']}"
                row=solve_case(base,volume,material,comparison,out/"cases"/tag)
                row.update(volume_spacing_m=spacing,material=material_name,case=tag)
                rows.append(row);group.append(row)
                (out/"progress.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
            if len({r["mesh_sha256"] for r in group})!=1 or len({r["material_sha256"] for r in group})!=1 or len({r["fixed_facets_sha256"] for r in group})!=1:
                raise RuntimeError("Mesh/material/fixed-facet mismatch in element comparison")
            common=[r for r in group if r["contact_mode"]=="vertices"]
            if len({r["contact_sha256"] for r in common})!=1:raise RuntimeError("Common contact coordinates differ")
    keys=list(dict.fromkeys(k for row in rows for k in row))
    save_table(out/"comparison.csv",[{k:row.get(k,"") for k in keys} for row in rows])
    summary={"config":cfg,"rows":rows,"source_sha256":{p:hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest() for p in ("compare_element_order.py","fem.py","organ_fem.py","organ_mesh.py")},
             "limitations":["One CT organ and contact point; native P2 also changes contact sampling.","P2 determinants are sampled, not certified globally.","Common-node cases can miss between-node contact and are operator diagnostics."]}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("Completed:",out.resolve(),flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--config",type=Path,default=Path("configs/contact_element_order.yaml"));parser.add_argument("--out",type=Path,default=Path("results/contact_element_order"))
    args=parser.parse_args();run(yaml.safe_load(args.config.read_text(encoding="utf-8")),args.out)


if __name__=="__main__":main()
