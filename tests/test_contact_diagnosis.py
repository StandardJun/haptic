"""One-variable mesh studies must preserve geometry and the elastic operator."""
import numpy as np
import pytest
from scipy.spatial import cKDTree
from skfem import MeshTet

from contact.diagnose_contact import spaced_subset, probe_volume_points, SubsetContactFEM, canonical_points
from contact.contact_diagnosis_report import sampled_surface_penetration
from contact.organ_mesh import refine_boundary, tetrahedralize
from contact.verification import homogeneous_scene
from contact.view_fem import boundary_faces
from haptic.contracts import SurfaceMesh, PressCommand
from perception.mock import adjacency_from_faces


@pytest.fixture
def sphere():
    m = MeshTet.init_ball(nrefs=1)
    faces = m.facets[:, m.boundary_facets()].T.copy()
    ids, inv = np.unique(faces, return_inverse=True)
    v, f = m.p[:, ids].T*.02, inv.reshape(-1, 3)
    tri = v[f]
    inward = np.einsum("ij,ij->i", np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),tri.mean(axis=1)) < 0
    f[inward] = f[inward,::-1]
    n = v/np.linalg.norm(v,axis=1)[:,None]
    return SurfaceMesh("sphere",v,f,n,adjacency_from_faces(f,len(v)))


def test_contact_subsets_are_nested_covering_and_keep_first_touch():
    points = np.array([[0.,0,0],[1,0,0],[0,1,0],[1,1,0],[.5,.5,0]])
    gap = np.array([1.,1.,1.,1.,0.])
    a,b = (spaced_subset(points,gap,h) for h in (1.,.5))
    assert a[0] == b[0] == 4
    assert set(a) <= set(b)
    assert np.max(np.min(np.linalg.norm(points[:,None]-points[b][None],axis=2),axis=1)) <= .5
    np.testing.assert_array_equal(spaced_subset(points,gap,0),np.arange(len(points)))
    with pytest.raises(ValueError):
        spaced_subset(points,gap,-1)


def test_interior_seeds_preserve_exact_frozen_shell(sphere):
    vertex = int(np.argmax(sphere.vertices[:,2])); p=sphere.vertices[vertex]
    shell=refine_boundary(sphere.vertices,sphere.faces,p,.004,.0065)
    extra=probe_volume_points(sphere,p,sphere.normals[vertex],.002,.003,.008)
    assert len(extra)>0
    points,cells,mapping=tetrahedralize(sphere,p,.004,.0065,.008,180000,boundary=shell,volume_points_m=extra)
    assert cKDTree(points.T).query(extra)[0].max()<1e-11
    np.testing.assert_allclose(points[:,mapping].T,sphere.vertices,atol=1e-12)
    boundary,_=boundary_faces(cells.T)
    np.testing.assert_allclose(canonical_points(points.T[np.unique(boundary)]),canonical_points(shell[0]),atol=1e-12)
    with pytest.raises(ValueError,match="strictly inside"):
        tetrahedralize(sphere,p,.004,.0065,.008,180000,boundary=shell,volume_points_m=[[.1,0,0]])


def test_contact_sampling_reuses_identical_factorization_and_mesh(sphere):
    vertex=int(np.argmax(sphere.vertices[:,2]))
    volume=tetrahedralize(sphere,sphere.vertices[vertex],.003,.0065,.008,180000)
    tissue=SubsetContactFEM(volume,mesh_size_m=.003,coarse_size_m=.008,n_samples=3)
    tissue.reset(homogeneous_scene(sphere),sphere)
    tissue.contact_spacing_m=.004
    tissue.press(PressCommand(0,vertex,.0003,1.))
    factor=tissue.full_system.factor
    old=tissue.last_solution["vertices_m"].copy();old_count=len(tissue.keep)
    tissue.contact_spacing_m=0
    result=tissue.press(PressCommand(0,vertex,.0003,1.))
    assert tissue.full_system.factor is factor
    assert len(tissue.keep)>=old_count
    np.testing.assert_array_equal(old,tissue.last_solution["vertices_m"])
    assert tissue.last_solution["contact_force_N"].sum()==pytest.approx(result.peak_force_N,rel=1e-10)


def test_surface_check_detects_sphere_chord_between_contact_nodes():
    import json
    m=MeshTet.init_tensor(np.array([-.001,.001]),np.array([-.001,.001]),np.array([-.01,0.]))
    v=m.p.T
    radius=.005;depth=.0005;sag=radius-np.sqrt(radius**2-2*.001**2)
    u=np.zeros_like(v);u[np.isclose(v[:,2],0.),2]=sag-depth
    data={"vertices_m":v,"tetrahedra":m.t.T,"displacement_m":np.array([np.zeros_like(u),u]),
          "probe_origin_m":np.zeros(3),"probe_normal":np.array([0.,0.,1.]),"depth_m":np.array([0.,depth]),
          "metadata":np.array(json.dumps({"config":{"fem":{"probe_radius_m":radius}}}))}
    result=sampled_surface_penetration(data)
    assert result["sampled_initial_penetration_mm"]==pytest.approx(0.,abs=1e-12)
    assert result["sampled_loaded_penetration_mm"]==pytest.approx(sag*1000,rel=1e-10)
