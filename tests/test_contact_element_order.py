"""Experimental P2 must retain its edge DOFs and control contact coordinates."""
import numpy as np
import pytest
from skfem import MeshTet, Basis, ElementVector, ElementTetP2
from contact.compare_element_order import ElementOrderStudyFEM, solve_case
from contact.organ_fem import OrganFEMTissue
from contact.organ_mesh import tetrahedralize
from contact.verification import homogeneous_scene
from contact.diagnose_contact import canonical_points
from haptic.contracts import SurfaceMesh, PressCommand, Inclusion
from perception.mock import adjacency_from_faces


@pytest.fixture(scope="module")
def example():
    m=MeshTet.init_ball(nrefs=1);f=m.facets[:,m.boundary_facets()].T.copy();ids,inv=np.unique(f,return_inverse=True)
    v=m.p[:,ids].T*.02;f=inv.reshape(-1,3);tri=v[f]
    inward=np.einsum('ij,ij->i',np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),tri.mean(axis=1))<0
    f[inward]=f[inward,::-1];n=v/np.linalg.norm(v,axis=1)[:,None]
    mesh=SurfaceMesh('p2_sphere',v,f,n,adjacency_from_faces(f,len(v)));vertex=int(np.argmax(v[:,2]))
    volume=tetrahedralize(mesh,v[vertex],.004,.0065,.008,180000)
    return mesh,vertex,volume


def solve(example,order,mode):
    mesh,vertex,volume=example
    tissue=ElementOrderStudyFEM(volume,element_order=order,contact_mode=mode,mesh_size_m=.004,coarse_size_m=.008,n_samples=2)
    tissue.reset(homogeneous_scene(mesh),mesh);tissue._study_depth_m=.0001
    curve=tissue.press(PressCommand(0,vertex,.0001,1.))
    return tissue,curve


def test_common_contact_and_material_are_identical_between_orders(example):
    a,ca=solve(example,1,'vertices');b,cb=solve(example,2,'vertices')
    np.testing.assert_array_equal(a.last_solution['tetrahedra'],b.last_solution['tetrahedra'])
    np.testing.assert_array_equal(a.last_solution['element_E_Pa'],b.last_solution['element_E_Pa'])
    np.testing.assert_allclose(canonical_points(a.last_solution['contact_points_m']),canonical_points(b.last_solution['contact_points_m']),atol=1e-12)
    assert a.diagnostics['fixed_facets_sha256']==b.diagnostics['fixed_facets_sha256']
    assert b.diagnostics['dofs']>a.diagnostics['dofs']
    assert ca.peak_force_N>0 and cb.peak_force_N>0


def test_quadratic_archive_retains_edge_displacement_and_reconstructs_vertices(example):
    tissue,curve=solve(example,2,'all');d=tissue.last_solution;mesh,vertex,_=example
    assert d['fe_element_dofs'].shape[0]==30
    assert len(d['fe_coefficients_local_m'])==tissue.diagnostics['dofs']
    assert d['min_sampled_volume_ratio']>0
    np.testing.assert_allclose(d['contact_force_N'].sum(),curve.peak_force_N,rtol=1e-10)
    m=MeshTet(d['fe_frame'].T @ (d['vertices_m']-d['fe_origin_m']).T,d['tetrahedra'].T)
    basis=Basis(m,ElementVector(ElementTetP2()),intorder=2)
    reconstructed=(d['fe_frame'] @ d['fe_coefficients_local_m'][basis.nodal_dofs]).T
    np.testing.assert_allclose(reconstructed,d['displacement_m'],atol=1e-12)
    idx=d['surface_to_volume_vertex'][vertex]
    assert d['displacement_m'][idx] @ mesh.normals[vertex]==pytest.approx(-.0001,abs=1e-10)
    with pytest.raises(ValueError,match='P1'):
        OrganFEMTissue(element_order=2)


def test_native_quadratic_adds_contact_samples_without_changing_volume(example):
    a,_=solve(example,2,'vertices');b,_=solve(example,2,'all')
    assert len(b.last_solution['contact_points_m'])>=len(a.last_solution['contact_points_m'])
    assert a.diagnostics['dofs']==b.diagnostics['dofs']
    np.testing.assert_array_equal(a.last_solution['tetrahedra'],b.last_solution['tetrahedra'])


def test_inclusion_config_serializes_and_verified_archive_replays(example,tmp_path,monkeypatch):
    mesh,vertex,_=example
    source=tmp_path/'sphere.npz';np.savez_compressed(source,vertices=mesh.vertices,faces=mesh.faces,normals=mesh.normals)
    inc=Inclusion(np.zeros(3),.004,np.float64(np.log10(15000.)))
    volume=tetrahedralize(mesh,mesh.vertices[vertex],.004,.0065,.008,180000,[inc])
    base={'mesh_path':str(source),'organ':'liver','vertex_id':vertex,'background_E_Pa':3000.,'seed':0,
          'frames':3,'max_depth_m':.0001,'max_force_N':1.,
          'fem':{'mesh_size_m':.004,'coarse_size_m':.008,'probe_radius_m':.005,'poisson_ratio':.45}}
    comparison={'name':'P1_common','element_order':1,'contact_mode':'vertices'}
    folder=tmp_path/'result';first=solve_case(base,volume,inc,comparison,folder)
    assert first['valid']
    def should_not_solve(*args,**kwargs):raise AssertionError('Matching verified cache should replay')
    monkeypatch.setattr(ElementOrderStudyFEM,'press',should_not_solve)
    second=solve_case(base,volume,inc,comparison,folder)
    assert second['cache_hit']
    assert second['force_N']==first['force_N']
