"""Use only the force curves actually returned by selected presses."""
from pathlib import Path
import hashlib
import numpy as np
from haptic.contracts import PressResult
from explore.fem_physics_features import FEMEarlyFeatures as PhysicsFeatures,FEATURE_NAMES as PHYSICS_NAMES

CURVE_NAMES=['curve_nearest_ratio1','curve_nearest_ratio2']
for width in [5,10,20]:CURVE_NAMES += [f'curve_ratio1_{width}mm',f'curve_ratio2_{width}mm',f'curve_magnitude_max_{width}mm']
CURVE_NAMES+=['curve_global_magnitude']
FEATURE_NAMES=list(PHYSICS_NAMES)+CURVE_NAMES

class SelectedCurveFeatures:
 def __init__(self,mesh,stiffness_calibration,curve_calibration,curve_calibration_sha256):
  path=Path(curve_calibration)
  if hashlib.sha256(path.read_bytes()).hexdigest()!=curve_calibration_sha256:raise ValueError('Curve shape calibration SHA mismatch')
  self.physics=PhysicsFeatures(mesh,stiffness_calibration);self.mesh=mesh
  with np.load(path,allow_pickle=False) as a:
   self.bias=a['shape_bias'].copy();ids=a['vertex_ids'].copy()
  if ids.ndim!=1 or len(set(ids))!=len(ids) or self.bias.shape!=(len(ids),2) or not np.isfinite(self.bias).all():raise ValueError('Invalid curve shape calibration')
  self.lookup={int(v):j for j,v in enumerate(ids)}
 def transform(self,raw,prior,observations,presses):
  x=self.physics.transform(raw,prior,observations);presses=list(presses)
  if any(not isinstance(p,PressResult) for p in presses):raise TypeError('Full curves must be selected PressResult objects')
  if len(presses)!=raw.n_obs or [p.command.vertex_id for p in presses]!=raw.observed_vertices:raise ValueError('Selected force history differs from map')
  if len({p.command.scene_id for p in presses})>1:raise ValueError('Selected curves span different scenes')
  z=[];ids=[]
  for p in presses:
   if not isinstance(p,PressResult):raise TypeError('Full curves must be selected PressResult objects')
   p.validate();v=p.command.vertex_id
   if not p.contact_ok or p.backend!='fem' or not np.isclose(p.probe_radius_m,.005,rtol=0,atol=1e-12) or not np.isclose(p.poisson_ratio,.45,rtol=0,atol=1e-12):raise ValueError('Selected curve physics differs from training')
   if v not in self.lookup or p.force_N.shape!=(4,) or not np.allclose(p.depth_m,np.linspace(0,.0005,4),rtol=0,atol=1e-12) or np.any(p.force_N[1:]<=0):raise ValueError('Unsupported selected press curve')
   z.append(np.log(p.force_N[1:3]/p.force_N[3])-self.bias[self.lookup[v]]);ids.append(v)
  if not ids:return np.c_[x,np.zeros((len(x),len(CURVE_NAMES)))].astype(np.float32)
  z=np.asarray(z);dist=np.linalg.norm(self.mesh.vertices[:,None]-self.mesh.vertices[ids][None],axis=2);nearest=dist.argmin(axis=1);parts=[z[nearest,0],z[nearest,1]]
  for width in [.005,.01,.02]:
   weight=np.exp(-.5*(dist/width)**2);den=np.maximum(weight.sum(axis=1),1e-8);parts += [(weight@z[:,c])/den for c in range(2)];parts += [(weight*np.linalg.norm(z,axis=1)[None]).max(axis=1)]
  parts += [np.full(len(x),float(np.linalg.norm(z,axis=1).max()))]
  out=np.c_[x,np.stack(parts,axis=1)].astype(np.float32)
  if out.shape!=(self.mesh.n_vertices,len(FEATURE_NAMES)) or not np.isfinite(out).all():raise ValueError('Invalid selected curve features')
  return out
