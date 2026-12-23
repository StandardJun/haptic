"""D reconstruction of intrinsic log stiffness from selected calibrated responses.

The multiplier and residual error are supervised TRAIN parameters. This is an
inverse reconstruction, not the unchanged C mapper's physical GP posterior.
Acquisition always receives the original raw map.
"""
from pathlib import Path
from dataclasses import replace
import json,hashlib
import numpy as np
from explore.fem_early_head import FEMEarlyFeatures

def kernel_response(mesh,ids,values,lengthscale,noise,quantile):
 values=np.asarray(values,float);ids=np.asarray(ids,int);background=float(np.quantile(values,quantile));delta=values-background;points=mesh.vertices[ids];d2=np.sum((points[:,None]-points[None])**2,axis=2);crossd2=np.sum((mesh.vertices[:,None]-points[None])**2,axis=2);k=np.exp(-d2/(2*lengthscale**2));cross=np.exp(-crossd2/(2*lengthscale**2));a=k+np.eye(len(ids))*noise**2;mu=background+cross@np.linalg.solve(a,delta);variance=np.maximum(1.-np.sum(cross*np.linalg.solve(a,cross.T).T,axis=1),0.);return background,np.maximum(mu-background,0.),variance

class FEMCalibratedReconstruction:
 def __init__(self,path,mesh):
  self.path=Path(path);self.model=json.loads(self.path.read_text());m=self.model
  if m['schema']!='haptic-calibrated-intrinsic-reconstruction-v1':raise ValueError('Unknown reconstruction model')
  if hashlib.sha256(Path(m['calibration_path']).read_bytes()).hexdigest()!=m['calibration_sha256']:raise ValueError('Reconstruction calibration SHA differs')
  self.calibration=FEMEarlyFeatures(mesh,m['calibration_path']);self.mesh=mesh
  for key in ['lengthscale_m','noise','gain','residual_sd_logE']:
   if not np.isfinite(m[key]) or m[key]<=0:raise ValueError('Invalid reconstruction parameter')
  if not 0<=m['background_quantile']<=.5:raise ValueError('Invalid robust background quantile')
 def reconstruct(self,raw,observations):
  obs=self.calibration.validate_observations(raw,observations)
  if not obs:return raw
  ids=raw.observed_vertices;y=np.array([o.logE_hat for o in obs])-self.calibration.bias[ids];m=self.model;b,g,var=kernel_response(self.mesh,ids,y,m['lengthscale_m'],m['noise'],m['background_quantile']);mu=b+m['gain']*g;sd=np.sqrt(m['residual_sd_logE']**2+var*m['conditional_sd_logE']**2);out=replace(raw,mean_logE=mu,sd_logE=sd,background_logE=(b,max(m['background_sd_logE'],1e-6)));out.validate(self.mesh.n_vertices);return out
