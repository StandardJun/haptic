"""Inverse FEM classifier using every depth sample of selected press results.

No extra presses are taken. TRAIN homogeneous calibration removes geometry;
patient background is a nuisance offset shared by all depths and contacts.
"""
from pathlib import Path
from dataclasses import replace
import json,hashlib
import numpy as np
from scipy.special import logsumexp
from explore.fem_template_head import FEMTemplateHead,fit_forward_model,_parameters
from explore.ab_data import load_bundle
from explore.ab_fem_cache import load_scene_cache,mesh_fingerprint
from haptic.contracts import PressResult


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fit(root,out):
 root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=False);records=[];normal=[];sources=[]
 for phase in ['train','validation']:
  path=root/'results/d_ab_data'/phase;cache=root/'results/d_ab_cache'/phase
  mesh,scenes,region,meta=load_bundle(path);sources.append(dict(phase=phase,manifest_sha256=sha(path/'manifest.json'),cache_manifest_sha256=sha(cache/'manifest.json'),scene_ids=[s.scene_id for s in scenes]))
  for s in scenes:
   d=load_scene_cache(cache,s.scene_id);force=d['force_N'][:,1:];assert (force>0).all();logf=np.log10(force)
   if not s.inclusions:normal.append(logf-s.background_logE)
   records.append((s,logf,d))
 assert len(records)==54 and len(normal)==18
 bias=np.mean(normal,axis=0);depths=records[0][2]['depth_m'][0]
 cal=dict(schema='haptic-selected-force-calibration-v1',mesh_fingerprint=mesh_fingerprint(mesh),vertex_ids=records[0][2]['vertex_ids'].tolist(),bias_log10_force_per_Pa=bias.tolist(),depth_m=depths.tolist(),training_scene_ids=sorted(s.scene_id for s,_,_ in records),clean_training_ids=sorted(s.scene_id for s,_,_ in records if not s.inclusions),source_records=sources)
 cp=out/'calibration.json';cp.write_text(json.dumps(cal,indent=2))
 profiles=[]
 for s,logf,d in records:
  if len(s.inclusions)!=1:continue
  inc=s.inclusions[0];anchor=int(np.linalg.norm(mesh.vertices-inc.center,axis=1).argmin());top=float((mesh.vertices[anchor]-inc.center)@mesh.normals[anchor]-inc.radius)
  profiles.append(dict(radius_m=float(inc.radius),top_depth_m=top,contrast=float(10**(inc.logE-s.background_logE)),distance_m=np.linalg.norm(mesh.vertices[d['vertex_ids']]-mesh.vertices[anchor],axis=1),response=logf-bias-s.background_logE))
 models=[];errors=[];design=np.stack([_parameters(p['radius_m'],p['top_depth_m'],p['contrast']) for p in profiles]);widths=np.linspace(.002,.035,300)
 for channel in range(3):
  pp=[dict(p,response_logE=p['response'][:,channel]) for p in profiles];best,_=fit_forward_model(mesh,pp);models.append(best);amplitudes=[];fittedwidth=[]
  for p in pp:
   k=np.exp(-.5*(p['distance_m'][None]/widths[:,None])**best['exponent']);a=np.maximum((k@p['response_logE'])/(k*k).sum(axis=1),1e-9);e=((k*a[:,None]-p['response_logE'])**2).mean(axis=1);j=int(e.argmin());amplitudes.append(a[j]);fittedwidth.append(widths[j])
  residual=[]
  for i,p in enumerate(pp):
   keep=np.arange(len(pp))!=i;ac=np.linalg.lstsq(design[keep],np.log(amplitudes)[keep],rcond=None)[0];wc=np.linalg.lstsq(design[keep],np.log(fittedwidth)[keep],rcond=None)[0];pred=np.exp(design[i]@ac)*np.exp(-.5*(p['distance_m']/np.exp(design[i]@wc))**best['exponent']);residual.append(p['response_logE']-pred)
  errors.append(np.concatenate(residual))
 err=np.stack(errors,axis=1);cov=np.cov(err,rowvar=False);cov=.9*cov+.1*np.diag(np.diag(cov))+np.eye(3)*1e-10
 base=root/'results/d_fem_early_diagnosis/template_training_v1/template_single_noise_1.json'
 common=dict(schema='haptic-multidepth-inverse-v1',template_base_path=str(base.resolve()),template_base_sha256=sha(base),calibration_path=str(cp.resolve()),calibration_sha256=sha(cp),forward=models,error_covariance=cov.tolist(),training_scene_ids=cal['training_scene_ids'],min_contacts=1,source_sha256=sha(__file__),semantics='Approximate multi-depth inverse classification score; unknown patient background fitted, not supplied',new_evaluation_read=False)
 paths=[]
 for multiplier in [.5,1.,2.]:
  p=out/f'model_noise{multiplier}.json';p.write_text(json.dumps(dict(common,noise_multiplier=multiplier),indent=2));paths.append(str(p.resolve()))
 (out/'fit.json').write_text(json.dumps(dict(models=paths,normal_curve_spread=float(np.std(normal,axis=0).max()),leave_one_train_residual_covariance=cov.tolist(),curve_channels=3,new_test_read=False),indent=2));return paths


class FEMCurveInverse:
 def __init__(self,path,mesh):
  self.model=json.loads(Path(path).read_text());m=self.model
  if m['schema']!='haptic-multidepth-inverse-v1' or sha(m['template_base_path'])!=m['template_base_sha256'] or sha(m['calibration_path'])!=m['calibration_sha256']:raise ValueError('Curve inverse asset binding differs')
  self.base=FEMTemplateHead(m['template_base_path'],mesh);self.mesh=mesh;c=json.loads(Path(m['calibration_path']).read_text())
  if c['mesh_fingerprint']!=mesh_fingerprint(mesh):raise ValueError('Curve calibration mesh differs')
  self.bias=np.asarray(c['bias_log10_force_per_Pa']);self.depths=np.asarray(c['depth_m']);self.ids=np.asarray(c['vertex_ids']);self.lookup={int(v):i for i,v in enumerate(self.ids)}
  params=self.base.parameters;features=np.stack([_parameters(r,d,co) for _,r,d,co in params]);distance=np.linalg.norm(mesh.vertices[self.ids][None]-mesh.vertices[params[:,0].astype(int)][:,None],axis=2);profiles=[]
  for f in m['forward']:
   amplitude=np.clip(np.exp(features@np.asarray(f['amplitude_coefficients'])),1e-7,.8);width=np.clip(np.exp(features@np.asarray(f['width_coefficients'])),.001,.05);profiles.append(amplitude[:,None]*np.exp(-.5*(distance/width[:,None])**f['exponent']))
  self.profiles=np.stack(profiles,axis=2);self.precision=np.linalg.inv(np.asarray(m['error_covariance'])*m['noise_multiplier']**2);self.one=self.precision@np.ones(3);self.denominator=float(self.one.sum());self.min_contacts=1
 def posterior(self,raw,presses):
  raw.validate(self.mesh.n_vertices);presses=list(presses)
  if len(presses)!=raw.n_obs or [p.command.vertex_id for p in presses]!=raw.observed_vertices or len(set(raw.observed_vertices))!=raw.n_obs:raise ValueError('Selected press history mismatch')
  values=[];idx=[]
  for p in presses:
   if not isinstance(p,PressResult):raise TypeError('Only selected PressResult inputs accepted')
   p.validate();v=p.command.vertex_id
   if v not in self.lookup or not np.allclose(p.depth_m,self.depths,rtol=0,atol=1e-12) or np.any(p.force_N[1:]<=0):raise ValueError('Unsupported selected curve')
   i=self.lookup[v];values.append(np.log10(p.force_N[1:])-self.bias[i]);idx.append(i)
  if not presses:return None
  y=np.asarray(values)
  if np.ptp(y)<=1e-5:return np.r_[1.,np.zeros(len(self.profiles))]
  z=y[None]-self.profiles[:,idx,:];b=np.einsum('knc,c->k',z,self.one)/(len(idx)*self.denominator);z=z-b[:,None,None];sse=np.einsum('knc,cd,knd->k',z,self.precision,z,optimize=True)
  b0=float(np.einsum('nc,c->',y,self.one)/(len(idx)*self.denominator));z0=y-b0;null=float(np.einsum('nc,cd,nd->',z0,self.precision,z0));lw=np.r_[np.log(self.base.clean_prior)-.5*null,self.base.log_model_prior-.5*sse];return np.exp(lw-logsumexp(lw))
 def predict_map(self,raw,prior,presses):
  w=self.posterior(raw,presses)
  if w is None:return raw
  return replace(raw,p_abnormal=np.clip(w[1:]@self.base.target_masks,0,1))

if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('--root',required=True);a.add_argument('--out',required=True);v=a.parse_args();print(fit(v.root,v.out))
