"""Staged curve-aware classifier; raw acquisition map and press budget preserved."""
from pathlib import Path
from dataclasses import replace
import json,hashlib
import numpy as np
from scipy.special import expit
from explore.fem_curve_features import SelectedCurveFeatures
from explore.fem_curve_training import predict as mlp_predict
from explore.fem_curve_boosting import bin_features,tree_predict
from explore.fem_contact_curve_training import contact_features
from explore.fem_supported_head import FEMSupportedHead

def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def expert_predict(spec,x,raw):
 model=spec['model'];kind=spec['kind']
 if kind=='global_mlp81':
  from explore.fem_curve_retraining import predict as interaction_predict
  p=interaction_predict(model,x[None],raw.p_abnormal[None],np.array([raw.n_obs]))[0]
 elif kind=='global_mlp':p=mlp_predict(model,x[None],raw.p_abnormal[None],np.array([raw.n_obs]))[0]
 elif kind=='contact_boost':
  selected = (x[:,20]==0) if raw.n_obs==5 and spec['radius_over_5mm']==0 else np.ones(len(x),bool)
  bins=bin_features(contact_features(x[selected]),[np.asarray(e) for e in model['edges']]);score=np.full(len(bins),model['base_score'],float)
  for tree in model['trees']:score+=model['learning_rate']*tree_predict(tree,bins)
  p=np.zeros(len(x));p[selected]=expit(score);p=np.where(x[:,-1]>1e-5,p,0.)
 else:raise ValueError('Unknown curve expert type')
 if p.shape!=(len(x),) or not np.isfinite(p).all() or np.any(p<0) or np.any(p>1):raise ValueError('Invalid curve expert score')
 return p

class FEMCurveHeadV2:
 uses_selected_curves=True
 def __init__(self,path,mesh):
  self.path=Path(path);self.model=json.loads(self.path.read_text());m=self.model
  if m.get('schema')!='haptic-staged-selected-curve-head-v2' or m['min_contacts']!=5 or m['late_start']!=11:raise ValueError('Unsupported curve head schema/prefix')
  for key in ['reference_head','geometry_calibration','curve_calibration']:
   if _sha(m[key+'_path'])!=m[key+'_sha256']:raise ValueError('Curve head asset binding differs: '+key)
  for source,expected in m['source_sha256'].items():
   if _sha(source)!=expected:raise ValueError('Curve head source binding differs: '+source)
  self.features=SelectedCurveFeatures(mesh,m['geometry_calibration_path'],m['curve_calibration_path'],m['curve_calibration_sha256']);self.reference=FEMSupportedHead(m['reference_head_path'],mesh)
  self.early,self.late=dict(m['early']),dict(m['late'])
  for spec in [self.early,self.late]:
   if _sha(spec['path'])!=spec['sha256']:raise ValueError('Expert model SHA differs')
   spec['model']=json.loads(Path(spec['path']).read_text())
   if not np.isfinite(spec['power']) or spec['power']<1 or not 0<=spec['agreement']<=1 or not np.isfinite(spec['radius_over_5mm']) or spec['radius_over_5mm']<0:raise ValueError('Invalid expert confidence/support rule')
  self.memory=np.zeros(mesh.n_vertices);self.prefix=None;self.early_snapshot=None
 def predict_map(self,raw,prior,observations,presses):
  x=self.features.transform(raw,prior,observations,presses)
  if raw.n_obs==0:self.memory[:]=0;self.prefix=None;self.early_snapshot=None
  reference=self.reference.predict_map(raw,prior,observations)
  if raw.n_obs>=11 and self.model.get('late_reference_mode')=='old_base_without5_memory':
   reference=self.reference.reference.predict_map(raw,prior)
  if raw.n_obs<5:return reference
  if 5<raw.n_obs<11 and self.model.get('early_update_mode')=='snapshot5':
   if self.early_snapshot is None or tuple(raw.observed_vertices[:5])!=self.prefix:raise ValueError('Missing actual5-contact snapshot')
   return replace(raw,p_abnormal=self.early_snapshot.copy())
  spec=self.early if raw.n_obs<11 else self.late;p=expert_predict(spec,x,raw);q=np.maximum(np.where(x[:,20]<=spec['radius_over_5mm'],p**spec['power'],0.),np.where(p>=spec['agreement'],reference.p_abnormal,0.))
  if raw.n_obs==5:self.memory=np.where(q>.5,q,0.);self.prefix=tuple(raw.observed_vertices);self.early_snapshot=q.copy()
  elif self.prefix is None or tuple(raw.observed_vertices[:5])!=self.prefix:raise ValueError('Curve head requires ordered reset and5-contact snapshot')
  if raw.n_obs>=11:q=np.maximum(q,self.memory)
  out=replace(raw,p_abnormal=np.clip(q,0,1));out.validate(len(q));return out
