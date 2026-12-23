"""Public observation features plus TRAIN-fitted spatial inverse uncertainty."""
from pathlib import Path
import json
import numpy as np
from scipy.special import logsumexp
from haptic.contracts import Inclusion
from contact.mock import ray_hits_inclusion
from explore.fem_early_head import FEMEarlyFeatures as BaseFeatures,FEATURE_NAMES as BASE_NAMES
from explore.fem_template_head import FEMTemplateHead
ROOT=Path(__file__).resolve().parents[1]
EXTRA=[]
for n in [1,2]:
 EXTRA += [f'template{n}_{x}' for x in ['logit','full','core1mm','core2mm','core3mm','entropy','best_error','null_probability','neighbor','peak_relative','logit_squared']]
FEATURE_NAMES=list(BASE_NAMES)+EXTRA

def feature_names(mode='map_contact'):return list(FEATURE_NAMES)

class FEMEarlyFeatures:
 def __init__(self,mesh,calibration=None,feature_mode='map_contact'):
  self.base=BaseFeatures(mesh,calibration,'map_contact');self.mesh=mesh
  self.head=FEMTemplateHead(ROOT/'results/d_fem_early_diagnosis/template_training_v1/template_single_noise_1.json',mesh)
  h=self.head;self.masks=[h.target_masks]
  for margin in [.001,.002,.003]:
   masks=[]
   for anchor,radius,depth,contrast in h.parameters:
    anchor=int(anchor);center=mesh.vertices[anchor]-mesh.normals[anchor]*(radius+depth)
    masks.append(ray_hits_inclusion(mesh,Inclusion(center,float(radius-margin),4.),.025))
   self.masks.append(np.asarray(masks,dtype=float))
  self.masks=np.concatenate(self.masks,axis=1)
  a=mesh.adjacency.astype(float);self.smoothing=__import__('scipy').sparse.diags(1/np.maximum(np.asarray(a.sum(axis=1)).ravel(),1))@a
 def transform(self,raw,prior,observations):
  x=self.base.transform(raw,prior,observations);h=self.head
  obs,idx=h._observations(raw,observations)
  if len(obs)<3:return np.c_[x,np.zeros((len(x),len(EXTRA)),np.float32)].astype(np.float32)
  c=np.array([o.logE_hat for o in obs])-h.bias[idx];y=c-c.mean();r=h.profiles[:,idx];z=r-r.mean(axis=1)[:,None];sse=((z-y)**2).sum(axis=1)
  parts=[]
  for mult in [1,2]:
   sigma=h.sigma*mult;lw=np.r_[np.log(h.clean_prior)-float(y@y)/(2*sigma*sigma),h.log_model_prior-sse/(2*sigma*sigma)];w=np.exp(lw-logsumexp(lw));p=w[1:]@self.masks;p0=p[:len(x)];logit=np.log(np.clip(p0,1e-5,1-1e-5))-np.log1p(-np.clip(p0,1e-5,1-1e-5));entropy=-float(np.sum(w*np.log(np.maximum(w,1e-300))))/np.log(len(w));err=float(np.sqrt(sse.min()/len(obs))/h.sigma)
   parts += [logit,p0,p[len(x):2*len(x)],p[2*len(x):3*len(x)],p[3*len(x):],np.full(len(x),entropy),np.full(len(x),min(err,20)),np.full(len(x),w[0]),np.asarray(self.smoothing@p0).ravel(),p0/max(float(p0.max()),1e-6),logit*logit]
  out=np.c_[x,np.column_stack(parts)].astype(np.float32)
  if out.shape!=(len(x),len(FEATURE_NAMES)) or not np.isfinite(out).all():raise ValueError('Invalid physics features')
  return out
