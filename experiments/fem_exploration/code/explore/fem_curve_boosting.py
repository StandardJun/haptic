"""Small Newton-boosted histogram trees; NumPy/SciPy, TRAIN-only splits."""
import numpy as np
from scipy.special import expit

def bin_features(x,edges):
 x=np.asarray(x);return np.stack([np.searchsorted(e,x[:,j],side='right') for j,e in enumerate(edges)],axis=1).astype(np.uint8)

def tree_predict(tree,bins):
 out=np.full(len(bins),float(tree.get('value',0.)))
 if 'feature' not in tree:return out
 mask=bins[:,tree['feature']]<=tree['split'];out[mask]=tree_predict(tree['left'],bins[mask]);out[~mask]=tree_predict(tree['right'],bins[~mask]);return out

def fit_tree(bins,g,h,depth=3,min_leaf=100,l2=1.):
 totalg=float(g.sum());totalh=float(h.sum());node=dict(value=float(np.clip(-totalg/(totalh+l2),-3,3)))
 if depth<=0 or len(g)<2*min_leaf:return node
 best=None;parent=totalg**2/(totalh+l2)
 for j in range(bins.shape[1]):
  n=np.bincount(bins[:,j],minlength=33);gg=np.bincount(bins[:,j],weights=g,minlength=33);hh=np.bincount(bins[:,j],weights=h,minlength=33);nl=np.cumsum(n)[:-1];gl=np.cumsum(gg)[:-1];hl=np.cumsum(hh)[:-1];valid=(nl>=min_leaf)&(len(g)-nl>=min_leaf);gain=.5*(gl*gl/(hl+l2)+(totalg-gl)**2/(np.maximum(totalh-hl,0)+l2)-parent);gain[~valid]=-np.inf;k=int(gain.argmax())
  if gain[k]>1e-8 and (best is None or gain[k]>best[0]):best=(float(gain[k]),j,k)
 if best is None:return node
 _,j,k=best;mask=bins[:,j]<=k;node.update(feature=j,split=k,left=fit_tree(bins[mask],g[mask],h[mask],depth-1,min_leaf,l2),right=fit_tree(bins[~mask],g[~mask],h[~mask],depth-1,min_leaf,l2));return node

def predict(model,x,raw,steps):
 shape=x.shape[:-1];bins=bin_features(x.reshape(-1,x.shape[-1]),[np.asarray(e) for e in model['edges']]);score=np.full(len(bins),model['base_score'],float)
 for tree in model['trees']:score+=model['learning_rate']*tree_predict(tree,bins)
 p=expit(score).reshape(shape);p=np.where(np.maximum(x[...,19],x[...,-1])>1e-5,p,0.);return np.where((steps>=5)[:,None],p,raw)
