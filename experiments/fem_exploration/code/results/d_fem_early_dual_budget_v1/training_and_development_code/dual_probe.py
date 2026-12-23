from pathlib import Path
import sys,json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
R=Path.cwd();sys.path.insert(0,str(R))
from explore.train_anomaly_head import frame_metrics
O=R/'results/d_fem_early_dual_budget_v1';D=O/'development'
with np.load(D/'features.npz') as a:tags=a['tags'];x=a['X'];y=a['y'];rmse=a['logE_rmse']
with np.load(D/'predicted_maps.npz') as a:lookup={tuple(t):i for i,t in enumerate(a['tags'])};q=a['p_abnormal'][[lookup[tuple(t)] for t in tags]]
with np.load(D/'mesh.npz') as a:faces=a['faces']
edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]);edges=np.r_[edges,edges[:,::-1]];A=csr_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(225,225));A.data[:]=1
observed=x[...,20]==0;positive=q>.5;neighbors=(A@positive.T).T;size=np.zeros_like(q);maximum=np.zeros_like(q);anchor=np.zeros_like(q)
for i,row in enumerate(positive):
 ids=np.flatnonzero(row)
 if not len(ids):continue
 n,labels=connected_components(A[ids][:,ids],directed=False)
 for group in range(n):
  nodes=ids[labels==group];size[i,nodes]=len(nodes);maximum[i,nodes]=q[i,nodes].max();observed_nodes=nodes[observed[i,nodes]];anchor[i,nodes]=q[i,observed_nodes].max() if len(observed_nodes) else 0

def summary(v):
 m=frame_metrics(v,y,rmse);det=((v>.5)&y).any(axis=1);r={}
 for pi in [0,1]:
  for t in [5,10,20,30,40,45]:
   u=(tags[:,1]==pi)&(tags[:,3]==t);gt=m['n_gt']>0
   r[str((pi,t))]=dict(dice=float(m['dice'][u&gt].mean()),far=float(m['false_alarm_rate'][u].mean()),detected=float(det[u&gt].mean()),rmse=float(m['logE_rmse'][u].mean()),clean=float(m['clean_scene_false_positive'][u&~gt].mean()))
 return r
base=summary(q);rows=[];early=tags[:,3]<=10

def add(spec,keep):
 keep=keep|early[:,None]|~positive;values=summary(np.where(keep,q,0.));spec['values']=values
 for label,times in [('all_pass',[5,10,20,30,40,45]),('endpoint_pass',[5,10,40,45])]:
  spec[label]=all(v['dice']>=base[k]['dice']-1e-12 and v['detected']>=base[k]['detected']-1e-12 and v['far']<=base[k]['far']+1e-12 for k,v in values.items() if any(k.endswith(','+str(t)+')') or k.endswith(', '+str(t)+')') for t in times))
 spec['far_reduction']=min(1-values[str((pi,t))]['far']/base[str((pi,t))]['far'] for pi in [0,1] for t in [40,45]);spec['dice_gain']=sum(values[str((pi,t))]['dice']-base[str((pi,t))]['dice'] for pi in [0,1] for t in [40,45]);rows.append(spec)
for minimum in [2,3,4,5]:
 for strong in [.6,.7,.8,.9,.95,.99,1.01]:
  for anch in [.5,.7,.9,1.01]:add(dict(kind='component',min_size=minimum,strong=strong,anchor=anch),(size>=minimum)|(maximum>=strong)|(anchor>=anch))
for threshold in [.55,.6,.65,.7,.75,.8,.85,.9,.95]:
 for degree in [1,2,3]:
  for protect in [True,False]:add(dict(kind='boundary',threshold=threshold,neighbors=degree,protect_observed=protect),(q>=threshold)|(neighbors>=degree)|(observed if protect else False))
good=sorted([r for r in rows if r['all_pass'] and r['far_reduction']>0],key=lambda r:(r['far_reduction'],r['dice_gain']),reverse=True);end=sorted([r for r in rows if r['endpoint_pass'] and r['far_reduction']>0],key=lambda r:(r['far_reduction'],r['dice_gain']),reverse=True)
(O/'dual_probe.json').write_text(json.dumps(dict(baseline=base,strict_candidates=good,endpoint_candidates=end,all_candidates=rows),indent=2));print('strict',len(good),'endpoint',len(end));print(json.dumps((good or end)[:2],indent=2))
np.savez_compressed(O/'probe_public_arrays.npz',q=q,tags=tags,y=y,observed=observed,component_size=size,component_max=maximum,component_anchor=anchor,neighbors=neighbors)
