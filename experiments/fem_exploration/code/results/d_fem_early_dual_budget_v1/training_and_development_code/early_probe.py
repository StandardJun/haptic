from pathlib import Path
import sys,json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
R=Path.cwd();sys.path.insert(0,str(R))
from explore.train_anomaly_head import frame_metrics
out=R/'results/d_fem_early_dual_budget_v1'
with np.load(R/'results/d_fem_early_area_v1/dev_predictions.npz') as a:d={k:a[k] for k in a.files}
with np.load(R/'results/d_fem_early_curve_coverage_features/features.npz') as a:
 tags=a['tags'];allx=a['X']
use=np.isin(tags[:,3],[5,10]);x=allx[use];del allx
assert np.array_equal(tags[use],d['tags'])
paths=json.loads((R/'results/d_fem_early_area_v1/probe_results.json').read_text())['paths'];costs=[json.loads(Path(p).read_text())['cost'] for p in paths];p=d['p'][costs.index(.5)];q=np.maximum(d['base'],np.where(x[...,20]<=1,p**2,0.));observed=x[...,20]==0
with np.load(R/'results/d_fem_early_curve_coverage_features/mesh.npz') as a:faces=a['faces']
edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]);edges=np.r_[edges,edges[:,::-1]];A=csr_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(225,225));A.data[:]=1
positive=q>.5;neighbors=(A@positive.T).T;size=np.zeros_like(q);maximum=np.zeros_like(q);anchor=np.zeros_like(q)
for i,row in enumerate(positive):
 ids=np.flatnonzero(row)
 if not len(ids):continue
 n,labels=connected_components(A[ids][:,ids],directed=False)
 for group in range(n):
  nodes=ids[labels==group];size[i,nodes]=len(nodes);maximum[i,nodes]=q[i,nodes].max();observed_nodes=nodes[observed[i,nodes]];anchor[i,nodes]=q[i,observed_nodes].max() if len(observed_nodes) else 0

def summary(v):
 m=frame_metrics(v,d['y'],np.zeros(len(v)));det=((v>.5)&d['y']).any(axis=1);r={}
 for pi in [0,1]:
  for t in [5,10]:
   u=(d['tags'][:,1]==pi)&(d['tags'][:,3]==t);gt=m['n_gt']>0
   r[str((pi,t))]=dict(dice=float(m['dice'][u&gt].mean()),far=float(m['false_alarm_rate'][u].mean()),detected=float(det[u&gt].mean()))
 return r
base=summary(q);rows=[]
for minimum in [2,3,4]:
 for strong in [.6,.7,.8,.9,.95,.99]:
  for anch in [.5,.7,.9,.99,1.01]:
   keep=(size>=minimum)|(maximum>=strong)|(anchor>=anch);values=summary(np.where(keep,q,0.));rows.append(dict(kind='component',min_size=minimum,strong=strong,anchor=anch,values=values))
for threshold in [.55,.6,.65,.7,.75,.8,.9]:
 for degree in [1,2,3]:
  for protect in [True,False]:
   keep=(q>=threshold)|(neighbors>=degree)|(observed if protect else False);values=summary(np.where(keep,q,0.));rows.append(dict(kind='boundary',threshold=threshold,neighbors=degree,protect_observed=protect,values=values))
for r in rows:
 r['pass']=all(v['dice']>=base[k]['dice']-1e-12 and v['detected']>=base[k]['detected']-1e-12 and v['far']<=base[k]['far']+1e-12 for k,v in r['values'].items());r['far_reduction']=sum(base[k]['far']-v['far'] for k,v in r['values'].items());r['dice_gain']=sum(v['dice']-base[k]['dice'] for k,v in r['values'].items())
good=sorted([r for r in rows if r['pass'] and r['far_reduction']>0],key=lambda r:(r['far_reduction'],r['dice_gain']),reverse=True)
(out/'early_probe.json').write_text(json.dumps(dict(baseline=base,strict_candidates=good,all_candidates=rows),indent=2));print('strict',len(good));print(json.dumps(good[:3],indent=2))
