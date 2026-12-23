from pathlib import Path
import sys,json
import numpy as np
R=Path.cwd();sys.path.insert(0,str(R))
from explore.fem_residual_curve_head import blend_scores
from explore.train_anomaly_head import frame_metrics
O=R/'results/d_fem_early_dual_budget_v1';D=O/'development'
with np.load(O/'probe_public_arrays.npz') as a:q=a['q'];tags=a['tags'];y=a['y']
with np.load(D/'features.npz') as a:rmse=a['logE_rmse']

def summary(v):
 m=frame_metrics(v,y,rmse);det=((v>.5)&y).any(axis=1);r={}
 for pi in [0,1]:
  for t in [5,10,20,30,40,45]:
   u=(tags[:,1]==pi)&(tags[:,3]==t);gt=m['n_gt']>0
   r[str((pi,t))]=dict(dice=float(m['dice'][u&gt].mean()),far=float(m['false_alarm_rate'][u].mean()),detected=float(det[u&gt].mean()),rmse=float(m['logE_rmse'][u].mean()),clean=float(m['clean_scene_false_positive'][u&~gt].mean()))
 return r
base=summary(q);rows=[]
for count in [40,80,120]:
 with np.load(O/f'residual_{count}_development.npz') as a:p=a['p'];assert np.array_equal(tags,a['tags'])
 for power in [1,1.5,2,3,4,6,8,12]:
  for weight in [.25,.5,.75,1.]:
   spec=dict(trees=count,power=power,weight=weight,ramp_start=10,ramp_end=30,model_path=str((O/f'residual_{count}.json').resolve()));v=summary(blend_scores(q,p,tags[:,3],spec));spec['values']=v
   for label,times in [('all_pass',[5,10,20,30,40,45]),('endpoint_pass',[5,10,40,45])]:
    spec[label]=all(v[str((pi,t))]['dice']>=base[str((pi,t))]['dice']-1e-12 and v[str((pi,t))]['far']<=base[str((pi,t))]['far']+1e-12 and v[str((pi,t))]['clean']<=base[str((pi,t))]['clean']+1e-12 for pi in [0,1] for t in times)
   spec['far_reduction']=min(1-v[str((pi,t))]['far']/base[str((pi,t))]['far'] for pi in [0,1] for t in [40,45]);spec['dice_gain']=sum(v[str((pi,t))]['dice']-base[str((pi,t))]['dice'] for pi in [0,1] for t in [40,45]);rows.append(spec)
good=sorted([r for r in rows if r['all_pass'] and r['far_reduction']>0],key=lambda r:(r['far_reduction'],r['dice_gain']),reverse=True);end=sorted([r for r in rows if r['endpoint_pass'] and r['far_reduction']>0],key=lambda r:(r['far_reduction'],r['dice_gain']),reverse=True)
(O/'residual_probe.json').write_text(json.dumps(dict(baseline=base,strict_candidates=good,endpoint_candidates=end,all_candidates=rows),indent=2));print('ALL FOUR STRICT',len(good),'ENDPOINT',len(end));print(json.dumps((good or end)[:2],indent=2))
