from pathlib import Path
import sys,json
import numpy as np
R=Path.cwd();sys.path.insert(0,str(R))
from explore.fem_curve_retraining import predict
from explore.train_anomaly_head import frame_metrics
O=R/'results/d_fem_early_dual_budget_v1';D=O/'development'
with np.load(D/'features.npz') as a:d={k:a[k] for k in ['X','y','tags','raw_p','logE_rmse']}
with np.load(O/'probe_public_arrays.npz') as a:q=a['q'];assert np.array_equal(a['tags'],d['tags'])

def summary(v):
 m=frame_metrics(v,d['y'],d['logE_rmse']);det=((v>.5)&d['y']).any(axis=1);r={}
 for pi in [0,1]:
  for t in [5,10,20,30,40,45]:
   u=(d['tags'][:,1]==pi)&(d['tags'][:,3]==t);gt=m['n_gt']>0
   r[str((pi,t))]=dict(dice=float(m['dice'][u&gt].mean()),far=float(m['false_alarm_rate'][u].mean()),detected=float(det[u&gt].mean()),rmse=float(m['logE_rmse'][u].mean()),clean=float(m['clean_scene_false_positive'][u&~gt].mean()))
 return r
base=summary(q);rows=[];predictions=[];paths=[]
for cost in [.125,.5,1.]:
 path=R/f'results/d_fem_early_curve_retrained154_models/curve_interaction_cost{cost}.json';model=json.loads(path.read_text());p=np.empty_like(q)
 for j in range(0,len(p),128):p[j:j+128]=predict(model,d['X'][j:j+128],d['raw_p'][j:j+128],d['tags'][j:j+128,3])
 predictions.append(p);paths.append(str(path.resolve()))
 for power in [2,3,4,5,6,8,12,16]:
  for weight in [.25,.5,.75,1.]:
   alpha=weight*np.clip((d['tags'][:,3]-10)/20,0,1)[:,None];score=(1-alpha)*q+alpha*p**power;values=summary(score);r=dict(cost=cost,power=power,weight=weight,ramp_start=10,ramp_end=30,model_path=str(path.resolve()),values=values)
   for label,times in [('all_pass',[5,10,20,30,40,45]),('endpoint_pass',[5,10,40,45])]:
    r[label]=all(values[str((pi,t))]['dice']>=base[str((pi,t))]['dice']-1e-12 and values[str((pi,t))]['detected']>=base[str((pi,t))]['detected']-1e-12 and values[str((pi,t))]['far']<=base[str((pi,t))]['far']+1e-12 and values[str((pi,t))]['clean']<=base[str((pi,t))]['clean']+1e-12 for pi in [0,1] for t in times)
   r['far_reduction']=min(1-values[str((pi,t))]['far']/base[str((pi,t))]['far'] for pi in [0,1] for t in [40,45]);r['dice_gain']=sum(values[str((pi,t))]['dice']-base[str((pi,t))]['dice'] for pi in [0,1] for t in [40,45]);rows.append(r)
 print('Predicted',cost,flush=True)
good=sorted([r for r in rows if r['all_pass'] and r['far_reduction']>0],key=lambda r:(r['far_reduction'],r['dice_gain']),reverse=True);end=sorted([r for r in rows if r['endpoint_pass'] and r['far_reduction']>0],key=lambda r:(r['far_reduction'],r['dice_gain']),reverse=True)
np.savez_compressed(O/'fusion_expert_predictions.npz',p=predictions,tags=d['tags']);(O/'fusion_probe.json').write_text(json.dumps(dict(baseline=base,strict_candidates=good,endpoint_candidates=end,all_candidates=rows,model_paths=paths),indent=2));print('STRICT',len(good),'ENDPOINT',len(end));print(json.dumps((good or end)[:2],indent=2))
