from pathlib import Path
import sys,json
import numpy as np
R=Path.cwd();sys.path.insert(0,str(R))
from explore.fem_residual_curve_head import blend_scores
from explore.train_anomaly_head import frame_metrics
O=R/'results/d_fem_early_dual_budget_v1'
plan=dict(before_scores=True,reason='Coarse correction improved40/45 endpoints but changed earlier intermediate maps. Keep entire first30 predictions exact, then ramp through40. Refine around the sole coarse feasible operating point.',trees=120,powers=[2,2.5,3,3.5,4],weights=[.1,.15,.2,.25,.3,.35,.4],ramp_start=30,ramp_end=40,selection='DEV200 only, allfour endpoints nonworse; maximize worst relative FAR reduction. Previous100 capture not inspected.')
(O/'refinement_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
with np.load(O/'probe_public_arrays.npz') as a:q=a['q'];tags=a['tags'];y=a['y']
with np.load(O/'residual_120_development.npz') as a:p=a['p'];assert np.array_equal(tags,a['tags'])
b=json.loads((O/'residual_probe.json').read_text())['baseline'];rows=[]
for power in plan['powers']:
 for weight in plan['weights']:
  spec=dict(trees=120,power=power,weight=weight,ramp_start=30,ramp_end=40,model_path=str((O/'residual_120.json').resolve()));v=blend_scores(q,p,tags[:,3],spec);m=frame_metrics(v,y,np.zeros(len(v)));det=((v>.5)&y).any(axis=1);values={}
  for pi in [0,1]:
   for t in [40,45]:
    u=(tags[:,1]==pi)&(tags[:,3]==t);gt=m['n_gt']>0;values[str((pi,t))]=dict(dice=float(m['dice'][u&gt].mean()),far=float(m['false_alarm_rate'][u].mean()),detected=float(det[u&gt].mean()))
  spec['values']=values;spec['pass']=all(vv['dice']>=b[k]['dice']-1e-12 and vv['far']<=b[k]['far']+1e-12 for k,vv in values.items());spec['far_reduction']=min(1-vv['far']/b[k]['far'] for k,vv in values.items());spec['dice_gain']=sum(vv['dice']-b[k]['dice'] for k,vv in values.items());rows.append(spec)
good=sorted([r for r in rows if r['pass'] and r['far_reduction']>0],key=lambda r:(r['far_reduction'],r['dice_gain']),reverse=True);(O/'refinement.json').write_text(json.dumps(dict(baseline=b,candidates=rows,eligible=good),indent=2)+'\n');print('ELIGIBLE',len(good));print(json.dumps(good[:2],indent=2))
