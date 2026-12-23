"""Replay the original first8 scenes, seed0/prior/H40, and verify archived numbers.
This validates a small replay; the representative0.717 is from the saved100-scene evaluation.
"""
from pathlib import Path
import os,csv,json,hashlib,copy
import numpy as np,yaml
ROOT=Path(__file__).resolve().parent;os.chdir(ROOT)
from explore.prediction_episode import run_rows
from explore import dataset
proof=json.loads((ROOT/'archive_verification.json').read_text())
for file,digest in proof['source_locks_verified'].items():
 assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==digest,file
model=ROOT/'results/d_anomaly_head_training/models/spatial_l2_0p01_w0p25.json'
assert hashlib.sha256(model.read_bytes()).hexdigest()==proof['preserved_model_sha256']
cfg=yaml.safe_load((ROOT/'configs/d_learned_anomaly_head.yaml').read_text());c=copy.deepcopy(cfg['base']);c.update(copy.deepcopy(cfg['priors'][0]['override']));m=next(m for m in cfg['methods'] if m['name']=='head_model');c.update(n_scenes=8,policy=m['policy'],prediction_head=m['prediction_head'],seed=0,scene_seed=cfg['scene_seed'],budget=40)
small=copy.deepcopy(cfg);small['base']['n_scenes']=8;felt=dataset.build(small)['felt']
actual=run_rows(c,felt);expected={(int(r['scene_id']),int(r['step'])):r for r in csv.DictReader((ROOT/'fixtures/smoke_expected.csv').open()) if r['method']=='head_model' and r['prior']=='prior' and int(r['seed'])==0 and int(r['scene_id'])<8}
errors={k:0. for k in ['dice','false_alarm_rate','logE_rmse','clean_scene_false_positive']}
for row in actual:
 old=expected[(row['scene_id'],row['step'])]
 for k,v in row.items():
  if k not in old:continue
  if k=='organ':assert v==old[k];continue
  if v=='':assert old[k]=='';continue
  assert np.isclose(float(v),float(old[k]),rtol=0,atol=1e-12,equal_nan=True),(row['scene_id'],row['step'],k,v,old[k])
  if k in errors and np.isfinite(float(v)):errors[k]=max(errors[k],abs(float(v)-float(old[k])))
result=dict(backend='surrogate only',scenes=8,seed=0,prior='prior',contacts=40,replayed_frames=len(actual),all_archived_numeric_fields_match=True,four_metric_max_error=errors,full100_rerun_this_turn=False)
(ROOT/'smoke_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
