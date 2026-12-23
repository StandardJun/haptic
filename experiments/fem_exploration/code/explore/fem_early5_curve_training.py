"""First-five-specific supervised curve classification; no late-point loss dominance."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.special import expit
from explore.ab_data import load_bundle
from explore.ab_fem_cache import load_scene_cache
from explore.fem_early_head import FEMEarlyFeatures
from explore.fem_contact_curve_training import contact_features
from explore.fem_curve_boosting import fit_tree,tree_predict,bin_features
from explore.fem_curve_training import summarize

def prefix_features(values,shape):
 """Public evidence from exactly five selected scalar estimates/curves."""
 values=np.asarray(values);shape=np.asarray(shape);x=np.zeros((*values.shape,70),np.float32);x[...,17]=np.clip(values-np.median(values,axis=-1)[...,None],-1,1);x[...,18]=np.clip(values-np.quantile(values,.25,axis=-1)[...,None],-1,1);x[...,19]=np.minimum(np.ptp(values,axis=-1),1)[...,None];x[...,58:60]=shape;x[...,69]=np.linalg.norm(shape,axis=-1).max(axis=-1)[...,None];return contact_features(x)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);args=ap.parse_args();root=Path(__file__).resolve().parents[1];out=Path(args.out);out.mkdir(exist_ok=False)
 plan=dict(before_fit=True,TRAIN154_only=True,reason='Previous contact classifier had 8x more40contact rows than5contact rows. Train the early expert on exactly5 selected contacts.',prefixes_per_train_case=64,geometry_prefix_repeats=8,random5_prefixes=56,n_selected=5,seed=2026112842,depth=[3,4],trees=[200,400,600],cost=.5,min_leaf=80,l2=1.,learning_rate=.075,powers=[1,2,4,8,16,32,64,128],baseline_agreement=[0,.05,.25,.5,1],evaluation='200 already-seen development cases under fixed geometry coverage prefix; new5000 untouched');(out/'plan.json').write_text(json.dumps(plan,indent=2))
 sources=[('results/d_ab_data/train','results/d_ab_cache/train'),('results/d_ab_data/validation','results/d_ab_cache/validation'),('results/d_fem_early_extra_training_data','results/d_fem_early_extra_training_cache')];curvepath=root/'results/d_fem_precision_v2/curve_calibration.npz'
 with np.load(curvepath) as a:bias=a['shape_bias'];vertex_ids=a['vertex_ids']
 calibration=root/'results/d_fem_early_diagnosis/geometry_calibration.json';rng=np.random.default_rng(plan['seed']);xs=[];ys=[];scene_ids=[];source_records=[];coverage=np.array([98,139,63,147,41]);lookup={int(v):i for i,v in enumerate(vertex_ids)};cover_idx=np.array([lookup[int(v)] for v in coverage])
 for data,cache in sources:
  mesh,scenes,_,_=load_bundle(root/data);cal=FEMEarlyFeatures(mesh,calibration);source_records.append(dict(data=data,cache=cache,data_manifest_sha256=hashlib.sha256((root/data/'manifest.json').read_bytes()).hexdigest(),cache_manifest_sha256=hashlib.sha256((root/cache/'manifest.json').read_bytes()).hexdigest()))
  for scene in scenes:
   bank=load_scene_cache(root/cache,scene.scene_id);assert np.array_equal(bank['vertex_ids'],vertex_ids);values=bank['logE_hat']-cal.bias[vertex_ids];shape=np.log(bank['force_N'][:,1:3]/bank['force_N'][:,3:4])-bias;indices=np.r_[np.tile(cover_idx,(8,1)),np.stack([rng.choice(49,5,False) for _ in range(56)])];features=prefix_features(values[indices],shape[indices]);xs.append(features.reshape(-1,11));ys.append(scene.gt_abnormal[vertex_ids[indices]].ravel());scene_ids.append(scene.scene_id)
 assert len(set(scene_ids))==154
 x=np.concatenate(xs);y=np.concatenate(ys).astype(float);np.savez_compressed(out/'training_features.npz',X=x,y=y,scene_ids=np.array(scene_ids));edges=[np.unique(np.quantile(x[:,j],np.linspace(0,1,33)[1:-1])).tolist() for j in range(11)];bins=bin_features(x,[np.asarray(e) for e in edges]);w=np.where(y>0,.5,1.);base=float(np.log(np.sum(w*y)/np.sum(w*(1-y))));print('TRAIN FEATURES READY',x.shape,flush=True)
 # Prepare predetermined geometry coverage observations for already-seen development200.
 vx=[];vy=[];tags=[];activity=[]
 for fold,(data,cache) in enumerate([('results/d_ab_data/holdout','results/d_ab_cache/holdout'),('results/d_fem_early_fresh_data','results/d_fem_early_fresh_cache')]):
  mesh,scenes,_,_=load_bundle(root/data);cal=FEMEarlyFeatures(mesh,calibration)
  for scene in scenes:
   bank=load_scene_cache(root/cache,scene.scene_id);values=bank['logE_hat'][cover_idx]-cal.bias[coverage];shape=np.log(bank['force_N'][cover_idx,1:3]/bank['force_N'][cover_idx,3:4])-bias[cover_idx];local=prefix_features(values,shape);full=np.zeros((225,11));full[coverage]=local;vx.append(full);activity.append(bool(np.linalg.norm(shape,axis=1).max()>1e-5));vy.append(scene.gt_abnormal);tags.append([scene.scene_id,0,0,5,0,fold])
 vx=np.asarray(vx);vy=np.asarray(vy);tags=np.asarray(tags);vb=bin_features(vx.reshape(-1,11),[np.asarray(e) for e in edges]);rows=[]
 for depth in [3,4]:
  score=np.full(len(y),base);vscore=np.full(len(vb),base);trees=[]
  for iteration in range(1,601):
   p=expit(score);tree=fit_tree(bins,w*(p-y),w*p*(1-p),depth,80,1.);score+=.075*tree_predict(tree,bins);vscore+=.075*tree_predict(tree,vb);trees.append(tree)
   if iteration%100==0:print('ITER',depth,iteration,flush=True)
   if iteration not in [200,400,600]:continue
   model=dict(schema='haptic-contact-curve-boosting-v1',feature_count=11,edges=edges,base_score=base,learning_rate=.075,trees=trees,training_scene_ids=sorted(scene_ids),source_records=source_records,early_contact_count=5,random_prefix_seed=plan['seed'],training_feature_sha256=hashlib.sha256((out/'training_features.npz').read_bytes()).hexdigest(),quiet_gate=1e-5,fresh5000_read=False,semantics='First5-only selected-curve classifier; cost-sensitive score, not physical posterior');path=out/f'early5_depth{depth}_{iteration}.json';path.write_text(json.dumps(model));p=expit(vscore).reshape(200,225);support=np.zeros(225,bool);support[coverage]=True;p=np.where(support[None]&np.asarray(activity)[:,None],p,0.)
   # Score directly against truth on full225, without baseline OR; reference agreement can be tested in the integrated runner.
   for power in plan['powers']:
    pred=p**power>.5;fp=(pred&~vy).sum(axis=1);ngt=vy.sum(axis=1);dice=2*(pred&vy).sum(axis=1)/np.maximum(pred.sum(axis=1)+ngt,1);rows.append(dict(path=str(path.resolve()),power=power,detection5=float((pred&vy).any(axis=1)[ngt>0].mean()),dice5=float(dice[ngt>0].mean()),false_alarm_rate5=float((fp/(225-ngt)).mean()),clean_scene_false_positive5=float((fp[ngt==0]>0).mean()),early_zero_FP=not bool(fp.any())))
   (out/'selection.json').write_text(json.dumps(dict(candidates=rows,validation_role='Previouslyseen200development',not_final_independent_evidence=True),indent=2));print('CHECKPOINT',depth,iteration,flush=True)
if __name__=='__main__':main()
