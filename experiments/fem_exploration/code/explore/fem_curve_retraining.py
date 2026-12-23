"""Additional independent TRAIN scenes for selected force-curve classifiers."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.optimize import minimize
from explore.fem_curve_training import objective,unpack,summarize
from explore.fem_contact_curve_training import contact_features
from scipy.special import expit

def augment(x):return np.concatenate([x,contact_features(x).astype(x.dtype)],axis=-1)
def predict(model,x,raw,steps):
 x=augment(x);a,b,c,e=unpack(np.asarray(model['theta']),81,model['hidden']);shape=x.shape[:-1];z=np.clip((x.reshape(-1,81)-model['mean'])/model['scale'],-6,6);p=expit(np.tanh(z@a+b)@c+e).reshape(shape);p=np.where(np.maximum(x[...,19],x[...,69])>1e-5,p,0.);return np.where((steps>=5)[:,None],p,raw)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--train',required=True);ap.add_argument('--validation',required=True);ap.add_argument('--out',required=True);args=ap.parse_args();out=Path(args.out);out.mkdir(exist_ok=False)
 plan=dict(before_fit_and_scores=True,training_scenes=154,hidden=24,costs=[.125,.5,1.],l2=.0001,seed=2026112841,sample_nodes=32,maxiter=500,ftol=1e-10,gtol=1e-6,feature_count=81,feature_recipe='Original70 selected-curve features +11 local curve interactions',validation200_previously_seen=True,fresh5000_read=False,powers=[1,2,4,8,16,32,64,128],agreement=[0,.05,.25,.5],radius_over_5mm=[0,.5,1,2,8]);(out/'plan.json').write_text(json.dumps(plan,indent=2))
 data=[]
 for directory in [args.train,args.validation]:
  q=Path(directory);m=json.loads((q/'manifest.json').read_text());assert hashlib.sha256((q/'features.npz').read_bytes()).hexdigest()==m['features_sha256']
  with np.load(q/'features.npz') as a:data.append({k:a[k] for k in a.files})
 tr,va=data;assert len(set(tr['tags'][:,0]))==154 and len(set(va['tags'][:,0]))==200 and not set(tr['tags'][:,0])&set(va['tags'][:,0]);rng=np.random.default_rng(plan['seed']);indices=np.stack([rng.choice(225,32,False) for _ in tr['X']]);x=augment(tr['X'][np.arange(len(indices))[:,None],indices]).reshape(-1,81).astype(float);y=tr['y'][np.arange(len(indices))[:,None],indices].ravel().astype(float);steps=np.repeat(tr['tags'][:,3],32);mean=x.mean(axis=0);scale=x.std(axis=0);scale[scale<1e-8]=1;x=np.clip((x-mean)/scale,-6,6);baseline=summarize(va['reference_p'],va);rows=[]
 for cost in plan['costs']:
  h=24;t=np.r_[rng.normal(scale=.1,size=81*h),np.zeros(h),rng.normal(scale=.01,size=h),np.log(max(float((y*cost).mean()),1e-6))];w=np.where(y>0,cost,1.)*np.where(steps==5,3.,1.);fit=minimize(objective,t,args=(x,y,w,.0001,h),jac=True,method='L-BFGS-B',options=dict(maxiter=500,ftol=1e-10,gtol=1e-6,maxls=30));model=dict(schema='haptic-curve-interaction-mlp-v1',theta=fit.x.tolist(),mean=mean.tolist(),scale=scale.tolist(),hidden=h,feature_count=81,cost=cost,l2=.0001,optimizer_success=bool(fit.success),optimizer_message=str(fit.message),iterations=int(fit.nit),loss=float(fit.fun),gradient_norm=float(np.max(np.abs(fit.jac))),training_scene_ids=sorted(set(map(int,tr['tags'][:,0]))),sample_seed=plan['seed'],train_features_sha256=hashlib.sha256((Path(args.train)/'features.npz').read_bytes()).hexdigest(),fresh5000_read=False)
  path=out/f'curve_interaction_cost{cost}.json';path.write_text(json.dumps(model));p=np.empty(va['raw_p'].shape)
  for j in range(0,len(p),128):p[j:j+128]=predict(model,va['X'][j:j+128],va['raw_p'][j:j+128],va['tags'][j:j+128,3])
  for radius in plan['radius_over_5mm']:
   for power in plan['powers']:
    for agreement in plan['agreement']:
     q=np.maximum(np.where(va['X'][...,20]<=radius,p**power,0.),np.where(p>=agreement,va['reference_p'],0.));v=summarize(q,va);ok={t:all(v[str((i,t))]['dice']>=baseline[str((i,t))]['dice']-1e-12 and all(v[str((i,t))][k]<=baseline[str((i,t))][k]+1e-12 for k in ['false_alarm_rate','logE_rmse','clean_scene_false_positive']) for i in [0,1]) for t in [5,40]};rows.append(dict(path=str(path.resolve()),radius=radius,power=power,agreement=agreement,early_pass=ok[5],late_pass=ok[40],metrics=v))
  (out/'selection.json').write_text(json.dumps(dict(baseline=baseline,candidates=rows,fresh5000_read=False),indent=2));print(path.name,'fit',fit.success,'gradient',model['gradient_norm'],flush=True)
if __name__=='__main__':main()
