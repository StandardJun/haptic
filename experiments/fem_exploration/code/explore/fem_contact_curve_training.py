"""Contact-local force-curve evidence: TRAIN-selected public observations only."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from explore.fem_curve_training import objective,unpack,summarize

def contact_features(x):
 z1=-x[...,58];z2=-x[...,59];mag=np.hypot(z1,z2);ratio=np.divide(z2,z1,out=np.zeros_like(z1),where=np.abs(z1)>1e-6)
 return np.stack([x[...,17],x[...,18],x[...,19],z1,z2,np.log1p(mag*100),np.clip(ratio,-4,4),x[...,17]*np.clip(ratio,-4,4),x[...,18]*np.clip(ratio,-4,4),np.minimum(mag/np.maximum(x[...,18],1e-5),10),np.log1p(np.maximum(x[...,18],0)*100)],axis=-1).astype(float)

def main():
 root=Path(__file__).resolve().parents[1];out=root/'results/d_fem_early_contact_curve_models';out.mkdir(exist_ok=False)
 data=[]
 for role in ['train','historical_validation']:
  with np.load(root/f'results/d_fem_curves_{role}_features/features.npz') as a:d={k:a[k] for k in a.files}
  keep=np.isin(d['tags'][:,3],[5,40]);data.append({k:(v[keep] if len(v)==len(keep) else v) for k,v in d.items()})
 tr,va=data;observed=tr['X'][...,20]==0;xx=contact_features(tr['X']);x=xx[observed];y=tr['y'][observed].astype(float);mean=x.mean(axis=0);scale=x.std(axis=0);scale[scale<1e-8]=1;x=np.clip((x-mean)/scale,-8,8);vx=np.clip((contact_features(va['X'])-mean)/scale,-8,8);rng=np.random.default_rng(2026112839);rows=[];baseline=summarize(va['reference_p'],va)
 plan=dict(training_only=sorted(set(map(int,tr['tags'][:,0]))),validation200_seen=True,fresh5000_read=False,features='Contact-local3stiffness+2shapes+6interactions; selectedcurve only',min_contacts=5,hidden=16,l2=[.001,.0001,.00001],cost=[.125,.5,1],powers=[1,2,4,8,16,32,64,128],agreement=[0,.05,.25,.5],maxiter=500)
 (out/'plan.json').write_text(json.dumps(plan,indent=2))
 for l2 in plan['l2']:
  for cost in plan['cost']:
   h=plan['hidden'];theta=np.r_[rng.normal(scale=.1,size=x.shape[1]*h),np.zeros(h),rng.normal(scale=.01,size=h),np.log(max(float((y*cost).mean()),1e-6))];w=np.where(y>0,cost,1.)
   fit=minimize(objective,theta,args=(x,y,w,l2,h),jac=True,method='L-BFGS-B',options=dict(maxiter=500,gtol=1e-6,ftol=1e-10,maxls=30));a,b,c,e=unpack(fit.x,x.shape[1],h);p=expit(np.tanh(vx@a+b)@c+e);p=np.where((va['X'][...,20]==0)&(va['X'][...,-1]>1e-5),p,0.)
   model=dict(l2=l2,cost=cost,mean=mean.tolist(),scale=scale.tolist(),theta=fit.x.tolist(),hidden=h,converged=bool(fit.success),message=str(fit.message),iterations=int(fit.nit));name=f'contact_curve_l2{l2}_cost{cost}';path=out/(name+'.json');path.write_text(json.dumps(model,indent=2));local=[]
   for power in plan['powers']:
    for agreement in plan['agreement']:
     q=np.maximum(p**power,np.where(p>=agreement,va['reference_p'],0.));v=summarize(q,va);ok={t:all(v[str((i,t))]['dice']>=baseline[str((i,t))]['dice']-1e-12 and all(v[str((i,t))][k]<=baseline[str((i,t))][k]+1e-12 for k in ['false_alarm_rate','logE_rmse','clean_scene_false_positive']) for i in [0,1]) for t in [5,40]};local.append(dict(path=str(path),power=power,agreement=agreement,early_pass=ok[5],late_pass=ok[40],metrics=v))
   rows+=local;good=[r for r in local if r['early_pass']];best=max(good,key=lambda r:min(r['metrics'][str((i,5))]['detected'] for i in [0,1]),default=None);print(name,'fit',fit.success,'BEST',best,flush=True)
   (out/'selection.json').write_text(json.dumps(dict(baseline=baseline,candidates=rows,new_test_read=False),indent=2))
if __name__=='__main__':main()
