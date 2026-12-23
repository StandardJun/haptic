"""Curve-aware nonlinear calibration; selected original force samples, unchanged press budget."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from explore.train_anomaly_head import frame_metrics,write_csv

def unpack(t,d,h):
 k=d*h;return t[:k].reshape(d,h),t[k:k+h],t[k+h:k+2*h],t[-1]
def objective(t,x,y,w,l2,h):
 a,b,c,e=unpack(t,x.shape[1],h);z=np.tanh(x@a+b);score=z@c+e;total=w.sum();error=w*(expit(score)-y)/total;dz=error[:,None]*c*(1-z*z)
 loss=float((w*(np.logaddexp(0,score)-y*score)).sum()/total+.5*l2*((a*a).sum()+c@c))
 grad=np.r_[(x.T@dz+l2*a).ravel(),dz.sum(axis=0),z.T@error+l2*c,error.sum()]
 return loss,grad

def predict(model,x,raw,steps):
 a,b,c,e=unpack(np.asarray(model['theta']),x.shape[-1],model['hidden']);shape=x.shape[:-1];v=np.clip((x.reshape(-1,x.shape[-1])-model['mean'])/model['scale'],-6,6);p=expit(np.tanh(v@a+b)@c+e).reshape(shape);p=np.where(np.maximum(x[...,19],x[...,-1])>1e-5,p,0.);return np.where((steps>=5)[:,None],p,raw)
def summarize(p,d):
 m=frame_metrics(p,d['y'],d['logE_rmse']);m['detected']=((p>.5)&d['y'].astype(bool)).any(axis=1);out={}
 for pi in [0,1]:
  for step in [5,40]:
   q=(d['tags'][:,1]==pi)&(d['tags'][:,3]==step);gt=m['n_gt']>0
   out[str((pi,step))]={k:float(m[k][q & (gt if k in ['dice','detected'] else ~gt if k=='clean_scene_false_positive' else np.ones(len(gt),bool))].mean()) for k in ['dice','detected','false_alarm_rate','logE_rmse','clean_scene_false_positive']}
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--train',required=True);ap.add_argument('--validation',required=True);ap.add_argument('--out',required=True);args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
 data=[]
 for directory in [args.train,args.validation]:
  p=Path(directory);manifest=json.loads((p/'manifest.json').read_text());assert hashlib.sha256((p/'features.npz').read_bytes()).hexdigest()==manifest['features_sha256']
  with np.load(p/'features.npz') as z:data.append({k:z[k] for k in z.files})
 tr,va=data;assert len(set(tr['tags'][:,0]))==54 and len(set(va['tags'][:,0]))==200 and not set(tr['tags'][:,0])&set(va['tags'][:,0])
 rng=np.random.default_rng(2026112837);idx=np.stack([rng.choice(225,96,replace=False) for _ in tr['X']]);x=tr['X'][np.arange(len(idx))[:,None],idx].reshape(-1,tr['X'].shape[-1]).astype(float);y=tr['y'][np.arange(len(idx))[:,None],idx].ravel().astype(float);steps=np.repeat(tr['tags'][:,3],96);mean=x.mean(axis=0);scale=x.std(axis=0);scale[scale<1e-8]=1;x=np.clip((x-mean)/scale,-6,6)
 # Numeric gradient on a small independent synthetic problem.
 xx=rng.normal(size=(11,4));yy=rng.integers(0,2,11);ww=np.ones(11);tt=rng.normal(size=4*3+2*3+1)*.1;f,g=objective(tt,xx,yy,ww,.001,3)
 for i in range(len(tt)):
  e=np.zeros_like(tt);e[i]=1e-6;num=(objective(tt+e,xx,yy,ww,.001,3)[0]-objective(tt-e,xx,yy,ww,.001,3)[0])/2e-6;assert abs(num-g[i])<1e-7
 baseline=summarize(va['reference_p'],va);results=[]
 for l2 in [.001,.0001]:
  for cost in [.0625,.125,.25,.5,1.]:
   hidden=24;theta=np.r_[rng.normal(scale=.1,size=x.shape[1]*hidden),np.zeros(hidden),rng.normal(scale=.01,size=hidden),np.log(max(float((y*cost).mean()),1e-6))];w=np.where(y>0,cost,1.)*np.where(steps==5,3.,1.)
   fitted=minimize(objective,theta,args=(x,y,w,l2,hidden),jac=True,method='L-BFGS-B',options={'maxiter':180,'ftol':1e-9,'gtol':1e-6,'maxls':30})
   model=dict(name=f'physics_mlp_l2{l2}_cost{cost}',theta=fitted.x.tolist(),mean=mean.tolist(),scale=scale.tolist(),hidden=hidden,min_contacts=5,range_gate=1e-5,normalization_training_only=True,training_scene_ids=sorted(set(map(int,tr['tags'][:,0]))),l2=float(l2),positive_class_weight=float(cost),n_training_rows=len(y),sample_seed=2026112837,feature_count=x.shape[1],optimizer_iterations=int(fitted.nit),training_loss=float(fitted.fun),gradient_norm=float(np.max(np.abs(fitted.jac))),optimizer_success=bool(fitted.success),optimizer_message=str(fitted.message),classifier_semantics='Cost-sensitive nonlinear projected lesion classification, not physical stiffness posterior',no_fresh_test_read=True)
   p=np.empty(va['raw_p'].shape)
   for begin in range(0,len(p),128):p[begin:begin+128]=predict(model,va['X'][begin:begin+128],va['raw_p'][begin:begin+128],va['tags'][begin:begin+128,3])
   values=summarize(p,va);good=all(values[k]['dice']>=baseline[k]['dice']-1e-12 and all(values[k][m]<=baseline[k][m]+1e-12 for m in ['false_alarm_rate','logE_rmse','clean_scene_false_positive']) for k in baseline);strong=good and min(values[str((pi,5))]['detected'] for pi in [0,1])>=.25 and min(values[str((pi,40))]['dice'] for pi in [0,1])>=.35
   path=out/(model['name']+'.json');path.write_text(json.dumps(model));results.append(dict(path=str(path.resolve()),metrics=values,nonworse=good,strong=strong));(out/'selection.json').write_text(json.dumps(dict(baseline=baseline,candidates=results,fresh_test_read=False),indent=2));print(model['name'],'nonworse',good,'strong',strong,values,flush=True)
if __name__=='__main__':main()
