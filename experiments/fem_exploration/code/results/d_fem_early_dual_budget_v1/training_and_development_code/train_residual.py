from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from scipy.special import expit,logit
R=Path.cwd();sys.path.insert(0,str(R))
from explore.fem_curve_retraining import predict,augment
from explore.fem_curve_boosting import bin_features,fit_tree,tree_predict
O=R/'results/d_fem_early_dual_budget_v1';D=O/'development';T=R/'results/d_fem_early_curves_train154_features';basepath=R/'results/d_fem_early_curve_retrained154_models/curve_interaction_cost0.125.json';base=json.loads(basepath.read_text());seed=2026112901
plan=dict(before_fit=True,training_scene_ids=base['training_scene_ids'],train_features_sha256=hashlib.sha256((T/'features.npz').read_bytes()).hexdigest(),base_model_sha256=hashlib.sha256(basepath.read_bytes()).hexdigest(),sample_seed=seed,random_nodes_per_frame=32,hard_negative_nodes_per_frame=12,hard_negative_weight=.25,positive_weight=.125,learning_rate=.075,depth=3,min_leaf=80,l2=3.,trees=[40,80,120],phase='TRAIN154 only, active frames at20/40. DEV200 for operating point; no previous100 read.',success='Early<=10 exact reference. Four metrics nonworse at40 and45, FAR lower. No claim of guaranteed improvement on recheck.')
(O/'residual_training_plan.json').write_text(json.dumps(plan,indent=2)+'\n');start=time.monotonic()
with np.load(T/'features.npz') as a:tags=a['tags'];allx=a['X'];ally=a['y']
use=(tags[:,3]>=20)&(np.maximum(allx[:,0,19],allx[:,0,69])>1e-5);x=allx[use];y=ally[use];trainids=set(map(int,tags[use,0]));del allx,ally
assert trainids<=set(plan['training_scene_ids'])
rng=np.random.default_rng(seed);ids=np.stack([rng.choice(225,32,False) for _ in x]);xx=x[np.arange(len(x))[:,None],ids].reshape(-1,70);yy=y[np.arange(len(y))[:,None],ids].ravel();weights=np.where(yy>0,.125,1.)
# Add actual TRAIN false-positive candidates; keep their training weight modest.
basep=np.empty((len(x),225))
for j in range(0,len(x),128):basep[j:j+128]=predict(base,x[j:j+128],np.zeros((len(x[j:j+128]),225)),np.full(len(x[j:j+128]),20))
priority=np.where(y==0,basep,-1.);hard=np.argsort(priority,axis=1)[:,-12:];hx=x[np.arange(len(x))[:,None],hard].reshape(-1,70);hy=y[np.arange(len(y))[:,None],hard].ravel();xx=np.r_[xx,hx];yy=np.r_[yy,hy];weights=np.r_[weights,np.full(len(hy),.25)];del x,y,basep,priority,hx,hy
p=np.empty(len(xx))
for j in range(0,len(xx),4096):p[j:j+4096]=predict(base,xx[None,j:j+4096],np.zeros((1,len(xx[j:j+4096]))),np.array([20]))[0]
margin=logit(np.clip(p,1e-5,1-1e-5));xx=np.c_[augment(xx),np.clip(margin,-10,10)];edges=[np.unique(np.quantile(xx[:,j],np.linspace(0,1,33)[1:-1])).tolist() for j in range(xx.shape[1])];bins=bin_features(xx,[np.array(e) for e in edges]);del xx
with np.load(D/'features.npz') as a:vx=a['X'];vtags=a['tags'];vy=a['y']
with np.load(O/'fusion_expert_predictions.npz') as a:vp=a['p'][0];assert np.array_equal(a['tags'],vtags)
v_margin=logit(np.clip(vp,1e-5,1-1e-5));vfeatures=np.c_[augment(vx).reshape(-1,81),np.clip(v_margin.ravel(),-10,10)];vb=bin_features(vfeatures,[np.array(e) for e in edges]);activity=np.maximum(vx[...,19],vx[...,69])>1e-5;del vx,vfeatures
score=margin.copy();vscore=v_margin.ravel().copy();trees=[]
for iteration in range(1,121):
 p=expit(score);tree=fit_tree(bins,weights*(p-yy),weights*p*(1-p),depth=3,min_leaf=80,l2=3.);trees.append(tree);score+=.075*tree_predict(tree,bins);vscore+=.075*tree_predict(tree,vb)
 if iteration%10==0:print('TREE',iteration,'seconds',round(time.monotonic()-start,1),flush=True)
 if iteration not in [40,80,120]:continue
 model=dict(schema='haptic-curve-residual-booster-v1',base_model_path=str(basepath.resolve()),base_model_sha256=plan['base_model_sha256'],training_scene_ids=plan['training_scene_ids'],sample_seed=seed,training_plan_sha256=hashlib.sha256((O/'residual_training_plan.json').read_bytes()).hexdigest(),feature_count=82,feature_recipe='Original70 +11 contact interactions + clipped base logit',edges=edges,learning_rate=.075,trees=trees,min_training_contacts=20,max_training_contacts=40,quiet_gate=1e-5,semantics='Cost-sensitive classification score, not calibrated probability')
 (O/f'residual_{iteration}.json').write_text(json.dumps(model)+'\n');prediction=np.where(activity,expit(vscore).reshape(vp.shape),0.);np.savez_compressed(O/f'residual_{iteration}_development.npz',p=prediction,tags=vtags)
print('DONE',round(time.monotonic()-start,1),flush=True)
