"""Fit frozen spatial classifiers on scene-disjoint synthetic training maps.

Validation chooses among predeclared models using separate Dice/FAR and safety
criteria. It never updates coefficients, standardization, or the evaluation
threshold. Selected weights are not refit on validation scenes.
"""
from __future__ import annotations
import argparse,copy,csv,hashlib,json
from pathlib import Path
import numpy as np
import yaml
from scipy.optimize import minimize
from scipy.special import expit
from explore.anomaly_head import FEATURE_NAMES

CORE=('dice','false_alarm_rate','logE_rmse','clean_scene_false_positive')


def logistic_objective(theta,x,y,sample_weight,l2):
    z=x@theta[:-1]+theta[-1];total=sample_weight.sum()
    loss=float(np.sum(sample_weight*(np.logaddexp(0.,z)-y*z))/total+.5*l2*(theta[:-1]@theta[:-1]))
    error=sample_weight*(expit(z)-y)/total
    grad=np.r_[x.T@error+l2*theta[:-1],error.sum()]
    return loss,grad


def fit_head(x,y,l2,positive_class_weight,feature_indices,maxiter=400):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if not len(y) or not np.isfinite(x).all() or set(np.unique(y))!={0.,1.}:raise ValueError('Need finite training features and both labels')
    mean=x.mean(axis=0);scale=x.std(axis=0);scale=np.where(scale<1e-8,1.,scale)
    indices=np.asarray(feature_indices,dtype=int)
    train=(x[:,indices]-mean[indices])/scale[indices]
    weights=np.where(y>0,positive_class_weight,1.)
    prevalence=float(np.sum(weights*y)/weights.sum())
    theta=np.r_[np.zeros(len(indices)),np.log(prevalence/(1-prevalence))]
    initial=logistic_objective(theta,train,y,weights,l2)[0]
    result=minimize(logistic_objective,theta,args=(train,y,weights,l2),jac=True,method='L-BFGS-B',
        options=dict(maxiter=maxiter,gtol=1e-6,ftol=1e-10,maxls=40))
    full=np.zeros(x.shape[1]);full[indices]=result.x[:-1]
    model=dict(version=1,feature_names=FEATURE_NAMES,feature_mean=mean.tolist(),feature_scale=scale.tolist(),weights=full.tolist(),bias=float(result.x[-1]),
        protected_contacts=10,candidate_gate='raw_any_p_gt_0.5',positive_class_weight=float(positive_class_weight),l2=float(l2),feature_indices=indices.tolist(),
        classifier_semantics='Cost-sensitive learned projected-anomaly decision score; not the physicalGPposterior.',
        optimizer_success=bool(result.success),optimizer_message=str(result.message),optimizer_iterations=int(result.nit),initial_training_objective=float(initial),final_training_objective=float(result.fun),n_training_rows=len(y),sample_positive_fraction=float(y.mean()))
    return model


def predict_validation(model,x,raw_p,steps):
    mean=np.asarray(model['feature_mean']);scale=np.asarray(model['feature_scale']);w=np.asarray(model['weights'])
    effective=w/scale;intercept=model['bias']-float(mean@effective)
    predicted=expit(np.asarray(x)@effective+intercept)
    active=(np.asarray(steps)>10)&np.any(raw_p>.5,axis=1)
    return np.where(active[:,None],predicted,raw_p)


def frame_metrics(p,y,rmse):
    predicted=p>.5;truth=y.astype(bool)
    gt=truth.sum(axis=1);count=predicted.sum(axis=1);tp=(predicted&truth).sum(axis=1)
    dice=np.where(gt+count>0,2*tp/np.maximum(gt+count,1),1.)
    far=(predicted&~truth).sum(axis=1)/np.maximum((~truth).sum(axis=1),1)
    clean=np.where(gt==0,np.any(predicted,axis=1).astype(float),np.nan)
    return dict(dice=dice,false_alarm_rate=far,logE_rmse=np.asarray(rmse),clean_scene_false_positive=clean,n_gt=gt)


def aggregate(name,metrics,tags,prior_names):
    rows=[]
    for pindex,prior in enumerate(prior_names):
        for step in sorted(set(map(int,tags[:,3]))):
            for key in CORE:
                selected=(tags[:,1]==pindex)&(tags[:,3]==step)
                if key=='dice':selected&=metrics['n_gt']>0
                if key=='clean_scene_false_positive':selected&=metrics['n_gt']==0
                ids=tags[selected,0];seeds=sorted(set(map(int,tags[selected,2])))
                if not len(ids):raise ValueError(f'Missing validation population: {key}')
                means=[float(metrics[key][selected&(tags[:,2]==s)].mean()) for s in seeds]
                rows.append(dict(model=name,prior=prior,contact=step,metric=key,mean=float(np.mean(means)),seed_sd=float(np.std(means,ddof=1)) if len(means)>1 else 0.,n_scenes=len(set(map(int,ids))),n_seeds=len(seeds)))
    return rows


def guard_checks(rows,name,priors):
    lookup={(r['model'],r['prior'],r['contact'],r['metric']):r['mean'] for r in rows}
    out=[]
    for prior in priors:
        for step,dice_min,far_max in [(11,-.01,.0005),(20,0.,0.),(40,.02,-.0002)]:
            for key,limit,relation in [('dice',dice_min,'>='),('false_alarm_rate',far_max,'<=')]:
                delta=lookup[name,prior,step,key]-lookup['raw_gp',prior,step,key]
                out.append(dict(model=name,prior=prior,contact=step,metric=key,delta=delta,limit=limit,relation=relation,passes=bool(delta>=limit-1e-12 if relation=='>=' else delta<=limit+1e-12)))
        for step in sorted({r['contact'] for r in rows}):
            for key in ['logE_rmse','clean_scene_false_positive']:
                delta=lookup[name,prior,step,key]-lookup['raw_gp',prior,step,key]
                out.append(dict(model=name,prior=prior,contact=step,metric=key,delta=delta,limit=0.,relation='==' if key=='logE_rmse' else '<=',passes=bool(abs(delta)<=1e-12 if key=='logE_rmse' else delta<=1e-12)))
    return out


def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def train(data_dir,protocol_file):
    out=Path(data_dir);protocol=json.loads(Path(protocol_file).read_text());cfg=yaml.safe_load((out/'config.yaml').read_text())
    for rel,sha in protocol['source_sha256'].items():
        if hashlib.sha256(Path(rel).read_bytes()).hexdigest()!=sha:raise ValueError(f'Source lock mismatch: {rel}')
    with np.load(out/'training_data.npz') as d:
        x=d['train_X'];y=d['train_y'];train_tags=d['train_tags'];vx=d['val_X'];vy=d['val_y'];vp=d['val_raw_p'];vt=d['val_tags'];vr=d['val_logE_rmse']
    if x.shape[1]!=len(FEATURE_NAMES) or vx.shape[-1]!=len(FEATURE_NAMES):raise ValueError('Wrong public feature count')
    if set(map(int,train_tags[:,0]))&set(map(int,vt[:,0])):raise ValueError('Scene leakage')
    if not set(map(int,train_tags[:,0]))<=set(protocol['training_scene_ids']) or set(map(int,vt[:,0]))!=set(protocol['validation_scene_ids']):raise ValueError('Unplanned source scenes')
    if len({tuple(map(int,r)) for r in vt})!=len(vt):raise ValueError('Duplicate validation frame')
    priors=[p['name'] for p in cfg['priors']]
    baseline=frame_metrics(vp,vy,vr);rows=aggregate('raw_gp',baseline,vt,priors);checks=[];model_files={};eligible=[]
    dest=out/'models';dest.mkdir(exist_ok=True)
    for spec in protocol['models']:
        model=fit_head(x,y,spec['l2'],spec['positive_class_weight'],spec['feature_indices'],maxiter=protocol['optimizer']['maxiter'])
        model.update(name=spec['name'],training_scene_ids=protocol['training_scene_ids'],training_source_sha256=hashlib.sha256((out/'training_data.npz').read_bytes()).hexdigest())
        path=dest/(spec['name']+'.json');path.write_text(json.dumps(model,indent=2)+'\n');model_files[spec['name']]=str(path)
        predicted=predict_validation(model,vx,vp,vt[:,3]);metrics=frame_metrics(predicted,vy,vr)
        assert np.array_equal(predicted[vt[:,3]<=10],vp[vt[:,3]<=10])
        clean=baseline['n_gt']==0
        if np.any(metrics['clean_scene_false_positive'][clean]>baseline['clean_scene_false_positive'][clean]):raise ValueError('Conservative clean-scene bound violated')
        rows.extend(aggregate(spec['name'],metrics,vt,priors));head_checks=guard_checks(rows,spec['name'],priors);checks.extend(head_checks)
        if spec['eligible'] and model['optimizer_success'] and all(r['passes'] for r in head_checks):eligible.append(spec['name'])
        print(spec['name'],'converged',model['optimizer_success'],'iterations',model['optimizer_iterations'],'all_guards',all(r['passes'] for r in head_checks),flush=True)
    selected=eligible[0] if eligible else None
    write_csv(out/'validation_metrics.csv',rows);write_csv(out/'validation_guardrails.csv',checks)
    result=dict(selected_model=selected,all_guardrails_passed=selected is not None,eligible_models=eligible,model_files=model_files,training_scenes=protocol['training_scene_ids'],validation_scenes=protocol['validation_scene_ids'],n_train_rows=len(y),n_validation_frames=len(vt),training_positive_fraction=float(y.mean()),features=FEATURE_NAMES,normalization_training_only=True,refit_with_validation=False,failed_checks_by_model={s['name']:[r for r in checks if r['model']==s['name'] and not r['passes']] for s in protocol['models']})
    (out/'selection.json').write_text(json.dumps(result,indent=2)+'\n')
    if selected:
        baseline_cfg=yaml.safe_load(Path('configs/d_late_recovery.yaml').read_text())
        baseline_cfg.update(name='d_learned_anomaly_head',scene_seed=protocol['confirmation_scene_seed'],seeds=protocol['confirmation_seeds'])
        head_method=copy.deepcopy(next(m for m in baseline_cfg['methods'] if m['name']=='early_router'));head_method.update(name='head_model',prediction_head=model_files[selected])
        baseline_cfg['methods'].append(head_method)
        Path('configs/d_learned_anomaly_head.yaml').write_text(yaml.safe_dump(baseline_cfg,sort_keys=False))
        frozen=dict(protocol,phase='confirmation_locked_before_evaluation',selected_model=selected,model_path=model_files[selected],model_sha256=hashlib.sha256(Path(model_files[selected]).read_bytes()).hexdigest(),development_all_guardrails_passed=True,selection_sha256=hashlib.sha256((out/'selection.json').read_bytes()).hexdigest())
        paths=['configs/d_learned_anomaly_head.yaml','explore/anomaly_head.py','explore/train_anomaly_head.py','explore/prediction_episode.py','explore/prediction_experiment.py','explore/prediction_training_data.py','explore/prediction_study.py','explore/early_boundary_selector.py','explore/state_selector.py','explore/early_boundary_study.py','explore/state_selector_study.py','explore/metrics.py','explore/late_recovery_selector.py','explore/balanced_late_selector.py','haptic/registry.py']
        frozen['confirmation_source_sha256']={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
        Path('configs/d_learned_anomaly_head_protocol.json').write_text(json.dumps(frozen,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(selected=selected,eligible_models=eligible,n_train_rows=len(y),n_validation_frames=len(vt)),indent=2))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--data',default='results/d_anomaly_head_training');ap.add_argument('--protocol',default='configs/d_anomaly_head_protocol.json');args=ap.parse_args();train(args.data,args.protocol)

if __name__=='__main__':main()
