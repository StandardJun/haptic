"""Development selection for changed contact-ranking criteria, not routing."""
from __future__ import annotations
import argparse,copy,csv,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
import yaml
from explore.state_selector_study import read_arrays,write_csv
from explore.early_boundary_study import metric_records,verify_curve_coverage
from explore.segmentation_acquisition import SegmentationAcquisitionPolicy
from explore.early_boundary_selector import EarlyBoundarySelectorPolicy


def metric_checks(means,candidate,prior):
    checks=[]
    get=lambda m,b,k:means[m,prior,b,k]
    definitions=[('early_router',20,[('dice',-.005,'>='),('false_alarm_rate',.0005,'<='),('logE_rmse',.001,'<='),('clean_scene_false_positive',0.,'<=')]),
        ('early_router',40,[('dice',.005,'>='),('false_alarm_rate',-.0002,'<='),('logE_rmse',.001,'<='),('clean_scene_false_positive',0.,'<=')]),
        ('scheduled_latest',40,[('dice',-.01,'>='),('false_alarm_rate',.0005,'<='),('logE_rmse',.002,'<='),('clean_scene_false_positive',0.,'<=')])]
    for reference,step,criteria in definitions:
        for metric,limit,relation in criteria:
            delta=get(candidate,step,metric)-get(reference,step,metric)
            checks.append(dict(candidate=candidate,prior=prior,reference=reference,contact=step,metric=metric,delta=delta,limit=limit,relation=relation,passes=bool(delta>=limit-1e-12 if relation=='>=' else delta<=limit+1e-12)))
    return checks


def choose_candidate(checks,candidates):
    for c in candidates:
        rs=[r for r in checks if r['candidate']==c]
        if len(rs)!=24 or {r['prior'] for r in rs}!={'prior','no_prior'}:raise ValueError('Incomplete independent guardrails')
        if all(r['passes'] for r in rs):return c
    return None


def prefix_and_diagnostics(out,cfg,arrays,candidates):
    assert SegmentationAcquisitionPolicy.route is EarlyBoundarySelectorPolicy.route
    for candidate in candidates:
        for p in ['prior','no_prior']:
            np.testing.assert_allclose(arrays[candidate,p][:,:,:11,:],arrays['early_router',p][:,:,:11,:],atol=1e-12,rtol=0,equal_nan=True)
    with (out/'decisions.csv').open() as f:trace=list(csv.DictReader(f))
    index={};counts=Counter();changes=Counter()
    kinds={m['name']:m['policy']['params']['acquisition_kind'] for m in cfg['methods'] if m['name'] in candidates}
    for r in trace:
        key=(r['method'],r['prior'],r['seed'],r['scene_id'],int(r['step']))
        if key in index:raise ValueError('Duplicate trace')
        index[key]=r;counts[r['method']]+=1
        if r['selected_vertex']!=r[r['mode']+'_vertex']:raise ValueError('Expert/contact mismatch')
        if r['method'] in candidates and int(r['step'])>10:
            if r['acquisition_kind']!=kinds[r['method']] or not np.isfinite(float(r['acquisition_score'])):raise ValueError('Bad acquisition diagnostics')
            legacy=int(r['legacy_boundary_vertex'])
            changes[r['method']]+=r['mode']=='boundary' and int(r['selected_vertex'])!=legacy
    expected=len(cfg['priors'])*len(cfg['seeds'])*cfg['base']['n_scenes']*40
    if any(counts[m]!=expected for m in ('early_router','late_router',*candidates)):raise ValueError('Incomplete real contact count')
    prefix_count=0
    for key,r in index.items():
        method,p,seed,sid,step=key
        if method in candidates and step<=10:
            old=index['early_router',p,seed,sid,step]
            if any(r[k]!=old[k] for k in r if k!='method'):raise ValueError('Protected contact differs')
            prefix_count+=1
    return dict(prefix_decision_pairs=prefix_count,all_prefix_six_metric_fields_identical=True,route_function_identical=True,router_contact_counts=dict(counts),selected_boundary_points_changed=dict(changes))


def analyze_and_freeze(out,protocol_file,confirm_config):
    out=Path(out);cfg=yaml.safe_load((out/'config.yaml').read_text());protocol=json.loads(Path(protocol_file).read_text())
    for rel,sha in protocol['source_sha256'].items():
        if hashlib.sha256(Path(rel).read_bytes()).hexdigest()!=sha:raise ValueError(f'Source lock mismatch: {rel}')
    verify_curve_coverage(out,cfg);arrays,abnormal,sids,count=read_arrays(out,cfg)
    candidates=[m['name'] for m in protocol['variants']]
    audit=prefix_and_diagnostics(out,cfg,arrays,candidates)
    records=metric_records(arrays,abnormal);means={(r['method'],r['prior'],r['contact'],r['metric']):r['mean'] for r in records}
    checks=[r for c in candidates for p in ['prior','no_prior'] for r in metric_checks(means,c,p)]
    chosen=choose_candidate(checks,candidates)
    selection=dict(chosen_candidate=chosen,all_guardrails_passed=chosen is not None,scene_seed=cfg['scene_seed'],n_abnormal=int(abnormal.sum()),n_clean=int((~abnormal).sum()),raw_metric_rows=count,trace_audit=audit,preference_order=candidates,checks=checks)
    write_csv(out/'all_metrics.csv',records);write_csv(out/'guardrails.csv',checks)
    (out/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    if chosen:
        c=copy.deepcopy(cfg);c.update(name='d_segmentation_acquisition',scene_seed=protocol['confirmation_scene_seed'],seeds=[0,1,2,3,4]);c['base']['n_scenes']=100
        selected=copy.deepcopy(next(m for m in cfg['methods'] if m['name']==chosen));selected['name']='acq_router'
        c['methods']=[copy.deepcopy(next(m for m in cfg['methods'] if m['name']==n)) for n in ['scheduled_latest','early_router','late_router']]+[selected]
        Path(confirm_config).write_text(yaml.safe_dump(c,sort_keys=False))
        frozen=dict(protocol,phase='confirmation_locked_before_evaluation',selected_candidate=chosen,development_all_guardrails_passed=True,confirmation_policy=selected['policy'],development_selection_sha256=hashlib.sha256((out/'selection.json').read_bytes()).hexdigest())
        files=['haptic/registry.py',confirm_config]+[str(f) for f in Path('explore').glob('segmentation*.py')]+['explore/early_boundary_selector.py','explore/state_selector.py','explore/early_boundary_study.py','explore/state_selector_study.py','explore/traced_episode.py','explore/traced_experiment.py','explore/early_info_policy.py','explore/first_five_policy.py','explore/first_five_recovery_policy.py','explore/late_recovery_selector.py','explore/balanced_late_selector.py']
        frozen['confirmation_source_sha256']={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}
        Path('configs/d_segmentation_protocol.json').write_text(json.dumps(frozen,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(chosen=chosen,trace_audit=audit,failed_checks=[r for r in checks if not r['passes']]),indent=2))
    return selection


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--out',required=True);ap.add_argument('--protocol',default='configs/d_segmentation_development_protocol.json');ap.add_argument('--confirm-config',default='configs/d_segmentation_acquisition.yaml');args=ap.parse_args();analyze_and_freeze(args.out,args.protocol,args.confirm_config)

if __name__=='__main__':main()
