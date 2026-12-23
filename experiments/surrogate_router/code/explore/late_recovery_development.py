"""Separate development guardrails for early-prefix-preserving recovery."""
from __future__ import annotations
import argparse,copy,csv,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
import yaml
from explore.state_selector_study import read_arrays,write_csv
from explore.early_boundary_study import metric_records,verify_curve_coverage


def metric_checks(means,candidate,prior):
    get=lambda method,step,key:means[method,prior,step,key]
    checks=[]
    for step,min_dice in [(10,-.01),(20,-.005),(40,.005)]:
        checks.append(dict(reference='early_router',contact=step,metric='dice',delta=get(candidate,step,'dice')-get('early_router',step,'dice'),limit=min_dice,relation='>='))
        for metric,limit in [('false_alarm_rate',.001),('logE_rmse',.001),('clean_scene_false_positive',0.)]:
            checks.append(dict(reference='early_router',contact=step,metric=metric,delta=get(candidate,step,metric)-get('early_router',step,metric),limit=limit,relation='<='))
    for metric,limit,relation in [('dice',-.01,'>='),('false_alarm_rate',.001,'<='),('logE_rmse',.002,'<='),('clean_scene_false_positive',0.,'<=')]:
        checks.append(dict(reference='scheduled_latest',contact=40,metric=metric,delta=get(candidate,40,metric)-get('scheduled_latest',40,metric),limit=limit,relation=relation))
    for r in checks:
        r.update(candidate=candidate,prior=prior)
        r['passes']=bool(r['delta']>=r['limit']-1e-12 if r['relation']=='>=' else r['delta']<=r['limit']+1e-12)
    return checks


def choose_candidate(checks,candidates):
    for candidate in candidates:
        rows=[r for r in checks if r['candidate']==candidate]
        if len(rows)!=32 or {r['prior'] for r in rows}!={'prior','no_prior'}:
            raise ValueError('Missing independent development guardrails')
        if all(r['passes'] for r in rows):return candidate
    return None


def prefix_and_trace(out,cfg,arrays,candidates):
    prefixes={m['name']:int(m['policy'].get('params',{}).get('recovery_after_obs',6)) for m in cfg['methods'] if m['name'] in candidates}
    for candidate in candidates:
        for prior in [p['name'] for p in cfg['priors']]:
            np.testing.assert_allclose(arrays[candidate,prior][:,:,:prefixes[candidate]+1,:],arrays['early_router',prior][:,:,:prefixes[candidate]+1,:],rtol=0,atol=1e-12,equal_nan=True)
    with (out/'decisions.csv').open() as f:trace=list(csv.DictReader(f))
    index={};counts=Counter()
    for r in trace:
        key=(r['method'],r['prior'],int(r['seed']),int(r['scene_id']),int(r['step']))
        if key in index:raise ValueError('Duplicate trace')
        index[key]=r
        if r['selected_vertex']!=r[r['mode']+'_vertex']:raise ValueError('Expert mismatch')
        counts[r['method']]+=1
    expected=len(cfg['priors'])*len(cfg['seeds'])*cfg['base']['n_scenes']*40
    if any(counts[m]!=expected for m in ('early_router',*candidates)) or len(counts)!=len(candidates)+1:
        raise ValueError('Incomplete development contact trace')
    prefix_count=0
    for key,r in index.items():
        method,prior,seed,sid,step=key
        if method in candidates and step<=prefixes[method]:
            old=index['early_router',prior,seed,sid,step]
            # Ignore method tag; every recorded decision field is identical.
            if any(r[k]!=old[k] for k in r if k!='method'):
                raise ValueError('Initial six-contact decision differs')
            prefix_count+=1
    return dict(verified_prefix_decisions=prefix_count,protected_contacts_by_candidate=prefixes,prefix_metrics_identical=True,router_trace_counts=dict(counts),
        recovery_counts={m:dict(Counter(r['reason'] for r in trace if r['method']==m and r['reason'].startswith('late_'))) for m in candidates})


def analyze_and_freeze(out,protocol_file,confirm_config):
    out=Path(out);cfg=yaml.safe_load((out/'config.yaml').read_text());protocol=json.loads(Path(protocol_file).read_text())
    for rel,sha in protocol['source_sha256'].items():
        if hashlib.sha256(Path(rel).read_bytes()).hexdigest()!=sha:raise ValueError(f'Source lock mismatch: {rel}')
    verify_curve_coverage(out,cfg);arrays,abnormal,sids,count=read_arrays(out,cfg)
    candidates=[v['name'] for v in protocol['variants']]
    audit=prefix_and_trace(out,cfg,arrays,candidates)
    records=metric_records(arrays,abnormal)
    means={(r['method'],r['prior'],r['contact'],r['metric']):r['mean'] for r in records}
    checks=[r for c in candidates for p in ['prior','no_prior'] for r in metric_checks(means,c,p)]
    chosen=choose_candidate(checks,candidates)
    selection=dict(chosen_candidate=chosen,all_guardrails_passed=chosen is not None,
        n_abnormal=int(abnormal.sum()),n_clean=int((~abnormal).sum()),raw_metric_rows=count,
        preference_order=candidates,checks=checks,trace_audit=audit)
    write_csv(out/'all_metrics.csv',records);write_csv(out/'guardrails.csv',checks)
    (out/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    if chosen is not None:
        c=copy.deepcopy(cfg);c.update(name='d_late_recovery',scene_seed=protocol['confirmation_scene_seed'],seeds=[0,1,2,3,4]);c['base']['n_scenes']=100
        new=copy.deepcopy(next(m for m in cfg['methods'] if m['name']==chosen));new['name']='late_router'
        c['methods']=[copy.deepcopy(next(m for m in cfg['methods'] if m['name']==n)) for n in ['scheduled_latest','early_router']]+[new]
        Path(confirm_config).write_text(yaml.safe_dump(c,sort_keys=False))
        frozen=dict(protocol,phase='confirmation_locked_before_evaluation',selected_candidate=chosen,development_all_guardrails_passed=True,
            confirmation_policy=new['policy'],development_selection_sha256=hashlib.sha256((out/'selection.json').read_bytes()).hexdigest())
        files=['haptic/registry.py',confirm_config,'explore/balanced_late_selector.py']+[str(p) for p in Path('explore').glob('*recovery*.py')]+['explore/early_boundary_selector.py','explore/early_boundary_study.py','explore/state_selector.py','explore/state_selector_study.py','explore/traced_episode.py','explore/traced_experiment.py','explore/early_info_policy.py','explore/first_five_policy.py']
        frozen['confirmation_source_sha256']={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}
        Path('configs/d_late_recovery_protocol.json').write_text(json.dumps(frozen,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(chosen=chosen,trace_audit=audit,failed_checks=[r for r in checks if not r['passes']]),indent=2))
    return selection


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--out',required=True);ap.add_argument('--protocol',default='configs/d_late_recovery_development_protocol.json');ap.add_argument('--confirm-config',default='configs/d_late_recovery.yaml')
    args=ap.parse_args();analyze_and_freeze(args.out,args.protocol,args.confirm_config)

if __name__=='__main__':main()
