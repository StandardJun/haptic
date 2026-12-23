"""Inspect two predeclared routing variants on development scenes only.

Independent metric guardrails, no weighted score. Prefer the simpler variant
only after every guard passes; otherwise confirmation remains investigative.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import yaml

from explore.state_selector_study import CORE, read_arrays, write_csv
from explore.early_boundary_study import metric_records, verify_curve_coverage

CANDIDATES=('early_threshold','early_probe')


def checks_for(means, mechanism, candidate, prior):
    get=lambda method,step,metric:means[method,prior,step,metric]
    delta=lambda step,metric:get(candidate,step,metric)-get('state_router',step,metric)
    checks=[dict(criterion='dice_gain_at5',value=delta(5,'dice'),limit=.02,relation='>=')]
    checks.append(dict(criterion='dice_delta_at40',value=delta(40,'dice'),limit=-.01,relation='>='))
    for step in (5,40):
        for metric,limit in [('false_alarm_rate',.001),('logE_rmse',.002),('clean_scene_false_positive',0.)]:
            checks.append(dict(criterion=f'{metric}_delta_at{step}',value=delta(step,metric),limit=limit,relation='<='))
    c=mechanism[candidate,prior];b=mechanism['state_router',prior]
    checks += [dict(criterion='abnormal_boundary_by5_gain',value=c['boundary_by5_fraction']-b['boundary_by5_fraction'],limit=.10,relation='>='),
               dict(criterion='abnormal_uncertainty_share5_reduction',value=b['uncertainty_share5']-c['uncertainty_share5'],limit=.10,relation='>=')]
    for r in checks:
        r.update(candidate=candidate,prior=prior)
        r['passes']=bool(r['value']>=r['limit']-1e-12 if r['relation']=='>=' else r['value']<=r['limit']+1e-12)
    return checks


def choose_candidate(checks, candidates=CANDIDATES):
    eligible=[c for c in candidates if all(r['passes'] for r in checks if r['candidate']==c)]
    if eligible:
        return eligible[0],True,'All independent guardrails passed in both priors; use predeclared candidate preference if both pass.'
    return candidates[0],False,'No candidate passed every independent guardrail; predeclared first-candidate fallback for investigative confirmation, not adoption.'


def development_mechanism(out,cfg,sids,abnormal,candidates=CANDIDATES):
    truth=dict(zip(sids,map(bool,abnormal)));groups=defaultdict(list)
    with (out/'decisions.csv').open() as f:
        for r in csv.DictReader(f):groups[r['method'],r['prior'],int(r['seed']),int(r['scene_id'])].append(r)
    expected=(len(candidates)+1)*len(cfg['priors'])*len(cfg['seeds'])*len(sids)
    if len(groups)!=expected:raise ValueError('Incomplete development trace groups')
    mechanisms={}
    for method in (*candidates,'state_router'):
        for prior in [p['name'] for p in cfg['priors']]:
            episodes=[]
            for (m,p,seed,sid),rs in groups.items():
                if m!=method or p!=prior:continue
                rs.sort(key=lambda r:int(r['step']))
                if [int(r['step']) for r in rs]!=list(range(1,41)):raise ValueError('Wrong development horizon')
                if len({int(r['selected_vertex']) for r in rs})!=40:raise ValueError('Repeated development contact')
                if not all(r['selected_vertex']==r[r['mode']+'_vertex'] for r in rs):raise ValueError('Expert mismatch')
                if truth[sid]:episodes.append(rs)
            timing=[next((int(r['step']) for r in rs if r['mode']=='boundary'),41) for rs in episodes]
            mechanisms[method,prior]=dict(boundary_by5_fraction=float(np.mean(np.array(timing)<=5)),
                uncertainty_share5=float(np.mean([r['mode']=='uncertainty' for rs in episodes for r in rs[:5]])),
                median_first_boundary_or_censor=float(np.median(timing)),n_abnormal_episodes=len(episodes))
    return mechanisms


def analyze_and_freeze(out,confirm_config,protocol_path='configs/d_early_boundary_development_protocol.json'):
    out=Path(out);cfg=yaml.safe_load((out/'config.yaml').read_text())
    protocol=json.loads(Path(protocol_path).read_text())
    candidates=tuple(v['name'] for v in protocol['variants'])
    for rel,sha in protocol['source_sha256'].items():
        if hashlib.sha256(Path(rel).read_bytes()).hexdigest()!=sha:raise ValueError(f'Source lock mismatch: {rel}')
    verify_curve_coverage(out,cfg)
    arrays,abnormal,sids,count=read_arrays(out,cfg)
    records=metric_records(arrays,abnormal)
    means={(r['method'],r['prior'],r['contact'],r['metric']):r['mean'] for r in records}
    mechanism=development_mechanism(out,cfg,sids,abnormal,candidates)
    checks=[r for c in candidates for p in ['prior','no_prior'] for r in checks_for(means,mechanism,c,p)]
    chosen,passed,reason=choose_candidate(checks,candidates)
    selection=dict(chosen_candidate=chosen,all_guardrails_passed=passed,reason=reason,
        raw_metric_rows=count,scene_seed=cfg['scene_seed'],n_abnormal=int(abnormal.sum()),n_clean=int((~abnormal).sum()),
        mechanism=[dict(method=m,prior=p,**vals) for (m,p),vals in mechanism.items()],checks=checks)
    write_csv(out/'all_metrics.csv',records);write_csv(out/'guardrails.csv',checks)
    (out/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    c=copy.deepcopy(cfg);c.update(name='d_early_boundary',scene_seed=protocol['confirmation_scene_seed'],seeds=[0,1,2,3,4]);c['base']['n_scenes']=100
    selected=copy.deepcopy(next(m for m in cfg['methods'] if m['name']==chosen));selected['name']='early_router'
    c['methods']=[copy.deepcopy(next(m for m in cfg['methods'] if m['name']==n)) for n in ['scheduled_latest','state_router']]+[selected]
    Path(confirm_config).write_text(yaml.safe_dump(c,sort_keys=False))
    frozen=dict(protocol,phase='confirmation_locked_before_evaluation',selected_candidate=chosen,
        development_all_guardrails_passed=passed,development_selection_reason=reason,
        confirmation_config=confirm_config,confirmation_policy=selected['policy'],development_selection_sha256=hashlib.sha256((out/'selection.json').read_bytes()).hexdigest())
    source_paths=['haptic/registry.py',confirm_config]+[str(p) for p in Path('explore').glob('*boundary*.py')]+['explore/state_selector.py','explore/state_selector_study.py','explore/traced_episode.py','explore/traced_experiment.py','explore/early_info_policy.py','explore/first_five_policy.py','explore/first_five_recovery_policy.py']
    frozen['confirmation_source_sha256']={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in source_paths}
    Path('configs/d_early_boundary_protocol.json').write_text(json.dumps(frozen,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'chosen':chosen,'all_guards_passed':passed,'reason':reason,'failed_checks':[r for r in checks if not r['passes']]},indent=2))
    return selection


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--out',required=True);ap.add_argument('--confirm-config',default='configs/d_early_boundary.yaml')
    ap.add_argument('--protocol',default='configs/d_early_boundary_development_protocol.json')
    args=ap.parse_args();analyze_and_freeze(args.out,args.confirm_config,args.protocol)

if __name__=='__main__':main()
