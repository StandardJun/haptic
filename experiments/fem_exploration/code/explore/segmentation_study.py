"""Four separate outcomes for boundary acquisition with unchanged routing code.

Only offline evaluation has truth. Bootstrap resamples paired scenes after
averaging repeated seeds. Proxy acquisition scores are not evaluation metrics.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import yaml

from explore.early_boundary_study import metric_records,verify_curve_coverage
from explore.state_selector_study import (
    CORE,DIRECTIONS,KEYS,LABELS,REPORT,paired_scene_interval,
    read_arrays,seed_curves,write_csv,
)

ROUTERS=('early_router','late_router','acq_router')
MODES=('coverage','uncertainty','boundary','recovery')
DIAGNOSTICS=('acquisition_kind','acquisition_score','legacy_boundary_vertex')
PREFIX_CONTACTS=10
NAMES={'early_router':'Current early selector','late_router':'Previous recovery candidate',
       'scheduled_latest':'Previous scheduled policy','acq_router':'Boundary acquisition candidate'}
COLORS={'early_router':'#777777','late_router':'#9467bd',
        'scheduled_latest':'#1f77b4','acq_router':'#d62728'}
METRIC_NAMES={'dice':'Dice','false_alarm_rate':'정상 위치 오경보율',
              'logE_rmse':'실제 강성 RMSE','clean_scene_false_positive':'정상 장면 오탐률'}


def paired_comparisons(arrays,abnormal,priors,contacts=REPORT,draws=5000):
    rng=np.random.default_rng(2026112815)
    records=[]
    for prior,reference,step,metric in product(priors,('early_router','late_router','scheduled_latest'),contacts,CORE):
        if ('acq_router',prior) not in arrays or (reference,prior) not in arrays:continue
        if step>=arrays['acq_router',prior].shape[2]:continue
        ci=paired_scene_interval(arrays['acq_router',prior],arrays[reference,prior],metric,abnormal,step,rng,draws=draws)
        signed=ci['delta']*DIRECTIONS[metric]
        records.append(dict(method='acq_router',reference=reference,prior=prior,contact=step,metric=metric,**ci,
            observed_direction='better' if signed>1e-12 else ('worse' if signed< -1e-12 else 'tie'),
            interval_contains_zero=bool(ci['ci_low']<=0<=ci['ci_high'])))
    return records


def audit_prefix_metrics(out,cfg,scene_ids,through=PREFIX_CONTACTS):
    """Validate every numeric raw field and NaN, not only the four outcomes."""
    end=min(through,max(cfg['budgets']))
    expected=set(product((p['name'] for p in cfg['priors']),cfg['seeds'],scene_ids,range(end+1)))
    collected={m:{} for m in ('early_router','acq_router')}
    with (Path(out)/'metrics.csv').open() as f:
        reader=csv.DictReader(f)
        numeric=[k for k in reader.fieldnames if k not in ('method','prior','seed','scene_id','organ','step')]
        for row in reader:
            method=row['method']
            if method not in collected or int(row['step'])>end:continue
            key=row['prior'],int(row['seed']),int(row['scene_id']),int(row['step'])
            if key not in expected or key in collected[method]:raise ValueError('Unexpected or duplicate raw prefix row')
            collected[method][key]=row
    if any(set(rows)!=expected for rows in collected.values()):raise ValueError('Incomplete paired raw prefix')
    for key in expected:
        a,b=(collected[m][key] for m in ('early_router','acq_router'))
        if a['organ']!=b['organ']:raise ValueError('Prefix metadata differs')
        for field in numeric:
            if not np.isclose(float(a[field]),float(b[field]),rtol=0,atol=1e-12,equal_nan=True):
                raise ValueError(f'Prefix metric differs: {field} at {key}')
    return dict(preserved_through_contact=end,n_paired_scene_steps=len(expected),numeric_fields=numeric,tolerance=1e-12)


def audit_trace(out,cfg,scene_ids,abnormal,n_vertices=None):
    """Audit actual contacts, diagnostics, ten-step identity, and changed ranking."""
    out=Path(out);horizon=max(cfg['budgets']);end=min(PREFIX_CONTACTS,horizon)
    configured={m['name'] for m in cfg['methods']}
    if not {'early_router','acq_router'}<=configured:raise ValueError('Both early_router and acq_router required')
    routers=[m for m in ROUTERS if m in configured]
    priors=[p['name'] for p in cfg['priors']]
    expected=set(product(routers,priors,cfg['seeds'],scene_ids));groups={}
    for row in csv.DictReader((out/'decisions.csv').open()):
        method=row['method'];step=int(row['step'])
        key=method,row['prior'],int(row['seed']),int(row['scene_id'])
        if key not in expected:raise ValueError('Unexpected trace method, seed, prior or scene')
        mode=row['mode']
        if mode not in MODES:raise ValueError('Unknown expert mode')
        if mode=='recovery' and row.get('recovery_vertex','')=='':raise ValueError('Recovery proposal missing')
        selected=int(row['selected_vertex'])
        if selected!=int(row[mode+'_vertex']):raise ValueError('Selected point differs from expert proposal')
        for field in ('selected_vertex','coverage_vertex','uncertainty_vertex','boundary_vertex','recovery_vertex'):
            value=row.get(field,'')
            if field=='recovery_vertex' and value=='':continue
            if n_vertices is not None and not 0<=int(value)<n_vertices:raise ValueError('Out-of-range expert proposal')
        diag=[row.get(k,'') for k in DIAGNOSTICS]
        if method!='acq_router' or step<=PREFIX_CONTACTS:
            if any(value!='' for value in diag):raise ValueError('Acquisition diagnostics forbidden in controls or prefix')
        else:
            if any(value=='' for value in diag):raise ValueError('Incomplete acquisition diagnostics after prefix')
            if not np.isfinite(float(row['acquisition_score'])):raise ValueError('Nonfinite acquisition score')
            legacy=int(row['legacy_boundary_vertex'])
            if n_vertices is not None and not 0<=legacy<n_vertices:raise ValueError('Out-of-range legacy boundary proposal')
        groups.setdefault(key,[]).append(row)
    if set(groups)!=expected or sum(map(len,groups.values()))!=len(expected)*horizon:
        raise ValueError('Incomplete or duplicated contact trace')
    truth=dict(zip(scene_ids,map(bool,abnormal)));episodes=[]
    for (method,prior,seed,sid),rows in groups.items():
        rows.sort(key=lambda r:int(r['step']))
        if [int(r['step']) for r in rows]!=list(range(1,horizon+1)):raise ValueError('Incomplete or duplicate steps')
        if len({int(r['selected_vertex']) for r in rows})!=horizon:raise ValueError('Repeated actual contact')
        changed=[r for r in rows if r.get('legacy_boundary_vertex','')!='' and int(r['boundary_vertex'])!=int(r['legacy_boundary_vertex'])]
        selected_changed=[r for r in changed if r['mode']=='boundary']
        episodes.append(dict(method=method,prior=prior,seed=seed,scene_id=sid,
            population='abnormal' if truth[sid] else 'clean',
            postprefix_boundary_decisions=sum(int(r['step'])>PREFIX_CONTACTS and r['mode']=='boundary' for r in rows),
            changed_boundary_proposals=len(changed),changed_actual_boundary_contacts=len(selected_changed),
            switches=sum(a['mode']!=b['mode'] for a,b in zip(rows,rows[1:]))))
    prefix_pairs=0
    for prior,seed,sid in product(priors,cfg['seeds'],scene_ids):
        a,b=(groups[m,prior,seed,sid] for m in ('early_router','acq_router'))
        for ar,br in zip(a[:end],b[:end]):
            # All shared recorded fields (including features and reasons) match.
            for field in ar:
                if field in ('method',*DIAGNOSTICS):continue
                if ar[field]!=br.get(field,''):raise ValueError(f'Prefix trace field differs: {field}')
            prefix_pairs+=1
    usage=[];acquisition=[]
    for method,prior,pop in product(routers,priors,('abnormal','clean')):
        selected=[r for key,rs in groups.items() if key[0]==method and key[1]==prior and truth[key[3]]==(pop=='abnormal') for r in rs]
        if not selected:continue
        for lo,hi in ((1,10),(11,20),(21,40)):
            if lo>horizon:continue
            hi=min(hi,horizon);part=[r for r in selected if lo<=int(r['step'])<=hi];counts=Counter(r['mode'] for r in part)
            usage.append(dict(method=method,prior=prior,population=pop,from_contact=lo,to_contact=hi,total=len(part),**{m:counts[m] for m in MODES}))
        if method=='acq_router':
            part=[r for r in selected if int(r['step'])>PREFIX_CONTACTS]
            changed=[r for r in part if int(r['boundary_vertex'])!=int(r['legacy_boundary_vertex'])]
            taken=[r for r in changed if r['mode']=='boundary']
            acquisition.append(dict(method=method,prior=prior,population=pop,n_proposal_steps=len(part),
                changed_boundary_proposals=len(changed),postprefix_boundary_decisions=sum(r['mode']=='boundary' for r in part),
                changed_actual_boundary_contacts=len(taken),acquisition_kinds=dict(Counter(r['acquisition_kind'] for r in part)),
                mean_acquisition_score=float(np.mean([float(r['acquisition_score']) for r in part])) if part else None))
    per_method={}
    for method in routers:
        rows=[r for key,rs in groups.items() if key[0]==method for r in rs];eps=[e for e in episodes if e['method']==method]
        per_method[method]=dict(n_decisions=len(rows),n_episodes=len(eps),mode_counts=dict(Counter(r['mode'] for r in rows)),
            reason_counts=dict(Counter(r['reason'] for r in rows)),mean_switches_per_episode=float(np.mean([e['switches'] for e in eps])))
    write_csv(out/'routing_usage.csv',usage);write_csv(out/'acquisition_episodes.csv',episodes)
    # Nested kind counts are kept as JSON in the flat export.
    flat=[{**r,'acquisition_kinds':json.dumps(r['acquisition_kinds'],sort_keys=True)} for r in acquisition]
    if flat:write_csv(out/'acquisition_changes.csv',flat)
    return dict(n_decisions=len(expected)*horizon,prefix_trace_pairs_verified=prefix_pairs,
                per_method=per_method,acquisition=acquisition,usage=usage,episodes=episodes)


def make_plots(out,cfg,arrays,abnormal,trace):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    priors=[p['name'] for p in cfg['priors']];methods=[m['name'] for m in cfg['methods']];horizon=max(cfg['budgets'])
    fig,axes=plt.subplots(4,len(priors),figsize=(7.5*len(priors),14),sharex=True,squeeze=False)
    for col,prior in enumerate(priors):
        for row,metric in enumerate(CORE):
            ax=axes[row,col]
            for index,method in enumerate(methods):
                a=seed_curves(arrays[method,prior],metric,abnormal);mean=a.mean(axis=0)
                sd=a.std(axis=0,ddof=1) if len(a)>1 else np.zeros_like(mean);color=COLORS.get(method,f'C{index}');t=np.arange(len(mean))
                ax.plot(t,mean,label=NAMES.get(method,method),color=color,lw=2.5 if method=='acq_router' else 1.5)
                ax.fill_between(t,np.maximum(0,mean-sd),mean+sd,color=color,alpha=.10)
            ax.set_title(LABELS[metric],fontsize=11);ax.set_ylabel('log10(E/Pa)' if metric=='logE_rmse' else 'Fraction')
            ax.set_xlim(0,horizon);ax.set_ylim(bottom=0);ax.axvline(PREFIX_CONTACTS,color='#555555',ls=':',lw=.8);ax.grid(alpha=.25)
            if metric=='clean_scene_false_positive':ax.set_ylim(0,1)
            if row==0:ax.text(.02,.97,'Prior available' if prior=='prior' else 'No prior',transform=ax.transAxes,va='top',fontweight='bold')
            if row==3:ax.set_xlabel('Number of actual contacts')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,fontsize=10)
    fig.suptitle(f'Boundary acquisition | {len(abnormal)} surrogate scenes x {len(cfg["seeds"])} seeds\nFour separate metrics; SD of seed means; first ten contacts verified equal',fontsize=14)
    fig.tight_layout(rect=(0,.05,1,.945));fig.savefig(out/'four_metrics.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,len(priors),figsize=(6.5*len(priors),4),sharey=True,squeeze=False)
    for ax,prior in zip(axes[0],priors):
        labels=[];values=[]
        for pop in ('abnormal','clean'):
            row=next((r for r in trace['acquisition'] if r['prior']==prior and r['population']==pop),None)
            if row is None:continue
            labels.extend([f'{pop}\nproposal changed',f'{pop}\nactual point changed'])
            values.extend([row['changed_boundary_proposals']/max(row['n_proposal_steps'],1),
                           row['changed_actual_boundary_contacts']/max(row['postprefix_boundary_decisions'],1)])
        ax.bar(range(len(values)),values,color=['#b46a6a','#d62728']*(len(values)//2));ax.set_xticks(range(len(labels)),labels,fontsize=9)
        ax.set_ylim(0,1);ax.set_title(prior);ax.grid(axis='y',alpha=.25)
    axes[0,0].set_ylabel('Fraction of eligible decisions after contact10')
    fig.suptitle('Changed boundary ranking (legacy proposal uses the SAME current map)')
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(out/'acquisition_changes.png',dpi=160);plt.close(fig)


def write_report(out,cfg,summary):
    records=summary['records'];lookup={(r['method'],r['prior'],r['contact'],r['metric']):r for r in records}
    contacts=[b for b in REPORT if b<=summary['horizon']];methods=[m['name'] for m in cfg['methods']];prefix=summary['prefix_audit']
    lines=['# 전환 조건 보존·경계 접촉 위치 개선 비교','',
        f'같은 합성 장면 {summary["n_scenes"]}개(이상 {summary["n_abnormal"]}, 정상 {summary["n_clean"]}) × 시드 {summary["n_seeds"]}개 × 사전 조건 {len(cfg["priors"])}개. 서로게이트 결과이며 FEM/실제 조직 검증이 아니다.','',
        '`acq_router`: 경계 접촉 위치 기준을 바꾼 후보. `early_router`: 현재 조기 탐색 기준선. `late_router`: 앞선 후반 복귀 후보. `scheduled_latest`: 예정 전환 기준선.','',
        '탐색 전환 함수와 파라미터는 보존하고, 보호 구간 뒤 경계 전문가의 위치 순위만 변경하는 실험이다. 측정 결과가 달라지면 이후 지도와 실제 모드 경로도 자연스럽게 달라질 수 있다. 전환 경로 자체가 고정됐다는 뜻은 아니다. 원래 판정 문턱 p>.5와 지도/물리는 유지한다.','',
        '평균 ± 시드 평균의 표준편차를 보고한다. Dice는 이상 장면만, 정상 장면 오탐률은 정상 장면만 평균낸다. 정상 위치 오경보율은 각 장면의 정상 꼭짓점 중 오분류 비율을 모든 장면에서 평균낸다. 실제 RMSE의 대상은 gt_logE이고 단위는 log10(E/Pa)다. 보조 felt RMSE와 다른 대상이다.','',
        f'H={summary["horizon"]}의 중간5/10/20/40회 성능이다. H5에 별도로 맞춘 실행이 아니다. 네 지표를 합산하거나 Dice 하나만으로 최종 승자를 고르지 않는다.','',
        '## 초반 보존', '',f'early와acq의0~{prefix["preserved_through_contact"]}회 모든 기록 수치와 NaN 위치를 오차1e-12로 비교해 {prefix["n_paired_scene_steps"]:,}쌍이 일치했다. 첫10회 선택 전문가·후보·실제 위치와 공유 상태 필드도 일치했다. 새 위치 점수/진단은 보호 구간에서 비어 있어야 한다.','']
    for prior in [p['name'] for p in cfg['priors']]:
        lines += [f'## 사전 조건: {prior}','','| 접촉 | 방식 | Dice ↑ | 정상 위치 오경보율 ↓ | 실제 강성 RMSE ↓ | 정상 장면 오탐률 ↓ |','|---:|---|---:|---:|---:|---:|']
        for step,method in product(contacts,methods):
            vals=[lookup[method,prior,step,m] for m in CORE]
            lines.append(f'| {step} | {method} | '+' | '.join(f'{r["mean"]:.5f} ± {r["seed_sd"]:.5f}' for r in vals)+' |')
        lines += ['','### 접촉 위치 후보 − 각 기존 방식','','| 접촉 | 기준 | 지표 | 차이 | 짝지은 장면 bootstrap95% 구간 | 관측 평균 방향 |','|---:|---|---|---:|---|---|']
        for r in summary['paired_comparisons']:
            if r['prior']!=prior:continue
            direction={'better':'개선 방향','worse':'악화 방향','tie':'동일'}[r['observed_direction']]
            lines.append(f'| {r["contact"]} | {r["reference"]} | {METRIC_NAMES[r["metric"]]} | {r["delta"]:+.5f} | [{r["ci_low"]:+.5f}, {r["ci_high"]:+.5f}] | {direction} |')
        lines += ['','Dice 차이는 양수, 다른 세 지표는 음수가 유리하다. 관측 평균 방향은 유의성이나 전체 우월성을 뜻하지 않는다. 시드 반복을 먼저 평균하고 같은 장면을 짝지어5,000회 복원추출했다. 개별 구간이며 다중 비교 보정은 하지 않았다.','']
    lines += ['## 위치 기준 변경과 접촉 검사','','| 사전 | 사후 장면 구분 | 보호구간 뒤 제안 수 | 달라진 경계 후보 | 실제로 다른 경계 접촉 수 | 경계 선택 수 |','|---|---|---:|---:|---:|---:|']
    for r in summary['trace_audit']['acquisition']:
        lines.append(f'| {r["prior"]} | {r["population"]} | {r["n_proposal_steps"]} | {r["changed_boundary_proposals"]} | {r["changed_actual_boundary_contacts"]} | {r["postprefix_boundary_decisions"]} |')
    lines += ['','legacy_boundary_vertex는 같은 현재 지도에서 기존 경계 점수가 제안한 위치다. 기존 정책 전체의 반사실적 궤적을 재현한 것이 아니다. 횟수는 계산 기준이 실제 위치를 바꿨는지를 보여 주며 정확도 향상 증거와 별도로 해석한다. acquisition_score는 근사 위치 선택 점수이며 실제 Dice/RMSE나 C의 정확한 미래 posterior가 아니다.','']
    for method,r in summary['trace_audit']['per_method'].items():
        lines.append(f'- {method}: {r["n_decisions"]:,}접촉/{r["n_episodes"]:,}에피소드에서 예산·무중복·선택된 전문가 후보와 실제 위치 일치를 확인했다.')
    lines += ['','## 해석과 재현','',
        '초반 보존과 후반 Dice/오경보 개선 여부를 별도로 확인한다. 정상 장면에서 오탐0을 관측해도 다른 조직의 무오탐을 보장하지 않는다. 개발 후보 검토와 독립 확인 결과는 구분하며 config.yaml/protocol.json에 실제 조건과 동결 근거를 보존한다.','',
        '원자료는 metrics.csv, 기존 팀 집계는 curve.csv, 접촉 전 후보·진단은 decisions.csv다. 모든 수치 집계를 기존 표와 교차검사했다. all_metrics.csv에는 핵심 네 지표와 felt RMSE/탐지율, paired_comparison.csv에는 세 기준 각각과의 차이가 있다. acquisition_changes.csv/acquisition_episodes.csv는 위치 기준 변경의 진단이며 평가 점수를 합산하지 않는다.','',
        '```bash',f'python -m explore.segmentation_study --out {out}','```','']
    (out/'REPORT.md').write_text('\n'.join(lines))


def analyze(out):
    out=Path(out);cfg=yaml.safe_load((out/'config.yaml').read_text());verify_curve_coverage(out,cfg)
    arrays,abnormal,ids,count=read_arrays(out,cfg)
    if not abnormal.any() or abnormal.all():raise ValueError('Need both abnormal and clean scenes')
    prefix=audit_prefix_metrics(out,cfg,ids)
    records=metric_records(arrays,abnormal);comparisons=paired_comparisons(arrays,abnormal,[p['name'] for p in cfg['priors']])
    if not comparisons:raise ValueError('Final comparison needs acquisition and reference methods')
    with np.load(out/'dataset.npz') as ds:trace=audit_trace(out,cfg,ids,abnormal,n_vertices=len(ds['vertices']))
    make_plots(out,cfg,arrays,abnormal,trace)
    summary=dict(scene_seed=cfg['scene_seed'],n_scenes=len(ids),n_abnormal=int(abnormal.sum()),n_clean=int((~abnormal).sum()),n_seeds=len(cfg['seeds']),horizon=max(cfg['budgets']),
        backend='surrogate, not FEM',raw_metric_rows=count,analysis='Four independent outcomes; no scalar ranking or automatic winner',prefix_audit=prefix,records=records,paired_comparisons=comparisons,
        trace_audit={k:v for k,v in trace.items() if k not in ('usage','episodes')})
    write_csv(out/'all_metrics.csv',records);write_csv(out/'paired_comparison.csv',comparisons)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n');write_report(out,cfg,summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('records','paired_comparisons')},indent=2,ensure_ascii=False))
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--out',required=True);analyze(ap.parse_args().out)

if __name__=='__main__':main()
