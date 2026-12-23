"""Four separate outcomes for the predeclared state-selector comparison.

Analyze frozen raw trajectories; no policy tuning, composite score, or winner choice.
Bootstrap paired scenes after averaging the repeated seeds (not independent seeds).
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import yaml

CORE = ('dice', 'false_alarm_rate', 'logE_rmse', 'clean_scene_false_positive')
EXTRA = ('felt_rmse', 'detected')
KEYS = CORE + EXTRA
REPORT = (5, 10, 20, 40)
DIRECTIONS = {'dice': 1, 'false_alarm_rate': -1, 'logE_rmse': -1,
              'clean_scene_false_positive': -1}
LABELS = {
    'dice': 'Dice on abnormal scenes (higher is better)',
    'false_alarm_rate': 'Normal-vertex false alarm fraction (lower is better)',
    'logE_rmse': 'True stiffness RMSE [log10(E/Pa)] (lower is better)',
    'clean_scene_false_positive': 'Clean-scene false positive fraction (lower is better)',
}
METHOD_LABELS = {
    'scheduled_latest': 'Previous scheduled policy', 'state_router': 'State selector',
    'grid_only': 'Coverage only', 'uncertainty_only': 'Uncertainty only',
    'boundary_only': 'Boundary only', 'pr7_budget': 'PR7 budget straddle',
}
COLORS = {'scheduled_latest':'#1f77b4', 'state_router':'#d62728',
          'grid_only':'#8c8c8c', 'uncertainty_only':'#2ca02c',
          'boundary_only':'#9467bd', 'pr7_budget':'#e69f00'}


def population(metric, abnormal):
    if metric in ('dice', 'detected'):
        return np.flatnonzero(abnormal)
    if metric == 'clean_scene_false_positive':
        return np.flatnonzero(~abnormal)
    return np.arange(len(abnormal))


def seed_curves(values, metric, abnormal):
    """values has seed, scene, time, metric axes; keep those axes explicit."""
    selected = np.take(values, population(metric, abnormal), axis=1)[..., KEYS.index(metric)]
    return selected.mean(axis=1)


def paired_scene_interval(a, b, metric, abnormal, step, rng, draws=5000):
    idx = population(metric, abnormal)
    delta = np.take(a, idx, axis=1)[:, :, step, KEYS.index(metric)] - np.take(b, idx, axis=1)[:, :, step, KEYS.index(metric)]
    delta = delta.mean(axis=0)  # independent sampling unit = scene, not seed
    estimates = delta[rng.integers(0, len(delta), size=(draws, len(delta)))].mean(axis=1)
    lo, hi = np.quantile(estimates, [.025, .975])
    return {'delta':float(delta.mean()), 'ci_low':float(lo), 'ci_high':float(hi),
            'n_scenes':len(delta), 'bootstrap_draws':draws}


def read_arrays(out, cfg):
    ds = np.load(out / 'dataset.npz')
    sids = list(map(int, ds['scene_id']))
    abnormal = ds['gt_abnormal'].any(axis=1)
    methods = [m['name'] for m in cfg['methods']]
    priors = [p['name'] for p in cfg['priors']]
    seeds = list(cfg['seeds']); horizon=max(cfg['budgets'])
    shape=(len(seeds),len(sids),horizon+1)
    arrays={(m,p):np.full((*shape,len(KEYS)),np.nan) for m in methods for p in priors}
    seen={k:np.zeros(shape,dtype=bool) for k in arrays}
    seed_index={s:i for i,s in enumerate(seeds)};scene_index={s:i for i,s in enumerate(sids)}
    count=0
    with (out / 'metrics.csv').open() as f:
        for r in csv.DictReader(f):
            key=(r['method'],r['prior']);i=seed_index[int(r['seed'])]
            j=scene_index[int(r['scene_id'])];t=int(r['step'])
            if seen[key][i,j,t]: raise ValueError('Duplicated raw measurement')
            seen[key][i,j,t]=True
            if bool(int(r['n_gt_abnormal'])) != bool(abnormal[j]):
                raise ValueError('Ground truth differs between paired jobs')
            arrays[key][i,j,t]=[float(r[k]) for k in KEYS]
            count+=1
    if not all(x.all() for x in seen.values()): raise ValueError('Incomplete trajectories')
    for values in arrays.values():
        for k in KEYS:
            if not np.isfinite(np.take(values,population(k,abnormal),axis=1)[...,KEYS.index(k)]).all():
                raise ValueError(f'Nonfinite evaluated {k}')
    # Independently reproduce the original team aggregate from per-scene rows.
    curve_keys={'dice':'dice_abn','false_alarm_rate':'false_alarm_rate',
                'logE_rmse':'logE_rmse','clean_scene_false_positive':'clean_fp',
                'felt_rmse':'felt_rmse','detected':'detect_rate'}
    with (out/'curve.csv').open() as f:
        for r in csv.DictReader(f):
            values=arrays[r['method'],r['prior']]
            i=seed_index[int(r['seed'])];t=int(r['step'])
            for metric, col in curve_keys.items():
                v=seed_curves(values,metric,abnormal)[i,t]
                if not np.isclose(v,float(r[col]),rtol=1e-10,atol=1e-12):
                    raise ValueError(f'Aggregate disagreement: {metric}')
    return arrays,abnormal,sids,count


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def analyze_trace(out, cfg, sids, abnormal):
    with (out/'decisions.csv').open() as f: trace=list(csv.DictReader(f))
    expected=len(cfg['seeds'])*len(cfg['priors'])*len(sids)*max(cfg['budgets'])
    if len(trace)!=expected: raise ValueError('Wrong number of actual contacts in trace')
    grouped={};reasons=Counter();modes=Counter()
    for r in trace:
        if r['method']!='state_router': raise ValueError('Unexpected trace method')
        key=(r['prior'],int(r['seed']),int(r['scene_id']))
        grouped.setdefault(key,[]).append(r)
        if int(r['selected_vertex'])!=int(r[r['mode']+'_vertex']): raise ValueError('Wrong expert selected')
        modes[r['mode']]+=1;reasons[r['reason']]+=1
    switches=[];usage=[]
    for p in [x['name'] for x in cfg['priors']]:
        for lo,hi in [(1,5),(6,10),(11,20),(21,40)]:
            c=Counter(r['mode'] for r in trace if r['prior']==p and lo<=int(r['step'])<=hi)
            usage.append(dict(prior=p,from_contact=lo,to_contact=hi,total=sum(c.values()),**{m:c[m] for m in ('coverage','uncertainty','boundary')}))
    for key,rows in grouped.items():
        rows.sort(key=lambda r:int(r['step']))
        if [int(r['step']) for r in rows]!=list(range(1,max(cfg['budgets'])+1)):
            raise ValueError('Incomplete/duplicate contact steps')
        if len({int(r['selected_vertex']) for r in rows})!=len(rows): raise ValueError('Repeated contact')
        switches.append(sum(a['mode']!=b['mode'] for a,b in zip(rows,rows[1:])))
    example_id=sids[int(np.flatnonzero(abnormal)[0])]
    example=grouped[('prior',cfg['seeds'][0],example_id)]
    write_csv(out/'routing_usage.csv',usage)
    write_csv(out/'example_decisions.csv',example)
    return {'n_decisions':len(trace),'mode_counts':dict(modes),'reason_counts':dict(reasons),
            'mean_switches_per_episode':float(np.mean(switches)),
            'episodes_with_switches':sum(x>0 for x in switches),'n_episodes':len(grouped),
            'example_scene_id':example_id,'trace':example,'usage':usage}


def plot_results(out,cfg,arrays,abnormal,trace_info):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    priors=[p['name'] for p in cfg['priors']]
    methods=[m['name'] for m in cfg['methods']]
    fig,axes=plt.subplots(4,2,figsize=(15,15),sharex=True)
    for col,prior in enumerate(priors):
        for row,metric in enumerate(CORE):
            ax=axes[row,col]
            for method in methods:
                a=seed_curves(arrays[method,prior],metric,abnormal)
                mean=a.mean(axis=0);sd=a.std(axis=0,ddof=1) if len(a)>1 else np.zeros(a.shape[1])
                strong=method in ('state_router','scheduled_latest')
                x=np.arange(a.shape[1])
                ax.plot(x,mean,color=COLORS[method],label=METHOD_LABELS[method],lw=2.5 if strong else 1.1,ls='-' if strong else '--',alpha=1 if strong else .75)
                if strong: ax.fill_between(x,mean-sd,mean+sd,color=COLORS[method],alpha=.12)
            ax.set_title(LABELS[metric],fontsize=11)
            ax.set_ylabel('log10(E/Pa)' if metric=='logE_rmse' else 'Fraction')
            ax.grid(alpha=.25);ax.set_xlim(0,40)
            ax.axvline(5,color='#777777',lw=.8,ls=':')
            ax.set_ylim(bottom=0)
            if metric=='clean_scene_false_positive': ax.set_ylim(0,1)
            if row==3:ax.set_xlabel('Number of actual contacts')
            if row==0:ax.text(.02,.98,'Prior available' if prior=='prior' else 'No prior',transform=ax.transAxes,va='top',fontsize=11,fontweight='bold')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=10)
    fig.suptitle(f'All four original metrics | {len(abnormal)} fresh surrogate scenes x {len(cfg["seeds"])} seeds\nSolid: paired main comparison; shaded: SD across seed means | H=40 prefixes',fontsize=14)
    fig.tight_layout(rect=(0,.055,1,.95));fig.savefig(out/'four_metrics.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4),sharey=True)
    for ax,prior in zip(axes,priors):
        rows=[r for r in trace_info['usage'] if r['prior']==prior];bottom=np.zeros(len(rows))
        for mode,color in [('coverage','#8c8c8c'),('uncertainty','#2ca02c'),('boundary','#9467bd')]:
            v=np.array([r[mode]/r['total'] for r in rows]);ax.bar(range(len(rows)),v,bottom=bottom,label=mode,color=color);bottom+=v
        ax.set_xticks(range(len(rows)),[f'{r["from_contact"]}-{r["to_contact"]}' for r in rows]);ax.set_title(prior);ax.set_xlabel('Actual contact range');ax.set_ylim(0,1)
    axes[0].set_ylabel('Fraction of selector decisions');axes[1].legend(loc='center left',bbox_to_anchor=(1, .5))
    fig.suptitle('Observed strategy choices (one real contact per decision)');fig.tight_layout();fig.savefig(out/'routing_usage.png',dpi=160);plt.close(fig)
    example=trace_info['trace'];sid=trace_info['example_scene_id'];modes=('coverage','uncertainty','boundary')
    fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True,gridspec_kw={'height_ratios':[1,2]})
    x=np.array([int(r['step']) for r in example])
    axes[0].step(x,[modes.index(r['mode']) for r in example],where='mid',color='#333333')
    axes[0].set_yticks(range(3),modes);axes[0].set_title(f'Predeclared example: first abnormal scene (id {sid}), prior, seed 0')
    for k,label in [('peak_probability','Peak abnormal probability'),('uncertain_fraction','Fraction with high SD'),('uncovered_fraction','Spatial uncovered fraction')]:
        axes[1].plot(x,[float(r[k]) for r in example],label=label)
    axes[1].set_ylabel('Observable feature value');axes[1].set_xlabel('Next contact number (features measured before pressing)');axes[1].legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.22));axes[1].grid(alpha=.3)
    fig.tight_layout();fig.savefig(out/'example_routing.png',dpi=150);plt.close(fig)


def analyze(out):
    out=Path(out);cfg=yaml.safe_load((out/'config.yaml').read_text())
    arrays,abnormal,sids,raw_count=read_arrays(out,cfg)
    records=[];comparison=[];rng=np.random.default_rng(2026112708)
    for (method,prior),a in arrays.items():
        for metric in KEYS:
            curves=seed_curves(a,metric,abnormal)
            for step in REPORT:
                v=curves[:,step]
                records.append(dict(method=method,prior=prior,contact=step,metric=metric,
                    mean=float(v.mean()),seed_sd=float(v.std(ddof=1)) if len(v)>1 else 0.,
                    n_scenes=len(population(metric,abnormal)),n_seeds=len(v),core=metric in CORE))
    for prior in [p['name'] for p in cfg['priors']]:
        for step in REPORT:
            for metric in CORE:
                ci=paired_scene_interval(arrays['state_router',prior],arrays['scheduled_latest',prior],metric,abnormal,step,rng)
                direction=DIRECTIONS[metric]
                comparison.append(dict(prior=prior,contact=step,metric=metric,**ci,
                    observed_direction='better' if ci['delta']*direction>1e-12 else ('worse' if ci['delta']*direction < -1e-12 else 'tie'),
                    interval_contains_zero=bool(ci['ci_low']<=0<=ci['ci_high'])))
    trace_info=analyze_trace(out,cfg,sids,abnormal)
    plot_results(out,cfg,arrays,abnormal,trace_info)
    summary={'scene_seed':cfg['scene_seed'],'n_scenes':len(abnormal),'n_abnormal':int(abnormal.sum()),
        'n_clean':int((~abnormal).sum()),'n_seeds':len(cfg['seeds']),'raw_metric_rows':raw_count,
        'horizon':40,'backend':'surrogate, not FEM','analysis':'four separate outcomes; no composite score or winner selection',
        'records':records,'paired_router_minus_scheduled':comparison,
        'trace_audit':{k:v for k,v in trace_info.items() if k not in ('trace','usage')}}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    write_csv(out/'all_metrics.csv',records);write_csv(out/'paired_comparison.csv',comparison)
    # Human-readable report: all four metrics at every declared budget.
    lines=['# 상태 기반 탐색 선택기 비교','',
        f'동일한 새 합성 장면 {len(abnormal)}개(이상 {abnormal.sum()}, 정상 {(~abnormal).sum()}) × 5시드 × 사전 2조건. 서로게이트 실험이며 FEM/실제 조직 결과가 아니다.',
        '', '평균 ± 시드 평균의 표준편차를 보고한다. Dice는 이상 장면만, 정상 장면 오탐률은 정상 장면만 평균낸다. 오경보율과 실제 강성 RMSE는 모든 장면의 평균이다. RMSE 대상은 `gt_logE`이며 보조 지표 `felt_rmse`와 다르다.',
        '', 'H40의 5·10·20·40회 시점이다. 독립적인 H5 최적화 실험이 아니다. 네 지표를 가중합하거나 Dice만으로 최종 승자를 고르지 않았다.', '']
    lookup={(r['method'],r['prior'],r['contact'],r['metric']):r for r in records}
    for prior in ['prior','no_prior']:
        lines += [f'## 사전 조건: {prior}', '', '| 접촉 | 방식 | Dice ↑ | 정상 위치 오경보율 ↓ | 실제 강성 RMSE ↓ | 정상 장면 오탐률 ↓ |', '|---:|---|---:|---:|---:|---:|']
        for step in REPORT:
            for method in ['scheduled_latest','state_router']:
                vals=[lookup[method,prior,step,m] for m in CORE]
                lines.append(f'| {step} | {method} | '+' | '.join(f'{v["mean"]:.4f} ± {v["seed_sd"]:.4f}' for v in vals)+' |')
        lines += ['', '### 선택기 − 기존 방식: 장면 단위 짝지은 95% bootstrap 구간', '', '| 접촉 | 지표 | 차이 | 95% 구간 | 관측 평균 방향 |','|---:|---|---:|---|---|']
        for r in comparison:
            if r['prior']==prior: lines.append(f'| {r["contact"]} | {r["metric"]} | {r["delta"]:+.5f} | [{r["ci_low"]:+.5f}, {r["ci_high"]:+.5f}] | {r["observed_direction"]} |')
        lines += ['','차이의 부호는 지표마다 해석이 다르다. Dice는 양수가 유리하고 나머지 세 지표는 음수가 유리하다. 구간은 시드 반복을 먼저 평균하고 장면을 5,000회 복원추출했다. 이 구간들은 각각의 비교용이며 다중 비교 보정을 하지 않았다. 정상 장면에서 모든 방법의 오탐이 0이어도 다른 정상 조직에서의 0을 보장하지 않는다.','']
    audit=summary['trace_audit']
    lines += ['## 선택 구조와 기록','',
        '매 접촉 직전의 미관측 위치 불확실성, 이상 확률, 공간적으로 아직 살펴보지 못한 비율을 본다. 먼저 세 전문가가 위치를 제안하고, 규칙 선택기가 하나를 골라 그 위치 한 곳만 누른다. 같은 방법을 연속 선택할 수 있다. 이전 방식의 횟수별 시간표를 따르지 않는다. 정답/Dice/실제 RMSE는 평가기에만 있다.',
        '', '확률 진입/이탈 기준을 다르게 두어 잦은 전환을 줄인다. 경계 모드에서 추정 확률 변화가 작고 미탐색 공간이 남으면 일시적으로 다른 모드를 고른다. 이 조건들은 경험적 규칙이며 학습된 분류기가 아니다.',
        '', f'검증한 선택 {audit["n_decisions"]:,}회; 모드 횟수 {audit["mode_counts"]}. 에피소드당 평균 전환 {audit["mean_switches_per_episode"]:.2f}회. 중복 접촉 없이 선택된 전문가 후보와 실제 접촉 위치가 일치했다.',
        '', '## 해석의 범위와 재현','',
        '한 개의 사전 고정한 규칙 설정을 평가했다. 열위 지표도 그대로 제시하며, 새로운 설정을 결과에 맞춰 조정하지 않았다. 여러 목표가 충돌할 수 있으므로 이 결과만으로 전체 우승 방식이나 최종 채택을 선언하지 않는다.',
        '', '단독 coverage/uncertainty/boundary 및 PR7 기준선 수치는 `all_metrics.csv`에 함께 있다. 모든 시점 원자료는 `metrics.csv`, 접촉 전 선택 근거는 `decisions.csv`, 조건은 `config.yaml`, 사전 규약과 해시는 `protocol.json`을 확인한다.',
        '', '```bash','python -m explore.traced_experiment --config configs/d_state_selector.yaml',
        'python -m explore.state_selector_study --out results/d_state_selector','```','']
    (out/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps({k:v for k,v in summary.items() if k not in ('records','paired_router_minus_scheduled')},ensure_ascii=False,indent=2))
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--out',default='results/d_state_selector')
    analyze(ap.parse_args().out)

if __name__=='__main__':main()
