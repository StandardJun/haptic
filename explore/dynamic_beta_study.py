"""예산별 독립 에피소드로 유동 beta를 비교하고 선택을 동결한 뒤 확인한다.

실행: python -m explore.dynamic_beta_study --stage all
결과: results/d_dynamic_beta_{dev,confirm}_b{5,10,20,40}/ 및 results/d_dynamic_beta_summary/
"""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_name, '1')

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from explore.analyze_ucb_beta import METRICS, read_curve, sha, stats, vals
from explore.run_experiment import run_experiment

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'configs/d_dynamic_beta_protocol.yaml'
LOCK = 'configs/d_dynamic_beta_selection.json'
LABELS = {'ucb_fixed_1': 'Fixed beta=1', 'ucb_decay_1_0p5': 'Linear beta 1 -> 0.5',
          'ucb_decay_2_0p5': 'Linear beta 2 -> 0.5', 'gp_straddle': 'Straddle (reference)'}
COLORS = {'ucb_fixed_1':'#0072B2', 'ucb_decay_1_0p5':'#009E73',
          'ucb_decay_2_0p5':'#CC79A7', 'gp_straddle':'#E69F00'}


def build_config(root: Path, p: dict, stage: str, budget: int, method_names=None) -> dict:
    """총예산마다 설정 하나를 만든다. 짧은 예산을 40회 기록의 prefix로 평가하지 않는다."""
    if stage not in ('dev','confirm') or budget not in p['budgets']:
        raise ValueError('Unknown stage or budget')
    cfg = copy.deepcopy(yaml.safe_load((root / p[f'{stage}_template']).read_text()))
    cfg.update(name=f"{p['name']}_{stage}_b{budget}", scene_seed=p[f'{stage}_scene_seed'],
               seeds=p['seeds'], budgets=[budget], workers=p['workers'])
    cfg['base']['n_scenes'] = p['n_scenes']
    cfg['priors'] = [x for x in cfg['priors'] if x['name'] in p['priors']]
    lookup = {m['name']: m for m in p['methods']}
    cfg['methods'] = [copy.deepcopy(lookup[n]) for n in (method_names or list(lookup))]
    cfg['figures'] = {'map_scene_ids': []}
    return cfg


def choose_candidate(p: dict, data: dict) -> dict:
    """개발용 주 예산에서만 후보를 선택하고 기본값보다 좋은지도 따로 반환한다."""
    step, seeds = p['selection_budget'], p['seeds']
    baseline = {pr:stats(data,p['baseline_method'],pr,step,seeds) for pr in p['priors']}
    baseline_score = float(np.mean([v['dice_abn']['mean'] for v in baseline.values()]))
    candidates = {}
    for name in p['candidates']:
        detail = {pr:stats(data,name,pr,step,seeds) for pr in p['priors']}
        eligible = all(detail[pr]['clean_fp']['mean'] <= baseline[pr]['clean_fp']['mean'] + 1e-12
                       for pr in p['priors'])
        score = float(np.mean([v['dice_abn']['mean'] for v in detail.values()]))
        candidates[name] = dict(score=score, eligible=eligible, by_prior=detail)
    pool = [n for n in p['candidates'] if candidates[n]['eligible']] or list(p['candidates'])
    best = max(candidates[n]['score'] for n in pool)
    winner = next(n for n in pool if best-candidates[n]['score'] <= 1e-12)
    return dict(selected_method=winner, candidates=candidates, baseline_score=baseline_score,
                baseline_by_prior=baseline, development_gain=candidates[winner]['score']-baseline_score,
                development_gate=bool(candidates[winner]['eligible'] and candidates[winner]['score']>baseline_score+1e-12))


def phase(root: Path, p: dict, stage: str, rerun=False):
    method_names = None
    if stage == 'confirm':
        locked = verify_lock(root,p)
        method_names = [p['baseline_method'], locked['selected_method'], p['reference_method']]
    for budget in p['budgets']:
        cfg = build_config(root,p,stage,budget,method_names)
        out = root/'results'/cfg['name']
        if (out/'curve.csv').exists() and not rerun:
            read_curve(root,cfg)
            print(f"재사용: {cfg['name']} (저장 설정·표본 완전성 확인)",flush=True)
        else:
            print(f"실행: {cfg['name']} / {len(cfg['methods'])}정책 × 2사전 × 5시드 × 100장면 / 독립 총예산 {budget}",flush=True)
            run_experiment(cfg,out)
            read_curve(root,cfg)
            print(f"완료: {cfg['name']}",flush=True)


def freeze(root: Path, p: dict):
    files = [PROTOCOL,p['dev_template'],p['confirm_template'],'explore/budget_policy.py','haptic/registry.py']
    curves = {}
    for budget in p['budgets']:
        cfg = build_config(root,p,'dev',budget)
        curves[budget] = read_curve(root,cfg)
        files += [f"results/{cfg['name']}/curve.csv", f"results/{cfg['name']}/config.yaml"]
    # At H=40 the unchanged controls must reproduce the previous fixed-beta study.
    old_cfg_path = root/'configs/d_ucb_beta_dev.yaml'
    if old_cfg_path.exists():
        old = read_curve(root,yaml.safe_load(old_cfg_path.read_text()))
        for name,previous in [(p['baseline_method'],'ucb_beta_1'),(p['reference_method'],'gp_straddle')]:
            for pr in p['priors']:
                for seed in p['seeds']:
                    for step in range(41):
                        for metric in METRICS:
                            assert np.isclose(curves[40][name,pr,seed,step][metric],
                                              old[previous,pr,seed,step][metric],rtol=0,atol=1e-10)
    selected = choose_candidate(p,curves[p['selection_budget']])
    selected.update(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
                    files_sha256={f:sha(root/f) for f in files},
                    confirmation_scene_seed=p['confirm_scene_seed'],
                    independent_budget_execution=True)
    (root/LOCK).write_text(json.dumps(selected,ensure_ascii=False,indent=2)+'\n')
    print('선택 동결:',json.dumps({k:selected[k] for k in ('selected_method','development_gain','development_gate')},ensure_ascii=False),flush=True)


def verify_lock(root: Path, p: dict):
    lock = json.loads((root/LOCK).read_text())
    assert lock['confirmation_scene_seed']==p['confirm_scene_seed']!=p['dev_scene_seed']
    for f,h in lock['files_sha256'].items():
        assert sha(root/f)==h, f'Frozen input changed: {f}'
    return lock


def report(root: Path, p: dict):
    lock = verify_lock(root,p)
    chosen, baseline = lock['selected_method'], p['baseline_method']
    configs, data = {}, {}
    for stage in ('dev','confirm'):
        names = None if stage=='dev' else [baseline,chosen,p['reference_method']]
        for b in p['budgets']:
            cfg = build_config(root,p,stage,b,names)
            configs[stage,b]=cfg
            data[stage,b]=read_curve(root,cfg)
    step, seeds = p['selection_budget'],p['seeds']
    scores = {}
    for stage in ('dev','confirm'):
        d=data[stage,step]
        score = lambda name:float(np.mean([vals(d,name,pr,step,'dice_abn',seeds).mean() for pr in p['priors']]))
        clean_ok = all(vals(d,chosen,pr,step,'clean_fp',seeds).mean() <=
                       vals(d,baseline,pr,step,'clean_fp',seeds).mean()+1e-12 for pr in p['priors'])
        scores[stage] = dict(selected=score(chosen),baseline=score(baseline),
                             gain=score(chosen)-score(baseline),clean_gate=bool(clean_ok))
    supported = bool(lock['development_gate'] and scores['confirm']['gain']>1e-12 and scores['confirm']['clean_gate'])
    out=root/'results/d_dynamic_beta_summary'
    out.mkdir(parents=True,exist_ok=True)
    details={}
    lines=['유동 beta GP-UCB 비교 실험 / 2026-11-21','',
           '질문: 접촉 예산이 줄어들수록 beta를 낮추면 고정 beta=1보다 이상 영역을 잘 찾는가?',
           '후보: 선형 1→0.5, 선형 2→0.5. 비교: 고정 1, 참고: Straddle.',
           '중요: 예산 5/10/20/40마다 모든 방법을 각각 초기화해 독립 실행했다. 40회 실행의 앞부분을 재사용하지 않았다.',
           f"선택 기준: 총예산 {step}회의 사전 있음/없음 평균 Dice 최대. 정상 장면 오탐이 늘지 않는 후보를 우선한다.",
           '개발용 100장면(scene_seed 20261113), 새로운 확인용 100장면(scene_seed 2026112102), 각 시드 0~4.',
           '확인용은 mismatch 분포이며 이전 beta 실험 확인용 장면과 겹치지 않는다. 선택 동결 뒤 후보 하나만 확인했다.',
           f"선택 후보: {LABELS[chosen]}",
           f"미리 정한 개발/확인 기준 충족: {'예 (이 조건의 관찰 평균)' if supported else '아니오'}",'',
           '선택 예산의 사전 두 조건 평균 Dice (동일 단계 내 비교)',
           *[f"{s}: 고정 {v['baseline']:.6f}, 유동 {v['selected']:.6f}, 차이 {v['gain']:+.6f}" for s,v in scores.items()],
           '', '단위: 탐지율/오탐은 비율 0~1, 지도 RMSE는 log10(E/Pa). ±는 시드 간 표준편차.',
           'Dice·탐지율은 이상 장면, 정상 장면 오탐은 정상 장면, 지도 RMSE는 전체 장면에서 계산한다.']
    def avg_confirm(budget, name, metric):
        return float(np.mean([vals(data['confirm',budget],name,pr,budget,metric,seeds).mean() for pr in p['priors']]))
    lines += ['', '핵심 결론',
              f"- 접촉 10회 관찰 평균 기준: {'개선 후보 기준 충족' if supported else '개선 후보 기준 미충족'}. 고정 1 대비 범위와 한계를 함께 보고한다.",
              f"- 확인용 10회 탐지율: {avg_confirm(10,baseline,'detect_rate'):.4f} → {avg_confirm(10,chosen,'detect_rate'):.4f}.",
              f"- 확인용 10회 지도 RMSE: {avg_confirm(10,baseline,'felt_rmse'):.4f} → {avg_confirm(10,chosen,'felt_rmse'):.4f} (낮을수록 좋음).",
              *[f"- 확인용 {b}회 Dice: {avg_confirm(b,baseline,'dice_abn'):.4f} → {avg_confirm(b,chosen,'dice_abn'):.4f}." for b in (20,40)],
              f"- 참고 Straddle의 확인용 10회 Dice 평균은 {avg_confirm(10,p['reference_method'],'dice_abn'):.4f}. 모든 방법을 능가한다는 결론은 아니다."]
    for stage in ('dev','confirm'):
        d=data[stage,step]
        lines += ['',f'[{stage}: 총예산 {step}회]',
                  '정책 | 사전 | Dice | 탐지율 | 정상 장면 오탐 | 꼭짓점 오경보율 | 지도 RMSE']
        for m in configs[stage,step]['methods']:
            for pr in p['priors']:
                st=stats(d,m['name'],pr,step,seeds)
                lines.append(f"{LABELS[m['name']]} | {pr} | "+' | '.join(
                    f"{st[k]['mean']:.4f} ± {st[k]['sd_over_seeds']:.4f}" for k in METRICS))
        lines += ['','총예산별 선택 유동 정책 - 고정 1 (같은 시드의 대응 차이)',
                  '예산 | 사전 | Dice 변화 | 탐지율 변화 | 정상 장면 오탐 변화 | 지도 RMSE 변화']
        for b in p['budgets']:
            for pr in p['priors']:
                diffs=[]
                for k in ('dice_abn','detect_rate','clean_fp','felt_rmse'):
                    delta=vals(data[stage,b],chosen,pr,b,k,seeds)-vals(data[stage,b],baseline,pr,b,k,seeds)
                    diffs.append(f'{delta.mean():+.4f} ± {delta.std():.4f}')
                lines.append(f'{b} | {pr} | '+' | '.join(diffs))
                for m in configs[stage,b]['methods']:
                    details[f"{stage}/{b}/{pr}/{m['name']}"]=stats(data[stage,b],m['name'],pr,b,seeds)
    lines += ['','해석 범위',
              '- 후보 선택은 개발용에서만 했으며 확인 결과로 재선택하지 않았다. 두 조건/모든 예산/다른 지표의 악화도 함께 본다.',
              '- 확인용은 생성 분포도 달라 개발용과의 절대값 차이를 개선량으로 읽지 않는다.',
              '- 같은 장면에 대한 시드 5개는 독립 환자 500명이 아니다. 기술 통계로 유의성이나 일반적 우월성을 주장하지 않는다.',
              '- 이전 고정 beta 실험은 40회 기록의 prefix였다. 이번에는 예산별 독립 실행이므로 기존 5/10/20회 수치와 직접 대조하지 않는다.',
              '- 강성 표·분류기·조직 계수는 임시값. FEM 검증 또는 PPO 학습 결과가 아니다.',
              '- 예산 인식 정책은 총예산을 첫 select의 budget_left로 읽고, 에피소드 reset마다 초기화한다.',
              '', '재현: python -m explore.dynamic_beta_study --stage all --rerun']
    (out/'summary.txt').write_text('\n'.join(lines)+'\n')
    (out/'summary.json').write_text(json.dumps(dict(selection=lock,scores=scores,criterion_met=supported,details=details),ensure_ascii=False,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
    for ri,stage in enumerate(('dev','confirm')):
        for ci,pr in enumerate(p['priors']):
            ax=axes[ri,ci]
            for m in configs[stage,step]['methods']:
                name=m['name']
                a=np.array([vals(data[stage,b],name,pr,b,'dice_abn',seeds) for b in p['budgets']])
                ax.errorbar(p['budgets'],a.mean(axis=1),yerr=a.std(axis=1),label=LABELS[name],color=COLORS[name],marker='o',lw=1.7,capsize=3)
            ax.axvline(step,color='.5',ls=':',lw=1)
            ax.set_title(('Development' if ri==0 else 'Separate-scene confirmation')+' / '+pr,fontsize=10)
            ax.set_xlim(3,42); ax.set_ylim(0,.8); ax.grid(alpha=.2)
            ax.legend(loc='lower right',fontsize=8)
            if ri==1: ax.set_xlabel('Total contact budget (independent episodes)')
            if ci==0: ax.set_ylabel('Dice vs projected abnormal region')
    fig.suptitle('Budget-dependent beta vs fixed beta=1',fontsize=14)
    fig.text(.5,.015,'100 scenes per split x 5 seeds | each budget rerun from reset | error bars: SD over seeds | surrogate',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.045,1,.95)); fig.savefig(out/'comparison.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.5,3.6))
    x=np.linspace(0,1,101)
    for m in p['methods']:
        name=m['name']
        if name==p['reference_method']: continue
        a=m['policy']['params']
        y=np.full_like(x,a['beta']) if 'beta' in a else a['beta_start']+x*(a['beta_end']-a['beta_start'])
        ax.plot(x,y,label=LABELS[name],color=COLORS[name],lw=2)
    ax.set(xlabel='Fraction of the episode completed',ylabel='Exploration weight beta',title='Schedules fixed before the experiment')
    ax.legend(fontsize=9); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/'beta_schedules.png',dpi=160); plt.close(fig)
    print(json.dumps(dict(chosen=chosen,scores=scores,criterion_met=supported),ensure_ascii=False,indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['dev','select','confirm','report','all'],default='all')
    ap.add_argument('--rerun',action='store_true')
    args=ap.parse_args()
    p=yaml.safe_load((ROOT/PROTOCOL).read_text())
    if args.stage in ('dev','all'):
        before=ROOT/'results/d_dynamic_beta'
        before.mkdir(parents=True,exist_ok=True)
        (before/'protocol_before_run.yaml').write_text((ROOT/PROTOCOL).read_text())
        phase(ROOT,p,'dev',args.rerun)
    if args.stage in ('select','all'): freeze(ROOT,p)
    if args.stage in ('confirm','all'): phase(ROOT,p,'confirm',args.rerun)
    if args.stage in ('report','all'): report(ROOT,p)


if __name__=='__main__': main()
