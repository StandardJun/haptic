"""Reproduce selection/report for the D beta study. No policy/model changes.

Usage from the repository root:
  python -m explore.analyze_ucb_beta select --repo .
  python -m explore.analyze_ucb_beta report --repo . --out results/d_ucb_beta_summary
"""
import argparse
import copy
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml


METRICS = ['dice_abn', 'detect_rate', 'clean_fp', 'false_alarm_rate', 'felt_rmse']
LABELS = {'ucb_beta_0p5': 'UCB beta=0.5', 'ucb_beta_1': 'UCB beta=1 (baseline)',
          'ucb_beta_2': 'UCB beta=2', 'gp_straddle': 'Straddle (reference)'}
COLORS = {'ucb_beta_0p5': '#009E73', 'ucb_beta_1': '#0072B2',
          'ucb_beta_2': '#CC79A7', 'gp_straddle': '#E69F00'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_curve(root, cfg):
    path = root / 'results' / cfg['name']
    assert yaml.safe_load((path / 'config.yaml').read_text()) == cfg, 'Saved config differs'
    rows = list(csv.DictReader((path / 'curve.csv').open()))
    data = {}
    for r in rows:
        key = (r['method'], r['prior'], int(r['seed']), int(r['step']))
        assert key not in data, f'Duplicate curve row: {key}'
        data[key] = {k: float(r[k]) for k in METRICS}
    expected = {(m['name'], p['name'], s, t) for m in cfg['methods']
                for p in cfg['priors'] for s in cfg['seeds']
                for t in range(max(cfg['budgets']) + 1)}
    assert set(data) == expected, 'Incomplete method/prior/seed/step coverage'
    assert all(np.isfinite(list(v.values())).all() for v in data.values()), 'Non-finite metrics'
    return data


def vals(data, method, prior, step, metric, seeds):
    return np.array([data[(method, prior, s, step)][metric] for s in seeds])


def stats(data, method, prior, step, seeds):
    return {k: {'mean': float((v := vals(data, method, prior, step, k, seeds)).mean()),
                'sd_over_seeds': float(v.std())} for k in METRICS}


def select(root):
    protocol = json.loads((root / 'configs/d_ucb_beta_protocol.json').read_text())
    cfg_path = root / 'configs/d_ucb_beta_dev.yaml'
    cfg = yaml.safe_load(cfg_path.read_text())
    data = read_curve(root, cfg)
    baseline_cfg = yaml.safe_load((root / 'configs/baseline.yaml').read_text())
    baseline_data = read_curve(root, baseline_cfg)
    # Same controls and same samples. Compare the unchanged beta=1 and Straddle
    # trajectories to the user's original baseline before selecting a candidate.
    for key in ('base', 'reference_tissue', 'scene_seed', 'seeds', 'budgets', 'priors'):
        assert cfg[key] == baseline_cfg[key], key
    for method, old_method in [('ucb_beta_1', 'gp_ucb'), ('gp_straddle', 'gp_straddle')]:
        for prior in ('prior', 'no_prior'):
            for seed in cfg['seeds']:
                for t in range(max(cfg['budgets']) + 1):
                    for metric in METRICS:
                        assert np.isclose(data[(method,prior,seed,t)][metric],
                                          baseline_data[(old_method,prior,seed,t)][metric],
                                          rtol=0, atol=1e-10), (method, prior, seed, t, metric)
    with np.load(root / 'results/baseline/dataset.npz') as a, \
         np.load(root / 'results/d_ucb_beta_dev/dataset.npz') as b:
        assert set(a.files) == set(b.files)
        for k in a.files:
            assert np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == 'f'), k
    seeds, step = cfg['seeds'], protocol['selection_budget']
    priors = protocol['confirmation_priors']
    baseline = protocol['baseline_method']
    summaries = {}
    for method, beta in protocol['candidates'].items():
        detail = {p: stats(data, method, p, step, seeds) for p in priors}
        eligible = all(detail[p]['clean_fp']['mean'] <=
                       stats(data, baseline, p, step, seeds)['clean_fp']['mean'] + 1e-12
                       for p in priors)
        score = float(np.mean([detail[p]['dice_abn']['mean'] for p in priors]))
        summaries[method] = dict(beta=beta, eligible=eligible, score=score, by_prior=detail)
    eligible = [m for m, d in summaries.items() if d['eligible']]
    best_score = max(summaries[m]['score'] for m in eligible)
    tied = [m for m in eligible if best_score - summaries[m]['score'] <= 1e-12]
    winner = min(tied, key=lambda m: (abs(summaries[m]['beta'] - 1), summaries[m]['beta']))
    confirm = copy.deepcopy(yaml.safe_load((root / protocol['confirmation_template']).read_text()))
    confirm.update(name='d_ucb_beta_confirm', scene_seed=protocol['confirmation_scene_seed'], workers=4)
    keep = [baseline] + ([winner] if winner != baseline else []) + [protocol['reference_method']]
    lookup = {m['name']: m for m in cfg['methods']}
    confirm['methods'] = [copy.deepcopy(lookup[m]) for m in keep]
    confirm['priors'] = [p for p in confirm['priors'] if p['name'] in priors]
    confirm['figures'] = {'map_scene_ids': []}
    assert confirm['scene_seed'] != cfg['scene_seed']
    assert confirm['priors'] == cfg['priors']
    text = '# beta selected using development data only; do not retune on confirmation.\n'
    text += yaml.safe_dump(confirm, allow_unicode=True, sort_keys=False)
    selection = dict(selected_method=winner, selected_beta=summaries[winner]['beta'],
                     primary_budget=step, candidates=summaries,
                     frozen_at_utc=datetime.now(timezone.utc).isoformat(),
                     dev_config_sha256=sha(cfg_path),
                     dev_curve_sha256=sha(root / 'results/d_ucb_beta_dev/curve.csv'),
                     protocol_sha256=sha(root / 'configs/d_ucb_beta_protocol.json'),
                     confirmation_config_sha256=hashlib.sha256(text.encode()).hexdigest(),
                     baseline_trajectories_match=True, development_datasets_match=True)
    (root / 'configs/d_ucb_beta_selection.json').write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + '\n')
    (root / 'configs/d_ucb_beta_confirm.yaml').write_text(text)
    print(json.dumps({'selected_beta': selection['selected_beta'],
                      'scores': {m:d['score'] for m,d in summaries.items()},
                      'controls_verified': True}, ensure_ascii=False, indent=2))


def report(root, out):
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((root / 'configs/d_ucb_beta_protocol.json').read_text())
    lock = json.loads((root / 'configs/d_ucb_beta_selection.json').read_text())
    assert sha(root / 'configs/d_ucb_beta_dev.yaml') == lock['dev_config_sha256']
    assert sha(root / 'results/d_ucb_beta_dev/curve.csv') == lock['dev_curve_sha256']
    assert sha(root / 'configs/d_ucb_beta_protocol.json') == lock['protocol_sha256']
    assert sha(root / 'configs/d_ucb_beta_confirm.yaml') == lock['confirmation_config_sha256']
    configs = {s: yaml.safe_load((root / f'configs/d_ucb_beta_{s}.yaml').read_text())
               for s in ('dev','confirm')}
    data = {s: read_curve(root, cfg) for s,cfg in configs.items()}
    chosen, baseline = lock['selected_method'], protocol['baseline_method']
    all_summary = {'selection': lock, 'stages': {}}
    lines = ['GP-UCB beta 비교 실험 결과', '정리: 2026-11-21', '',
             '질문: GP-UCB의 탐색 가중치 beta만 바꾸면 적은 접촉에서 이상 영역을 더 잘 찾는가?',
             '후보 beta: 0.5, 1(기존값), 2. Straddle은 고정된 참고 방법이다.',
             '개발: 기존 baseline 장면 100개, scene_seed=20261113, 시드 0~4.',
             '확인: mismatch 분포의 별도 장면 100개, scene_seed=20261121, 시드 0~4.',
             '두 단계 모두 동일한 모델·사전 두 조건·접촉 예산 5/10/20/40, 서로게이트 사용.',
             '선택: 접촉 10회의 두 사전 조건 평균 Dice 최대. 각 조건의 정상 장면 오탐이 기본값보다 증가하면 제외.',
             '선택 결과와 개발 결과 해시를 확인 실험 전에 동결. 확인 결과로 다시 선택하지 않음.',
             f"선택된 beta: {lock['selected_beta']}", '',
             '평균 ± 시드 간 표준편차. 반복 시드는 같은 장면을 공유하므로 독립 환자 500명으로 해석하지 않는다.',
             'Dice는 이상 장면, 정상 장면 오탐은 정상 장면, 지도 RMSE는 모든 장면에서 계산한다.',
             '오경보율/정상 장면 오탐/탐지율은 아래 표에서 비율(0~1). 지도 RMSE 단위는 log10(E/Pa).', '']
    for stage in ('dev','confirm'):
        cfg, d = configs[stage], data[stage]
        label = '개발용' if stage == 'dev' else '별도 장면 확인용'
        lines += [f'[{label}: 접촉 10회]',
                  '방법 | 사전 | Dice | 탐지율 | 정상 장면 오탐 | 꼭짓점 오경보율 | 지도 RMSE']
        stage_summary = {}
        for m in cfg['methods']:
            for p in cfg['priors']:
                name, prior = m['name'], p['name']
                st = stats(d, name, prior, 10, cfg['seeds'])
                fmt = lambda k: f"{st[k]['mean']:.4f} ± {st[k]['sd_over_seeds']:.4f}"
                lines.append(f"{name} | {prior} | " + ' | '.join(fmt(k) for k in METRICS))
                stage_summary[f'{name}/{prior}'] = {str(b):stats(d,name,prior,b,cfg['seeds']) for b in cfg['budgets']}
        lines += ['', '전체 보고 예산의 값은 summary.json과 각 실험의 table.md에 저장한다.']
        if chosen != baseline:
            lines += ['선택값 - 기존 beta=1: 같은 장면·시드의 대응 차이',
                      '사전 | 접촉 | Dice 변화 | 탐지율 변화 | 정상 장면 오탐 변화 | 지도 RMSE 변화']
        for p in cfg['priors'] if chosen != baseline else []:
            prior = p['name']
            for b in cfg['budgets']:
                ds = []
                for metric in ('dice_abn','detect_rate','clean_fp','felt_rmse'):
                    delta = vals(d,chosen,prior,b,metric,cfg['seeds']) - vals(d,baseline,prior,b,metric,cfg['seeds'])
                    ds.append(f'{delta.mean():+.4f} ± {delta.std():.4f}')
                lines.append(f"{prior} | {b} | " + ' | '.join(ds))
        lines.append('')
        all_summary['stages'][stage] = stage_summary
    if chosen == baseline:
        lines += ['실험 결론',
                  '- 사전 지정한 저접촉 Dice 기준에서 기존 beta=1이 유지되었다. beta=0.5/2로 개선되었다는 근거는 얻지 못했다.',
                  '- 따라서 선택값-기존값 차이는 0이다. 별도 장면에서는 유지한 beta=1과 고정 참고 정책 Straddle을 확인했다.',
                  '- beta=0.5/2는 확인용에서 추가로 순위를 매기지 않았다. 이 실험으로 두 후보의 확인용 성능을 주장하지 않는다.', '']
    lines += ['해석과 한계',
              '- Dice/탐지율은 양의 변화, 지도 RMSE/오탐은 음의 변화가 개선이다.',
              '- 개발용에서 고른 값이 별도 장면에서도 유지되는지 두 사전 조건을 나누어 해석한다.',
              '- 개발용과 확인용은 장면 분포도 다르다. 두 단계의 절대값 차이는 개선량이 아니며, 같은 단계 내 방법을 비교한다.',
              '- 일부 예산이나 지표가 나빠지면 함께 보고한다. 유의성이나 모든 조직에서의 우월성을 주장하지 않는다.',
              '- 장기 강성 표·분류기 혼동 행렬·서로게이트 계수는 임시값이다. FEM 및 실제 조직 검증이 아니다.',
              '- 기존 baseline, 정책 구현, 공용 규약과 mapper는 변경하지 않았다. 새 모델 학습/PPO는 수행하지 않았다.', '',
              '재현 명령(저장소 루트, Python 3.11 가상환경)',
              'python scripts/make_figures.py --config configs/d_ucb_beta_dev.yaml --rerun',
              'python -m explore.analyze_ucb_beta select --repo .',
              'python scripts/make_figures.py --config configs/d_ucb_beta_confirm.yaml --rerun',
              'python -m explore.analyze_ucb_beta report --repo . --out results/d_ucb_beta_summary',
              '(분석 도구는 explore/analyze_ucb_beta.py에 포함.)']
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n')
    (out / 'summary.json').write_text(json.dumps(all_summary,ensure_ascii=False,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
    for row,stage in enumerate(('dev','confirm')):
        cfg, d = configs[stage], data[stage]
        for col,prior in enumerate(('prior','no_prior')):
            ax = axes[row,col]
            steps = np.arange(max(cfg['budgets']) + 1)
            for m in cfg['methods']:
                name = m['name']
                a = np.array([vals(d,name,prior,int(t),'dice_abn',cfg['seeds']) for t in steps])
                mean, sd = a.mean(axis=1), a.std(axis=1)
                ax.plot(steps,mean,label=LABELS[name],color=COLORS[name],lw=2)
                ax.fill_between(steps,mean-sd,mean+sd,color=COLORS[name],alpha=.12)
            ax.axvline(10,color='#777777',ls=':',lw=1)
            ax.set_title(('Development' if row==0 else 'Separate-scene confirmation') +
                         (' / organ prior' if prior=='prior' else ' / no organ prior'),fontsize=10)
            ax.grid(alpha=.22)
            ax.set_xlim(0,40)
            ax.set_ylim(0,.8)
            ax.legend(fontsize=8,loc='lower right')
            if row==1: ax.set_xlabel('Number of contacts')
            if col==0: ax.set_ylabel('Dice vs projected abnormal region')
    fig.suptitle(f"GP-UCB beta study | selected beta={lock['selected_beta']} on development data only",fontsize=13)
    fig.text(.5,.015,'100 scenes per split x 5 seeds | surrogate tissue | bands: SD over seeds | vertical line: selection budget',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.045,1,.95))
    fig.savefig(out / 'comparison.png',dpi=160)
    plt.close(fig)
    print(out / 'summary.txt')
    for stage in ('dev','confirm'):
        cfg = configs[stage]
        for p in ('prior','no_prior'):
            a = stats(data[stage],chosen,p,10,cfg['seeds'])
            b = stats(data[stage],baseline,p,10,cfg['seeds'])
            print(stage,p,'beta',lock['selected_beta'],'Dice',b['dice_abn']['mean'],'->',a['dice_abn']['mean'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['select','report'])
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--out',type=Path)
    args = ap.parse_args()
    root = args.repo.resolve()
    if args.stage == 'select': select(root)
    else: report(root,(args.out or root/'results/d_ucb_beta_summary').resolve())
