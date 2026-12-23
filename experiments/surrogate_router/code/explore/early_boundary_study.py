"""Compare earlier boundary entry using four independent original outcomes.

Only evaluation uses ground truth. Repeated seeds are averaged within each
scene before paired scene bootstrap; no composite score or winner is selected.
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

from explore.state_selector_study import (
    CORE, DIRECTIONS, KEYS, LABELS, REPORT, paired_scene_interval,
    population, read_arrays, seed_curves, write_csv,
)

ROUTERS = ('state_router', 'early_router')
MODES = ('coverage', 'uncertainty', 'boundary')
NAMES = {'scheduled_latest': 'Previous scheduled policy',
         'state_router': 'Previous state selector',
         'early_router': 'Earlier boundary selector'}
COLORS = {'scheduled_latest': '#1f77b4', 'state_router': '#777777',
          'early_router': '#d62728'}
METRIC_NAMES = {'dice': 'Dice', 'false_alarm_rate': '정상 위치 오경보율',
                'logE_rmse': '실제 강성 RMSE',
                'clean_scene_false_positive': '정상 장면 오탐률'}


def verify_curve_coverage(out, cfg):
    """The inherited numeric check also needs a complete, unique curve table."""
    expected = set(product((m['name'] for m in cfg['methods']),
                           (p['name'] for p in cfg['priors']), cfg['seeds'],
                           range(max(cfg['budgets']) + 1)))
    seen = set()
    with (Path(out) / 'curve.csv').open() as f:
        for row in csv.DictReader(f):
            key = row['method'], row['prior'], int(row['seed']), int(row['step'])
            if key not in expected or key in seen:
                raise ValueError('Unexpected or duplicate aggregate row')
            seen.add(key)
    if seen != expected:
        raise ValueError('Incomplete aggregate curve')


def audit_trace(out, cfg, scene_ids, abnormal, n_vertices=None):
    """Validate real contacts, then report entry timing with explicit censoring.

    first_boundary_contact_or_censor is H+1 if never entered. Its median is a
    descriptive censored summary, not an estimate of unobserved event time.
    Population splits use truth only here, after all actions have completed.
    """
    out = Path(out)
    horizon = max(cfg['budgets'])
    methods = [m for m in ROUTERS if m in {x['name'] for x in cfg['methods']}]
    if not methods:
        raise ValueError('No router methods configured for trace audit')
    priors = [p['name'] for p in cfg['priors']]
    expected_keys = set(product(methods, priors, cfg['seeds'], scene_ids))
    expected_count = len(expected_keys) * horizon
    groups = {}
    with (out / 'decisions.csv').open() as f:
        for row in csv.DictReader(f):
            key = row['method'], row['prior'], int(row['seed']), int(row['scene_id'])
            if key not in expected_keys:
                raise ValueError('Unexpected trace method, seed, prior, or scene')
            mode = row['mode']
            if mode not in MODES:
                raise ValueError('Unknown expert mode')
            selected = int(row['selected_vertex'])
            if selected != int(row[mode + '_vertex']):
                raise ValueError('Selected contact differs from expert proposal')
            if n_vertices is not None:
                for field in ('selected_vertex', 'coverage_vertex', 'uncertainty_vertex', 'boundary_vertex'):
                    if not 0 <= int(row[field]) < n_vertices:
                        raise ValueError('Out-of-range proposed vertex')
            groups.setdefault(key, []).append(row)
    if set(groups) != expected_keys or sum(map(len, groups.values())) != expected_count:
        raise ValueError('Incomplete or duplicated contact trace')
    scene_abnormal = dict(zip(scene_ids, map(bool, abnormal)))
    episodes = []
    for (method, prior, seed, scene_id), rows in groups.items():
        rows.sort(key=lambda r: int(r['step']))
        if [int(r['step']) for r in rows] != list(range(1, horizon + 1)):
            raise ValueError('Incomplete or duplicate contact steps')
        chosen = [int(r['selected_vertex']) for r in rows]
        if len(set(chosen)) != horizon:
            raise ValueError('Repeated contact within an episode')
        boundary = [int(r['step']) for r in rows if r['mode'] == 'boundary']
        episodes.append(dict(method=method, prior=prior, seed=seed, scene_id=scene_id,
            population='abnormal' if scene_abnormal[scene_id] else 'clean',
            first_boundary_contact_or_censor=boundary[0] if boundary else horizon + 1,
            boundary_observed=bool(boundary),
            switches=sum(a['mode'] != b['mode'] for a, b in zip(rows, rows[1:]))))
    timing, usage = [], []
    for method, prior, pop in product(methods, priors, ('abnormal', 'clean')):
        selected = [e for e in episodes if (e['method'], e['prior'], e['population']) == (method, prior, pop)]
        if not selected:
            continue
        times = np.array([e['first_boundary_contact_or_censor'] for e in selected])
        timing.append(dict(method=method, prior=prior, population=pop, n_episodes=len(selected),
            boundary_by5_fraction=float(np.mean(times <= min(5, horizon))),
            median_first_boundary_contact_or_censor=float(np.median(times)),
            never_boundary_count=int(np.count_nonzero(times == horizon + 1)), censor_contact=horizon + 1))
        for lo, hi in ((1, 5), (6, 10), (11, 20), (21, 40)):
            if lo > horizon:
                continue
            hi = min(hi, horizon)
            counts = Counter(r['mode'] for key, rows in groups.items()
                if key[0] == method and key[1] == prior and scene_abnormal[key[3]] == (pop == 'abnormal')
                for r in rows if lo <= int(r['step']) <= hi)
            usage.append(dict(method=method, prior=prior, population=pop,
                from_contact=lo, to_contact=hi, total=sum(counts.values()),
                **{mode: counts[mode] for mode in MODES}))
    per_method = {}
    for method in methods:
        rows = [r for key, rs in groups.items() if key[0] == method for r in rs]
        ep = [e for e in episodes if e['method'] == method]
        per_method[method] = dict(n_decisions=len(rows), n_episodes=len(ep),
            mean_switches_per_episode=float(np.mean([e['switches'] for e in ep])),
            episodes_with_switches=sum(e['switches'] > 0 for e in ep),
            mode_counts=dict(Counter(r['mode'] for r in rows)),
            reason_counts=dict(Counter(r['reason'] for r in rows)))
    write_csv(out / 'first_boundary_episodes.csv', episodes)
    write_csv(out / 'first_boundary_timing.csv', timing)
    write_csv(out / 'routing_usage.csv', usage)
    return dict(n_decisions=expected_count, per_method=per_method,
                first_boundary_timing=timing, usage=usage, episodes=episodes)


def metric_records(arrays, abnormal, contacts=REPORT):
    records = []
    for (method, prior), values in arrays.items():
        for metric in KEYS:
            curves = seed_curves(values, metric, abnormal)
            for step in contacts:
                if step >= curves.shape[1]:
                    continue
                means = curves[:, step]
                records.append(dict(method=method, prior=prior, contact=step, metric=metric,
                    mean=float(means.mean()), seed_sd=float(means.std(ddof=1)) if len(means) > 1 else 0.,
                    n_scenes=len(population(metric, abnormal)), n_seeds=len(means), core=metric in CORE))
    return records


def paired_comparisons(arrays, abnormal, priors, contacts=REPORT, draws=5000):
    rng = np.random.default_rng(2026112711)
    rows = []
    for prior, reference, step, metric in product(priors, ('state_router', 'scheduled_latest'), contacts, CORE):
        if ('early_router', prior) not in arrays or (reference, prior) not in arrays:
            continue
        if step >= arrays['early_router', prior].shape[2]:
            continue
        ci = paired_scene_interval(arrays['early_router', prior], arrays[reference, prior],
                                   metric, abnormal, step, rng, draws=draws)
        signed = ci['delta'] * DIRECTIONS[metric]
        rows.append(dict(method='early_router', reference=reference, prior=prior,
            contact=step, metric=metric, **ci,
            observed_direction='better' if signed > 1e-12 else ('worse' if signed < -1e-12 else 'tie'),
            interval_contains_zero=bool(ci['ci_low'] <= 0 <= ci['ci_high'])))
    return rows


def make_plots(out, cfg, arrays, abnormal, trace):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    priors = [p['name'] for p in cfg['priors']]
    methods = [m['name'] for m in cfg['methods']]
    horizon = max(cfg['budgets'])
    fig, axes = plt.subplots(4, len(priors), figsize=(7.5 * len(priors), 14), sharex=True, squeeze=False)
    for col, prior in enumerate(priors):
        for row, metric in enumerate(CORE):
            ax = axes[row, col]
            for index, method in enumerate(methods):
                curves = seed_curves(arrays[method, prior], metric, abnormal)
                mean = curves.mean(axis=0)
                sd = curves.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(mean)
                color = COLORS.get(method, f'C{index}')
                x = np.arange(len(mean))
                ax.plot(x, mean, color=color, label=NAMES.get(method, method), lw=2.4 if method == 'early_router' else 1.7)
                ax.fill_between(x, np.maximum(0, mean - sd), mean + sd, color=color, alpha=.1)
            ax.set_title(LABELS[metric], fontsize=11)
            ax.set_ylabel('log10(E/Pa)' if metric == 'logE_rmse' else 'Fraction')
            ax.set_xlim(0, horizon); ax.set_ylim(bottom=0)
            if metric == 'clean_scene_false_positive':
                ax.set_ylim(0, 1)
            ax.axvline(5, color='#555555', ls=':', lw=.8)
            ax.grid(alpha=.25)
            if row == 0:
                ax.text(.02, .97, 'Prior available' if prior == 'prior' else 'No prior', transform=ax.transAxes, va='top', fontweight='bold')
            if row == 3:
                ax.set_xlabel('Number of actual contacts')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=min(3, len(methods)), fontsize=10)
    fig.suptitle(f'Earlier boundary entry | {len(abnormal)} surrogate scenes x {len(cfg["seeds"])} seeds\nFour separate metrics; shading = SD of seed means; H={horizon} prefixes', fontsize=14)
    fig.tight_layout(rect=(0, .035, 1, .945))
    fig.savefig(out / 'four_metrics.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, len(priors), figsize=(6.5 * len(priors), 4), squeeze=False, sharey=True)
    for ax, prior in zip(axes[0], priors):
        for method in ROUTERS:
            for pop, ls in [('abnormal', '-'), ('clean', '--')]:
                times = [e['first_boundary_contact_or_censor'] for e in trace['episodes']
                         if e['method'] == method and e['prior'] == prior and e['population'] == pop]
                if times:
                    x = np.arange(1, horizon + 1)
                    y = [(np.asarray(times) <= t).mean() for t in x]
                    ax.step(x, y, where='post', color=COLORS[method], ls=ls,
                            label=f'{NAMES[method]} / {pop}')
        ax.set_title(prior); ax.set_xlabel('Number of actual contacts')
        ax.set_xlim(1, horizon); ax.set_ylim(0, 1.02); ax.axvline(5, ls=':', color='#555555', lw=.8); ax.grid(alpha=.25)
    axes[0, 0].set_ylabel('Fraction that have entered boundary mode')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=9)
    fig.suptitle('First boundary-entry timing (truth used only for this offline split)')
    fig.tight_layout(rect=(0, .13, 1, .93));fig.savefig(out / 'boundary_entry.png', dpi=160);plt.close(fig)


def write_report(out, cfg, summary):
    records, comparisons = summary['records'], summary['paired_comparisons']
    lookup = {(r['method'], r['prior'], r['contact'], r['metric']): r for r in records}
    methods = [m['name'] for m in cfg['methods']]
    priors = [p['name'] for p in cfg['priors']]
    contacts = [b for b in REPORT if b <= summary['horizon']]
    lines = ['# 경계 탐색 조기 전환 비교', '',
        f'동일한 합성 장면 {summary["n_scenes"]}개(이상 {summary["n_abnormal"]}, 정상 {summary["n_clean"]}) × 시드 {summary["n_seeds"]}개 × 사전 조건 {len(priors)}개. 서로게이트 결과이며 FEM/실제 조직 검증이 아니다.', '',
        '`early_router`: 조기 경계 전환 선택기. `state_router`: 직전 상태 선택기. `scheduled_latest`: 이전의 횟수별 예정 전환 정책.', '',
        '아래는 평균 ± 시드 평균의 표준편차다. Dice는 이상 장면만, 정상 장면 오탐률은 정상 장면만 평균낸다. 정상 위치 오경보율은 각 장면의 정상 꼭짓점 중 잘못 이상으로 표시한 비율을 모든 장면에서 평균낸다. 실제 강성 RMSE는 `gt_logE`와의 오차이며 단위는 log10(E/Pa)다. 보조 지표인 느껴지는 강성 `felt_rmse`와 다르다.', '',
        f'H={summary["horizon"]}의 중간 시점 성능이다. H=5에 따로 맞춘 에피소드가 아니다. 네 지표를 하나로 합치거나 Dice만으로 전체 승자를 고르지 않는다.', '']
    for prior in priors:
        lines += [f'## 사전 조건: {prior}', '', '| 접촉 | 방식 | Dice ↑ | 정상 위치 오경보율 ↓ | 실제 강성 RMSE ↓ | 정상 장면 오탐률 ↓ |', '|---:|---|---:|---:|---:|---:|']
        for step, method in product(contacts, methods):
            values = [lookup[method, prior, step, metric] for metric in CORE]
            lines.append(f'| {step} | {method} | ' + ' | '.join(f'{r["mean"]:.5f} ± {r["seed_sd"]:.5f}' for r in values) + ' |')
        lines += ['', '### 조기 전환 − 각 기존 방식의 차이', '', '| 접촉 | 비교 기준 | 지표 | 차이 | 장면 bootstrap 95% 구간 | 관측 평균 방향 |', '|---:|---|---|---:|---|---|']
        for r in comparisons:
            if r['prior'] == prior:
                direction = {'better': '개선 방향', 'worse': '악화 방향', 'tie': '동일'}[r['observed_direction']]
                lines.append(f'| {r["contact"]} | {r["reference"]} | {METRIC_NAMES[r["metric"]]} | {r["delta"]:+.5f} | [{r["ci_low"]:+.5f}, {r["ci_high"]:+.5f}] | {direction} |')
        lines += ['', 'Dice는 차이가 양수이면 유리하고, 나머지는 음수이면 유리하다. 관측 평균 방향은 통계적 유의성을 뜻하지 않는다. 구간은 시드 반복을 먼저 평균하고 같은 장면을 짝지어 5,000회 복원추출했다. 각 구간은 개별 비교용이며 다중 비교 보정은 하지 않았다.', '']
    lines += ['## 경계 전환 시점과 접촉 검사', '', '| 방식 | 사전 | 오프라인 장면 구분 | 에피소드 수 | 5회 이내 경계 진입 비율 | 첫 경계 시점 중앙값* | 끝까지 미진입 수 |', '|---|---|---|---:|---:|---:|---:|']
    for r in summary['trace_audit']['first_boundary_timing']:
        lines.append(f'| {r["method"]} | {r["prior"]} | {r["population"]} | {r["n_episodes"]} | {r["boundary_by5_fraction"]:.3f} | {r["median_first_boundary_contact_or_censor"]:.1f} | {r["never_boundary_count"]} |')
    lines += ['', f'*경계 모드에 끝까지 들어가지 않으면 {summary["horizon"] + 1}로 우측 검열해 표시한 기술 통계다. 실제로 그 접촉에서 진입했다는 뜻이 아니다. 장면 구분은 사후 분석에만 쓰며 정책 입력이 아니다.', '']
    for method, audit in summary['trace_audit']['per_method'].items():
        lines.append(f'- {method}: 접촉 {audit["n_decisions"]:,}회, 에피소드 {audit["n_episodes"]:,}개, 평균 방법 전환 {audit["mean_switches_per_episode"]:.3f}회. 각 접촉의 선택된 전문가 후보와 실제 위치가 일치했고 에피소드 안에 중복 접촉이 없었다.')
    lines += ['', '## 해석과 재현', '',
        '조기 경계 진입이 실제로 늘었는지와 네 성능 지표가 좋아졌는지는 별개로 확인해야 한다. 악화된 지표도 그대로 남기며 전체 우월성을 자동으로 선언하지 않는다. 정상 장면 오탐이 0이어도 다른 조직에서의 무오탐을 보장하지 않는다.', '',
        '개발용 결과와 최종 확인용 결과를 구분한다. 실제로 사용한 정책 설정은 config.yaml, 후보 선택과 동결 근거는 protocol.json을 확인한다. 선택기는 정답이나 실제 Dice/RMSE를 볼 수 없고, 세 전문가가 제안해도 한 위치만 실제 측정한다.', '',
        '원자료는 metrics.csv, 팀의 기존 집계는 curve.csv, 접촉 전 선택 근거는 decisions.csv다. 이 분석은 모든 장면별 원자료의 집계가 기존 표와 맞는지 검사한다. all_metrics.csv에는 네 지표와 보조 felt RMSE/탐지율이 있고, paired_comparison.csv에는 각각의 짝지은 차이가 있다.', '',
        '```bash', f'python -m explore.early_boundary_study --out {out}', '```', '']
    (out / 'REPORT.md').write_text('\n'.join(lines))


def analyze(out):
    out = Path(out)
    cfg = yaml.safe_load((out / 'config.yaml').read_text())
    verify_curve_coverage(out, cfg)
    arrays, abnormal, scene_ids, count = read_arrays(out, cfg)
    if not abnormal.any() or abnormal.all():
        raise ValueError('Four-metric comparison needs both abnormal and clean scenes')
    records = metric_records(arrays, abnormal)
    comparisons = paired_comparisons(arrays, abnormal, [p['name'] for p in cfg['priors']])
    if not comparisons:
        raise ValueError('Final comparison needs early_router and reference methods')
    with np.load(out / 'dataset.npz') as ds:
        trace = audit_trace(out, cfg, scene_ids, abnormal, n_vertices=len(ds['vertices']))
    make_plots(out, cfg, arrays, abnormal, trace)
    summary = dict(scene_seed=cfg['scene_seed'], n_scenes=len(scene_ids), n_abnormal=int(abnormal.sum()),
        n_clean=int((~abnormal).sum()), n_seeds=len(cfg['seeds']), horizon=max(cfg['budgets']),
        backend='surrogate, not FEM', raw_metric_rows=count,
        analysis='Four separate metrics; no composite ranking or automatic winner selection',
        records=records, paired_comparisons=comparisons,
        trace_audit={k: v for k, v in trace.items() if k not in ('usage', 'episodes')})
    write_csv(out / 'all_metrics.csv', records)
    write_csv(out / 'paired_comparison.csv', comparisons)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    write_report(out, cfg, summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('records', 'paired_comparisons')}, indent=2, ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True)
    analyze(parser.parse_args().out)


if __name__ == '__main__':
    main()
