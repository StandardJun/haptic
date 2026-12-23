"""Four separate outcomes for late recovery with an audited six-contact prefix.

Seeds are repeated measurements. Paired bootstrap resamples scenes only after
averaging seeds. Truth is used by this offline analyzer, never by the router.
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

from explore.early_boundary_study import metric_records, verify_curve_coverage
from explore.state_selector_study import (
    CORE, DIRECTIONS, KEYS, LABELS, REPORT, paired_scene_interval,
    read_arrays, seed_curves, write_csv,
)

ROUTERS = ('early_router', 'late_router')
MODES = ('coverage', 'uncertainty', 'boundary', 'recovery')
PREFIX_CONTACTS = 6
NAMES = {'scheduled_latest': 'Previous scheduled policy',
         'early_router': 'Earlier boundary selector',
         'late_router': 'Late recovery selector'}
COLORS = {'scheduled_latest': '#1f77b4', 'early_router': '#777777',
          'late_router': '#d62728'}
METRIC_NAMES = {'dice': 'Dice', 'false_alarm_rate': '정상 위치 오경보율',
                'logE_rmse': '실제 강성 RMSE',
                'clean_scene_false_positive': '정상 장면 오탐률'}


def paired_comparisons(arrays, abnormal, priors, contacts=REPORT, draws=5000):
    rng = np.random.default_rng(2026112805)
    rows = []
    for prior, reference, step, metric in product(priors, ('early_router', 'scheduled_latest'), contacts, CORE):
        if ('late_router', prior) not in arrays or (reference, prior) not in arrays:
            continue
        if step >= arrays['late_router', prior].shape[2]:
            continue
        ci = paired_scene_interval(arrays['late_router', prior], arrays[reference, prior],
                                   metric, abnormal, step, rng, draws=draws)
        signed = ci['delta'] * DIRECTIONS[metric]
        rows.append(dict(method='late_router', reference=reference, prior=prior,
            contact=step, metric=metric, **ci,
            observed_direction='better' if signed > 1e-12 else ('worse' if signed < -1e-12 else 'tie'),
            interval_contains_zero=bool(ci['ci_low'] <= 0 <= ci['ci_high'])))
    return rows


def audit_prefix_metrics(out, cfg, scene_ids, through=PREFIX_CONTACTS):
    """Compare every numeric raw field, including auxiliary metrics and NaNs."""
    end = min(through, max(cfg['budgets']))
    expected = set(product((p['name'] for p in cfg['priors']), cfg['seeds'], scene_ids, range(end + 1)))
    collected = {method: {} for method in ROUTERS}
    fields = None
    with (Path(out) / 'metrics.csv').open() as f:
        reader = csv.DictReader(f)
        numeric = [k for k in reader.fieldnames if k not in ('method', 'prior', 'seed', 'scene_id', 'organ', 'step')]
        for row in reader:
            method = row['method']
            if method not in collected or int(row['step']) > end:
                continue
            key = row['prior'], int(row['seed']), int(row['scene_id']), int(row['step'])
            if key not in expected or key in collected[method]:
                raise ValueError('Unexpected or duplicate raw prefix row')
            collected[method][key] = row
        fields = numeric
    if any(set(rows) != expected for rows in collected.values()):
        raise ValueError('Incomplete paired raw prefix')
    for key in expected:
        a, b = (collected[m][key] for m in ROUTERS)
        if a['organ'] != b['organ']:
            raise ValueError('Prefix scene metadata differs')
        for field in fields:
            av, bv = float(a[field]), float(b[field])
            if not np.isclose(av, bv, rtol=0, atol=1e-12, equal_nan=True):
                raise ValueError(f'Prefix metric differs: {field} at {key}')
    return dict(preserved_through_contact=end, n_paired_scene_steps=len(expected),
                numeric_fields=fields, tolerance=1e-12)


def longest_boundary_run(rows, lo, hi):
    longest = current = 0
    for row in rows:
        if lo <= int(row['step']) <= hi:
            current = current + 1 if row['mode'] == 'boundary' else 0
            longest = max(longest, current)
    return longest


def audit_trace(out, cfg, scene_ids, abnormal, n_vertices=None):
    """Check one actual contact per decision, prefix equality, and late dwell."""
    out = Path(out)
    horizon = max(cfg['budgets'])
    configured = {m['name'] for m in cfg['methods']}
    if not set(ROUTERS) <= configured:
        raise ValueError('Both early_router and late_router are required')
    priors = [p['name'] for p in cfg['priors']]
    expected = set(product(ROUTERS, priors, cfg['seeds'], scene_ids))
    groups = {}
    with (out / 'decisions.csv').open() as f:
        for row in csv.DictReader(f):
            key = row['method'], row['prior'], int(row['seed']), int(row['scene_id'])
            if key not in expected:
                raise ValueError('Unexpected trace method, prior, seed, or scene')
            mode = row['mode']
            if mode not in MODES:
                raise ValueError('Unknown expert mode')
            recovery_vertex = row.get('recovery_vertex', '')
            if int(row['step']) <= PREFIX_CONTACTS and recovery_vertex != '':
                raise ValueError('Prefix recovery proposal must be absent')
            if mode == 'recovery' and recovery_vertex == '':
                raise ValueError('Recovery mode requires a recovery proposal')
            selected = int(row['selected_vertex'])
            if selected != int(row[mode + '_vertex']):
                raise ValueError('Selected contact differs from expert proposal')
            if n_vertices is not None:
                for field in ('selected_vertex', 'coverage_vertex', 'uncertainty_vertex', 'boundary_vertex', 'recovery_vertex'):
                    value = row.get(field, '')
                    if field == 'recovery_vertex' and value == '':
                        continue
                    if not 0 <= int(value) < n_vertices:
                        raise ValueError('Out-of-range expert vertex')
            groups.setdefault(key, []).append(row)
    if set(groups) != expected or sum(map(len, groups.values())) != len(expected) * horizon:
        raise ValueError('Incomplete or duplicated contact trace')
    truth = dict(zip(scene_ids, map(bool, abnormal)))
    episodes = []
    for (method, prior, seed, sid), rows in groups.items():
        rows.sort(key=lambda r: int(r['step']))
        if [int(r['step']) for r in rows] != list(range(1, horizon + 1)):
            raise ValueError('Incomplete or duplicate contact steps')
        if len({int(r['selected_vertex']) for r in rows}) != horizon:
            raise ValueError('Repeated contact within an episode')
        reasons = Counter(r['reason'] for r in rows if int(r['step']) > PREFIX_CONTACTS)
        episodes.append(dict(method=method, prior=prior, seed=seed, scene_id=sid,
            population='abnormal' if truth[sid] else 'clean',
            switches=sum(a['mode'] != b['mode'] for a, b in zip(rows, rows[1:])),
            longest_boundary_run_after6=longest_boundary_run(rows, 7, horizon),
            longest_boundary_run_after20=longest_boundary_run(rows, 21, horizon),
            late_recovery_contacts=sum(n for reason, n in reasons.items() if reason.startswith('late_')),
            original_stagnation_escapes=reasons['stagnation_escape']))
    prefix_pairs = 0
    for prior, seed, sid in product(priors, cfg['seeds'], scene_ids):
        a, b = (groups[m, prior, seed, sid] for m in ROUTERS)
        for ar, br in zip(a[:PREFIX_CONTACTS], b[:PREFIX_CONTACTS]):
            if ar['mode'] != br['mode']:
                raise ValueError('Prefix expert selection differs')
            for field in ('selected_vertex', 'coverage_vertex', 'uncertainty_vertex', 'boundary_vertex'):
                if int(ar[field]) != int(br[field]):
                    raise ValueError(f'Prefix contact/proposal differs: {field}')
            if ar.get('recovery_vertex', '') != br.get('recovery_vertex', ''):
                raise ValueError('Prefix recovery proposal differs')
            prefix_pairs += 1
    usage, dwell = [], []
    for method, prior, pop in product(ROUTERS, priors, ('abnormal', 'clean')):
        selected = [e for e in episodes if (e['method'], e['prior'], e['population']) == (method, prior, pop)]
        if not selected:
            continue
        dwell.append(dict(method=method, prior=prior, population=pop, n_episodes=len(selected),
            median_longest_boundary_run_after6=float(np.median([e['longest_boundary_run_after6'] for e in selected])),
            mean_longest_boundary_run_after6=float(np.mean([e['longest_boundary_run_after6'] for e in selected])),
            median_longest_boundary_run_after20=float(np.median([e['longest_boundary_run_after20'] for e in selected])),
            late_recovery_contacts=sum(e['late_recovery_contacts'] for e in selected),
            original_stagnation_escapes=sum(e['original_stagnation_escapes'] for e in selected)))
        for lo, hi in ((1, 6), (7, 20), (21, 40)):
            if lo > horizon:
                continue
            hi = min(hi, horizon)
            counts = Counter(r['mode'] for key, rows in groups.items()
                if key[0] == method and key[1] == prior and truth[key[3]] == (pop == 'abnormal')
                for r in rows if lo <= int(r['step']) <= hi)
            usage.append(dict(method=method, prior=prior, population=pop,
                from_contact=lo, to_contact=hi, total=sum(counts.values()),
                **{mode: counts[mode] for mode in MODES}))
    per_method = {}
    for method in ROUTERS:
        rows = [r for key, rs in groups.items() if key[0] == method for r in rs]
        ep = [e for e in episodes if e['method'] == method]
        per_method[method] = dict(n_decisions=len(rows), n_episodes=len(ep),
            mean_switches_per_episode=float(np.mean([e['switches'] for e in ep])),
            mode_counts=dict(Counter(r['mode'] for r in rows)),
            reason_counts=dict(Counter(r['reason'] for r in rows)))
    write_csv(out / 'routing_usage.csv', usage)
    write_csv(out / 'boundary_dwell.csv', dwell)
    write_csv(out / 'recovery_episodes.csv', episodes)
    return dict(n_decisions=len(expected) * horizon, per_method=per_method,
                prefix_trace_pairs_verified=prefix_pairs, dwell=dwell,
                usage=usage, episodes=episodes)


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
                t = np.arange(len(mean))
                ax.plot(t, mean, color=color, label=NAMES.get(method, method), lw=2.4 if method == 'late_router' else 1.7)
                ax.fill_between(t, np.maximum(0, mean - sd), mean + sd, color=color, alpha=.1)
            ax.set_title(LABELS[metric], fontsize=11)
            ax.set_ylabel('log10(E/Pa)' if metric == 'logE_rmse' else 'Fraction')
            ax.set_xlim(0, horizon); ax.set_ylim(bottom=0)
            if metric == 'clean_scene_false_positive':
                ax.set_ylim(0, 1)
            ax.axvline(PREFIX_CONTACTS, color='#555555', ls=':', lw=.8)
            ax.grid(alpha=.25)
            if row == 0:
                ax.text(.02, .97, 'Prior available' if prior == 'prior' else 'No prior', transform=ax.transAxes, va='top', fontweight='bold')
            if row == 3:
                ax.set_xlabel('Number of actual contacts')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=min(3, len(methods)), fontsize=10)
    fig.suptitle(f'Late recovery | {len(abnormal)} surrogate scenes x {len(cfg["seeds"])} seeds\nFour separate metrics; shading = SD of seed means; first six contacts verified equal', fontsize=14)
    fig.tight_layout(rect=(0, .035, 1, .945)); fig.savefig(out / 'four_metrics.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, len(priors), figsize=(6.5 * len(priors), 4), squeeze=False, sharey=True)
    for ax, prior in zip(axes[0], priors):
        labels, values = [], {mode: [] for mode in MODES}
        for lo, hi in ((1, 6), (7, 20), (21, 40)):
            if lo > horizon:
                continue
            for method in ROUTERS:
                row = next(r for r in trace['usage'] if r['method'] == method and r['prior'] == prior and r['population'] == 'abnormal' and r['from_contact'] == lo)
                labels.append(f'{lo}-{min(hi,horizon)}\n' + ('early' if method == 'early_router' else 'recovery'))
                for mode in MODES:
                    values[mode].append(row[mode] / row['total'])
        bottom = np.zeros(len(labels))
        for mode, color in [('coverage', '#8c8c8c'), ('uncertainty', '#2ca02c'), ('boundary', '#9467bd'), ('recovery', '#e69f00')]:
            ax.bar(np.arange(len(labels)), values[mode], bottom=bottom, label=mode, color=color)
            bottom += np.array(values[mode])
        ax.set_xticks(np.arange(len(labels)), labels, fontsize=9)
        ax.set_title(prior); ax.set_ylim(0, 1); ax.set_xlabel('Contact range / router')
    axes[0, 0].set_ylabel('Fraction of actual contacts (abnormal scenes)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=10)
    fig.suptitle('Observed late recovery choices (truth used only for offline grouping)')
    fig.tight_layout(rect=(0, .075, 1, .93)); fig.savefig(out / 'recovery_usage.png', dpi=160); plt.close(fig)


def write_report(out, cfg, summary):
    records, comparisons = summary['records'], summary['paired_comparisons']
    lookup = {(r['method'], r['prior'], r['contact'], r['metric']): r for r in records}
    methods = [m['name'] for m in cfg['methods']]
    contacts = [b for b in REPORT if b <= summary['horizon']]
    prefix = summary['prefix_audit']
    lines = ['# 초반 보존·후반 탐색 회복 비교', '',
        f'동일한 합성 장면 {summary["n_scenes"]}개(이상 {summary["n_abnormal"]}, 정상 {summary["n_clean"]}) × 시드 {summary["n_seeds"]}개 × 사전 조건 {len(cfg["priors"])}개. 서로게이트 결과이며 FEM/실제 조직 검증이 아니다.', '',
        '`late_router`: 후반 회복 후보. `early_router`: 직전의 조기 경계 확인 정책. `scheduled_latest`: 이전 횟수별 예정 전환 정책.', '',
        '평균 ± 시드 평균의 표준편차다. Dice는 이상 장면만, 정상 장면 오탐률은 정상 장면만 평균낸다. 정상 위치 오경보율은 각 장면의 정상 꼭짓점 중 잘못 이상으로 표시한 비율을 모든 장면에서 평균낸다. 실제 강성 RMSE는 `gt_logE`와의 오차(log10(E/Pa))로 보조 `felt_rmse`와 대상이 다르다.', '',
        f'H={summary["horizon"]} 에피소드의 중간 시점이며 별도로 최적화한 H5 실행이 아니다. 네 지표를 가중합하거나 Dice만으로 승자를 고르지 않는다.', '',
        f'## 초반 보존 검사', '', f'직전 정책과 새 후보의 접촉 0~{prefix["preserved_through_contact"]}의 장면별 모든 수치 필드(핵심 및 보조 지표, NaN 위치 포함)를 절대 오차 1e-12로 비교했다. 짝지은 장면·시점 {prefix["n_paired_scene_steps"]:,}개에서 일치했다. 첫 {prefix["preserved_through_contact"]}접촉의 실제 위치와 전문가 선택·후보 위치도 일치했다.', '']
    for prior in [p['name'] for p in cfg['priors']]:
        lines += [f'## 사전 조건: {prior}', '', '| 접촉 | 방식 | Dice ↑ | 정상 위치 오경보율 ↓ | 실제 강성 RMSE ↓ | 정상 장면 오탐률 ↓ |', '|---:|---|---:|---:|---:|---:|']
        for step, method in product(contacts, methods):
            vals = [lookup[method, prior, step, metric] for metric in CORE]
            lines.append(f'| {step} | {method} | ' + ' | '.join(f'{r["mean"]:.5f} ± {r["seed_sd"]:.5f}' for r in vals) + ' |')
        lines += ['', '### 후반 회복 − 각 기존 방식', '', '| 접촉 | 비교 기준 | 지표 | 차이 | 장면 bootstrap 95% 구간 | 관측 평균 방향 |', '|---:|---|---|---:|---|---|']
        for r in comparisons:
            if r['prior'] == prior:
                direction = {'better': '개선 방향', 'worse': '악화 방향', 'tie': '동일'}[r['observed_direction']]
                lines.append(f'| {r["contact"]} | {r["reference"]} | {METRIC_NAMES[r["metric"]]} | {r["delta"]:+.5f} | [{r["ci_low"]:+.5f}, {r["ci_high"]:+.5f}] | {direction} |')
        lines += ['', 'Dice는 양수 차이가 유리하고 다른 지표는 음수가 유리하다. 관측 평균 방향은 유의성을 뜻하지 않는다. 시드를 먼저 평균하고 같은 장면을 짝지어 5,000회 복원추출했다. 개별 구간이며 다중 비교 보정은 하지 않았다.', '']
    lines += ['## 후반 체류와 접촉 검사', '', '| 방식 | 사전 | 오프라인 장면 구분 | 에피소드 수 | 7회 이후 최장 경계 연속 횟수 중앙값 | 후반 회복 접촉 수 | 기존 정체 탈출 수 |', '|---|---|---|---:|---:|---:|---:|']
    for r in summary['trace_audit']['dwell']:
        lines.append(f'| {r["method"]} | {r["prior"]} | {r["population"]} | {r["n_episodes"]} | {r["median_longest_boundary_run_after6"]:.1f} | {r["late_recovery_contacts"]} | {r["original_stagnation_escapes"]} |')
    lines += ['', '연속 횟수는 접촉 7회 이후의 구간 안에서 센 최장 경계 모드 연속 길이다. 회복 접촉은 기록된 late_ 이유의 선택 수다. 선택적 recovery 모드는 별도 회복 전문가의 제안이며 recovery_vertex와 실제 선택 위치를 검사한다. 첫 6회에는 이 제안이 없어야 한다. 구체적인 이유별 수는 summary.json에 있다. 장면 구분은 사후 분석용이며 정책 입력이 아니다.', '']
    for method, audit in summary['trace_audit']['per_method'].items():
        lines.append(f'- {method}: {audit["n_decisions"]:,}접촉·{audit["n_episodes"]:,}에피소드. 선택된 전문가 후보와 실제 위치가 일치했고 중복 접촉이 없었다. 에피소드당 방법 전환 평균 {audit["mean_switches_per_episode"]:.3f}회.')
    lines += ['', '## 해석과 재현', '',
        '초반 지표의 정확한 보존과 후반 지표의 개선은 별도로 확인한다. 회복 모드가 늘어도 모든 평가 지표가 좋아진다는 보장은 없으며 악화된 값도 그대로 남긴다. 정상 장면 오탐이 0이라도 표본 밖의 무오탐을 보장하지 않는다.', '',
        '개발용 후보 검토와 독립 확인 결과는 구분한다. 설정/후보 선택 근거는 config.yaml과 protocol.json을 확인한다. 정답과 실제 Dice/RMSE는 선택기에 들어가지 않으며 한 결정에 한 위치만 실제 측정한다.', '',
        '원자료 metrics.csv의 모든 집계는 기존 curve.csv와 대조했다. all_metrics.csv에 핵심 네 지표와 보조 felt RMSE/탐지율, paired_comparison.csv에 두 기준과의 개별 차이가 있다. decisions.csv는 접촉 전 특징/후보/위치, routing_usage.csv는 1–6·7–20·21–40회 모드 비중, boundary_dwell.csv와 recovery_episodes.csv는 체류 요약/장면별 기록이다.', '',
        '```bash', f'python -m explore.late_recovery_study --out {out}', '```', '']
    (out / 'REPORT.md').write_text('\n'.join(lines))


def analyze(out):
    out = Path(out)
    cfg = yaml.safe_load((out / 'config.yaml').read_text())
    verify_curve_coverage(out, cfg)
    arrays, abnormal, scene_ids, count = read_arrays(out, cfg)
    if not abnormal.any() or abnormal.all():
        raise ValueError('Four-metric comparison needs both abnormal and clean scenes')
    prefix = audit_prefix_metrics(out, cfg, scene_ids)
    records = metric_records(arrays, abnormal)
    comparisons = paired_comparisons(arrays, abnormal, [p['name'] for p in cfg['priors']])
    if not comparisons:
        raise ValueError('Final comparison needs late_router and reference methods')
    with np.load(out / 'dataset.npz') as ds:
        trace = audit_trace(out, cfg, scene_ids, abnormal, n_vertices=len(ds['vertices']))
    make_plots(out, cfg, arrays, abnormal, trace)
    summary = dict(scene_seed=cfg['scene_seed'], n_scenes=len(scene_ids), n_abnormal=int(abnormal.sum()),
        n_clean=int((~abnormal).sum()), n_seeds=len(cfg['seeds']), horizon=max(cfg['budgets']),
        backend='surrogate, not FEM', raw_metric_rows=count,
        analysis='Four separate metrics; no composite ranking or automatic winner selection',
        prefix_audit=prefix, records=records, paired_comparisons=comparisons,
        trace_audit={k: v for k, v in trace.items() if k not in ('usage', 'episodes')})
    write_csv(out / 'all_metrics.csv', records); write_csv(out / 'paired_comparison.csv', comparisons)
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
