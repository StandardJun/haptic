"""Audit prediction-only learning and report four independent outcomes.

Seeds are repeated measurements. Bootstrap resamples paired scenes only after
averaging seeds. The physical policy always receives the original GP map.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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

REFERENCES = ('early_router', 'late_router', 'scheduled_latest')
ROUTERS = ('early_router', 'late_router', 'head_model')
MODES = ('coverage', 'uncertainty', 'boundary', 'recovery')
PREFIX_CONTACTS = 10
DIAGNOSTICS = ('acquisition_kind', 'acquisition_score', 'legacy_boundary_vertex')
INVARIANT_FIELDS = ('logE_rmse', 'felt_rmse', 'sd_coverage')
NAMES = {'early_router': 'Current early selector',
         'late_router': 'Previous recovery candidate',
         'scheduled_latest': 'Previous scheduled policy',
         'head_model': 'Learned anomaly classifier (same contacts)'}
COLORS = {'early_router': '#777777', 'late_router': '#9467bd',
          'scheduled_latest': '#1f77b4', 'head_model': '#d62728'}
METRIC_NAMES = {'dice': 'Dice', 'false_alarm_rate': '정상 위치 오경보율',
                'logE_rmse': '실제 강성 RMSE',
                'clean_scene_false_positive': '정상 장면 오탐률'}


def paired_comparisons(arrays, abnormal, priors, contacts=REPORT, draws=5000):
    rng = np.random.default_rng(2026112819)
    rows = []
    for prior, reference, step, metric in product(priors, REFERENCES, contacts, CORE):
        if ('head_model', prior) not in arrays or (reference, prior) not in arrays:
            continue
        if step >= arrays['head_model', prior].shape[2]:
            continue
        ci = paired_scene_interval(arrays['head_model', prior], arrays[reference, prior],
                                   metric, abnormal, step, rng, draws=draws)
        signed = ci['delta'] * DIRECTIONS[metric]
        rows.append(dict(method='head_model', reference=reference, prior=prior,
            contact=step, metric=metric, **ci,
            observed_direction='better' if signed > 1e-12 else ('worse' if signed < -1e-12 else 'tie'),
            interval_contains_zero=bool(ci['ci_low'] <= 0 <= ci['ci_high'])))
    return rows


def _numeric_equal(a, b):
    # Observation fields may be empty at the prior-only step zero.
    if a == '' or b == '':
        return a == b
    return bool(np.isclose(float(a), float(b), rtol=0, atol=1e-12, equal_nan=True))


def _paired_raw(out, cfg, scene_ids, through):
    expected = set(product((p['name'] for p in cfg['priors']), cfg['seeds'],
                           scene_ids, range(through + 1)))
    collected = {method: {} for method in ('early_router', 'head_model')}
    with (Path(out) / 'metrics.csv').open() as f:
        reader = csv.DictReader(f)
        fields = [k for k in reader.fieldnames if k not in
                  ('method', 'prior', 'seed', 'scene_id', 'organ', 'step')]
        for row in reader:
            method = row['method']
            if method not in collected or int(row['step']) > through:
                continue
            key = row['prior'], int(row['seed']), int(row['scene_id']), int(row['step'])
            if key not in expected or key in collected[method]:
                raise ValueError('Unexpected or duplicate paired raw row')
            collected[method][key] = row
    if any(set(rows) != expected for rows in collected.values()):
        raise ValueError('Incomplete paired raw trajectories')
    return expected, collected, fields


def audit_prefix_metrics(out, cfg, scene_ids, through=PREFIX_CONTACTS):
    """Compare every numeric raw field, including auxiliary metrics and NaNs."""
    end = min(through, max(cfg['budgets']))
    expected, collected, fields = _paired_raw(out, cfg, scene_ids, end)
    for key in expected:
        a, b = (collected[method][key] for method in ('early_router', 'head_model'))
        if a['organ'] != b['organ']:
            raise ValueError('Prefix metadata differs')
        for field in fields:
            if not _numeric_equal(a[field], b[field]):
                raise ValueError(f'Prefix metric differs: {field} at {key}')
    return dict(preserved_through_contact=end, n_paired_scene_steps=len(expected),
                numeric_fields=fields, tolerance=1e-12)


def audit_prediction_invariants(out, cfg, scene_ids, abnormal):
    """A probability-only output cannot change physical errors or add clean FP."""
    horizon = max(cfg['budgets'])
    expected, collected, fields = _paired_raw(out, cfg, scene_ids, horizon)
    if not set(INVARIANT_FIELDS) <= set(fields):
        raise ValueError('Missing RMSE or SD-coverage invariant field')
    invariant_fields = list(INVARIANT_FIELDS) + [field for field in
        ('vertex_id', 'logE_hat', 'obs_sd_logE', 'n_inclusions', 'n_gt_abnormal', 'n_felt_abnormal')
        if field in fields]
    truth = dict(zip(scene_ids, map(bool, abnormal)))
    clean_checks = 0
    for key in expected:
        a, b = (collected[method][key] for method in ('early_router', 'head_model'))
        if a['organ'] != b['organ']:
            raise ValueError('Full-trajectory scene metadata differs')
        for field in invariant_fields:
            if not _numeric_equal(a[field], b[field]):
                raise ValueError(f'Prediction-only invariant differs: {field} at {key}')
        if not truth[key[2]]:
            raw, head = float(a['clean_scene_false_positive']), float(b['clean_scene_false_positive'])
            if raw not in (0., 1.) or head not in (0., 1.):
                raise ValueError('Clean-scene FP must be a finite binary indicator')
            if head > raw:
                raise ValueError(f'Clean-scene FP increased at {key}')
            clean_checks += 1
    return dict(preserved_through_contact=horizon, n_paired_scene_steps=len(expected),
                invariant_fields=invariant_fields, n_clean_scene_steps_checked=clean_checks,
                clean_scene_fp_never_increased=True, tolerance=1e-12)


def verify_auxiliary_aggregates(out, cfg, scene_ids):
    """Cross-check every original per-seed aggregate, beyond read_arrays' six."""
    expected = set(product((m['name'] for m in cfg['methods']),
                           (p['name'] for p in cfg['priors']), cfg['seeds'],
                           scene_ids, range(max(cfg['budgets']) + 1)))
    seen, grouped = set(), defaultdict(list)
    with (Path(out) / 'metrics.csv').open() as f:
        for row in csv.DictReader(f):
            key = row['method'], row['prior'], int(row['seed']), int(row['scene_id']), int(row['step'])
            if key not in expected or key in seen:
                raise ValueError('Unexpected or duplicate raw measurement')
            seen.add(key)
            grouped[key[:3] + key[4:]].append(row)
    if seen != expected:
        raise ValueError('Incomplete raw measurements')
    checked = 0
    with (Path(out) / 'curve.csv').open() as f:
        for row in csv.DictReader(f):
            key = row['method'], row['prior'], int(row['seed']), int(row['step'])
            selected = grouped[key]
            abn = [r for r in selected if float(r['n_gt_abnormal']) > 0]
            clean = [r for r in selected if float(r['n_gt_abnormal']) == 0]
            felt = [r for r in selected if float(r['n_felt_abnormal']) > 0]
            populations = {'felt_rmse': (selected, 'felt_rmse'), 'dice_felt': (felt, 'felt_dice'),
                'auroc': (abn, 'auroc'), 'sd_coverage': (selected, 'sd_coverage'),
                'dice_abn': (abn, 'dice'), 'detect_rate': (abn, 'detected'),
                'dice_all': (selected, 'dice'), 'false_alarm_rate': (selected, 'false_alarm_rate'),
                'logE_rmse': (selected, 'logE_rmse'), 'clean_fp': (clean, 'clean_scene_false_positive')}
            values = {col: float(np.mean([float(r[field]) for r in pop])) if pop else np.nan
                      for col, (pop, field) in populations.items()}
            values.update(n_scenes=len(selected), n_abn_scenes=len(abn), n_felt_scenes=len(felt))
            for field, value in values.items():
                if not np.isclose(value, float(row[field]), rtol=1e-10, atol=1e-12, equal_nan=True):
                    raise ValueError(f'Aggregate disagreement: {field}')
                checked += 1
    return dict(n_raw_rows=len(seen), n_aggregate_values_checked=checked)


def audit_trace(out, cfg, scene_ids, abnormal, n_vertices=None):
    """Check all contacts and all recorded head/early fields for the full run."""
    out = Path(out)
    horizon = max(cfg['budgets'])
    configured = {m['name'] for m in cfg['methods']}
    if not {'early_router', 'head_model'} <= configured:
        raise ValueError('Both early_router and head_model are required')
    methods = [method for method in ROUTERS if method in configured]
    priors = [p['name'] for p in cfg['priors']]
    expected = set(product(methods, priors, cfg['seeds'], scene_ids))
    groups = {}
    with (out / 'decisions.csv').open() as f:
        for row in csv.DictReader(f):
            key = row['method'], row['prior'], int(row['seed']), int(row['scene_id'])
            if key not in expected:
                raise ValueError('Unexpected trace method, prior, seed, or scene')
            mode = row['mode']
            if mode not in MODES:
                raise ValueError('Unknown expert mode')
            if any(row.get(field, '') != '' for field in DIAGNOSTICS):
                raise ValueError('Acquisition diagnostics forbidden in prediction-only comparison')
            recovery = row.get('recovery_vertex', '')
            if mode == 'recovery' and recovery == '':
                raise ValueError('Recovery mode requires a recovery proposal')
            if row['method'] != 'late_router' and (mode == 'recovery' or recovery != ''):
                raise ValueError('Only the previous late router has a recovery expert')
            if int(row['selected_vertex']) != int(row[mode + '_vertex']):
                raise ValueError('Selected contact differs from expert proposal')
            if n_vertices is not None:
                for field in ('selected_vertex', 'coverage_vertex', 'uncertainty_vertex', 'boundary_vertex', 'recovery_vertex'):
                    value = row.get(field, '')
                    if field == 'recovery_vertex' and value == '':
                        continue
                    if not 0 <= int(value) < n_vertices:
                        raise ValueError('Out-of-range expert proposal')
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
            raise ValueError('Repeated actual contact')
        episodes.append(dict(method=method, prior=prior, seed=seed, scene_id=sid,
            population='abnormal' if truth[sid] else 'clean',
            switches=sum(a['mode'] != b['mode'] for a, b in zip(rows, rows[1:]))))
    pairs = 0
    for prior, seed, sid in product(priors, cfg['seeds'], scene_ids):
        early, head = (groups[method, prior, seed, sid] for method in ('early_router', 'head_model'))
        for a, b in zip(early, head):
            for field in a:
                if field != 'method' and a[field] != b.get(field, ''):
                    raise ValueError(f'Full-trajectory trace field differs: {field}')
            pairs += 1
    usage, per_method = [], {}
    for method in methods:
        rows = [row for key, part in groups.items() if key[0] == method for row in part]
        eps = [ep for ep in episodes if ep['method'] == method]
        per_method[method] = dict(n_decisions=len(rows), n_episodes=len(eps),
            mode_counts=dict(Counter(row['mode'] for row in rows)),
            reason_counts=dict(Counter(row['reason'] for row in rows)),
            mean_switches_per_episode=float(np.mean([ep['switches'] for ep in eps])))
        for prior, population, (lo, hi) in product(priors, ('abnormal', 'clean'), ((1, 10), (11, 20), (21, 40))):
            if lo > horizon:
                continue
            hi = min(hi, horizon)
            selected = [r for r in rows if r['prior'] == prior and
                        truth[int(r['scene_id'])] == (population == 'abnormal') and lo <= int(r['step']) <= hi]
            counts = Counter(row['mode'] for row in selected)
            usage.append(dict(method=method, prior=prior, population=population,
                from_contact=lo, to_contact=hi, total=len(selected), **{mode: counts[mode] for mode in MODES}))
    write_csv(out / 'routing_usage.csv', usage)
    write_csv(out / 'prediction_episodes.csv', episodes)
    return dict(n_decisions=len(expected) * horizon, n_episodes=len(expected),
                identical_trace_through_contact=horizon, full_trace_pairs_verified=pairs,
                prefix_trace_pairs_verified=len(priors) * len(cfg['seeds']) * len(scene_ids) * min(PREFIX_CONTACTS, horizon),
                per_method=per_method, usage=usage, episodes=episodes)


def make_plots(out, cfg, arrays, abnormal):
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
                ax.plot(x, mean, color=color, label=NAMES.get(method, method),
                        lw=2.5 if method == 'head_model' else 1.5)
                ax.fill_between(x, np.maximum(0, mean - sd), mean + sd, color=color, alpha=.10)
            ax.set_title(LABELS[metric], fontsize=11)
            ax.set_ylabel('log10(E/Pa)' if metric == 'logE_rmse' else 'Fraction')
            ax.set_xlim(0, horizon)
            ax.set_ylim(bottom=0)
            if metric == 'clean_scene_false_positive':
                ax.set_ylim(0, 1)
            ax.axvline(PREFIX_CONTACTS, color='#555555', ls=':', lw=.8)
            ax.grid(alpha=.25)
            if row == 0:
                ax.text(.02, .97, 'Prior available' if prior == 'prior' else 'No prior',
                        transform=ax.transAxes, va='top', fontweight='bold')
            if row == 3:
                ax.set_xlabel('Number of actual contacts')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=10)
    fig.suptitle(f'Prediction-only classifier | {len(abnormal)} surrogate scenes x {len(cfg["seeds"])} seeds\n'
                 'Head and early selector: identical measurements; shading = SD of seed means', fontsize=14)
    fig.tight_layout(rect=(0, .05, 1, .945))
    fig.savefig(out / 'four_metrics.png', dpi=150)
    plt.close(fig)


def read_protocol_metadata(out):
    """Render the actual selected specification without baking in a candidate."""
    path = Path(out) / 'protocol.json'
    if not path.exists():
        return {}
    protocol = json.loads(path.read_text())
    metadata = {key: protocol[key] for key in
        ('training_scene_seed', 'confirmation_scene_seed', 'confirmation_scenes',
         'candidate_gate', 'protected_contacts', 'selected_model', 'model_path',
         'model_sha256', 'development_all_guardrails_passed') if key in protocol}
    for key in ('training_scene_ids', 'validation_scene_ids', 'feature_names'):
        if key in protocol:
            metadata['n_' + key] = len(protocol[key])
    if 'confirmation_seeds' in protocol:
        seeds = protocol['confirmation_seeds']
        metadata['n_confirmation_seeds'] = len(seeds) if isinstance(seeds, list) else int(seeds)
    selected = protocol.get('selected_model')
    if selected:
        matches = [model for model in protocol.get('models', []) if model['name'] == selected]
        if len(matches) != 1:
            raise ValueError('Selected model needs one matching protocol specification')
        metadata['selected_specification'] = matches[0]
        names = protocol.get('feature_names', [])
        indices = matches[0].get('feature_indices', list(range(len(names))))
        metadata['selected_features'] = [names[index] for index in indices]
    return metadata


def write_report(out, cfg, summary):
    lookup = {(r['method'], r['prior'], r['contact'], r['metric']): r for r in summary['records']}
    contacts = [step for step in REPORT if step <= summary['horizon']]
    methods = [method['name'] for method in cfg['methods']]
    prefix, invariant, trace = (summary[key] for key in ('prefix_audit', 'prediction_invariants', 'trace_audit'))
    lines = ['# 동일 측정에서의 학습 이상 영역 분류 비교', '',
        f'같은 합성 장면 {summary["n_scenes"]}개(이상 {summary["n_abnormal"]}, 정상 {summary["n_clean"]}) × 시드 {summary["n_seeds"]}개 × 사전 조건 {len(cfg["priors"])}개. 서로게이트 결과이며 FEM/실제 조직 검증이 아니다.', '',
        '`head_model`: 현재 조기 탐색 정책에 학습 분류 출력을 결합한 방법. `early_router`: 같은 측정의 원래 GP 이상 확률. `late_router`: 이전 후반 복귀 후보. `scheduled_latest`: 이전 예정 전환 기준선.', '',
        '학습 헤드는 10회까지 원래 출력을 보존하고, 11회부터 출력 p_abnormal만 계산한다. 정책은 모든 시점에 원래 GP 지도를 받는다. 따라서 early와 head의 접촉 위치·관측값은 전체 예산에서 같으며, 차이는 동일 측정에서의 투영 이상 영역 분류 성능이다. 새로운 물리 강성 모델이나 더 효율적인 탐색을 검증한 실험이 아니다.', '',
        '헤드 출력은 학습한 이상 영역 분류 점수이며 물리 GP posterior 확률로 해석하지 않는다. 평가 문턱은 p>0.5로 고정했지만, 분류 결정 경계는 학습으로 바뀐다. 선택한 학습에 클래스 가중치가 있으면 그것은 오분류 학습 비용을 바꾼다. 실제 모델 구조·가중치·장면 분할·선택 근거는 config.yaml과 protocol.json에 기록한 동결 조건을 따른다.', '',
        '정상 장면 안전 조건은 정답을 보고 적용하는 규칙이 아니다. 원래 GP의 모든 p가 0.5 이하이면 헤드를 우회한다. 원래 이상 표시가 하나도 없는 프레임에서 새 이상 표시를 만들 수 없으므로 정상 장면 오탐은 각 장면·시드·시점에서 원래 출력보다 늘 수 없다. 원래 오탐 장면의 정상 꼭짓점 오경보율까지 단조 감소한다는 보장은 없으며 아래에서 별도 평가한다.', '',
        '평균 ± 시드별 장면 평균의 표준편차다. Dice는 이상 장면만, 정상 장면 오탐률은 정상 장면만 사용한다. 정상 위치 오경보율은 각 장면의 정상 꼭짓점 중 오분류 비율을 모든 장면에서 평균낸다. 실제 강성 RMSE는 모든 장면에서 mean_logE와 gt_logE의 오차이며 단위는 log10(E/Pa)다. 느껴지는 강성과의 felt RMSE는 별도 보조 지표다.', '',
        f'H={summary["horizon"]} 에피소드의 5·10·20·40회 중간 성능이다. 네 지표를 합산하거나 Dice 하나로 승자를 정하지 않는다.', '',
        '## 초반·전체 측정·강성 오차 불변 검사', '',
        f'- 0~{prefix["preserved_through_contact"]}회 모든 원자료 수치와 NaN 위치: {prefix["n_paired_scene_steps"]:,}쌍 일치(절대 오차 1e-12).',
        f'- 1~{trace["identical_trace_through_contact"]}회 모든 접촉 전 trace 필드(method 제외): {trace["full_trace_pairs_verified"]:,}쌍 완전 일치. 선택 전문가·모든 제안 위치·실제 위치·상태·선택 사유가 포함된다.',
        f'- 0~{invariant["preserved_through_contact"]}회 실제 RMSE·felt RMSE·SD coverage와 기록된 관측 관련 필드: {invariant["n_paired_scene_steps"]:,}쌍 일치.',
        f'- 정상 장면·시드·시점 {invariant["n_clean_scene_steps_checked"]:,}개에서 head의 정상 장면 오탐 지표가 early보다 커지지 않았다.', '',
        'RMSE가 같다는 결과는 강성 추정 향상이 없다는 뜻이다. 평균/표준편차 보존은 실행기의 p 전용 출력 검사로 강제하고, 이 분석은 기록된 오차·불확실성 coverage·전체 접촉 기록을 다시 검사한다.', '']
    metadata = summary.get('protocol_metadata', {})
    if metadata:
        lines += ['## 동결한 학습·검증 조건', '']
        if 'n_training_scene_ids' in metadata and 'n_validation_scene_ids' in metadata:
            lines.append(f'장면 단위 학습 {metadata["n_training_scene_ids"]}개 / 검증 {metadata["n_validation_scene_ids"]}개. 생성 시드: {metadata.get("training_scene_seed", "protocol.json 참조")}. 같은 장면의 사전 조건·시드·시점은 같은 분할에 속한다.')
        if 'confirmation_scenes' in metadata:
            lines += ['', f'독립 확인 조건: {metadata["confirmation_scenes"]}장면 × {metadata.get("n_confirmation_seeds", "protocol.json 참조")}시드, 장면 생성 시드 {metadata.get("confirmation_scene_seed", "protocol.json 참조")}. 이 조건은 학습·검증 분할과 별도다.']
        spec = metadata.get('selected_specification')
        if spec:
            lines += ['', f'선택 모델: `{metadata["selected_model"]}`. L2={spec.get("l2")}, 양성 클래스 학습 가중치={spec.get("positive_class_weight")}, 사용 특징 {len(metadata["selected_features"])}개, 사전 지정 채택 후보 여부={spec.get("eligible")}.', '',
                '사용 특징: ' + ', '.join(f'`{name}`' for name in metadata['selected_features']) + '.']
            weight = spec.get('positive_class_weight', 1.)
            if float(weight) != 1.:
                lines += ['', f'양성 클래스 가중치 {weight}는 비용 민감 학습이다. 양성 오분류의 학습 비용을 바꿔 결정 경계를 학습한 것이며, 평가 문턱 0.5 고정이 원래 GP와 같은 확률 의미나 같은 분류 경계를 뜻하지 않는다.']
            if 'development_all_guardrails_passed' in metadata:
                status = '통과' if metadata['development_all_guardrails_passed'] else '미통과'
                lines += ['', f'개발 단계의 사전 지정 지표별 보호 조건: {status}. 이 기록과 독립 확인 결과의 해석은 구분한다.']
            if 'model_sha256' in metadata:
                lines += ['', f'모델 SHA-256: `{metadata["model_sha256"]}`.']
        lines += ['', f'헤드 적용 후보 조건: `{metadata.get("candidate_gate", "protocol.json 참조")}`. 보호 접촉 수: {metadata.get("protected_contacts", "protocol.json 참조")}.', '']
    for prior in [p['name'] for p in cfg['priors']]:
        lines += [f'## 사전 조건: {prior}', '',
            '| 접촉 | 방식 | Dice ↑ | 정상 위치 오경보율 ↓ | 실제 강성 RMSE ↓ | 정상 장면 오탐률 ↓ |',
            '|---:|---|---:|---:|---:|---:|']
        for step, method in product(contacts, methods):
            vals = [lookup[method, prior, step, metric] for metric in CORE]
            lines.append(f'| {step} | {method} | ' + ' | '.join(f'{r["mean"]:.5f} ± {r["seed_sd"]:.5f}' for r in vals) + ' |')
        lines += ['', '### head_model − 각 기준: 장면 단위 짝지은 95% bootstrap 구간', '',
            '| 접촉 | 기준 | 지표 | 차이 | 95% 구간 | 관측 평균 방향 |',
            '|---:|---|---|---:|---|---|']
        for r in summary['paired_comparisons']:
            if r['prior'] != prior:
                continue
            direction = {'better': '개선 방향', 'worse': '악화 방향', 'tie': '동일'}[r['observed_direction']]
            lines.append(f'| {r["contact"]} | {r["reference"]} | {METRIC_NAMES[r["metric"]]} | {r["delta"]:+.5f} | [{r["ci_low"]:+.5f}, {r["ci_high"]:+.5f}] | {direction} |')
        lines += ['', 'Dice 차이는 양수, 나머지 세 지표는 음수가 유리하다. 시드 반복을 장면별로 먼저 평균하고 같은 장면을 짝지어 5,000회 복원추출했다. 각 구간은 개별 비교이며 다중 비교 보정을 하지 않았다. 관측 평균 방향만으로 전체 우월성을 선언하지 않는다.', '']
    lines += ['## 접촉 회계와 해석', '']
    for method, audit in trace['per_method'].items():
        lines.append(f'- {method}: {audit["n_episodes"]:,}개 에피소드/{audit["n_decisions"]:,}회 실제 접촉. 빠짐·중복 단계·반복 접촉 없이 선택 전문가의 제안과 실제 위치가 일치했다. 모드 횟수: {audit["mode_counts"]}.')
    lines += ['', '이전 late_router의 네 번째 recovery 전문가도 같은 접촉 회계로 검사했다. scheduled_latest는 상태 선택기 trace를 내지 않으므로 원자료·시드 집계 검사에 포함하고 trace 에피소드 수에서는 제외한다. 헤드 때문에 추가 물리 측정을 하지 않았다.', '',
        '원자료는 metrics.csv, 시드별 기존 집계는 curve.csv, 접촉 전 기록은 decisions.csv다. 모든 원자료와 모든 기존 집계 필드를 교차검사했다. all_metrics.csv에는 핵심 네 지표와 felt RMSE/탐지율을 보존했다. paired_comparison.csv는 세 기준 각각과의 차이이며 종합 점수나 자동 채택 결과가 아니다. four_metrics.png의 음영은 시드별 평균의 표준편차이며 bootstrap 신뢰구간과 다르다.', '',
        '학습·검증 장면은 장면 단위로 분리하고 독립 확인용 장면을 모델 선택에 사용하지 않는다. 정확한 장면 수·시드·선택된 학습 조건과 파일 해시는 protocol.json을 확인한다. 정상 장면 오탐 0을 관측해도 새로운 조직의 무오탐을 보장하지 않는다.', '',
        '```bash', f'python -m explore.prediction_study --out {out}', '```', '']
    (out / 'REPORT.md').write_text('\n'.join(lines))


def analyze(out):
    out = Path(out)
    cfg = yaml.safe_load((out / 'config.yaml').read_text())
    configured = {method['name'] for method in cfg['methods']}
    if configured != {'head_model', *REFERENCES}:
        raise ValueError('Prediction comparison requires exactly head_model and three reference methods')
    verify_curve_coverage(out, cfg)
    # Validate raw key coverage first, including negative/out-of-range indices,
    # before calling the shared array reader and its independent numeric checks.
    with np.load(out / 'dataset.npz') as ds:
        scene_ids = list(map(int, ds['scene_id']))
        if len(set(scene_ids)) != len(scene_ids):
            raise ValueError('Duplicate dataset scene ID')
        n_vertices = len(ds['vertices'])
    aggregate = verify_auxiliary_aggregates(out, cfg, scene_ids)
    arrays, abnormal, scene_ids, count = read_arrays(out, cfg)
    if not abnormal.any() or abnormal.all():
        raise ValueError('Four-metric comparison needs both abnormal and clean scenes')
    prefix = audit_prefix_metrics(out, cfg, scene_ids)
    invariant = audit_prediction_invariants(out, cfg, scene_ids, abnormal)
    trace = audit_trace(out, cfg, scene_ids, abnormal, n_vertices=n_vertices)
    records = metric_records(arrays, abnormal)
    comparisons = paired_comparisons(arrays, abnormal, [p['name'] for p in cfg['priors']])
    if not comparisons:
        raise ValueError('No predeclared budget comparisons available')
    make_plots(out, cfg, arrays, abnormal)
    summary = dict(scene_seed=cfg['scene_seed'], n_scenes=len(scene_ids),
        n_abnormal=int(abnormal.sum()), n_clean=int((~abnormal).sum()),
        n_seeds=len(cfg['seeds']), horizon=max(cfg['budgets']), backend='surrogate, not FEM',
        raw_metric_rows=count, analysis='Four independent outcomes on identical measurements; no composite score or winner',
        prefix_audit=prefix, prediction_invariants=invariant, aggregate_audit=aggregate,
        protocol_metadata=read_protocol_metadata(out),
        records=records, paired_comparisons=comparisons,
        trace_audit={key: value for key, value in trace.items() if key not in ('usage', 'episodes')})
    write_csv(out / 'all_metrics.csv', records)
    write_csv(out / 'paired_comparison.csv', comparisons)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    write_report(out, cfg, summary)
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ('records', 'paired_comparisons')}, indent=2, ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True)
    analyze(parser.parse_args().out)


if __name__ == '__main__':
    main()
