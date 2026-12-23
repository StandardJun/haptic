"""Keep separate40/45 four-metric figures and an honest paired Dice curve."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from explore.fem_curve_figures import METRICS, interval, scene_values

NAMES = {'reference': '이전 초반 우선형', 'residual': '오경보 보정형'}
COLORS = {'reference': '#35698d', 'residual': '#cf6c23'}


def build(results, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    results, output = Path(results), Path(output)
    output.mkdir(exist_ok=False)
    font = Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
    if font.exists():
        plt.rcParams['font.family'] = FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 11})
    rows = list(csv.DictReader((results / 'budget45/metrics.csv').open()))
    manifest = json.loads((results / 'budget45/manifest.json').read_text())
    methods, priors = ['reference', 'residual'], manifest['prior_names']
    steps = sorted({int(r['step']) for r in rows})
    rng = np.random.default_rng(2026112902)
    summary = {}
    table = []
    for method in methods:
        for prior in priors:
            for step in steps:
                for metric, _, _ in METRICS + [('detected', '', 1.)]:
                    summary[method, prior, step, metric] = interval(
                        scene_values(rows, method, prior, step, metric), rng)
    for budget in [40, 45]:
        points = [t for t in steps if t <= budget]
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
        fig.suptitle(f'{budget}회 버전 개선 전후 | 기존 100개 장면 재평가', fontsize=18)
        for ax, (metric, title, factor) in zip(axes.flat, METRICS):
            for method in methods:
                for prior in priors:
                    data = np.array([summary[method, prior, t, metric] for t in points])
                    style = '-' if prior == 'prior' else '--'
                    label = NAMES[method] + (' · 장기 정보 사용' if prior == 'prior' else ' · 장기 정보 없음')
                    ax.plot(points, data[:, 0] * factor, style, color=COLORS[method],
                            lw=2.2, marker='o', ms=3, label=label)
                    ax.fill_between(points, data[:, 1] * factor, data[:, 2] * factor,
                                    color=COLORS[method], alpha=.055)
            ax.set_title(title)
            ax.set_xlabel('실제로 누른 횟수')
            ax.set_xlim(0, budget)
            ax.set_ylim(bottom=0)
            if metric in ['dice', 'clean_scene_false_positive']:
                ax.set_ylim(0, 1)
            if metric in ['logE_rmse', 'clean_scene_false_positive']:
                ax.text(.98, .95, '두 모델 결과 동일', transform=ax.transAxes,
                        ha='right', va='top', fontsize=9, color='#555555')
            ax.grid(alpha=.2)
            ax.spines[['top', 'right']].set_visible(False)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center',
                   ncol=2, bbox_to_anchor=(.5, .055), frameon=False)
        fig.text(.5, .015, '100개 장면 · 시드 5개 · 전체 표면 225점 · 음영: 장면 기준 95% 구간 · 새 독립 검증 아님',
                 ha='center', fontsize=10)
        fig.tight_layout(rect=[0, .14, 1, .95])
        fig.savefig(output / f'four_metrics_{budget}.png', dpi=190, facecolor='white')
        plt.close(fig)
        for prior in priors:
            for method in methods:
                for t in sorted({5, 10, budget}):
                    table.append(dict(budget=budget, method=method, prior=prior, step=t,
                                      **{key: summary[method, prior, t, key][0]
                                         for key in ['dice', 'false_alarm_rate', 'logE_rmse',
                                                     'clean_scene_false_positive', 'detected']}))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.3), sharey=True)
    for ax, budget in zip(axes, [40, 45]):
        points = [t for t in steps if t <= budget]
        inset = ax.inset_axes([.53, .57, .43, .34])
        zoom = []
        for method in methods:
            for prior in priors:
                data = np.array([summary[method, prior, t, 'dice'] for t in points])
                style = '-' if prior == 'prior' else '--'
                label = NAMES[method] + (' / 장기 정보 사용' if prior == 'prior' else ' / 장기 정보 없음')
                ax.plot(points, data[:, 0], style, color=COLORS[method], lw=2.4,
                        marker='o', ms=3.5, label=label)
                ax.fill_between(points, data[:, 1], data[:, 2], color=COLORS[method], alpha=.05)
                late = np.asarray(points) >= 30
                inset.plot(np.asarray(points)[late], data[late, 0], style,
                           color=COLORS[method], lw=1.8, marker='o', ms=3)
                zoom.extend(data[late, 0])
        ax.set_title(f'{budget}회까지 측정', fontsize=17)
        ax.set_xlabel('실제로 누른 횟수')
        ax.set_xlim(0, budget)
        ax.set_ylim(0, 1)
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        inset.set_title('후반 확대', fontsize=10)
        inset.set_xlim(30, budget)
        inset.set_ylim(max(0, min(zoom) - .015), min(1, max(zoom) + .015))
        inset.tick_params(labelsize=8)
        inset.grid(alpha=.15)
    axes[0].set_ylabel('Dice · 높을수록 좋음')
    fig.suptitle('초반 성능을 보존한 40회·45회 버전 비교', fontsize=20)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2,
               bbox_to_anchor=(.5, .055), frameon=False)
    fig.text(.5, .015, '첫 30회 출력 동일 · 동일한 앞 40회 측정 사용 · 기존 100개 재평가 · 새 독립 검증 아님',
             ha='center', fontsize=10)
    fig.tight_layout(rect=[0, .18, 1, .92])
    fig.savefig(output / 'dice_40_and_45.png', dpi=190, facecolor='white')
    plt.close(fig)
    with (output / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (output / 'summary.json').write_text(json.dumps(table, indent=2) + '\n')
    return table


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    build(args.results, args.out)
