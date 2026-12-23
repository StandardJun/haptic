"""Plot the same-development-scenes 40/45/49-contact pilot separately."""
import argparse
import csv
from pathlib import Path

import numpy as np

from explore.fem_curve_figures import METRICS, scene_values


def build(result, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
    if font.exists():
        plt.rcParams['font.family'] = FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 11})
    rows = list(csv.DictReader((Path(result) / 'metrics.csv').open()))
    steps = [40, 45, 49]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    fig.suptitle('측정을 5~9회 더 했을 때 | 같은 개발 장면 20개 예비 비교', fontsize=18)
    for ax, (metric, title, factor) in zip(axes.flat, METRICS):
        peak = 0.
        for prior, style, label in [('prior', '-', '장기 정보 사용'),
                                     ('no_prior', '--', '장기 정보 없음')]:
            values = [np.mean(list(scene_values(rows, 'early_area', prior, t, metric).values()))
                      * factor for t in steps]
            ax.plot(steps, values, style, color='#cf6c23', lw=2.4, marker='o', label=label)
            peak = max(peak, max(values))
            if prior == 'prior' and metric != 'clean_scene_false_positive':
                for x, y in zip(steps, values):
                    ax.annotate(f'{y:.4f}' if metric == 'logE_rmse' else f'{y:.3f}',
                                (x, y), xytext=(0, 9), textcoords='offset points',
                                ha='center', fontsize=10)
        ax.set_title(title)
        ax.set_xlabel('실제로 누른 횟수')
        ax.set_xticks(steps)
        ax.set_xlim(39, 50)
        ax.set_ylim(bottom=0)
        if metric == 'dice':
            ax.set_ylim(0, 1)
        if metric == 'clean_scene_false_positive':
            ax.set_ylim(0, 1)
        if metric not in ['dice', 'clean_scene_false_positive']:
            ax.set_ylim(0, max(peak * 1.25, .001))
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center',
               bbox_to_anchor=(.5, .07), ncol=2, frameon=False)
    fig.text(.5, .026, '첫 40회 경로 동일 · 전체 표면 225점 평가 · 조건별 1회 반복 · 새 독립 검증 아님',
             ha='center', fontsize=10)
    fig.text(.5, .005, '현재 분류기는 40회까지 학습했으므로 45·49회 결과는 적용 범위 밖의 예비 실험',
             ha='center', fontsize=9, color='#555555')
    fig.tight_layout(rect=[0, .13, 1, .95])
    fig.savefig(output, dpi=190, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    build(args.results, args.out)
