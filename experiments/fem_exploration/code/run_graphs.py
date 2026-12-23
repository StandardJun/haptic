"""실행: python run_graphs.py --out ../graphs_recreated

기존 100개 장면 재평가 CSV로40회/45회 네 지표와 Dice 곡선을 생성합니다.
새 독립 검증 자료가 아닙니다. 출력 폴더는 새 경로를 사용하세요.
"""
from pathlib import Path
import argparse
import os

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
from explore.fem_dual_budget_figures import build

parser = argparse.ArgumentParser()
parser.add_argument('--out', default=str(ROOT.parent / 'graphs_recreated'))
args = parser.parse_args()
build(ROOT / 'plot_data', args.out)
print(Path(args.out).resolve())
