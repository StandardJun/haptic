"""Run standalone40/45 on an existing compatible FEM bank; no new solves."""
from pathlib import Path
import argparse
import os

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
import yaml
from explore.fem_curve_experiment import run

parser = argparse.ArgumentParser()
parser.add_argument('--budget', type=int, choices=[40, 45], required=True)
parser.add_argument('--data', required=True)
parser.add_argument('--cache', required=True)
parser.add_argument('--out', required=True)
args = parser.parse_args()
config = yaml.safe_load((ROOT / f'configs/run{args.budget}.yaml').read_text())
config['data_sources'] = [dict(data_path=str(Path(args.data).resolve()),
                               cache_path=str(Path(args.cache).resolve()))]
config['phase'] = 'user_cached_fem_replay'
config['selection_provenance'] = 'Frozen descriptor replay on user-specified compatible FEM bank'
print(run(config, Path(args.out)))
