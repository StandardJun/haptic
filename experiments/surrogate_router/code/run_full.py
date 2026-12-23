"""Re-run the original100 scenes,5seeds,2priors,4methods. A new output directory is required."""
from pathlib import Path
import os,argparse,yaml
ROOT=Path(__file__).resolve().parent;os.chdir(ROOT)
from explore.prediction_experiment import run_experiment
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=1);a=p.parse_args();out=Path(a.out)
if out.exists():raise FileExistsError('Choose a new output directory')
c=yaml.safe_load((ROOT/'configs/d_learned_anomaly_head.yaml').read_text());print(run_experiment(c,out,workers=a.workers))
