"""Run the complete portable inference example from an unrelated directory."""
import os
from pathlib import Path
import subprocess
import sys
import pytest


@pytest.mark.parametrize('budget',[40,45])
def test_each_standalone_budget_from_another_directory(tmp_path,budget):
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       VECLIB_MAXIMUM_THREADS='1')
    completed = subprocess.run([sys.executable, str(root / 'run_model_demo.py'),'--budget',str(budget)],
                               cwd=tmp_path, env=environment, capture_output=True,
                               text=True, check=True)
    assert f'{budget}회버전' in completed.stdout
