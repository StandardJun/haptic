"""smoke 설정이 오류 없이 끝나고 결과 파일이 생기는지."""

import csv
import json
from pathlib import Path

import yaml

from explore.run_episode import run

ROOT = Path(__file__).resolve().parents[1]


def test_smoke(tmp_path):
    config = yaml.safe_load(open(ROOT / "configs" / "smoke.yaml"))
    out = run(config, tmp_path / "smoke")
    for name in ("metrics.csv", "config.yaml", "summary.json"):
        assert (out / name).exists()
    rows = list(csv.DictReader(open(out / "metrics.csv")))
    assert len(rows) == config["n_scenes"] * (config["budget"] + 1)
    summary = json.load(open(out / "summary.json"))
    assert 0.0 <= summary["final_step_mean"]["dice"] <= 1.0
