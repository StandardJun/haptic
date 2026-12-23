"""문턱용 장면에서 Hamlyn 이상 판정 문턱을 정한다. 평가 장면의 결과는 읽지 않는다.

실행(저장소 루트): python scripts/select_hamlyn_threshold.py
입력: experiments/hamlyn_final/threshold/thresholds.csv.gz (thresholds.csv 를 gzip 으로 줄인 것. explore.hamlyn_final_eval, 사전 없음 조건, 시드 0·1·2)
출력: experiments/hamlyn_final/threshold/selection.csv (후보마다 Dice와 정상 장면 오탐), selected.json

규칙(실행 전에 고정)
    후보: 1.03–1.30 (explore.hamlyn_final_eval.RATIOS 에서 설정 파일의 1.102를 뺀 16개)
    조건: 문턱용 정상 장면에서 40회 시점에 이상으로 표시한 꼭짓점이 어느 시드에서도 없어야 한다.
    선택: 조건을 만족하는 후보 중 40회 Dice(병변 장면마다 시드 평균, 그 다음 장면 평균)가 가장 높은 값. 같으면 더 높은 문턱.
표면 교차용으로 같은 규칙을 Hamlyn 14 장면만, Hamlyn 19 장면만으로도 적용한다.
"""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "hamlyn_final" / "threshold"
CONFIG_RATIO = 1.102
BUDGET = 40


def table(rows, surfaces):
    dice, clean = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for r in rows:
        if int(r["step"]) != BUDGET or r["surface"] not in surfaces or r["condition"] != "no_prior":
            continue
        ratio = float(r["apparent_ratio"])
        if int(r["n_inclusions"]):
            dice[ratio][r["case"]].append(float(r["dice"]))
        else:
            clean[ratio].append(int(r["any_pred_abnormal"]))
    out = []
    for ratio in sorted(dice):
        per_scene = np.array([np.mean(v) for v in dice[ratio].values()])
        out.append({"apparent_ratio": ratio, "n_lesion_scenes": len(per_scene), "dice_40_mean": float(per_scene.mean()),
                    "dice_40_se": float(per_scene.std(ddof=1) / np.sqrt(len(per_scene))),
                    "clean_runs": len(clean[ratio]), "clean_runs_with_false_positive": int(np.sum(clean[ratio]))})
    return out


def select(candidates):
    ok = [c for c in candidates if c["apparent_ratio"] != CONFIG_RATIO and c["clean_runs_with_false_positive"] == 0]
    if not ok:
        raise ValueError("정상 장면 오탐이 0인 후보가 없다")
    return max(ok, key=lambda c: (round(c["dice_40_mean"], 12), c["apparent_ratio"]))


def main():
    with gzip.open(OUT / "thresholds.csv.gz", "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    result, lines = {}, []
    for name, surfaces in (("all", ("h14", "h19")), ("h14", ("h14",)), ("h19", ("h19",))):
        candidates = table(rows, surfaces)
        chosen = select(candidates)
        result[name] = chosen
        lines += [{"tuning_surfaces": name, **c, "selected": int(c is chosen)} for c in candidates]
        print(name, "→", chosen["apparent_ratio"], f"Dice {chosen['dice_40_mean']:.3f}")
    with (OUT / "selection.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    (OUT / "selected.json").write_text(json.dumps({
        "rule": "candidates 1.03-1.30; zero abnormal vertices on threshold-set clean scenes at 40 contacts (all seeds); "
                "maximum mean Dice at 40 contacts over threshold-set lesion scenes; ties to the higher ratio",
        "condition": "no_prior", "seeds": [0, 1, 2], "config_ratio": CONFIG_RATIO,
        "selected": result["all"]["apparent_ratio"], "selected_on_h14_only": result["h14"]["apparent_ratio"],
        "selected_on_h19_only": result["h19"]["apparent_ratio"], "detail": result}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
