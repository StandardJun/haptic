"""Hamlyn 최종 평가의 행 자료를 표로 줄인다.

실행(저장소 루트): python scripts/summarize_hamlyn_final.py
입력: experiments/hamlyn_final/eval/steps.csv, thresholds.csv.gz (explore.hamlyn_final_eval 의 thresholds.csv 를 gzip 으로 줄인 것),
      experiments/hamlyn_final/threshold/selected.json (scripts/select_hamlyn_threshold.py)
출력(experiments/hamlyn_final/eval/)
    summary.csv            문턱 × 조건 × 장면 묶음 × 접촉 횟수: Dice, 오경보율, 정상 장면 오탐
    map_rmse.csv           조건 × 장면 묶음 × 접촉 횟수: 지도 RMSE(graph GP, 중앙값, 최근접, 역거리), 모든 꼭짓점과 안 누른 꼭짓점
    prior_differences.csv  사전 조건 사이의 차이(같은 장면끼리 뺀 값)
    actions.csv            정책이 고른 행동의 종류 비율
    median_scene.json      그림에 쓸 중앙값 장면

집계: 장면마다 시드 0·1·2의 평균을 먼저 내고, 그 값의 장면 평균과 표준오차(표준편차/√장면 수)를 적는다.
    Dice는 병변 장면만, 오경보율과 RMSE는 모든 장면. 정상 장면 오탐은 '한 시드에서라도 이상으로 표시한 꼭짓점이 있는 장면 수'.
문턱 이름: selected = 문턱용 장면에서 정한 값, config = 설정 파일의 1.102,
    cross = 다른 표면의 문턱용 장면에서 정한 값(Hamlyn 14 장면에는 19에서 정한 값, 19 장면에는 14에서 정한 값).
"""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "experiments" / "hamlyn_final" / "eval"
SELECTED = json.loads((ROOT / "experiments" / "hamlyn_final" / "threshold" / "selected.json").read_text(encoding="utf-8"))
CONDITIONS = ("no_prior", "perception", "organ_known")
METHODS = ("gp", "constant", "nearest", "idw")
BUDGET = 40


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean_se(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return "", ""
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else ""


def write(name, rows):
    with (EVAL / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratio_for(label, surface):
    if label == "selected":
        return SELECTED["selected"]
    if label == "config":
        return SELECTED["config_ratio"]
    return SELECTED["selected_on_h19_only"] if surface == "h14" else SELECTED["selected_on_h14_only"]


def main():
    steps, thresholds = read(EVAL / "steps.csv"), read(EVAL / "thresholds.csv.gz")
    cases = list(dict.fromkeys(r["case"] for r in steps))
    lesion = {r["case"]: int(r["n_inclusions"]) > 0 for r in steps}
    groups = {"all": cases, "h14": [c for c in cases if c.startswith("h14")], "h19": [c for c in cases if c.startswith("h19")]}

    # (조건, 문턱, 장면, 접촉 횟수) → 시드별 값
    by = defaultdict(lambda: defaultdict(list))
    for r in thresholds:
        key = (r["condition"], float(r["apparent_ratio"]), r["case"], int(r["step"]))
        for name in ("dice", "false_alarm_rate", "any_pred_abnormal"):
            by[key][name].append(float(r[name]))

    def scene_value(condition, label, case, step, name, reduce=np.mean):
        return float(reduce(by[(condition, ratio_for(label, case[:3]), case, step)][name]))

    summary = []
    for label in ("selected", "config", "cross"):
        for condition in CONDITIONS:
            for group, members in groups.items():
                for step in range(BUDGET + 1):
                    with_lesion = [c for c in members if lesion[c]]
                    clean = [c for c in members if not lesion[c]]
                    dice = mean_se([scene_value(condition, label, c, step, "dice") for c in with_lesion])
                    far = mean_se([scene_value(condition, label, c, step, "false_alarm_rate") for c in members])
                    summary.append({
                        "threshold": label, "apparent_ratio": ratio_for(label, group) if label != "cross" or group != "all" else "h14:%g h19:%g" % (ratio_for("cross", "h14"), ratio_for("cross", "h19")),
                        "condition": condition, "group": group, "step": step,
                        "n_lesion_scenes": len(with_lesion), "dice_mean": dice[0], "dice_se": dice[1],
                        "n_scenes": len(members), "false_alarm_rate_mean": far[0], "false_alarm_rate_se": far[1],
                        "n_clean_scenes": len(clean),
                        "clean_scenes_with_false_positive": int(sum(scene_value(condition, label, c, step, "any_pred_abnormal", np.max) for c in clean)),
                        "n_clean_runs": int(sum(len(by[(condition, ratio_for(label, c[:3]), c, step)]["any_pred_abnormal"]) for c in clean)),
                        "clean_runs_with_false_positive": int(sum(scene_value(condition, label, c, step, "any_pred_abnormal", np.sum) for c in clean)),
                    })
    write("summary.csv", summary)

    # 지도 RMSE(문턱과 무관)
    rmse = defaultdict(lambda: defaultdict(list))
    actions = defaultdict(list)
    for r in steps:
        key = (r["condition"], r["case"], int(r["step"]))
        for method in METHODS:
            for scope in ("all", "unpressed"):
                value = r[f"{method}_rmse_{scope}"]
                rmse[key][f"{method}_{scope}"].append(float(value) if value != "" else np.nan)
        if r["action"]:
            actions[(r["condition"], "lesion" if lesion[r["case"]] else "clean", (int(r["step"]) - 1) // 10)].append(r["action"] == "boundary")
    map_groups = {**groups, "lesion": [c for c in cases if lesion[c]], "clean": [c for c in cases if not lesion[c]]}
    map_rows = []
    for condition in CONDITIONS:
        for group, members in map_groups.items():
            for step in range(BUDGET + 1):
                row = {"condition": condition, "group": group, "step": step, "n_scenes": len(members)}
                for method in METHODS:
                    for scope in ("all", "unpressed"):
                        with np.errstate(all="ignore"):
                            values = [np.nanmean(rmse[(condition, c, step)][f"{method}_{scope}"]) for c in members]
                        row[f"{method}_rmse_{scope}"], row[f"{method}_rmse_{scope}_se"] = mean_se(values)
                map_rows.append(row)
    write("map_rmse.csv", map_rows)

    differences = []
    for label in ("selected", "config"):
        for a, b in (("perception", "no_prior"), ("organ_known", "no_prior"), ("perception", "organ_known")):
            for group, members in groups.items():
                for step in range(BUDGET + 1):
                    with_lesion = [c for c in members if lesion[c]]
                    dice = mean_se([scene_value(a, label, c, step, "dice") - scene_value(b, label, c, step, "dice") for c in with_lesion])
                    with np.errstate(all="ignore"):
                        gap = mean_se([np.nanmean(rmse[(a, c, step)]["gp_all"]) - np.nanmean(rmse[(b, c, step)]["gp_all"]) for c in members])
                    differences.append({"threshold": label, "comparison": f"{a} - {b}", "group": group, "step": step,
                                        "n_lesion_scenes": len(with_lesion), "dice_difference_mean": dice[0], "dice_difference_se": dice[1],
                                        "n_scenes": len(members), "gp_rmse_all_difference_mean": gap[0], "gp_rmse_all_difference_se": gap[1]})
    write("prior_differences.csv", differences)

    write("actions.csv", [{"condition": condition, "scenes": kind, "presses": f"{10 * k + 1}-{10 * k + 10}", "n_presses": len(v),
                           "boundary_fraction": float(np.mean(v)), "uncertainty_fraction": float(1 - np.mean(v))}
                          for (condition, kind, k), v in sorted(actions.items())])

    # 그림용 중앙값 장면: 전체 연결(perception) 조건, 정한 문턱, 40회 Dice의 시드 평균이 병변 장면 32개의 중앙값에 가장 가까운 장면.
    # 그 장면에서 Dice가 장면의 시드 평균에 가장 가까운 시드를 쓴다. 같으면 앞의 것.
    with_lesion = [c for c in cases if lesion[c]]
    values = np.array([scene_value("perception", "selected", c, BUDGET, "dice") for c in with_lesion])
    case = with_lesion[int(np.abs(values - np.median(values)).argmin())]
    per_seed = {}
    for r in thresholds:
        if (r["case"], r["condition"], int(r["step"])) == (case, "perception", BUDGET) and float(r["apparent_ratio"]) == SELECTED["selected"]:
            per_seed[int(r["seed"])] = float(r["dice"])
    seed = min(per_seed, key=lambda s: (abs(per_seed[s] - np.mean(list(per_seed.values()))), s))
    (EVAL / "median_scene.json").write_text(json.dumps({
        "rule": "perception condition, selected threshold, 40 contacts: lesion scene whose seed-mean Dice is closest to the median "
                "over the 32 lesion scenes; seed whose Dice is closest to that scene's seed mean",
        "case": case, "seed": seed, "dice_seed_mean": float(values[with_lesion.index(case)]), "dice_by_seed": per_seed,
        "median_over_scenes": float(np.median(values)), "min": float(values.min()), "max": float(values.max())}, indent=1), encoding="utf-8")
    print("median scene", case, "seed", seed, per_seed)


if __name__ == "__main__":
    main()
