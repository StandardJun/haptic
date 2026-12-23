"""C 분석: 장기 사전이 언제 돕고 언제 해치는가. 저예산(접촉 0~10회) 중심, 같은 장면끼리 짝지어 비교한다.

실행: python -m mapping.prior_effect --config configs/mapping_prior.yaml
결과: results/<name>/prior_effect.md

- 비전형 장면: 배경 logE − 그 장기 표의 평균 > 0.3 (장면 생성기는 20% 장면에 +0.5를 더한다)
- paired Δ: 같은 (시드, 장면)에서 조건 − 기준 조건. 95% 신뢰구간 = 평균 ± 1.96 × 표준오차.
  RMSE는 Δ < 0이면 개선, Dice는 Δ > 0이면 개선.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from haptic import registry
from mapping.compare import run_condition


def atypical_flags(base: dict, seeds: list[int]) -> dict[tuple[int, int], bool]:
    mesh = registry.build("mesh", base["mesh"])
    table = registry.build("prior", base["prior"]).table()
    gen = registry.build("scenes", base["scenes"])
    flags = {}
    for seed in seeds:
        for s in gen.generate(mesh, table, int(base["n_scenes"]), seed):
            flags[(seed, s.scene_id)] = (s.background_logE - table.mu_logE[s.organ]) > 0.3
    return flags


def paired_delta(rows_a: list[dict], rows_ref: list[dict], step: int, key: str, keys: set | None = None) -> tuple[float, float, int]:
    """(평균 Δ, 95% CI 반폭, 짝 수)."""
    ref = {(r["seed"], r["scene_id"]): r[key] for r in rows_ref if r["step"] == step}
    d = []
    for r in rows_a:
        k = (r["seed"], r["scene_id"])
        if r["step"] == step and k in ref and (keys is None or k in keys):
            if not (np.isnan(r[key]) or np.isnan(ref[k])):
                d.append(r[key] - ref[k])
    d = np.asarray(d)
    if len(d) < 2:
        return np.nan, np.nan, len(d)
    return float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(len(d))), len(d)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    base, seeds, budgets = cfg["base"], cfg["seeds"], cfg["report_budgets"]
    root = Path(cfg.get("output_root", "results")) / cfg["name"]

    flags = atypical_flags(base, seeds)
    typ = {k for k, v in flags.items() if not v}
    atyp = {k for k, v in flags.items() if v}
    results = {c["name"]: run_condition(base, c, seeds, max(budgets), root) for c in cfg["conditions"]}
    ref_name = cfg["reference"]
    hdr = " | ".join(f"예산 {b}" for b in budgets)
    sep = " | ".join("---" for _ in budgets)

    lines = [
        "# 장기 사전 효과 (저예산 중심)",
        "",
        f"조건: 장면 {base['n_scenes']}개 × 시드 {seeds} = {len(flags)}개(비전형 {len(atyp)}개), "
        f"정책 {base['policy']['name']}, 조직 {base['tissue']['name']}, 메시 {base['mesh']['name']}. 기준 조건: {ref_name}.",
        "",
        "## logE RMSE 평균 (낮을수록 좋음)",
        "",
        f"| 조건 | 장면 | {hdr} |",
        f"| --- | --- | {sep} |",
    ]
    for name, rows in results.items():
        for label, keys in (("전형", typ), ("비전형", atyp)):
            cells = [f"{np.mean([r['logE_rmse'] for r in rows if r['step'] == b and (r['seed'], r['scene_id']) in keys]):.3f}" for b in budgets]
            lines.append(f"| {name} | {label} | " + " | ".join(cells) + " |")

    for key, title, better in (("logE_rmse", "logE RMSE", "음수"), ("dice_abn", "Dice(이상 장면)", "양수")):
        lines += ["", f"## {title}: 기준 대비 paired Δ, 95% 신뢰구간 ({better}가 개선)", "", f"| 조건 | 장면 | {hdr} |", f"| --- | --- | {sep} |"]
        for name, rows in results.items():
            if name == ref_name:
                continue
            for label, keys in (("전체", None), ("전형", typ), ("비전형", atyp)):
                cells = []
                for b in budgets:
                    m, ci, n = paired_delta(rows, results[ref_name], b, key, keys)
                    mark = "*" if not np.isnan(m) and abs(m) > ci else ""
                    cells.append(f"{m:+.3f} ± {ci:.3f}{mark}")
                lines.append(f"| {name} | {label} | " + " | ".join(cells) + " |")
    lines += ["", "`*` = 95% 신뢰구간이 0을 포함하지 않음."]

    root.mkdir(parents=True, exist_ok=True)
    (root / "prior_effect.md").write_text("\n".join(lines) + "\n")
    with open(root / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
