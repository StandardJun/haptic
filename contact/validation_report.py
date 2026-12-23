"""Readable Korean findings from archived verification results; no FEM rerun.

python -X utf8 -m contact.validation_report --out results/contact_validation
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path


def table(headers, rows):
    def cells(tag, values):
        return "<tr>"+"".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in values)+"</tr>"
    return '<div class="scroll"><table>'+cells("th", headers)+"".join(cells("td", r) for r in rows)+"</table></div>"


def write_report(out):
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    normal = summary["conditions"]["normal"]
    rows = list(summary["conditions"].values())
    trend_pass = all(v["passed"] for v in summary["material_checks"].values())
    converged = all(v["passed"] for v in summary["convergence"].values())
    hashes = {r["actual_mesh_sha256"] for r in [*rows, *summary["supports"]]}
    if len(hashes) != 1:
        raise ValueError("Material/support study meshes differ; do not interpret as a controlled comparison")
    for level in {r["level"] for r in summary["levels"]}:
        if len({r["actual_mesh_sha256"] for r in summary["levels"] if r["level"] == level}) != 1:
            raise ValueError("Homogeneous and inclusion cases use different meshes at a resolution")
    findings = {"material_and_support_mesh_identical": True, "material_trends_passed": trend_pass,
                "last_mesh_step_passed": converged,
                "homogeneous_apparent_to_assigned_E_ratio": normal["E_app_Pa"]/normal["background_E_Pa"],
                "maximum_local_strain_norm": max(r["max_strain_frobenius"] for r in [*rows, *summary["supports"], *summary["levels"]]),
                "report_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out / "findings.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")
    report = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>장기 FEM 검증 결과</title>
<style>body{font:16px system-ui;max-width:1250px;margin:24px auto;padding:20px;color:#213547;line-height:1.75}h1{font-size:28px}h2{margin-top:38px}img{width:100%;height:auto}.scroll{overflow-x:auto}table{border-collapse:collapse;min-width:700px;width:100%;font-size:14px}th,td{padding:9px 12px;border-bottom:1px solid #dce4eb;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eef4f8}.note{padding:18px;background:#fff5df;border-left:5px solid #e3ac38}.pass{padding:18px;background:#eaf5f0}a{color:#17668b}</style>
<h1>내포물 조건·메시·고정 범위 비교</h1>'''
    report += f'<p>AMOS 간 1개 · 원본 지점 {summary["vertex_id"]} · 압입 0–0.5 mm · 구형 프로브 반지름 5 mm · 배경 E = {normal["background_E_Pa"]/1000:.3f} kPa.</p>'
    report += f'<p class="pass">내포물의 강성·크기 증가 및 깊이 증가에 따른 힘/겉보기 강성 경향 검사: {"통과" if trend_pass else "실패"}. 재료와 고정 범위 비교의 체적 메시 해시는 모두 같았습니다.</p>'
    changes = "; ".join(f'{"균질" if k=="normal" else "내포물"}: 힘 {v["peak_force_N"]*100:.2f}%, 겉보기 E {v["E_app_Pa"]*100:.2f}%' for k, v in summary["convergence"].items())
    report += f'<p class="note">마지막 두 해상도의 5% 수렴 기준: {"통과" if converged else "미통과"}. {changes}. 이 비교는 단일 형상·단일 지점의 수치 실험이며 임상 정확도 검증이 아닙니다.</p>'
    report += '<h2>1. 내포물 조건 비교</h2><p>크기를 비교할 때 중심 깊이는 11 mm로, 깊이를 비교할 때 반지름은 6 mm로 고정했습니다. 중심 깊이는 누르는 지점에서 안쪽 법선을 따라 잰 거리이며, 내포물 상단과 표면 사이의 최소 간격과는 다릅니다.</p>'
    report += table(["조건", "반경 [mm]", "중심 깊이 [mm]", "E 배수", "힘 [mN]", "겉보기 E [kPa]", "정상 대비 E 변화 [%]"],
                    [[r["case"], f'{r["radius_m"]*1000:.1f}', f'{r["center_depth_m"]*1000:.1f}', f'{r["stiffness_ratio"]:.0f}', f'{r["peak_force_N"]*1000:.4f}', f'{r["E_app_Pa"]/1000:.4f}', f'{(r["E_app_Pa"]/normal["E_app_Pa"]-1)*100:+.2f}'] for r in rows])
    report += '<img src="inclusion_comparison.png" alt="내포물 강성, 크기, 깊이에 따른 힘과 겉보기 강성">'
    report += '<h2>2. 고정 조건 민감도</h2><p>월드 Z 하단 높이 구간을 고정했습니다. 30%는 부피의 30%를 고정했다는 뜻이 아닙니다. 고정 범위를 넓히면 원거리 휘어짐은 줄고 압입력은 커집니다. 실제 해부학적 고정 조건을 추정한 결과는 아니며 브라우저의 기본 10% 조건은 변경하지 않았습니다. 국소 반응을 보기 위한 합성 실험에는 30%가 비교 후보이지만, 실제 수술을 대표하는 조건으로 채택하려면 별도 근거가 필요합니다.</p>'
    report += '<img src="support_sensitivity.png" alt="고정 범위에 따른 힘, 겉보기 강성, 원거리 변위">'
    report += '<h2>3. 메시 해상도</h2><p>프로브 주변 간격, 체적 목표 크기, 내포물 기준점 간격을 함께 줄였습니다. A의 원본 표면 형상은 그대로입니다. 중간의 거친 두 해상도만 우연히 비슷한 결과를 보일 수 있어, 마지막 두 단계로 기준을 검사했습니다.</p>'
    report += table(["해상도", "재료", "접촉 h [mm]", "사면체 수", "힘 [mN]", "겉보기 E [kPa]", "해석 [s]"],
                    [[r["level"], r["material"], f'{r["mesh_size_m"]*1000:.2f}', r["elements"], f'{r["peak_force_N"]*1000:.4f}', f'{r["E_app_Pa"]/1000:.4f}', f'{r["solve_seconds"]:.2f}'] for r in summary["levels"]])
    report += '<img src="mesh_convergence.png" alt="메시 해상도별 수렴 비교">'
    report += f'<h2>해석 범위와 다음 판단</h2><p>내포물이 없는 경우에도 배정한 배경 E {normal["background_E_Pa"]/1000:.3f} kPa와 Hertz 겉보기 E {normal["E_app_Pa"]/1000:.3f} kPa는 다릅니다. 겉보기 E를 내부 재료의 E로 해석하면 안 됩니다. 곡선 피팅의 잔차로 만든 sd_logE는 형상·지지·메시 오차를 포함하지 않습니다.</p>'
    report += f'<p>전체 실험의 국소 변형률 텐서 노름 최댓값은 {findings["maximum_local_strain_norm"]:.3f}입니다. 접촉점 근처의 미소 변형 가정은 별도 확인이 필요합니다. 힘 균형·양의 요소 부피·정상적인 경향을 확인한 것과 실제 장기의 정확도를 검증한 것은 구분합니다.</p>'
    report += '<p>정량 평가용 기본값을 고정하기 전에 메시/접촉 오차를 더 줄이고, 실제 사용 목적에 맞는 고정 조건 및 겉보기 강성의 보정·모델 오차 처리 방식을 정해야 합니다.</p><p><a href="conditions.csv">내포물 CSV</a> · <a href="supports.csv">고정 조건 CSV</a> · <a href="convergence.csv">메시 CSV</a> · <a href="summary.json">전체 수치와 실행 정보</a></p></html>'
    (out / "report.html").write_text(report, encoding="utf-8")
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/contact_validation"))
    args = parser.parse_args()
    print(json.dumps(write_report(args.out), indent=2))


if __name__ == "__main__":
    main()
