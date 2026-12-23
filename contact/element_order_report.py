"""Human-readable P1/P2 results from stored fields, without rerunning FEM."""
from __future__ import annotations
import argparse
import html
import json
from pathlib import Path
import numpy as np


def build_report(out):
    s=json.loads((out/'summary.json').read_text(encoding='utf-8'));rows=s['rows'];cfg=s['config']
    names=[c['name'] for c in cfg['comparisons']]
    labels={'P1_common':'P1 / vertex contact','P2_common':'P2 / same vertices (diagnostic)','P2_native':'P2 / vertices + edge nodes'}
    sensitivity={}
    for name in names:
        selected=[r for r in rows if r['material']=='normal' and r['comparison']==name]
        last=selected[-2:]
        sensitivity[name]=({k:abs(last[1][k]/last[0][k]-1) for k in ('force_N','E_app_Pa')}
                           if len(last)==2 and all(r['valid'] for r in last) else None)
    contrast={}
    for name in names:
        pair=[r for r in rows if r['comparison']==name and r['volume_spacing_m']==cfg['reference_volume_spacing_m']]
        if len(pair)==2 and all(r['valid'] for r in pair):
            normal=next(r for r in pair if r['material']=='normal');inc=next(r for r in pair if r['material']=='inclusion')
            contrast[name]=inc['E_app_Pa']/normal['E_app_Pa']-1
    findings={'sensitivity_last_two_volume_spacings':sensitivity,'reference_inclusion_relative_effect':contrast,
              'excluded_cases':[r['case'] for r in rows if not r['valid']],
              'common_P2_max_missed_edge_penetration_mm':max(r['all_candidate_penetration_mm'] for r in rows if r['comparison']=='P2_common'),
              'limitations':['Common P2 omits edge contact and is an operator diagnostic, not a deployable contact model.',
                             'One organ and point; sampled J positivity is not a global certificate.']}
    native=[r for r in rows if r['comparison']=='P2_native']
    findings['native_P2_max_sampled_strain']=max(r['max_sampled_strain'] for r in native)
    findings['native_P2_min_sampled_J']=min(r['min_sampled_J'] for r in native)
    (out/'findings.json').write_text(json.dumps(findings,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    for name in names:
        a=[r for r in rows if r['material']=='normal' and r['comparison']==name and r['valid']]
        style='--o' if name=='P2_common' else '-o'
        for ax,key,scale,ylabel in zip(axes,('force_N','E_app_Pa','solve_seconds'),(1000,.001,1),('Force at 0.5 mm [mN]','Apparent E [kPa]','Solve time [s]')):
            ax.plot([r['volume_spacing_m']*1000 for r in a],[r[key]*scale for r in a],style,label=labels[name]);ax.set(xlabel='Embedded interior grid spacing [mm]',ylabel=ylabel);ax.grid(alpha=.25)
    axes[0].legend(fontsize=8);axes[2].set_yscale('log')
    fig.suptitle('Element order comparison: same tetrahedra, material and fixed facets at each spacing')
    fig.savefig(out/'element_order_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,len(names),figsize=(14,4),constrained_layout=True,squeeze=False)
    for ax,name in zip(axes[0],names):
        for r in rows:
            if r['comparison']!=name or r['volume_spacing_m']!=cfg['reference_volume_spacing_m']:continue
            with np.load(out/'cases'/r['case']/'states.npz') as d:
                ax.plot(d['depth_m']*1000,d['force_N']*1000,'o-' if r['valid'] else 'x--',label=r['material']+(' EXCLUDED' if not r['valid'] else ''))
        ax.set(xlabel='Indentation [mm]',ylabel='Force [mN]',title=labels[name]);ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.savefig(out/'reference_force_curves.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for r in rows:
        if r['material']!='normal' or r['volume_spacing_m']!=cfg['reference_volume_spacing_m']:continue
        with np.load(out/'cases'/r['case']/'states.npz') as d:
            axes[0].plot(d['depth_m']*1000,d['max_sampled_strain_by_frame'],'o-',label=labels[r['comparison']])
            axes[1].plot(d['depth_m']*1000,d['min_sampled_J_by_frame'],'o-',label=labels[r['comparison']])
    axes[0].set(xlabel='Indentation [mm]',ylabel='Max sampled strain tensor norm')
    axes[1].set(xlabel='Indentation [mm]',ylabel='Min sampled det(I + grad u)');axes[1].axhline(0,color='black',lw=1)
    for ax in axes:ax.grid(alpha=.25)
    axes[0].legend(fontsize=7)
    fig.savefig(out/'sampled_deformation_checks.png',dpi=160);plt.close(fig)
    def table(headers,data):
        def tr(tag,row):return '<tr>'+''.join(f'<{tag}>{html.escape(str(v))}</{tag}>' for v in row)+'</tr>'
        return '<div class="scroll"><table>'+tr('th',headers)+''.join(tr('td',r) for r in data)+'</table></div>'
    report='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>1차·2차 사면체 비교</title><style>body{font:16px system-ui;line-height:1.75;max-width:1400px;margin:30px auto;padding:20px}img{width:100%}table{border-collapse:collapse;min-width:1050px;width:100%;font-size:14px}th,td{border-bottom:1px solid #ddd;padding:8px;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eef4f8}.scroll{overflow-x:auto}.note{background:#fff2dc;padding:18px}</style><h1>같은 장기·메시에서 1차와 2차 사면체 비교</h1><p>A의 표면 모양·재료·고정 면을 유지하고, 동일한 체적 메시마다 P1/P2를 비교했습니다. 선형 탄성 물성은 그대로이며 2차 요소를 사용했다고 비선형 FEM이 되는 것은 아닙니다.</p>'''
    report+=f'<p>계산 비용을 제한하기 위해 두 차수 모두 표면 간격 {cfg["surface_spacing_m"]*1000:g} mm의 공통 경계를 사용했습니다. 이전 0.5 mm 경계에서 관측한 민감도 7.6%를 동일한 설정으로 재검증한 실험은 아닙니다. 여기서의 개선을 이전 설정의 해결로 바로 해석하지 않습니다.</p>'
    report+='<p class="note">P2_common은 P1과 접촉 꼭짓점을 맞춘 원인 분리용입니다. 중간 절점의 접촉을 생략하므로, 관통이 있으면 실제 시뮬레이터로 채택할 수 없습니다. P2_native는 모서리 중간 절점까지 접촉에 포함합니다. 전체 후보 관통량은 각 차수의 절점에서 검사한 값이며, P1의 0이 연속 표면 전체의 관통 0을 뜻하지는 않습니다.</p>'
    report+='<h2>내부 기준점 간격 마지막 두 단계의 변화</h2>'+table(['비교','힘 변화 [%]','겉보기 E 변화 [%]'],[[name,('미판정' if v is None else f"{v['force_N']*100:.2f}"),('미판정' if v is None else f"{v['E_app_Pa']*100:.2f}")] for name,v in sensitivity.items()])
    report+='<img src="element_order_comparison.png" alt="요소 종류별 힘, 겉보기 강성, 계산 시간"><h2>모든 사례</h2>'
    report+=table(['조건','내부 h [mm]','재료','자유도','접촉 후보','수치 검사','힘 [mN]','E_app [kPa]','계산 [s]','최소 표본 J','전체 후보 관통 [mm]'],[[r['comparison'],f"{r['volume_spacing_m']*1000:g}",r['material'],r['dofs'],r['candidate_nodes'],'통과' if r['valid'] else '제외',f"{r['force_N']*1000:.5f}",f"{r['E_app_Pa']/1000:.4f}",f"{r['solve_seconds']:.2f}",f"{r['min_sampled_J']:.4f}",f"{r['all_candidate_penetration_mm']:.6f}"] for r in rows])
    report+='<h2>대표 내부 간격에서 정상/내포물 힘–변위</h2><img src="reference_force_curves.png" alt="정상과 내포물의 힘 변위 곡선"><p>수치 검사는 유한한 해와 양의 표본 변형 행렬식을 뜻하며 실제 조직 정확도 검증이 아닙니다. P2의 행렬식은 조립 적분점과 요소 꼭짓점에서 검사한 표본이며 요소 내부 전체의 최소값을 보증하지 않습니다. 제외 사례는 부분 곡선을 남기고 최종 강성 비교에 사용하지 않습니다.</p><p>2차 해의 모서리 절점 변위는 fe_coefficients_local_m에 보존했습니다. 기존 꼭짓점 변위만 직선 보간해서 2차 해라고 해석하지 않습니다. 브라우저 기본 백엔드는 P1로 유지했습니다.</p><p><a href="comparison.csv">전체 CSV</a> · <a href="summary.json">설정·해시·수치</a> · <a href="findings.json">요약</a></p></html>'
    quality=f'<h2>이미 계산한 압입 단계의 변형 표본 검사</h2><img src="sampled_deformation_checks.png" alt="깊이별 변형률과 표본 행렬식"><p>P2_native의 전체 사례에서 국소 변형률 텐서 노름 최대 {findings["native_P2_max_sampled_strain"]:.3f}, 표본 행렬식 최소 {findings["native_P2_min_sampled_J"]:.4f}를 관측했습니다. 내부 메시 민감도가 줄어도 미소 변형 가정까지 개선됐다고 볼 수는 없습니다.</p>'
    report=report.replace('<p>2차 해의',quality+'<p>2차 해의')
    (out/'report.html').write_text(report,encoding='utf-8')
    print(json.dumps(findings,indent=2));return findings


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=Path('results/contact_element_order'))
    args=parser.parse_args();build_report(args.out)


if __name__=='__main__':main()
