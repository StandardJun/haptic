"""Postprocess saved contact studies; no new equilibrium solutions.

python -X utf8 -m contact.contact_diagnosis_report --out results/contact_mesh_diagnosis
"""
from __future__ import annotations
import argparse
import hashlib
import html
import json
from pathlib import Path
import numpy as np
from contact.fem import _frame
from contact.view_fem import boundary_faces
from contact.verify_organ import save_table


def sampled_surface_penetration(data):
    """Check edge midpoints/centroids against the solver's linearized obstacle.

    Uses reference x/y and displaced z, consistently with the current contact
    model. This is a sampled check, NOT a certified maximum over every triangle.
    """
    metadata=json.loads(str(data["metadata"]))
    radius=metadata["config"]["fem"]["probe_radius_m"]
    Q=_frame(data["probe_normal"])
    xyz=(data["vertices_m"]-data["probe_origin_m"]) @ Q
    u=data["displacement_m"][-1] @ Q
    faces,_=boundary_faces(data["tetrahedra"])
    bary=np.array([[1/3,1/3,1/3],[.5,.5,0],[0,.5,.5],[.5,0,.5]])
    samples=np.einsum("ki,fij->fkj",bary,xyz[faces]).reshape(-1,3)
    motion=np.einsum("ki,fij->fkj",bary,u[faces]).reshape(-1,3)
    radial2=np.sum(samples[:,:2]**2,axis=1)
    keep=radial2<radius**2
    sphere=radius-np.sqrt(radius**2-radial2[keep])
    initial_gap=sphere-samples[keep,2]
    loaded_gap=initial_gap-data["depth_m"][-1]-motion[keep,2]
    return {"sampled_initial_penetration_mm":float(max(0.,-initial_gap.min())*1000),
            "sampled_loaded_penetration_mm":float(max(0.,-loaded_gap.min())*1000),
            "checked_surface_samples":int(keep.sum())}


def table(headers,rows):
    def tr(tag,row):return '<tr>'+''.join(f'<{tag}>{html.escape(str(v))}</{tag}>' for v in row)+'</tr>'
    return '<div class="scroll"><table>'+tr('th',headers)+''.join(tr('td',r) for r in rows)+'</table></div>'


def build_report(out):
    s=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    rows=s['rows']
    groups=['volume_field','probe_volume','inclusion_grid','focused_surface']
    for r in rows:
        with np.load(out/'cases'/r['case']/'states.npz',allow_pickle=False) as d:
            r.update(sampled_surface_penetration(d))
            r['candidate_nodes']=len(d['contact_points_m'])
    changes={}
    for group in groups:
        changes[group]={}
        for kind in ('normal','inclusion'):
            a=[r for r in rows if r['study']==group and r['material']==kind][-2:]
            changes[group][kind]={metric:abs(a[-1][metric]/a[-2][metric]-1) for metric in ('peak_force_N','E_app_Pa')}
    fixed_ok=len({r['fixed_coordinate_hash'] for r in rows})==1
    interior_ok=all(len({r['candidate_coordinate_hash'] for r in rows if r['study']==g})==1 for g in groups[:-1])
    if not fixed_ok or not interior_ok:raise ValueError('Control coordinates changed')
    findings={'last_step_relative_changes':changes,'same_support_coordinates':fixed_ok,
              'same_contact_candidates_in_interior_studies':interior_ok,
              'excluded_cases':s.get('excluded_cases',[]),'rows':rows,
              'report_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'findings.json').write_text(json.dumps(findings,indent=2),encoding='utf-8')
    keys=list(dict.fromkeys(k for r in rows for k in r))
    save_table(out/'contact_checks.csv',[{k:r.get(k,'') for k in keys} for r in rows])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(out/'footprints.npz') as archive:grids=dict(archive)
    selected=[r for r in rows if r['material']=='inclusion' and r['study'] in ('contact_constraints','focused_surface')]
    fig,axes=plt.subplots(1,len(selected),figsize=(4*len(selected),4),constrained_layout=True,squeeze=False)
    vmax=max(grids[r['case']].max() for r in selected)*100
    for ax,r in zip(axes[0],selected):
        im=ax.imshow(grids[r['case']].T*100,origin='lower',extent=(-5,5,-5,5),vmin=0,vmax=vmax,cmap='magma')
        label='Wide h=0.5 mm' if r['study']=='contact_constraints' else f"Local h={r['value']*1000:g} mm"
        ax.set(title=f"{label}\n{r['active_nodes']} active nodes",xlabel='Probe x [mm]',ylabel='Probe y [mm]')
    fig.colorbar(im,ax=list(axes[0]),label='Total force share per 1 mm bin [%]')
    fig.savefig(out/'focused_footprints.png',dpi=150);plt.close(fig)
    focused=[r for r in rows if r['study']=='focused_surface']
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for kind in ('normal','inclusion'):
        a=[r for r in focused if r['material']==kind];x=[r['value']*1000 for r in a]
        for ax,key,scale,label in zip(axes,('peak_force_N','sampled_loaded_penetration_mm','solve_seconds'),(1000,1,1),('Force [mN]','Sampled between-node penetration [mm]','Solve time [s]')):
            ax.plot(x,[r[key]*scale for r in a],'o-',label=kind);ax.set(xlabel='Local surface spacing [mm]',ylabel=label);ax.grid(alpha=.25);ax.legend()
    fig.savefig(out/'focused_contact_checks.png',dpi=150);plt.close(fig)
    report='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>접촉·내부 메시 원인 분리</title><style>body{font:16px system-ui;line-height:1.75;max-width:1400px;margin:25px auto;padding:20px}img{width:100%}table{border-collapse:collapse;min-width:900px;width:100%;font-size:14px}th,td{border-bottom:1px solid #ddd;padding:9px;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#edf4f8}.scroll{overflow-x:auto}.note{padding:18px;background:#fff4df}h2{margin-top:35px}</style><h1>접촉·내부 메시 원인 분리</h1><p>AMOS 간 원본 598번 · 압입 0–0.5 mm · 재료/고정 조건 유지 · 모든 유효 비교에서 접촉 후보를 전부 사용합니다. 내부 비교의 표면·접촉 후보 좌표와 전체 비교의 고정점 좌표는 해시가 같았습니다.</p>'''
    report+='<p class="note">접촉 후보를 일부 줄인 1.5 mm 진단에서는 요소 1개가 뒤집혀 실패했습니다. 사용자 확인 후 유효 결과에서 제외하고 원시 파일을 보존했습니다. 이 결과를 시뮬레이터의 개선안으로 사용하지 않습니다.</p>'
    report+='<h2>마지막 두 단계의 변화 요약</h2>'+table(['독립 비교','힘 변화 최대 [%]','겉보기 E 변화 최대 [%]'],
        [[label,f"{max(v['peak_force_N'] for v in changes[g].values())*100:.2f}",f"{max(v['E_app_Pa'] for v in changes[g].values())*100:.2f}"]
         for g,label in zip(groups,('배경 체적 목표 크기','프로브 아래 내부 기준점','내포물 격자','접촉부 국소 표면 간격'))])
    max_strain=max(r['max_strain_frobenius'] for r in rows)
    report+=f'<p>접촉부 국소 비교의 마지막 두 단계는 비교용 5% 범위 안으로 들어왔지만, 프로브 아래 내부 메시에는 약 7%의 민감도가 남았습니다. 유효 비교의 국소 변형률 텐서 노름 최댓값은 {max_strain:.3f}이므로 미소 변형 가정도 추가 검사가 필요합니다. 전체 모델의 수렴이나 실제 장기 정확도가 확보됐다는 뜻은 아닙니다.</p>'
    for group,title in zip(groups,('1. 배경 체적 목표 크기만 변경','2. 프로브 아래 내부 기준점 간격만 변경','3. 내포물 격자 간격만 변경','4. 접촉부 반경 3 mm의 표면 간격만 변경')):
        report+=f'<h2>{title}</h2>'
        a=[r for r in rows if r['study']==group]
        report+=table(['설정값 [mm / 분할 수]','재료','사면체 수','접촉 후보','활성 접촉점','힘 [mN]','겉보기 E [kPa]','면 사이 침투 표본 [mm]','해석 [s]'],
                      [[f"{r['value']*(1 if group=='inclusion_grid' else 1000):g}",r['material'],r['elements'],r['candidate_nodes'],r['active_nodes'],f"{r['peak_force_N']*1000:.5f}",f"{r['E_app_Pa']/1000:.5f}",f"{r['sampled_loaded_penetration_mm']:.6f}",f"{r['solve_seconds']:.2f}"] for r in a])
        report+='<p>마지막 두 설정의 변화: '+'; '.join(f"{kind}: 힘 {v['peak_force_N']*100:.2f}%, E {v['E_app_Pa']*100:.2f}%" for kind,v in changes[group].items())+'</p>'
    report+='<img src="separated_studies.png" alt="원인별 독립 비교"><h2>접촉부 집중 세분화의 반력 분포와 비용</h2><img src="focused_footprints.png" alt="동일 격자 반력 비중"><img src="focused_contact_checks.png" alt="국소 해상도와 힘, 면 침투, 계산 시간"><p>반력 그림은 고정 1 mm 격자에 들어간 전체 힘의 비중이며 압력(Pa)이 아닙니다. 면 침투는 기존 선형화 접촉 모델과 동일한 기준 좌표에서 삼각형 중심·변 중점을 검사한 표본값입니다. 면 전체의 최대 관통량을 보증하는 값은 아닙니다.</p><p>A의 원본 표면 모양은 바꾸지 않았고, 작은 수치 변화가 실제 장기 정확도를 보증하지도 않습니다. 이번 설정으로 브라우저의 기본 메시를 자동 변경하지 않았습니다.</p><p><a href="contact_checks.csv">전체 수치 CSV</a> · <a href="findings.json">검사와 해시</a> · <a href="excluded_cases.json">실패 조건</a></p></html>'
    (out/'report.html').write_text(report,encoding='utf-8')
    print(json.dumps(changes,indent=2))
    return findings


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=Path('results/contact_mesh_diagnosis'))
    args=parser.parse_args();build_report(args.out)


if __name__=='__main__':main()
