"""Reproducible four-metric PNGs; per-scene paired comparisons, fixed evaluation."""
from pathlib import Path
import argparse,csv,json,hashlib
import numpy as np

METRICS=[('dice','병변 영역 일치도 (Dice) ↑',1.),('false_alarm_rate','정상 부위 오경보율 (%) ↓',100.),('logE_rmse','강성 추정 오차 (RMSE, log10 Pa) ↓',1.),('clean_scene_false_positive','정상 조직 모형의 오탐률 (%) ↓',100.)]

def phase_label(phase):
 return {'fresh_holdout':'새 독립 장면 평가',
         'previous100_recheck':'기존 100개 장면 재평가 · 새 독립 검증 아님'}.get(phase,'개발 실험 · 최종 평가 아님')

def method_names(baseline,candidate):
 return {baseline:'직전 모델' if baseline=='current_frozen' else '기존 방법',
         candidate:'초반 우선형' if candidate=='early_area' else '개선 방법'}

def scene_values(rows,method,prior,step,metric):
 chosen=[r for r in rows if r['method']==method and r['prior']==prior and int(r['step'])==step];groups={}
 for r in chosen:
  n=int(r['n_gt_abnormal'])
  if metric in ['dice','detected'] and n==0:continue
  if metric=='clean_scene_false_positive' and n>0:continue
  groups.setdefault(int(r['scene_id']),[]).append(float(r[metric]))
 return {s:float(np.mean(v)) for s,v in groups.items()}

def interval(values,rng):
 a=np.asarray(list(values.values()),float)
 if not len(a):raise ValueError('Empty metric population')
 boot=a[rng.integers(0,len(a),(5000,len(a)))].mean(axis=1);return float(a.mean()),*map(float,np.quantile(boot,[.025,.975]))

def build(result,out,baseline,candidate):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.font_manager import FontProperties
 from matplotlib.ticker import MaxNLocator
 out=Path(out);out.mkdir(parents=True,exist_ok=False);result=Path(result);rows=list(csv.DictReader((result/'metrics.csv').open()));manifest=json.loads((result/'manifest.json').read_text());font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
 if font.exists():plt.rcParams['font.family']=FontProperties(fname=str(font)).get_name()
 plt.rcParams.update({'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 methods=[baseline,candidate];names=method_names(baseline,candidate);colors={baseline:'#35698d',candidate:'#cf6c23'};priors=manifest['prior_names'];steps=sorted(set(int(r['step']) for r in rows));phase=manifest['phase'];fresh=phase=='fresh_holdout';badge=phase_label(phase);n=len(manifest['scene_ids']);seed_count=len(manifest['seeds']);rng=np.random.default_rng(2026112844);summaries={};comparisons=[]
 for prior in priors:
  for step in steps:
   for metric,_,factor in METRICS+[('detected','5회 안에 병변을 찾은 비율 (%) ↑',100.)]:
    for method in methods:
     values=scene_values(rows,method,prior,step,metric);summaries[(method,prior,step,metric)]=interval(values,rng)
    a=scene_values(rows,baseline,prior,step,metric);b=scene_values(rows,candidate,prior,step,metric)
    if set(a)!=set(b):raise ValueError('Paired methods use different scenes')
    diff={s:b[s]-a[s] for s in a};estimate,lo,hi=interval(diff,rng);comparisons.append(dict(prior=prior,step=step,metric=metric,candidate_minus_baseline=estimate,paired_scene_CI95=[lo,hi],n_independent_scenes=len(diff)))
 fig,axes=plt.subplots(2,2,figsize=(13,8.8));fig.suptitle(f'기존 방법과 개선 방법 비교 | {badge}',fontsize=18,y=.985)
 for ax,(metric,title,factor) in zip(axes.flat,METRICS):
  for prior in priors:
   for method in methods:
    values=np.array([summaries[method,prior,t,metric] for t in steps]);label=names[method]+(' · 장기 정보 사용' if prior=='prior' else ' · 장기 정보 없음');style='-' if prior=='prior' else '--';ax.plot(steps,values[:,0]*factor,style,color=colors[method],lw=2,marker='o',ms=3,label=label);ax.fill_between(steps,values[:,1]*factor,values[:,2]*factor,color=colors[method],alpha=.055)
  ax.set_title(title,pad=10);ax.set_xlabel('실제로 누른 횟수');ax.grid(alpha=.2);ax.set_xlim(min(steps),max(steps));ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=6));ax.yaxis.set_major_locator(MaxNLocator(nbins=5));ax.set_ylim(bottom=0)
  if metric=='dice':ax.set_ylim(0,1)
  if metric=='clean_scene_false_positive':ax.set_ylim(0,max(1,ax.get_ylim()[1]))
  identical=all(abs(summaries[baseline,pr,t,metric][0]-summaries[candidate,pr,t,metric][0])<1e-12 for pr in priors for t in steps)
  if identical:ax.text(.98,.95,'두 모델의 결과가 같아 선이 겹침',transform=ax.transAxes,ha='right',va='top',fontsize=9,color='#555555')
 handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,bbox_to_anchor=(.5,.045),frameon=False);fig.text(.5,.013,f'조직 모형 {n}개 · 각 방법 {seed_count}회 반복 · 동일한 전체 표면 225점 평가 · 음영: 장면 기준 95% 구간',ha='center',fontsize=10);fig.tight_layout(rect=[0,.12,1,.95]);fig.savefig(out/'four_metrics.png',dpi=190,facecolor='white');plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,5.8));positions=np.arange(len(priors));width=.33
 for j,method in enumerate(methods):
  values=np.array([summaries[method,pr,5,'detected'] for pr in priors])*100;centers=positions+(j-.5)*width;ax.bar(centers,values[:,0],width,color=colors[method],label=names[method]);ax.errorbar(centers,values[:,0],yerr=np.c_[values[:,0]-values[:,1],values[:,2]-values[:,0]].T,fmt='none',ecolor='#444444',capsize=4)
  for x,value,upper in zip(centers,values[:,0],values[:,2]):ax.text(x,upper+2,f'{value:.1f}%',ha='center',fontweight='bold',fontsize=13)
 ax.set_xticks(positions,['장기 정보 사용' if p=='prior' else '장기 정보 없음' for p in priors]);ax.set_ylim(0,100);ax.set_ylabel('병변이 있는 조직 모형 중 찾은 비율 (%)');ax.set_title(f'첫 5회 안에 병변을 찾은 비율\n{badge}',fontsize=16,pad=15);ax.legend(frameon=False);ax.yaxis.grid(alpha=.2);ax.set_axisbelow(True);fig.text(.5,.02,'병변 영역과 예측 영역이 한 점 이상 겹치면 탐지 · 오경보율은 별도 지표로 함께 평가',ha='center',fontsize=9);fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(out/'detection_within5.png',dpi=190,facecolor='white');plt.close(fig)
 summary_rows=[]
 for prior in priors:
  for method in methods:
   summary_rows.append(dict(method=method,prior=prior,values={str(t):{k:summaries[method,prior,t,k][0] for k in ['dice','detected','false_alarm_rate','logE_rmse','clean_scene_false_positive']} for t in [5,10,20,30,40] if t in steps}))
 guards=[]
 for prior in priors:
  for t in [5,40]:
   for metric,_,_ in METRICS:
    delta=summaries[candidate,prior,t,metric][0]-summaries[baseline,prior,t,metric][0];guards.append(dict(prior=prior,step=t,metric=metric,nonworse=bool(delta>=-1e-12 if metric=='dice' else delta<=1e-12)))
 metadata=dict(result_path=str(result.resolve()),metrics_sha256=hashlib.sha256((result/'metrics.csv').read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256((result/'manifest.json').read_bytes()).hexdigest(),phase=phase,independent_fresh_phase=fresh,n_scene=n,seeds=manifest['seeds'],summary=summary_rows,paired_comparisons=comparisons,point_estimate_guards=guards,all_four_nonworse_5and40=all(g['nonworse'] for g in guards))
 (out/'figures_manifest.json').write_text(json.dumps(metadata,indent=2));build_dice_only(result,out/'dice_vs_contacts.png',baseline,candidate);return metadata

def build_dice_only(result,out_file,baseline='latest_baseline',candidate='curve_staged154'):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.font_manager import FontProperties
 result=Path(result);rows=list(csv.DictReader((result/'metrics.csv').open()));manifest=json.loads((result/'manifest.json').read_text());font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
 if font.exists():plt.rcParams['font.family']=FontProperties(fname=str(font)).get_name()
 plt.rcParams['axes.unicode_minus']=False;steps=sorted(set(int(r['step']) for r in rows));rng=np.random.default_rng(2026112844);fig,ax=plt.subplots(figsize=(10.8,6.6))
 names=method_names(baseline,candidate);inset=ax.inset_axes([.66,.58,.30,.34]) if manifest['phase']=='previous100_recheck' else None
 for method,color,label in [(baseline,'#35698d',names[baseline]),(candidate,'#ce6b23',names[candidate])]:
  for prior,style,plabel in [('prior','-','장기 정보 사용'),('no_prior','--','장기 정보 없음')]:
   a=np.array([interval(scene_values(rows,method,prior,t,'dice'),rng) for t in steps]);ax.plot(steps,a[:,0],style,color=color,label=f'{label} / {plabel}',lw=2.6,marker='o',ms=4);ax.fill_between(steps,a[:,1],a[:,2],color=color,alpha=.075)
   if inset is not None:
    early=np.asarray(steps)<=10;inset.plot(np.asarray(steps)[early],a[early,0],style,color=color,lw=1.7,marker='o',ms=2.5)
 ax.set_title('누른 횟수에 따른 병변 영역 일치도 (Dice)',fontsize=19,pad=17);ax.set_xlabel('실제로 누른 횟수',fontsize=14);ax.set_ylabel('Dice · 높을수록 좋음',fontsize=14);ax.set_xlim(0,40);ax.set_ylim(0,1);ax.set_xticks([0,5,10,20,30,40]);ax.grid(alpha=.22);ax.spines[['top','right']].set_visible(False);ax.legend(loc='upper left',frameon=False,fontsize=11)
 if inset is not None:inset.set_title('첫 10회 확대',fontsize=10);inset.set_xlim(0,10);inset.set_ylim(bottom=0);inset.set_xticks([0,5,10]);inset.tick_params(labelsize=8);inset.grid(alpha=.2)
 label=phase_label(manifest['phase'])
 fig.text(.5,.03,f"{label} | 조직 모형 {len(manifest['scene_ids'])}개 · 각 {len(manifest['seeds'])}회 반복",ha='center',fontsize=11);fig.tight_layout(rect=[0,.07,1,1]);fig.savefig(out_file,dpi=190,facecolor='white');plt.close(fig)


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--results',required=True);ap.add_argument('--out',required=True);ap.add_argument('--baseline',default='latest_baseline');ap.add_argument('--candidate',required=True);args=ap.parse_args();d=build(args.results,args.out,args.baseline,args.candidate);print('4METRIC GUARDS',d['all_four_nonworse_5and40'])
if __name__=='__main__':main()
