"""Regenerate preserved SURROGATE results. No FEM results are mixed into these curves."""
from pathlib import Path
import os,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parent;os.chdir(ROOT)
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'font.size':11})
rows=list(csv.DictReader((ROOT/'results/archived_surrogate/curve.csv').open()));steps=sorted({int(r['step']) for r in rows});methods=['early_router','head_model'];priors=['prior','no_prior'];names={'early_router':'판별기 추가 전','head_model':'보존한 0.7대 모델'};colors={'early_router':'#6b7280','head_model':'#d97706'}

def values(method,prior,metric):
 a=np.array([[float(next(r[metric] for r in rows if r['method']==method and r['prior']==prior and int(r['seed'])==seed and int(r['step'])==t)) for t in steps] for seed in range(5)])
 return a.mean(axis=0),a.std(axis=0,ddof=1)

def lines(ax,metric,factor=1.):
 for method in methods:
  for prior in priors:
   mean,sd=values(method,prior,metric);mean*=factor;sd*=factor;label=names[method]+(' · 장기 정보 사용' if prior=='prior' else ' · 장기 정보 없음');style='-' if prior=='prior' else '--';ax.plot(steps,mean,style,color=colors[method],lw=2.3,label=label,marker='o',ms=3,markevery=[0,5,10,20,30,40]);ax.fill_between(steps,mean-sd,mean+sd,color=colors[method],alpha=.07)
 ax.set_xlim(0,40);ax.set_ylim(bottom=0);ax.set_xlabel('실제로 누른 횟수');ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)

footer='보존된 100개 합성 장면 · 시드 5개 · 전체 표면 961점 · 음영: 시드 평균 ± 표준편차 · FEM 아님'
fig,ax=plt.subplots(figsize=(11,6.5));lines(ax,'dice_abn');ax.set_ylim(0,1);ax.set_ylabel('병변 영역 일치도 (Dice)');ax.set_title('기존 0.7대 성능 보존 | SURROGATE 모형',fontsize=20,pad=16);ax.legend(loc='lower right',frameon=False);ax.annotate('40회 Dice 0.717\n장기 정보 사용',(40,.7167660673786442),xytext=(26,.84),fontsize=12,arrowprops=dict(arrowstyle='->',color='#555555'));fig.text(.5,.025,footer,ha='center',fontsize=10);fig.tight_layout(rect=[0,.07,1,1]);fig.savefig(ROOT.parent/'surrogate_dice.png',dpi=190,facecolor='white');plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(13,8.5));fig.suptitle('보존한 기존 모델의 네 지표 | SURROGATE · FEM 아님',fontsize=18)
for ax,(key,title,factor) in zip(axes.flat,[('dice_abn','병변 영역 일치도 (Dice) ↑',1.),('false_alarm_rate','정상 위치 오경보율 (%) ↓',100.),('logE_rmse','강성 추정 오차 (RMSE, log10 Pa) ↓',1.),('clean_fp','정상 장면 오탐률 (%) ↓',100.)]):
 lines(ax,key,factor);ax.set_title(title)
 if key in ['dice_abn','clean_fp']:ax.set_ylim(0,1)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,bbox_to_anchor=(.5,.055),frameon=False);fig.text(.5,.015,footer,ha='center',fontsize=10);fig.tight_layout(rect=[0,.14,1,.95]);fig.savefig(ROOT.parent/'surrogate_four_metrics.png',dpi=190,facecolor='white');plt.close(fig)
print(ROOT.parent)
