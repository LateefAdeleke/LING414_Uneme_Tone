"""Run from the draft folder with Python, NumPy and Matplotlib. Pass the codex folder as argument 1."""
from pathlib import Path
import csv,sys,os,tempfile
os.environ['MPLCONFIGDIR']=tempfile.mkdtemp()
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
base=Path(sys.argv[1])
def get(f):return list(csv.DictReader((base/f).open(encoding='utf-8-sig')))
plt.rcParams.update({'font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.edgecolor':'#798890','text.color':'#152d39','axes.labelcolor':'#152d39'})
colors=['#145b82','#ac481e']
def save(fig,n):
 for ext in ['pdf','png']:fig.savefig('figures/'+n+'.'+ext,dpi=240)
 plt.close(fig)
fig,ax=plt.subplots(figsize=(6.35,2.15));fig.subplots_adjust(left=.22,right=.975,bottom=.25,top=.81)
ax.axvline(0,c='#8a969c',ls='--',lw=.9)
for j,(f,key,label) in enumerate([('phase15_bayesian_analysis/posterior_contrasts.csv','GAB_A2','Gaussian'),('phase16_robust_bayesian/contrasts.csv','TA','Student-t')]):
 rows=[x for x in get(f) if x['run']==key]
 for i,k in enumerate(['S1','S2','S2_minus_S1']):
  a=next(x for x in rows if x['contrast']==k)
  m,l,h=[float(a[x]) for x in ['mean','lower','upper']]
  ax.errorbar(m,2-i+.13-j*.26,xerr=[[m-l],[h-m]],color=colors[j],marker=['o','s'][j],ms=4.5,lw=1.45,capsize=2.5,label=label if not i else None)
ax.set(yticks=[0,1,2],yticklabels=['S2 minus S1','S2','S1'],ylim=(-.43,2.43),xlim=(-1.55,1.55),xlabel='Adjusted contrast (semitones)')
ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False);ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,.99),frameon=False)
save(fig,'posterior_intervals')
fig,axs=plt.subplots(2,2,figsize=(6.35,3.55));fig.subplots_adjust(left=.117,right=.97,top=.815,bottom=.085,hspace=.84,wspace=.39)
rows=get('phase16_robust_bayesian/predictions.csv')
for ax,metric,title in zip(axs.flat,['min','below78','pair_abs_median','pair_abs_max'],['Minimum (ST)','Vowels below 78 ST','Median absolute gap (ST)','Largest absolute gap (ST)']):
 ax.set_title(title,loc='left',fontsize=10,pad=5)
 for j,tag in enumerate(['GA','TA']):
  r=next(x for x in rows if x['run']==tag and x['group']=='all' and x['metric']==metric)
  m,l,h,o=[float(r[k]) for k in ['median','lo','hi','obs']]
  ax.errorbar(m,1-j,xerr=[[m-l],[h-m]],color=colors[j],marker=['o','s'][j],ms=4,lw=1.55,capsize=3)
 ax.axvline(o,color='#20232a',lw=1.3,ls='--')
 ax.set(yticks=[0,1],yticklabels=['T','G'],ylim=(-.65,1.65))
 ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
 ax.xaxis.set_major_locator(MaxNLocator(5,integer=metric=='below78'))
 ax.margins(x=.1)
fig.legend(handles=[Line2D([],[],color=colors[0],marker='o',label='G   Gaussian'),Line2D([],[],color=colors[1],marker='s',label='T   Student-t'),Line2D([],[],color='#20232a',ls='--',label='Observed')],loc='upper center',ncol=3,frameon=False)
save(fig,'predictive_checks')
