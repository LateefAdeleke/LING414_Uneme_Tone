from design15 import *
os.environ['MPLCONFIGDIR']=tempfile.mkdtemp()
import arviz as az,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import importlib.metadata as im
rows=[];diagn=[];pp=[];params=[];draws={};preds={}
def summ(a):
 l,m,h=np.quantile(a,[.025,.5,.975])
 return dict(mean=a.mean(),median=m,lower=l,upper=h,sd=a.std(ddof=1),P_positive=(a>0).mean(),P_negative=(a<0).mean(),rhat=float(az.rhat(a)),bulk=float(az.ess(a)),tail=float(az.ess(a,method='tail')),MCSE=float(az.mcse(a)))
for file in sorted(out.glob('*.npz')):
 d=np.load(file);name,sc,drop=map(lambda k:str(d[k]),['name','scenario','drop']);scale=int(d['scale'])
 y,X,labels,sd,items,i,t,L=design(name,sc,drop)
 sd[[1,3]]=scale
 z=d['z'];b=z[:,:,:len(sd)]*sd;b[:,:,0]+=84
 assert z.shape[:2]==(4,1250)
 run=file.stem
 info=dict(run=run,sample=name,scenario=sc,prior_SD=scale,omitted=drop,n=len(y),items=len(items),tokens=max(t)+1,S2_H=int(((X[:,1]==0)&(X[:,2]==1)).sum()))
 vals={k:b[:,:,j] for j,k in enumerate(labels)}
 vals.update(sigma=d['sigma'],token_SD=d['token'])
 if name=='GAB':
  vals['item_SD']=d['lex']
  for j,l in enumerate(design('GAB')[4]):
   if l!=drop:
    vals['z_'+l]=z[:,:,len(sd)+j];vals['effect_'+l]=z[:,:,len(sd)+j]*d['lex']
 par=[dict(**info,parameter=k,**summ(v)) for k,v in vals.items()]
 params+=par
 delta={'S1':b[:,:,1],'S2':b[:,:,1]+b[:,:,3],'S2_minus_S1':b[:,:,3]}
 ctr=[dict(**info,contrast=k,**summ(v)) for k,v in delta.items()];rows+=ctr
 checks=par+ctr
 diagn.append(dict(**info,rhat_max=max(x['rhat'] for x in checks),bulk_min=min(x['bulk'] for x in checks),tail_min=min(x['tail'] for x in checks),divergences=int(d['diverging'].sum()),depth10=int((d['num_steps']>=1023).sum()),max_steps=d['num_steps'].max(),BFMI_min=min(az.bfmi(d['energy'])),acceptance=d['accept_prob'].mean()))
 if drop:continue
 draws[run]=delta
 rng=np.random.default_rng(int(d['seed'])+10000);n=5000
 yp=b.reshape(n,-1)@X.T+rng.normal(size=(n,len(y)))*d['sigma'].reshape(-1,1)
 for ix,key in [(t,'token')]+([(i,'lex')] if name=='GAB' else []):
  yp+=rng.normal(size=(n,max(ix)+1))[:,ix]*d[key].reshape(-1,1)
 obs=stats(y[None,:],t);rep=stats(yp,t)
 for p in [0,1]:
  for l in [0,1]:
   mask=(X[:,1]==l)&(X[:,2]==p);lab='S'+str(1+p)+'HL'[l]
   obs[lab]=np.array([y[mask].mean()]);rep[lab]=yp[:,mask].mean(1)
 for k,a in rep.items():
  lo,m,hi=np.quantile(a,[.025,.5,.975])
  pp.append(dict(**info,metric=k,observed=obs[k][0],lower=lo,median=m,upper=hi,P_rep_ge_obs=(a>=obs[k][0]).mean()))
 preds[run]=(obs,rep)
assert len(diagn)==(19 if sample_mode else 27)
write('diagnostics',diagn);write('parameter_summary',params);write('predictive_checks',pp)
main=[x for x in rows if not x['omitted']]
write('posterior_contrasts',main)
def base(x,sc,scale):return next(u['mean'] for u in main if u['scenario']==sc and u['prior_SD']==scale and u['sample']==x['sample'] and u['contrast']==x['contrast'])
write('acoustic_sensitivity',[dict(**x,shift_from_A=x['mean']-base(x,'A',x['prior_SD'])) for x in main])
write('prior_sensitivity',[dict(**x,shift_from_SD2=x['mean']-base(x,x['scenario'],2)) for x in main if x['prior_SD']==4])
write('lexical_influence',[dict(**x,shift_from_full=x['mean']-base(x,'A',2)) for x in rows if x['omitted']])
for name in samples:
 fig,axs=plt.subplots(len(scenarios),4,figsize=(12,6.6),layout='constrained')
 for j,s in enumerate(scenarios):
  obs,rep=preds[name+'_'+s+'2']
  for ax,key in zip(axs[j],['SD','minimum','maximum','pair_RMS']):
   a=rep[key];ax.hist(a,bins=40,color='#247b91');ax.axvline(obs[key][0],color='#b03717',lw=2.2)
   if j==0:ax.set_title(key.replace('_',' '))
   if ax==axs[j,0]:ax.set_ylabel('Scenario '+s)
   ax.set_yticks([]);ax.spines[['top','right','left']].set_visible(False)
 fig.suptitle(name+'   |   Replicated datasets (blue) and observations (red) in ST   |   2 ST prior')
 fig.savefig(out/(name+'_PPC.png'),dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(11,5),sharey=True,layout='constrained')
for ax,ct in zip(axes,['S1','S2','S2_minus_S1']):
 ax.axvline(0,color='#777',ls=':')
 rr=[a for a in main if a['contrast']==ct][::-1]
 for j,r in enumerate(rr):
  c='#007187' if r['prior_SD']==2 else '#b25c28'
  ax.plot([r['lower'],r['upper']],[j,j],color=c);ax.scatter(r['mean'],j,color=c,s=24)
 ax.set_yticks(range(len(rr)),[x['run'] for x in rr]);ax.set_title(ct.replace('_',' '));ax.set_xlabel('Semitones')
fig.suptitle('L minus H   |   Posterior means and 95% intervals   |   Final digit = prior SD')
fig.savefig(out/'contrast_intervals.png',dpi=160)
(out/'versions.txt').write_text(sys.version+'\n'+'\n'.join(k+'=='+im.version(k) for k in ['numpyro','jax','jaxlib','arviz','numpy','scipy','matplotlib','pandas','xarray','ml_dtypes','xarray-einstats']))
