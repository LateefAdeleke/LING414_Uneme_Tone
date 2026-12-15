from fit16 import *
os.environ['MPLCONFIGDIR']=tempfile.mkdtemp()
import arviz as az,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t as td
from importlib.metadata import version
pp=[];pars=[];diagn=[];cont=[];cdf={};res=[];direct=[];traces={};chains=[]
def summ(a):
 lo,m,hi=np.quantile(a,[.025,.5,.975])
 return dict(mean=a.mean(),median=m,lower=lo,upper=hi,prob_gt0=(a>0).mean(),mcse_mean=float(az.mcse(a)),mcse_median=float(az.mcse(a,method='quantile',prob=.5)),rhat=float(az.rhat(a)),bulk=float(az.ess(a)),tail=float(az.ess(a,method='tail')))
def check(a):
 return np.quantile(a,[.025,.5,.975])
def diagdict(a):
 ds=az.convert_to_dataset(a)
 return [agg(float(getattr(z,op)()) for z in fun(ds).values()) for fun,agg,op in [(az.rhat,max,'max'),(az.ess,min,'min'),(lambda s:az.ess(s,method='tail'),min,'min')]]
def quantities(a):
 out={'min':a.min(1),'max':a.max(1),'mean':a.mean(1),'SD':a.std(1,ddof=1),'below78':(a<78).sum(1)}
 for q in (1,5,25,50,75,95,99):out['q'+str(q)]=np.percentile(a,q,axis=1)
 return out
for f in sorted(out.glob('*.npz')):
 tag=f.stem;d=np.load(f);rob=tag.startswith('T');sc=str(d['sc']);drop=str(d['drop'])
 y,mask=data(sc,drop);n=mask.sum();Yobs=y[mask];xx=X[mask];ti=t[mask];ii=i[mask]
 paired=np.where(np.bincount(ti)==2)[0]
 a,b=np.array([np.where(ti==k)[0] for k in paired]).T
 active=tag not in ('TC','Tdrop10');depth=11 if tag.endswith('_final') else 10
 z=d['z'];B=z[:,:,:7]*sd;B[:,:,0]+=84
 N=z.shape[0]*z.shape[1]
 base=dict(run=tag,model=tag[0],scenario=sc,omitted=drop,final=active,n=n,items=len(set(ii)),tokens=len(set(ti)),S2_H=int(((xx[:,1]==0)&(xx[:,2]==1)).sum()),seed=int(d['seed']))
 calc={'S1':B[:,:,1],'S2':B[:,:,1]+B[:,:,3],'S2_minus_S1':B[:,:,3]}
 ct=[dict(**base,contrast=k,**summ(v)) for k,v in calc.items()]
 par={k:B[:,:,j] for j,k in enumerate(labels)}
 par.update(scale=d['sigma'],token_SD=d['token'],item_SD=d['lex'])
 if rob:par['nu']=2+d['excess']
 pv=[dict(**base,parameter=k,**summ(v)) for k,v in par.items()]
 pars+=pv;cont+=ct
 raw=dict(z=z,sd_item=d['lex'],sd_token=d['token'],scale=d['sigma'],item_effects=z[:,:,7:]*d['lex'][:,:,None],S2origin=calc['S2'])
 if rob:raw.update(nu=par['nu'],tokens=d['u'])
 rh,be,te=diagdict(raw)
 bf=az.bfmi(d['energy']);dep=np.ceil(np.log2(1+d['num_steps'])).astype(int)
 for c in range(4):chains.append(dict(**base,chain=c+1,bfmi=bf[c],divergences=d['diverging'][c].sum(),max_depth=dep[c].max(),at_cap=(dep[c]==depth).sum(),acceptance=d['accept_prob'][c].mean()))
 diagn.append(dict(**base,draws=N,rhat_max=rh,bulk_min=be,tail_min=te,max_contrast_mcse=max(x['mcse_mean'] for x in ct),BFMI_min=bf.min(),divergences=d['diverging'].sum(),depth_limit=depth,depth_max=dep.max(),at_cap=(dep==depth).sum(),max_steps=d['num_steps'].max()))
 print(tag,round(rh,4),int(be),int(te),int(d['diverging'].sum()),flush=True)
 if not active or drop:continue
 rng=np.random.default_rng(int(d['seed'])+29000)
 loc=B.reshape(N,7)@xx.T
 def flat(k):return d[k].reshape(-1,1)
 sig=flat('sigma')
 noise=(rng.standard_t(flat('excess')+2,size=loc.shape) if rob else rng.normal(size=loc.shape))*sig
 yp=loc+flat('lex')*rng.normal(size=(N,len(items)))[:,ii]+flat('token')*rng.normal(size=(N,len(tok)))[:,ti]+noise
 # Shared projection removes fixed and paired-token level structure, using only within-token differences.
 dx=xx[a]-xx[b]
 Q=np.eye(len(a))-dx@np.linalg.pinv(dx)
 assert np.all(ii[a]==ii[b])
 def measures(v):
  diff=v[:,b]-v[:,a]
  centered=diff@Q/np.sqrt(2)
  return dict(pair_RMS=np.sqrt(np.mean(diff**2,axis=1)),pair_abs_median=np.median(abs(diff),axis=1),pair_abs_max=abs(diff).max(1),resid_RMS=np.sqrt((centered**2).sum(1)/np.trace(Q)),resid_MAD=np.median(abs(centered-np.median(centered,axis=1)[:,None]),axis=1),**quantities(v))
 def record(group,obs0,rep):
  for k,r in rep.items():
   o=obs0[k][0];lo,mid,hi=check(r)
   pp.append(dict(**base,group=group,metric=k,obs=o,lo=lo,median=mid,hi=hi,P_le=(r<=o).mean(),P_ge=(r>=o).mean(),inside=bool(lo<=o<=hi)))
 record('all',measures(Yobs[None,:]),measures(yp))
 record('all',{'above93':np.array([(Yobs>93).sum()])},{'above93':(yp>93).sum(1)})
 for pos in range(2):
  for ori in range(2):
   idx=(xx[:,1]==ori)&(xx[:,2]==pos)
   record('S'+str(pos+1)+'HL'[ori],quantities(Yobs[None,idx]),quantities(yp[:,idx]))
 if sc=='A':
  grid=np.linspace(68,102,171)
  cdf[tag]=(grid,np.array([(Yobs<=v).sum() for v in grid]),np.array([check((yp<=v).sum(1)) for v in grid]))
  traces[tag]=[yp.min(1),(yp<78).sum(1),yp.max(1),abs(yp[:,a]-yp[:,b]).max(1)]
  for h in bad:
   j=next(j for j,x in enumerate(obs) if x['vowel_id']==h)
   direct.append(dict(run=tag,vowel_id=h,observed=Yobs[j],P_rep_le_obs=(yp[:,j]<=Yobs[j]).mean()))
assert len(diagn)==(11 if sample_mode else 14)
write('diagnostics',diagn);write('chains',chains);write('parameters',pars);write('predictions',pp);write('case_checks',direct)
main=[x for x in cont if x['final'] and not x['omitted']]
write('contrasts',main)
p15=(read('results/tables/phase15_posterior_contrasts.csv')+read('results/tables/phase15_lexical_influence.csv')) if sample_mode else read('phase15_bayesian_analysis/posterior_contrasts.csv')+read('phase15_bayesian_analysis/lexical_influence.csv')
def find(rows,model,sc,k):
 return next(x['mean'] for x in rows if x['model']==model and x['scenario']==sc and x['contrast']==k)
def oldmean(x):
 return next((float(u['mean']) for u in p15 if u['sample']=='GAB' and u['scenario']==x['scenario'] and u['prior_SD']=='2' and u['contrast']==x['contrast'] and u['omitted']==x['omitted']),None)
write('acoustic_sensitivity',[dict(**x,phase15_mean=oldmean(x),shift_vs_phase15=x['mean']-oldmean(x),shift_vs_G=x['mean']-find(main,'G',x['scenario'],x['contrast']),shift_vs_A=x['mean']-find(main,x['model'],'A',x['contrast'])) for x in main])
write('lexical_and_recording_sensitivity',[dict(**x,phase15_deletion_mean=oldmean(x),shift_vs_TA=x['mean']-find(main,'T','A',x['contrast'])) for x in cont if x['final'] and x['omitted']])
write('initial_fit_checks',[x for x in cont if not x['final']])
fig,axs=plt.subplots(2,2,figsize=(11,6.7),layout='constrained')
for col,(tag,c) in enumerate([('GA','#166791'),('TA','#a95727')]):
 grid,o,q=cdf[tag]
 for row in [0,1]:
  ax=axs[row,col];ax.fill_between(grid,q[:,0],q[:,2],color=c,alpha=.22,label='95% predictive band')
  ax.plot(grid,q[:,1],color=c,label='Predictive median');ax.step(grid,o,where='post',color='#202833',label='Observed')
  if not row:ax.set_title(['Gaussian','Student-t'][col]);ax.set_xlim(68,98)
  else:ax.set(xlim=(68,81),ylim=(-.3,10),xlabel='Threshold (ST)');ax.axvline(78,ls=':',color='#444')
  if not col:ax.set_ylabel('Cumulative vowel count')
  if row==0 and col==0:ax.legend(fontsize=8)
fig.suptitle('GAB A   /   Overall distribution and lower tail')
fig.savefig(out/'cumulative.png',dpi=150);plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(11,6.5),layout='constrained')
for j,(key,title) in enumerate(zip(['min','below78','max','pair_abs_max'],['Minimum (ST)','Number below 78 ST','Maximum (ST)','Largest paired gap (ST)'])):
 ax=axs.flat[j]
 for tag,c in [('GA','#166791'),('TA','#a95727')]:
  v=traces[tag][j];s=np.sort(v);ax.plot(s,np.arange(1,len(s)+1)/len(s),label=tag[0],color=c,lw=2)
 o=next(x['obs'] for x in pp if x['group']=='all' and x['metric']==key and x['run']=='GA')
 ax.axvline(o,color='black',ls='--',label='Observed');ax.set_title(title)
 pooled=np.concatenate([traces['GA'][j],traces['TA'][j]])
 lo,hi=np.quantile(pooled,[.01,.99]);ax.set_xlim(min(o,lo)-.5,max(o,hi)+.5);ax.set_ylabel('Cumulative probability')
 if j==0:ax.legend()
fig.suptitle('Predictive distributions of dataset summaries   /   Scenario A')
fig.savefig(out/'tail_checks.png',dpi=150);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(10,4.2),layout='constrained',sharey=True)
for ax,k in zip(axes,calc):
 for j,tag in enumerate(['TC_final','GC','TB','GB','TA','GA'][-2*len(scenarios):]):
  u=next(x for x in main if x['run']==tag and x['contrast']==k)
  color='#166791' if tag[0]=='G' else '#a95727'
  ax.plot([u['lower'],u['upper']],[j,j],color=color);ax.scatter(u['mean'],j,color=color)
 ax.set_yticks(range(2*len(scenarios)),['T C','G C','T B','G B','T A','G A'][-2*len(scenarios):]);ax.axvline(0,ls=':',color='gray');ax.set_title(k.replace('_',' '));ax.set_xlabel('Semitones')
fig.suptitle('L minus H   /   Posterior means and 95% credible intervals')
fig.savefig(out/'intervals.png',dpi=150)
(out/'versions.txt').write_text(sys.version+'\n'+'\n'.join(k+'=='+version(k) for k in ['numpyro','jax','jaxlib','arviz','numpy','scipy','matplotlib','pandas','xarray','ml_dtypes','xarray-einstats']))
