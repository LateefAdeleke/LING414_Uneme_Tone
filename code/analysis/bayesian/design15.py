import os,sys,csv,hashlib,json,tempfile
from pathlib import Path
import numpy as np
from collections import Counter
root=Path(sys.argv[1]);out=Path(sys.argv[2])
def read(f):return list(csv.DictReader((root/f).open(encoding='utf-8-sig')))
def write(name,d):
 with (out/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=d[0]);w.writeheader();w.writerows(d)
bad=['v00343','v00561','v00567']
# Sample mode reads only the approved extract. Preserve A/B seeds by skipping C in place.
sample_mode = '--sample' in sys.argv
samples = ['GAB'] if sample_mode else ['GAB','All_C']
scenarios = 'AB' if sample_mode else 'ABC'
if sample_mode:
 sample_path=root/'data/processed/annotated_GAB_220.csv'
 if hashlib.sha256(sample_path.read_bytes()).hexdigest()!='4157a1bc63c275076c3facd7318bc41266cdd0e0f5b84cb07e02314bc3891059':
  raise ValueError('Instructor sample checksum mismatch')
 obs_sample=read('data/processed/annotated_GAB_220.csv')
 frozen={x['vowel_id']:float(x['central_ST']) for x in obs_sample}
 old={x['vowel_id']:float(x['mean_central_hz']) for x in obs_sample}
else:
 metrics=read('phase7_acoustic_comparison_v1/comparison_metrics.csv')
 def track(k):return {x['vowel_id']:float(x['mean_central_hz']) for x in metrics if x['configuration']==k}
 alt=track('display_fixed_step');old=track('original')
 assert set(bad)=={x['vowel_id'] for x in read('phase12C_validation/priority_vowel_manifest.csv') if x['assessment']=='unresolved height'}
 frozen={x['vowel_id']:float(x['central_ST']) for x in read('phase12_analysis/measurements.csv')}
def design(name,sc='A',drop=''):
 if name not in samples or sc not in scenarios: raise ValueError('Unavailable sample or scenario')
 d=obs_sample if sample_mode else read('phase7_models_v1/analysis_'+name+'.csv')
 assert len(set(x['vowel_id'] for x in d))==len(d)==(220 if name=='GAB' else 265)
 for x in d:
  v=x['vowel_id'];assert abs(float(x['central_ST'])-frozen[v])<1e-6
  if v in bad:assert abs(float(x['central_ST'])-12*np.log2(old[v]))<1e-6
 d=[x for x in d if not(sc=='B' and x['vowel_id'] in bad) and x['lexical_item_id']!=drop]
 y=np.array([12*np.log2(alt[x['vowel_id']]) if sc=='C' and x['vowel_id'] in bad else float(x['central_ST']) for x in d])
 def col(k):return np.array([x[k] for x in d])
 l=col('origin')=='L';s=col('position')=='S2'
 X=[np.ones(len(y)),l,s,l&s];labels=['intercept','originL','S2','interaction'];sd=[5,2,2,2]
 for k,ref,scale in [('modifier_type','adjective',2),('speaker_id','GAB',4)]:
  for val in sorted(set(col(k))-{ref}):X.append(col(k)==val);labels.append(val);sd.append(scale)
 X=np.array(X).T.copy()
 assert np.linalg.matrix_rank(X)==len(labels)
 items,i=np.unique(col('lexical_item_id'),return_inverse=True)
 tok,t=np.unique(col('word_token_id'),return_inverse=True)
 assert np.bincount(t).max()==2
 L=np.eye(len(items))[i] if name=='GAB' else np.zeros((len(y),0))
 return y,X,labels,np.array(sd,float),items,i,t,L
def stats(y,t):
 pairs=np.where(np.bincount(t)==2)[0]
 a,b=np.array([np.where(t==k)[0] for k in pairs]).T
 return dict(mean=y.mean(1),SD=y.std(1,ddof=1),minimum=y.min(1),maximum=y.max(1),pair_RMS=np.sqrt(((y[:,a]-y[:,b])**2).mean(1)),below_78=(y<78).sum(1))
def prior():
 rng=np.random.default_rng(15001);rows=[]
 for name in samples:
  y,X,labels,sd,items,i,t,L=design(name)
  for scale in [2,4]:
   sd[[1,3]]=scale;n=5000
   mu=84+rng.normal(size=(n,len(sd)))*sd@X.T
   for ix in ([t,i] if name=='GAB' else [t]):
    mu+=rng.normal(size=(n,max(ix)+1))[:,ix]*rng.normal(0,2,(n,1))
   yp=mu+rng.normal(size=(n,len(y)))*rng.normal(0,2,(n,1))
   vals=stats(yp,t);vals['vowels']=yp.ravel()
   obs=stats(y[None,:],t);obs['vowels']=np.array([np.median(y)])
   for k,z in vals.items():
    lo,m,hi=np.quantile(z,[.025,.5,.975]);rows.append(dict(sample=name,scale=scale,stat=k,observed=obs[k][0],lo=lo,median=m,hi=hi))
    if k in ['SD','vowels']:print(name,scale,k,lo,m,hi)
 write('prior_predictive',rows)
 if not sample_mode: write('acoustic_values',[dict(vowel_id=v,original_Hz=old[v],alternative_Hz=alt[v],original_ST=12*np.log2(old[v]),alternative_ST=12*np.log2(alt[v])) for v in bad])
