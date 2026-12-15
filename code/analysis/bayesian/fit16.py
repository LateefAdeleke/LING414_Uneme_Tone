import os,sys
from pathlib import Path
root=Path(sys.argv[1])
sys.dont_write_bytecode=True

from design15 import *
from fit15 import model as gaussian,gram,nr,jax,jn,dist,MCMC,NUTS
nr.set_host_device_count(4)
source=root/'phase15_bayesian_analysis'
for line in ([] if sample_mode else (source/'sources.sha256').read_text().splitlines()):
 h,f=line.split('  ');assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
obs=obs_sample if sample_mode else read('phase7_models_v1/analysis_GAB.csv')
Y,X,labels,sd,items,i,t,L=design('GAB')
tok=np.unique([x['word_token_id'] for x in obs])
assert len(items)==15 and len(tok)==125
def data(sc,drop):
 y=Y.copy()
 keep=np.array([not(sc=='B' and x['vowel_id'] in bad) and drop not in [x['lexical_item_id'],x['recording_id']] for x in obs])
 if sc=='C':
  for j,x in enumerate(obs):
   if x['vowel_id'] in bad:y[j]=12*np.log2(alt[x['vowel_id']])
 if not drop:assert np.allclose(y[keep],design('GAB',sc)[0])
 assert np.linalg.matrix_rank(X[keep])==X.shape[1]
 return y,keep
def robust(y,Xs,idx,tid,mask):
 z=nr.sample('z',dist.Normal(0,1).expand([22]).to_event(1))
 token=nr.sample('token',dist.HalfNormal(2.))
 sigma=nr.sample('sigma',dist.HalfNormal(2.))
 lex=nr.sample('lex',dist.HalfNormal(2.))
 u=nr.sample('u',dist.Normal(0,token).expand([125]).to_event(1))
 nu=2+nr.sample('excess',dist.Exponential(.1))
 mu=Xs@z[:7]+lex*z[7:][idx]+u[tid]
 nr.sample('observations',dist.StudentT(nu,mu,sigma).mask(mask),obs=y)
def save(m,tag,sc,drop,seed):
 d={k:np.asarray(a) for k,a in {**m.get_samples(True),**m.get_extra_fields(True)}.items()}
 np.savez_compressed(out/(tag+'.npz'),**d,sc=sc,drop=drop,seed=seed)
 print(tag,int(d['diverging'].sum()),d['num_steps'].max(),d['sigma'].mean(),flush=True)
if __name__=='__main__':
 out.mkdir(exist_ok=True)
 extra=('num_steps','energy','accept_prob')
 if 'gauss' in sys.argv:
  def G(g,c,s):gaussian(g,c,s,True)
  m=MCMC(NUTS(G,target_accept_prob=.95,dense_mass=True,max_tree_depth=10),num_chains=4,num_warmup=750,num_samples=1250,chain_method='vectorized',progress_bar=False,jit_model_args=True)
  for j,sc in enumerate(scenarios):
   if (out/('G'+sc+'.npz')).exists():continue
   y,x,_,s,_,_,tt,ll=design('GAB',sc)
   g,c=gram(y,x,ll,tt)
   m.run(jax.random.PRNGKey(16020+j),jn.array(g),jn.array(c),jn.array(np.r_[s,np.ones(15)]),extra_fields=extra)
   save(m,'G'+sc,sc,'',16020+j)
 else:
  m=MCMC(NUTS(robust,target_accept_prob=.94,max_tree_depth=10),num_chains=4,num_warmup=1000,num_samples=1500,chain_method='parallel',progress_bar=False,jit_model_args=True)
  runs=[('T'+sc,sc,'') for sc in 'ABC']+[('Tdrop'+str(k),'A',str(items[k])) for k in (2,8,12,4,10)]+[('Trec','A','une093_02')]
  for j,(tag,sc,drop) in enumerate(runs):
   if sc not in scenarios: continue
   if (out/(tag+'.npz')).exists():continue
   y,keep=data(sc,drop)
   args=[jn.array(a) for a in (y-84,X*sd,i,t,keep)]
   m.run(jax.random.PRNGKey(16040+j),*args,extra_fields=extra)
   save(m,tag,sc,drop,16040+j)
