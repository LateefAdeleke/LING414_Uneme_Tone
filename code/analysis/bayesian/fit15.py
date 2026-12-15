from design15 import *
import numpyro as nr,jax,jax.numpy as jn,numpyro.distributions as dist
from numpyro.infer import MCMC,NUTS
nr.enable_x64()
def model(grams,counts,scales,lex):
 z=nr.sample('z',dist.Normal(0,1).expand([len(scales)]).to_event(1))
 token=nr.sample('token',dist.HalfNormal(2.))
 sigma=nr.sample('sigma',dist.HalfNormal(2.))
 if lex:
  tau=nr.sample('lex',dist.HalfNormal(2.))
  scales=scales.at[-15:].set(tau)
 b=jn.concatenate([z*scales,jn.array([-1.])])
 var=sigma**2+jn.arange(3)*token**2
 rss=jn.einsum('i,kij,j->k',b,grams,b)
 nr.factor('integrated',-.5*jn.sum(counts*jn.log(var)+rss/var))
def gram(y,X,L,t):
 A=np.c_[X,L,y-84]
 # Demean each pair orthogonally. Singletons and normalized sums have variance sigma^2 + n*token^2
 W=np.eye(max(t)+1)[t];m=W.sum(0)
 S=W.T@A/np.sqrt(m[:,None])
 g1=S[m==1].T@S[m==1];g2=S[m==2].T@S[m==2]
 g0=A.T@A-g1-g2
 counts=np.array([sum(m==2),sum(m==1),sum(m==2)])
 grams=np.stack([g0,g1,g2])
 # independent dense covariance check
 V=1.7*np.eye(len(t))+2.3*W@W.T
 assert np.allclose(A.T@np.linalg.solve(V,A),np.einsum('kij,k->ij',grams,1/(1.7+2.3*np.arange(3))))
 assert abs(np.linalg.slogdet(V)[1]-counts@np.log(1.7+2.3*np.arange(3)))<1e-7
 return grams,counts
if __name__=='__main__':
 out.mkdir(exist_ok=True)
 if not (out/'prior_predictive.csv').exists():prior()
 for name in samples:
  lex=name=='GAB'
  def fn(g,c,s):model(g,c,s,lex)
  m=MCMC(NUTS(fn,target_accept_prob=.95,dense_mass=True,max_tree_depth=10),num_chains=4,num_warmup=750,num_samples=1250,chain_method='vectorized',progress_bar=False,jit_model_args=True)
  universe=list(design(name)[4])
  runs=[(a,s,'') for s in [2,4] for a in 'ABC']
  if lex:runs.extend(('A',2,l) for l in universe)
  for k,(sc,scale,drop) in enumerate(runs):
   if sc not in scenarios: continue
   tag=name+'_'+sc+str(scale)+('_drop'+str(k-6) if drop else '')
   path=out/(tag+'.npz')
   if path.exists():continue
   y,X,labels,sd,items,i,t,L=design(name,sc,drop)
   sd[[1,3]]=scale
   if lex:
    L=np.stack([items[i]==l for l in universe],axis=1)
    sd=np.r_[sd,np.ones(15)]
   G,c=gram(y,X,L,t)
   seed=15150+k+100*int(not lex)
   m.run(jax.random.PRNGKey(seed),jn.array(G),jn.array(c),jn.array(sd),extra_fields=('num_steps','energy','accept_prob'))
   draws={n:np.asarray(a) for n,a in {**m.get_samples(True),**m.get_extra_fields(True)}.items()}
   np.savez_compressed(path,**draws,name=name,scenario=sc,scale=scale,drop=drop,seed=seed)
   print(tag,draws['diverging'].sum(),draws['num_steps'].max(),flush=True)
