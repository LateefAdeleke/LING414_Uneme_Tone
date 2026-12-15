from fit16 import *
m=MCMC(NUTS(robust,target_accept_prob=.98,max_tree_depth=11),num_chains=4,num_warmup=1500,num_samples=3000,chain_method='parallel',progress_bar=False,jit_model_args=True)
for tag,sc,drop,seed in [('TC_final','C','',16442),('Tdrop10_final','A',str(items[10]),16447)]:
 if sc not in scenarios: continue
 if (out/(tag+'.npz')).exists():continue
 y,keep=data(sc,drop)
 args=[jn.array(a) for a in (y-84,X*sd,i,t,keep)]
 m.run(jax.random.PRNGKey(seed),*args,extra_fields=('num_steps','energy','accept_prob'))
 save(m,tag,sc,drop,seed)
