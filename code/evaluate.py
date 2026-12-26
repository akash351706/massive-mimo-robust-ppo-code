
"""Evaluation: every scheme on the same test channels; back-off of the baselines tuned on separate channels."""
from cdppo import *
import pandas as pd
A_GRID=np.round(np.arange(-1.6,.41,.1),1); B_GRID=(-8,-6,-4,-2,-1,0,1,2)
@jax.jit
def _gridv(e,X,ab):
    g=pred(e,X)[0]; R=rates(e,X)
    def f(q): r=mcs(g,q[0]+q[1]*e['tau']); return jnp.where(r<=R,r,0.).sum(-1).mean()
    return jax.lax.map(f,ab)
def tune(e,X,fine=True):      # coarse grid, then two refinements around the best pair
    ab=jnp.array([[a,b] for a in A_GRID for b in B_GRID],dtype=jnp.float32); c=ab[int(jnp.argmax(_gridv(e,X,ab)))]
    for _ in range(2 if fine else 0):
        q=jnp.array([[a,b] for a in np.arange(-.28,.29,.04) for b in np.arange(-2,2.1,.5)],dtype=jnp.float32)+c; c=q[int(jnp.argmax(_gridv(e,X,q)))]
    return float(c[0]),float(c[1])
J={n:jax.jit(f) for n,f in dict(ZF=X_zf,MRT=X_mrt,MMSE=X_mmse,RRZF=X_rrzf,WMMSE=lambda e:X_wmmse(e,50),RWMMSE=lambda e:X_rwmmse(e,50)).items()}
Jps=jax.jit(psla)
def rec(rows,meta,name,e,X,r=None,seed=-1):
    R=np.asarray(rates(e,X).sum(-1)); d=dict(meta,scheme=name,seed=seed,rate=R.mean(),rate_se=R.std()/np.sqrt(len(R)))
    if r is not None:
        G,bl,on=goodput_r(e,X,r); G=np.asarray(G.sum(-1)); d.update(gp=G.mean(),gp_se=G.std()/np.sqrt(len(G)),bler=float(bl.sum()/on.sum()),on=float(on.mean()))
        rows.append(d); return G
    rows.append(d)
def point(rows,meta,e,et,agents,conf=(),blind_agents=(),ps=True,schemes=('ZF','MRT','MMSE','RRZF','WMMSE','RWMMSE')):
    ref=None; gs=[]
    for n in schemes:
        X=J[n](e); ab=tune(et,J[n](et)); g=rec(rows,meta,n,e,X,mcs(pred(e,X)[0],ab[0]+ab[1]*e['tau'])); rows[-1].update(a=ab[0],b=ab[1])
        if n=='RWMMSE':
            ref=g
            if ps: rec(rows,meta,'RWMMSE-PS',e,X,Jps(jax.random.PRNGKey(5),e,X))
    for i,p in enumerate(conf):
        X=conf_agent_X(p,e); ab=tune(et,conf_agent_X(p,et)); rec(rows,meta,'CONF',e,X,mcs(pred(e,X)[0],ab[0]+ab[1]*e['tau']),i)
    for i,p in enumerate(agents):
        X=agent_X(p,e); gs.append(rec(rows,meta,'PROP',e,X,agent_b(p,e,X),i))
    if gs and ref is not None:
        d=np.mean(gs,0)-ref; rows.append(dict(meta,scheme='PROP-RWMMSE',seed=-1,gp=d.mean(),gp_se=d.std()/np.sqrt(len(d)),rate=ref.mean()))
def E(seed,K,M,snr,tlo=0.,thi=.4,corr=0.,chan='iid',eps=0.,B=4000): return sample_test(jax.random.PRNGKey(seed),B,K,M,10**(snr/10),tlo,thi,corr,chan,eps)
