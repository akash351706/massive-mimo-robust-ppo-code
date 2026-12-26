"""Held-out test on the measured channels: runs 0056 and 0057, never used for training or tuning."""
from evaluate2 import add,paired,load_base,pd
from measured import *
from anchor import actA
from learned import unf_X
def meas(L,unf,out='results_measured.csv',B=10000,seed=95000):
    P,Q=pool('train'),pool('test'); rows=[]
    def isof(x):
        @jax.jit
        def f(e): q=iso(e); X=x(q); return pred(q,X)[0],jnp.log2(1+sinr(q['C'],X))
        return f
    S=dict(MMSE=isof(X_mmse),RRZF=isof(X_rrzf),UNF=isof(lambda q:unf_X(unf,q)),RWMMSE=isof(lambda q:X_rwmmse(q,50)),cov30=jax.jit(lambda e:(lambda r:(r[3],r[2]))(linkc(e,wm(e,30)))))
    def run(p,sd,n,f):
        o=[]
        for j in range(n//1000): e=mbatch(jax.random.PRNGKey(sd+j),1000,8,p); g,R=f(e); o.append((g,R,e['tau'],e['rho']))
        return [jnp.concatenate(x) for x in zip(*o)]
    G={}; KEEP={}; m=dict(exp='meas')
    ni=[sample_train(jax.random.PRNGKey(7000+j),2000,8) for j in range(6)]; tn=[]
    for q in ni: X=X_rwmmse(q,50); tn.append((pred(q,X)[0],rates(q,X),q['tau'],q['rho']))
    abn=tunec(*[jnp.concatenate(x) for x in zip(*tn)])
    for k,f in S.items():
        ab=tunec(*run(P,seed-5000,12000,f)); g,R,t,r=run(Q,seed,B,f); G[k]=add(rows,m,k+' re-tuned',boc(g,t,r,ab),R); KEEP[k]=(g,R,t,r,ab)
        if k=='RWMMSE': add(rows,m,'RWMMSE nominal',boc(g,t,r,abn),R)
    A={'RC frozen':(act,'RC',1),'RC':(act,'MMb',1),'AW frozen':(actA,'AW',1),'AW':(actA,'MBb',1),'CP frozen':(actC,'AW',0),'CP':(actC,'MDb',0)}
    for n,(fn,t,i) in A.items():
        gs=[]
        for s in range(3):
            o=[fn(L(f'{t}_{s}'),(lambda e:wide(iso(e)) if i else e)(mbatch(jax.random.PRNGKey(seed+j),1000,8,Q))) for j in range(B//1000)]; gs.append(add(rows,m,n,jnp.concatenate([a for a,_ in o]),jnp.concatenate([b for _,b in o]),s))
        if n in('RC','AW','CP'):
            for b in ('RWMMSE','cov30'): paired(rows,m,f'{n}-{b}',gs,G[b])
        jax.clear_caches()
    for n in ('RC','AW','CP'):                                   # same comparison with the back-off shifted until the error rate on the test slots equals that of the policy
        q=[x for x in rows if x['scheme']==n]; tb=np.mean([x['bler'] for x in q]); tg=np.mean([x['gp'] for x in q])
        for b in ('RWMMSE','cov30'):
            g,R,t,r,ab=KEEP[b]; v=[]
            for da in np.arange(-.6,.61,.02): a,k,on=stats(boc(g,t,r,ab+jnp.array([da,0.])),R); v.append((float(k.sum()/on.sum()),float(a.mean())))
            v=np.array(sorted(v)); y=np.interp(tb,v[:,0],v[:,1]); rows.append(dict(m,scheme=f'{n}~{b} equal error',seed=-1,gp=tg-y,ref=y,bler=tb))
    paired(rows,m,'cov30-RWMMSE',[G['cov30']],G['RWMMSE']); d=pd.DataFrame(rows); d.to_csv(out,index=False); return d
