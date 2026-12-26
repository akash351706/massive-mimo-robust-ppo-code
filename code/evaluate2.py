"""Evaluation under the 10% packet-error limit: nominal points, six mismatch cases, 3GPP channels. Tuning always uses separate channels."""
from wb3gpp import *
from learned import *
import pandas as pd
Jp={'MMSE':jax.jit(X_mmse),'RRZF':jax.jit(X_rrzf),'RWMMSE':jax.jit(lambda f:X_rwmmse(f,50))}
def chunks(fn,f,n=4000):
    B=f['S'].shape[0]; return jnp.concatenate([fn({k:v[i:i+n] for k,v in f.items()}) for i in range(0,B,n)])
def XX(n,e,P):
    f=flat(e)[0]
    if n=='UNF': return chunks(lambda q:unf_X(P['unf'],q),f)
    if n=='SUP': return chunks(lambda q:agent_X(P['sup'],q),f)
    return chunks(Jp[n],f)
def add(rows,meta,n,r,R,seed=-1,ref=None):
    G,k,on=stats(r,R); G=np.asarray(G); d=dict(meta,scheme=n,seed=seed,gp=G.mean(),gp_se=G.std()/len(G)**.5,bler=float(k.sum()/on.sum()),sent=float(on.mean()),rate=float(R.sum(-1).mean())); rows.append(d); return G
def paired(rows,meta,n,ga,gb): d=np.mean(ga,0)-gb; rows.append(dict(meta,scheme=n,seed=-1,gp=d.mean(),gp_se=d.std()/len(d)**.5,ref=gb.mean()))
def load_base(load,out):
    import pickle
    return dict(unf=jnp.asarray(pickle.load(open(out+'/UNF3.pkl','rb'))),sup=load('SUP_0'))
def nominal(P,RC,out='results_rel.csv'):
    rows=[]
    for j,(K,M) in enumerate(((8,16),(8,32),(16,32))):
        for q in (0,10,20):
            g=lambda sd:wide(sample_test(jax.random.PRNGKey(sd+100*j+q),4000,K,M,10**(q/10),0.,.4,0.)); e,et=g(20000),g(30000); m=dict(exp='rel',K=K,M=M,snr=q)
            for n in ('MMSE','RRZF','SUP','UNF','RWMMSE'):
                X,Xt=XX(n,e,P),XX(n,et,P); R=link(e,X)[2]; ab=tuneb(et,Xt); G=add(rows,m,n,bob(e,X,ab),R)
            pr=ps_prob(jax.random.PRNGKey(5),e,X); prt=ps_prob(jax.random.PRNGKey(6),et,Xt); add(rows,m,'RWMMSE-PS',ps_rate(pr,tune_ps(prt,link(et,Xt)[2])),R)
            ga=[add(rows,m,'RC',*act(p,e),i) for i,p in enumerate(RC)]; paired(rows,m,'RC-RWMMSE',ga,G); print(m,flush=True)
        jax.clear_caches()
    pd.DataFrame(rows).to_csv(out,index=False)
def cases(P,RC,AD,names,out='results_cases.csv'):
    rows=[]; nom=wide(case('iid')(jax.random.PRNGKey(40000),12000,8,32)); ab0={n:tuneb(nom,XX(n,nom,P)) for n in ('UNF','RWMMSE')}; Xn=XX('RWMMSE',nom,P); c0=tune_ps(ps_prob(jax.random.PRNGKey(6),nom,Xn),link(nom,Xn)[2]); print(ab0,c0)
    for n in names:
        f=sample_mismatch if n=='under+mp10' else case(n); e=wide(f(jax.random.PRNGKey(41000),6000,8,32)); et=wide(f(jax.random.PRNGKey(42000),12000,8,32)); m=dict(exp='case',case=n)
        X=XX('UNF',e,P); add(rows,m,'UNF nominal',bob(e,X,ab0['UNF']),link(e,X)[2])
        X=XX('RWMMSE',e,P); R=link(e,X)[2]; add(rows,m,'RWMMSE nominal',bob(e,X,ab0['RWMMSE']),R); add(rows,m,'RWMMSE nominal PS',ps_rate(ps_prob(jax.random.PRNGKey(5),e,X),c0),R)
        ab=tuneb(et,XX('RWMMSE',et,P)); G=add(rows,m,'RWMMSE re-tuned',bob(e,X,ab),R)
        for i,p in enumerate(RC[:3]): add(rows,m,'RC frozen',*act(p,e),i)
        ga=[add(rows,m,'RC adapted',*act(p,e),i) for i,p in enumerate(AD[n])]; paired(rows,m,'adapted-retuned',ga,G); print(n,flush=True); jax.clear_caches()
    pd.DataFrame(rows).to_csv(out,index=False)
def g3(P,RC,SITE,path,out='results_3gpp.csv'):
    rows=[]
    for scn in ('umi','uma'):
        te=Pool(f'{path}/g_{scn}_test.npz'); tr=Pool(f'{path}/g_{scn}_train.npz')
        for q in (0,10,20):
            e=te.batch(jax.random.PRNGKey(50000+q),4000,8,q); et=tr.batch(jax.random.PRNGKey(51000+q),4000,8,q); m=dict(exp='3gpp',scn=scn,snr=q); nom=wide(sample_test(jax.random.PRNGKey(52000+q),4000,8,32,10**(q/10),0.,.4,0.))
            for n in ('MMSE','RRZF','UNF','RWMMSE'):
                X=XX(n,e,P); R=link(e,X)[2]; G=add(rows,m,n+' re-tuned',bob(e,X,tuneb(et,XX(n,et,P))),R)
            add(rows,m,'RWMMSE nominal',bob(e,X,tuneb(nom,XX('RWMMSE',nom,P))),R)
            for i,p in enumerate(RC[:3]): add(rows,m,'RC frozen',*act(p,e),i)
            ga=[add(rows,m,'RC on-site',*act(p,e),i) for i,p in enumerate(SITE[scn])]; paired(rows,m,'onsite-retuned',ga,G); print(m,flush=True)
        jax.clear_caches()
    pd.DataFrame(rows).to_csv(out,index=False)
