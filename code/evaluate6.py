"""Held-out tests of the stronger baselines on the same slots as the earlier tables, and per-user OLLA on sessions."""
from strong import *
import pickle,os
def cases6(L,TF,out='results_strong.csv'):
    rows=[]
    for n in NAMES:
        f=CF[n]; e=wide(f(jax.random.PRNGKey(41000),6000,8,32)); et=wide(f(jax.random.PRNGKey(42000),12000,8,32)); m=dict(case=n); G={}
        X=RW(flat(e)[0]); ab=tuneb(et,RW(flat(et)[0])); G['BO']=add(rows,m,'WMMSE re-tuned',bob(e,X,ab),link(e,X)[2])
        s,c,abt=TF[n]; q=tcorr(e,s,c); X=RW(flat(q)[0]); G['T']=add(rows,dict(m,s=s,c=c),'WMMSE tau',bob(q,X,jnp.asarray(abt)),link(q,X)[2])
        G['RN']=[add(rows,m,'WMMSE rate net',*actR(L(f'RN_{n}_{i}'),e,wlink),i) for i in range(3)]; G['RT']=[add(rows,m,'WMMSE tau rate net',*actR(L(f'RT_{n}_{i}'),q,wlink),i) for i in range(3)]
        A=[add(rows,m,'AW',*actA(L(f'AX_{n}_{i}'),e),i) for i in range(3)]; B=[add(rows,m,'RC',*act(L(f'AD2_{n}_{i}'),e),i) for i in range(3)]
        for nm,g in (('AW',A),('RC',B)):
            for b in ('BO','T','RN','RT'): paired(rows,m,f'{nm}-{b}',g,np.mean(G[b],0) if isinstance(G[b],list) else G[b])
        print(n,flush=True); jax.clear_caches()
    d=pd.DataFrame(rows); d.to_csv(out,index=False); return d
def pieces(fn,e,n=10000): B=e['tau'].shape[0]; o=[fn({k:v[i:i+n] for k,v in e.items()}) for i in range(0,B,n)]; return [jnp.concatenate(x) for x in zip(*o)]
def olla6(L,S=200,T=300,out='results_olla.csv'):
    """offset per user, reset at the start of a session; step and target chosen on separate sessions"""
    rows=[]; curves={}; nom=wide(case('iid')(jax.random.PRNGKey(40000),12000,8,32)); ab0=tuneb(nom,RW(flat(nom)[0]))
    for n in NAMES:
        et=wide(CF[n](jax.random.PRNGKey(42000),12000,8,32)); ab1=tuneb(et,RW(flat(et)[0])); tr,te=sess(n,jax.random.PRNGKey(43000),S,T),sess(n,jax.random.PRNGKey(44000),S,T); D={}
        def w(e): f=flat(e)[0]; X=RW(f); return pred(f,X)[0],link(e,X)[2]
        gt,Rt=pieces(w,tr); g,R=pieces(w,te)
        def rec(nm,o,seed=-1,par=(0,0)):
            a,er,cu=summ(o); b,e2,_=summ(o,T//2); per=np.asarray(o[0].sum(-1).mean(0)); rows.append(dict(case=n,scheme=nm,seed=seed,gp=a,bler=er,gp2=b,bler2=e2,se=per.std()/len(per)**.5,step=par[0],tgt=par[1])); return per
        for nm,ab in (('nominal',ab0),('re-tuned',ab1)):
            lb=lambda e:ab[binof(e['rho'])][:,:1]+ab[binof(e['rho'])][:,1:]*e['tau']; z=jnp.array([0.,.1]); rec(f'WMMSE {nm}',olla_w(g,lb(te),R,z,S,T)); pr=best_par(lambda q:olla_w(gt,lb(tr),Rt,q,S,T)); D[nm]=rec(f'WMMSE {nm} + OLLA',olla_w(g,lb(te),R,jnp.array(pr),S,T),par=pr)
        for t,pf,nm in (('AX',policyA,'AW'),('AD2',policyB,'RC')):
            for i in range(3):
                p=L(f'{t}_{n}_{i}'); a=pieces(lambda e:pf(p,e),te); b=pieces(lambda e:pf(p,e),tr); D[nm,i]=rec(nm,olla_p(p,*a,jnp.array([0.,.1]),S,T),i); pr=best_par(lambda q:olla_p(p,*b,q,S,T)); D[nm+'o',i]=rec(nm+' + OLLA',olla_p(p,*a,jnp.array(pr),S,T),i,pr)
        for x,y in ((nm,b) for nm in ('AW','AWo','RC','RCo') for b in ('nominal','re-tuned')):
            d=np.mean([D[x,i] for i in range(3)],0)-D[y]; rows.append(dict(case=n,scheme=f'{x}-{y} OLLA',seed=-1,gp=d.mean(),se=d.std()/len(d)**.5,ref=D[y].mean()))
        print(n,flush=True); jax.clear_caches(); pd.DataFrame(rows).to_csv(out,index=False)
    return pd.DataFrame(rows)
def show(d,ref='ref'):
    for n in d.case.unique():
        q=d[d.case==n]
        for s in q.scheme.unique(): v=q[q.scheme==s]; x=v.iloc[0]; se=x.get('gp_se',x.get('se')); print(n,'|',s,'|',round(v.gp.mean(),3),'' if np.isnan(v.bler.mean()) else 'err %.1f%%'%(100*v.bler.mean()),'' if np.isnan(x[ref]) else 'gain %.2f%% z %.1f'%(100*x.gp/x[ref],x.gp/se),flush=True)
