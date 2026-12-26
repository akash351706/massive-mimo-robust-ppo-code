"""Held-out tests of the multi-cell scenarios and of the covariance-aware policy."""
from evaluate2 import *
from anchor import *
def multi(P,L,out='results_multicell.csv'):
    from multicell import drop,mc,SCEN,tune3,bo3,grow
    PTR,PTE=drop(20000,1),drop(20000,3); rows=[]; nom=wide(case('iid')(jax.random.PRNGKey(40000),12000,8,32)); nom['kap']=jnp.zeros_like(nom['tau']); abn=tune3(nom,XX('RWMMSE',nom,P),kap=False)
    for n,(ld,lb) in SCEN.items():
        e,et=mc(jax.random.PRNGKey(81000),6000,PTE,ld,lb=lb),mc(jax.random.PRNGKey(82000),12000,PTR,ld,lb=lb); m=dict(exp='multi',case=n)
        for s in ('MMSE','RRZF','UNF','RWMMSE'): X=XX(s,e,P); R=link(e,X)[2]; G=add(rows,m,s+' re-tuned',bo3(e,X,tune3(et,XX(s,et,P))),R)
        add(rows,m,'RWMMSE nominal',bo3(e,X,abn),R)
        for t,tf,f,nm in (('MC','RC',act,'RC'),('MA','AW',actA,'AW')):
            [add(rows,m,nm+' frozen',*f(grow(L(f'{tf}_{i}')),e),i) for i in range(3)]; g=[add(rows,m,nm,*f(L(f'{t}_{n}_{i}'),e),i) for i in range(3)]; paired(rows,m,nm+'-RWMMSE',g,G)
        print(n,flush=True); jax.clear_caches()
    d=pd.DataFrame(rows); d.to_csv(out,index=False); return d
def cov(L,out='results_cov.csv'):
    from covpol import cenv,wm,linkc,actC,tunec,boc
    rows=[]; ax={'corr':'corr','mp5':'mp5','mp10u':'under+mp10'}
    iso=lambda e:dict(S=e['S'],Sh=e['S'],C=e['H']@H_(e['G']),Ch=e['H']@H_(e['G']),tau=e['tau'],beta=e['beta'],M=e['M'],rho=e['rho'])
    fw={it:jax.jit(lambda e,it=it:linkc(e,wm(e,it))) for it in (4,30)}
    @jax.jit
    def fi(e): f=iso(e); X=X_rwmmse(f,50); g=pred(f,X)[0]; return g,g,jnp.log2(1+sinr(f['C'],X))
    AB={}
    for kind in ax:
        acc={}
        def put(n,r,R): acc.setdefault(n,[]).append((np.asarray(r),np.asarray(R)))
        tune={k:[] for k in ('iso',4,30)}
        for j in range(12):
            e=cenv(jax.random.PRNGKey(83000+j),1000,8,32,kind); g,_,R=fi(e); tune['iso'].append((g,R,e['tau'],e['rho']))
            for it in fw: _,_,R,g=fw[it](e); tune[it].append((g,R,e['tau'],e['rho']))
        ab={k:tunec(*[jnp.concatenate(x) for x in zip(*v)]) for k,v in tune.items()}
        for j in range(6):
            e=cenv(jax.random.PRNGKey(84000+j),1000,8,32,kind); g,_,R=fi(e); put(('iso',-1),boc(g,e['tau'],e['rho'],ab['iso']),R)
            for it in fw: _,_,R,g=fw[it](e); put((f'cov{it}',-1),boc(g,e['tau'],e['rho'],ab[it]),R)
            w=wide(iso(e))
            for i in range(3): put(('AX',i),*actA(L(f'AX_{ax[kind]}_{i}'),w)); put(('CP frozen',i),*actC(L(f'AW_{i}'),e)); put(('CP',i),*actC(L(f'CP_{kind}_{i}'),e))
        m=dict(exp='cov',case=kind); G={}
        for (n,i),v in acc.items(): G[n,i]=add(rows,m,n,jnp.concatenate([a for a,_ in v]),jnp.concatenate([b for _,b in v]),i)
        for b in ('cov30','iso'): paired(rows,m,'CP-'+b,[G['CP',i] for i in range(3)],G[b,-1])
        paired(rows,m,'cov30-iso',[G['cov30',-1]],G['iso',-1]); print(kind,flush=True); jax.clear_caches()
    d=pd.DataFrame(rows); d.to_csv(out,index=False); return d
def show(d):
    for c in d.case.unique():
        q=d[d.case==c]
        for s in q.scheme.unique(): v=q[q.scheme==s]; print(c,s,round(v.gp.mean(),3),'err %.1f%%'%(100*v.bler.mean()) if '-' not in s or 're-tuned' in s else 'gain %.2f%% z %.1f'%(100*v.gp.iloc[0]/v.ref.iloc[0],v.gp.iloc[0]/v.gp_se.iloc[0]),flush=True)
