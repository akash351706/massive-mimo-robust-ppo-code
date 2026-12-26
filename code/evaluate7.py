"""Held-out tests, second part: policy after tau correction, learned baselines with OLLA, soft decoding, measured channels, covariance and multi-cell baselines with a learned rate network."""
from evaluate6 import *
import glob
def seeds(c,tag): return [i for i in range(3) if os.path.exists(f'{c}{tag}_{i}.pkl')]
def cmp(rows,m,a,A,b,B): n=min(len(A),len(B)) if isinstance(B,list) else len(A); paired(rows,m,f'{a}-{b}',A,np.mean(B,0) if isinstance(B,list) else B)
def final6(L,TF,S=200,T=300,out='results_final6.csv',outo='results_olla2.csv'):
    rows=[]; ro=[]
    for n in NAMES:
        s,c,ab=TF[n]; ab=jnp.asarray(ab); e=tcorr(wide(CF[n](jax.random.PRNGKey(41000),6000,8,32)),s,c); e0=wide(CF[n](jax.random.PRNGKey(41000),6000,8,32)); m=dict(case=n)
        X=RW(flat(e)[0]); tb=add(rows,m,'WMMSE tau',bob(e,X,ab),link(e,X)[2]); A=[add(rows,m,'AT',*actA(L(f'AT_{n}_{i}'),e),i) for i in range(3)]; R_=[add(rows,m,'RT',*actR(L(f'RT_{n}_{i}'),e,wlink),i) for i in range(3)]; X0=[add(rows,m,'AX',*actA(L(f'AX_{n}_{i}'),e0),i) for i in range(3)]
        cmp(rows,m,'AT',A,'RT',R_); cmp(rows,m,'AT',A,'WMMSE tau',tb); cmp(rows,m,'AT',A,'AX',X0)
        # fresh sessions, OLLA on top of every scheme; parameters chosen on other sessions
        tr,te=[tcorr(sess(n,jax.random.PRNGKey(k),S,T),s,c) for k in (43000,44000)]; D={}
        def rec(nm,o,i=-1,par=(0,0)): a,er,_=summ(o); per=np.asarray(o[0].sum(-1).mean(0)); ro.append(dict(case=n,scheme=nm,seed=i,gp=a,bler=er,se=per.std()/len(per)**.5,step=par[0],tgt=par[1])); return per
        def w(e): f=flat(e)[0]; X=RW(f); return pred(f,X)[0],link(e,X)[2]
        gt,Rt=pieces(w,tr); g,R=pieces(w,te); lb=lambda e:ab[binof(e['rho'])][:,:1]+ab[binof(e['rho'])][:,1:]*e['tau']; pr=best_par(lambda q:olla_w(gt,lb(tr),Rt,q,S,T)); D['WMMSE tau + OLLA']=[rec('WMMSE tau + OLLA',olla_w(g,lb(te),R,jnp.array(pr),S,T),par=pr)]
        for nm,t,pf in (('AT','AT',policyA),('RT','RT',lambda p,e:wlink(e))):
            D[nm]=[];D[nm+' + OLLA']=[]
            for i in range(3):
                p=L(f'{t}_{n}_{i}'); a=pieces(lambda e:pf(p,e),te); b=pieces(lambda e:pf(p,e),tr); D[nm].append(rec(nm,olla_p(p,*a,jnp.array([0.,.1]),S,T),i)); pr=best_par(lambda q:olla_p(p,*b,q,S,T)); D[nm+' + OLLA'].append(rec(nm+' + OLLA',olla_p(p,*a,jnp.array(pr),S,T),i,pr))
        for x,y in (('AT + OLLA','RT + OLLA'),('AT + OLLA','WMMSE tau + OLLA'),('RT + OLLA','WMMSE tau + OLLA')): d=np.mean(D[x],0)-np.mean(D[y],0); ro.append(dict(case=n,scheme=f'{x} - {y}',seed=-1,gp=d.mean(),se=d.std()/len(d)**.5,ref=np.mean(D[y])))
        print(n,flush=True); jax.clear_caches(); pd.DataFrame(rows).to_csv(out,index=False); pd.DataFrame(ro).to_csv(outo,index=False)
def soft7(L,SF,out='results_soft.csv'):
    rows=[]
    for n,g in SF.items():
        e,et=g(jax.random.PRNGKey(41000),6000),g(jax.random.PRNGKey(42000),12000); m=dict(case=n); X=RW(flat(e)[0]); BO=add(rows,m,'WMMSE re-tuned',bob(e,X,tuneb(et,RW(flat(et)[0]))),link(e,X)[2])
        [add(rows,m,'AW frozen',*actA(L(f'AW_{i}'),e),i) for i in range(3)]; A=[add(rows,m,'SA',*actA(L(f'SA_{n}_{i}'),e),i) for i in range(3)]; R_=[add(rows,m,'SR',*actR(L(f'SR_{n}_{i}'),e,wlink),i) for i in range(3)]; cmp(rows,m,'SA',A,'WMMSE re-tuned',BO); cmp(rows,m,'SA',A,'SR',R_); jax.clear_caches()
    pd.DataFrame(rows).to_csv(out,index=False)
def meas7(L,c,TF,B=10000,seed=95000,S=100,T=200,out='results_measured2.csv',outo='results_measured_olla.csv'):
    import measured as ms; from covpol import linkc,wm,actC,anchorc,obsc,a2W
    P,Q=ms.pool('train'),ms.pool('test'); rows=[]; ro=[]; m=dict(case='meas'); tf=TF['meas'][:2]; wi=lambda e:wide(ms.iso(e)); l10=jax.jit(lambda e:linkc(e,wm(e,10))[:3]); wl=jax.jit(wlink)
    def pol(p,e): lam,_,an=anchorc(e); return linkc(e,a2W(e,lam,an,gnn(p['pi'],obsc(e,an))))[:3]
    pC,pA,pB=jax.jit(pol),policyA,policyB; tc=lambda e:tcorr(wi(e),*tf)
    # scheme -> (tags, link function of (params, measured batch))
    Z={'iso WMMSE':(None,lambda p,e:wl(wi(e))),'iso WMMSE tau':(None,lambda p,e:wl(tc(e))),'cov WMMSE':(None,lambda p,e:l10(e)),'RM_iso':('RM_iso',lambda p,e:wl(wi(e))),'RM_isot':('RM_isot',lambda p,e:wl(tc(e))),'RM_cov':('RM_cov',lambda p,e:l10(e)),'RC':('MMb',lambda p,e:pB(p,wi(e))),'AW':('MBb',lambda p,e:pA(p,wi(e))),'CP':('MDb',lambda p,e:pC(p,e))}
    tau=lambda nm,e:tcorr(wi(e),*tf)['tau'] if nm=='iso WMMSE tau' else e['tau']
    def mk(pl,sd,n): return [ms.mbatch(jax.random.PRNGKey(sd+j),1000,8,pl) for j in range(n//1000)]
    def sess_m(pl,key):                                     # consecutive measurements of the same run for every user
        k=jax.random.split(key,4); h0,h1,R,t=pl; N=h0.shape[0]; i=(jax.random.randint(k[0],(S,8),0,N-T)[:,None]+jnp.arange(T)[None,:,None]).reshape(-1,8); f=jax.random.randint(k[1],(S*T,1),0,h0.shape[1]); rho=jnp.repeat(10**(jax.random.uniform(k[2],(S,),maxval=2.)),T); be=jnp.repeat(10**(jax.random.uniform(k[3],(S,8),minval=-.8,maxval=0.)),T,0)
        def part(a):
            q=slice(a,a+1000); s=jnp.sqrt(be[q])[...,None]; th=t[i[q]]; G=jnp.sqrt(1-th)[...,None]*h0[i[q],f[q]]*s; return dict(H=h1[i[q],f[q]]*s,G=G,R=R[i[q]]*(th*be[q])[...,None,None],tau=th,beta=be[q],rho=rho[q],M=jnp.full((1000,),32.),S=G@H_(G))
        return [part(a) for a in range(0,S*T,1000)]
    cat=lambda fn,es:[jnp.concatenate(x) for x in zip(*[fn(e) for e in es])]
    etr,ete=mk(P,seed-5000,12000),mk(Q,seed,B); str_,ste=sess_m(P,jax.random.PRNGKey(1)),sess_m(Q,jax.random.PRNGKey(2)); rt,re,rst,rse=[jnp.concatenate([e['rho'] for e in x]) for x in (etr,ete,str_,ste)]; G={}; O={}
    def rec(nm,o,i=-1,par=(0,0)): a,er,_=summ(o); per=np.asarray(o[0].sum(-1).mean(0)); ro.append(dict(case='meas',scheme=nm,seed=i,gp=a,bler=er,se=per.std()/len(per)**.5,step=par[0],tgt=par[1])); return per
    for nm,(tag,fn) in Z.items():
        G[nm]=[];O[nm]=[]; O[nm+' + OLLA']=[]
        for i in (seeds(c,tag) if tag else [-1]):
            p=L(f'{tag}_{i}') if tag else None; f=lambda e:fn(p,e)
            if tag:
                Rb,z,R=cat(f,ete); r=LV[jnp.argmax(logits(p,z,Rb),-1)]; G[nm].append(add(rows,m,nm,r,R,i)); a,b=cat(f,ste),cat(f,str_); O[nm].append(rec(nm,olla_p(p,*a,jnp.array([0.,.1]),S,T),i)); pr=best_par(lambda q:olla_p(p,*b,q,S,T)); O[nm+' + OLLA'].append(rec(nm+' + OLLA',olla_p(p,*a,jnp.array(pr),S,T),i,pr))
            else:
                t_=[jnp.concatenate([tau(nm,e) for e in x]) for x in (etr,ete,str_,ste)]; Rb,_,R=cat(f,etr); ab=ms.tunec(2**Rb-1,R,t_[0],rt); Rb,_,R=cat(f,ete); G[nm].append(add(rows,m,nm,ms.boc(2**Rb-1,t_[1],re,ab),R)); lb=lambda t,r:ab[binof(r)][:,:1]+ab[binof(r)][:,1:]*t
                a,b=cat(f,ste),cat(f,str_); O[nm].append(rec(nm,olla_w(2**a[0]-1,lb(t_[3],rse),a[2],jnp.array([0.,.1]),S,T))); pr=best_par(lambda q:olla_w(2**b[0]-1,lb(t_[2],rst),b[2],q,S,T)); O[nm+' + OLLA'].append(rec(nm+' + OLLA',olla_w(2**a[0]-1,lb(t_[3],rse),a[2],jnp.array(pr),S,T),-1,pr))
        print(nm,flush=True); jax.clear_caches()
    for x,y in (('CP','cov WMMSE'),('CP','RM_cov'),('AW','RM_iso'),('AW','RM_isot'),('RC','RM_iso'),('AW','iso WMMSE'),('CP','iso WMMSE'),('RM_cov','cov WMMSE'),('RM_iso','iso WMMSE')): cmp(rows,m,x,G[x],y,G[y])
    for x,y in (('CP','cov WMMSE'),('CP','RM_cov'),('AW','iso WMMSE'),('AW','RM_iso')): x,y=x+' + OLLA',y+' + OLLA'; d=np.mean(O[x],0)-np.mean(O[y],0); ro.append(dict(case='meas',scheme=f'{x} - {y}',seed=-1,gp=d.mean(),se=d.std()/len(d)**.5,ref=np.mean(O[y])))
    pd.DataFrame(rows).to_csv(out,index=False); pd.DataFrame(ro).to_csv(outo,index=False)
def extra7(L,c):
    import covpol as cp; from multicell import mc,drop,SCEN,grow; rows=[]; f10=jax.jit(lambda e:cp.linkc(e,cp.wm(e,10))[:3])
    for kind in ('corr','mp5','mp10u'):
        sd=seeds(c,f'RQ_{kind}'); m=dict(case=kind)
        if not sd: continue
        es=[cp.cenv(jax.random.PRNGKey(84000+j),1000,8,32,kind) for j in range(6)]; A=[];B=[]
        Rb,z,R=[jnp.concatenate(x) for x in zip(*[f10(e) for e in es])]; B=[add(rows,m,'RQ',LV[jnp.argmax(logits(L(f'RQ_{kind}_{i}'),z,Rb),-1)],R,i) for i in sd]
        for i in range(3): o=[cp.actC(L(f'CP_{kind}_{i}'),e) for e in es]; A.append(add(rows,m,'CP',jnp.concatenate([x for x,_ in o]),jnp.concatenate([x for _,x in o]),i))
        cmp(rows,m,'CP',A,'RQ',B); jax.clear_caches()
    P=drop(20000,3)
    for n,(ld,lb) in SCEN.items():
        sd=seeds(c,f'RX_{n}'); m=dict(case=n)
        if not sd: continue
        e=mc(jax.random.PRNGKey(81000),6000,P,ld,lb=lb); B=[add(rows,m,'RX',*actR(L(f'RX_{n}_{i}'),e,wlink),i) for i in sd]; A=[add(rows,m,'AW',*actA(L(f'MA_{n}_{i}'),e),i) for i in range(3)]; C=[add(rows,m,'RC',*act(L(f'MC_{n}_{i}'),e),i) for i in range(3)]; cmp(rows,m,'AW',A,'RX',B); cmp(rows,m,'RC',C,'RX',B); jax.clear_caches()
    pd.DataFrame(rows).to_csv('results_extra.csv',index=False)
