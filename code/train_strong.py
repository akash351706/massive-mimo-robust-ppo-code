import os,time; c=os.environ['CS_WORKDIR']+'/.cache/'; exec(open(c+'run_head.py').read()); from strong import *
TF=c+'tau_fix.pkl'
def env(n,s=1.,d=0.): f=CF[n]; return lambda a,u:tcorr(wide(f(a,2048,8,32)),s,d)
def val(n,s=1.,d=0.): return [tcorr(wide(CF[n](jax.random.PRNGKey(950),4096,8,32)),s,d)]
def taufix(n):
    D=pickle.load(open(TF,'rb')) if os.path.exists(TF) else {}
    if n not in D: s,d,ab=tune_tau(wide(CF[n](jax.random.PRNGKey(42000),12000,8,32))); D=pickle.load(open(TF,'rb')) if os.path.exists(TF) else {}; D[n]=(s,d,np.asarray(ab)); pickle.dump(D,open(TF,'wb'))
    return D[n]
def rn(n,s):  go(f'RN_{n}_{s}',lambda:trainR(s,load(f'RC_{s}'),env(n),val(n),wlink))
def rt(n,s):  a,d,_=taufix(n); go(f'RT_{n}_{s}',lambda:trainR(s,load(f'RC_{s}'),env(n,a,d),val(n,a,d),wlink))

# ---- measured channels, multi-cell, estimated covariance: rate network on the matching robust WMMSE
def meas_rn(kind,s):                                        # iso | cov | isot (with tau correction)
    import measured as ms; from covpol import linkc,wm
    P=ms.pool('train'); lk=wlink if kind!='cov' else LC(linkc,wm); tf=(1.,0.)
    if kind=='isot':
        if 'meas' not in (pickle.load(open(TF,'rb')) if os.path.exists(TF) else {}): a,d,ab=tune_tau(wide(ms.iso(ms.mbatch(jax.random.PRNGKey(90000),12000,8,P)))); D=pickle.load(open(TF,'rb')); D['meas']=(a,d,np.asarray(ab)); pickle.dump(D,open(TF,'wb'))
        tf=pickle.load(open(TF,'rb'))['meas'][:2]; print('meas tau fix',tf,flush=True)
    g=lambda k,B:(lambda e:e if kind=='cov' else tcorr(wide(ms.iso(e)),*tf))(ms.mbatch(k,B,8,P))
    go(f'RM_{kind}_{s}',lambda:trainR(s,load(f'RC_{s}'),lambda a,u:g(a,2048),[g(jax.random.PRNGKey(960),2000)],lk,upd=250,mucap=6.))
_LC={}
def LC(linkc,wm):
    if 'f' not in _LC: _LC['f']=lambda e:linkc(e,wm(e,10))[:3]
    return _LC['f']
def cov_rn(kind,s):
    import covpol as cp; lk=LC(cp.linkc,cp.wm); go(f'RQ_{kind}_{s}',lambda:trainR(s,load(f'RC_{s}'),lambda a,u:cp.cenv(a,2048,8,32,kind),[cp.cenv(jax.random.PRNGKey(970),1000,8,32,kind)],lk))
def mc_rn(n,s):
    from multicell import mc,drop,SCEN,grow; ld,lb=SCEN[n]; P=drop(20000,1); go(f'RX_{n}_{s}',lambda:trainR(s,grow(load(f'RC_{s}')),lambda a,u:mc(a,2048,P,ld,lb=lb),[mc(jax.random.PRNGKey(960),2000,P,ld,lb=lb)],wlink))
# ---- goodput achieved while learning (case F), exploration included
def cost(s,n='under+mp10',upd=150):
    from anchor import collectA
    f=CF[n]; out={}
    for kind in ('AW','RC'):
        p=load(f'{kind}_{s}'); mu=jnp.full(NBIN,.2) if kind=='AW' else p['mu']+.2; th=p.get('th'); q={k:v for k,v in p.items() if k not in('th','mu')}; q['ls']=jnp.full(2,-1.5); st=adam_init(q); key=jax.random.PRNGKey(s); h=[]; warm,ps=(10,.5) if kind=='AW' else (5,.3)
        for u in range(upd):
            if u==warm: st=adam_init(q)
            lr=3e-5+(1e-3-3e-5)*.5*(1+np.cos(np.pi*u/upd)); key,a,b,cc=jax.random.split(key,4); e=wide(f(a,2048,8,32))
            if kind=='AW': d,bl=collectA(b,e,{**q,'th':th},mu); g=float(d['gp'].mean())
            else: d,bl,g=collect2(b,e,q,mu); g=float(g)
            h.append([g,float(bl.mean())]); q,st=update2(cc,q,st,d,lr,4,8,float(u>=warm),ps); er=bl-.095; mu=jnp.clip(mu+jnp.where(er>0,.5,2.)*er,0,1.)
        out[kind]=np.array(h)
    # robust WMMSE with nominal back-off plus one OLLA offset per SNR interval, updated after every slot
    nom=wide(case('iid')(jax.random.PRNGKey(40000),12000,8,32)); ab=tuneb(nom,RW(flat(nom)[0])); key=jax.random.PRNGKey(s); o=jnp.zeros(NBIN); h=[]
    @jax.jit
    def ol(o,e):
        ff=flat(e)[0]; X=RW(ff); g=pred(ff,X)[0]; R=link(e,X)[2]; b=binof(e['rho']); lb=ab[b][:,:1]+ab[b][:,1:]*e['tau']
        def st(o,x): g,lb,R,b=x; r=lvl(jnp.log2(1+jnp.exp(lb+o[b])*g)); n=((r>0)&(r>R)).sum(); on=(r>0).sum(); return o.at[b].add(.02*DB*(-n+(on-n)/9.)),((r*(r<=R)).sum(),n,on)
        o,(G,n,on)=jax.lax.scan(st,o,(g,lb,R,b)); return o,G.mean(),n.sum()/on.sum()
    for u in range(upd): key,a,*_=jax.random.split(key,4); o,G,er=ol(o,wide(f(a,2048,8,32))); h.append([float(G),float(er)])
    out['OLLA']=np.array(h); pickle.dump(out,open(c+f'COST_{s}.pkl','wb')); print('cost',s,{k:v[-10:].mean(0).round(3).tolist() for k,v in out.items()},flush=True)
# ---- soft decoding
def soft(f): return lambda key,B:(lambda e:{**e,'bz':jax.random.normal(jax.random.fold_in(key,7),e['tau'].shape)})(wide(f(key,B,8,32)))
SF={'nom':soft(case('iid')),'F':soft(sample_mismatch)}
def soft_tr(n,s):
    from anchor import trainA; g=SF[n]; env=lambda a,u:g(a,2048); V=[g(jax.random.PRNGKey(950),4096)]
    p=load(f'AW_{s}'); p['ls']=jnp.full(2,-1.5); go(f'SA_{n}_{s}',lambda:trainA(s,p,env,V,upd=150,log=15,mucap=3.)); go(f'SR_{n}_{s}',lambda:trainR(s,load(f'RC_{s}'),env,V,wlink,mucap=3.))
def safe(fn,*a):
    try: fn(*a)
    except Exception as x: import traceback; print('FAILED',fn.__name__,a,repr(x)[:300],flush=True)
    jax.clear_caches()
