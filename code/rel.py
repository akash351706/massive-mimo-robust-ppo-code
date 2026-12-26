"""Reliability-constrained, wideband extension of cdppo.py.
All quantities carry a sub-band axis F (F=1 is the narrowband case). One MCS per user covers all sub-bands.
Rate action: 15 MCS levels or silence. A dual variable per SNR bin enforces the packet-error target."""
from cdppo import *
LV=jnp.concatenate([jnp.zeros(1),CQI]); EPS=0.1; NBIN=5; BLOCKN=1000; GAP=10**-.1
def wide(e): return {**e,**{k:e[k][:,None] for k in ('S','C','Sh','Ch')}}
def flat(e):
    B,F,K=e['S'].shape[:3]; r=lambda x:x.reshape((B*F,)+x.shape[2:]); t=lambda x:jnp.repeat(x,F,0)
    return dict(S=r(e['S']),C=r(e['C']),Sh=r(e['Sh']),Ch=r(e['Ch']),tau=t(e['tau']),beta=t(e['beta']),M=t(e['M']),rho=t(e['rho']),**{k:t(e[k]) for k in ('nu','kap','bz') if k in e}),B,F,K
def pre(fn,e): f,B,F,K=flat(e); return fn(f)                       # precoder per sub-band, flat (BF,K,K)
def link(e,X):                                                    # predicted rate, features, true rate per user
    f,B,F,K=flat(e); g,z=pred(f,X); m=lambda x:x.reshape((B,F)+x.shape[1:]).mean(1)
    z=jnp.concatenate([z,jnp.log(f['rho'])[:,None,None]/2*jnp.ones(z.shape[:2]+(1,))-1.2],-1)
    if 'kap' in f: z=jnp.concatenate([z,2*f['kap'][...,None]-1],-1)        # multi-cell: share of interference in the mean noise power
    if 'bz' in f:                                                  # soft decoding: normal approximation, BLOCKN symbols, GAP loss; sending r succeeds iff r <= returned value
        s=sinr(f['C'],X,f.get('nu',1.))*GAP; R=jnp.log2(1+s)-jnp.sqrt((1-(1+s)**-2)/BLOCKN)*1.4427*f['bz']; return m(jnp.log2(1+g)),m(z),m(R)
    return m(jnp.log2(1+g)),m(z),m(jnp.log2(1+sinr(f['C'],X,f.get('nu',1.))))
def logits(p,z,Rb):
    t=Rb[...,None]-LV; f=jnp.concatenate([jnp.broadcast_to(z[...,None,:],t.shape+(z.shape[-1],)),jnp.clip(t,-3,3)[...,None],jnp.broadcast_to(LV/4,t.shape)[...,None]],-1)
    return jax.nn.log_softmax(-2*jnp.abs(t-.4)+3*mlp(p['rp'],f)[...,0],-1)
def stats(r,R): ok=r<=R; return (r*ok).sum(-1),((r>0)&~ok).sum(-1),(r>0).sum(-1)
@jax.jit
def act(p,e):
    f,B,F,K=flat(e); X=act2X(f,gnn(p['pi'],obs(f))); Rb,z,R=link(e,X); return LV[jnp.argmax(logits(p,z,Rb),-1)],R
def init2(key,src): k=jax.random.split(key,2); return dict(pi=src['pi'],v=src['v'],ls=jnp.full(2,-1.8),rp=mlp_init(k[0],[9,32,32,1]),rv=mlp_init(k[1],[7,32,32,1]))
binof=lambda rho:jnp.clip((10*jnp.log10(rho)/20*NBIN).astype(int),0,NBIN-1)
@jax.jit
def collect2(key,e,p,mu):
    f,B,F,K=flat(e); k=jax.random.split(key,2); o=obs(f); m=gnn(p['pi'],o); a=m+jnp.exp(p['ls'])*jax.random.normal(k[0],m.shape); X=act2X(f,a)
    ref=jnp.log2(1+pred(f,X_rrzf(f))[0]).reshape(B,F,K).mean(1).sum(-1,keepdims=True)
    Rb,z,R=link(e,X); lg=logits(p,z,Rb); c=jax.random.categorical(k[1],lg); r=LV[c]; ok=r<=R; sent=r>0; nack=sent&~ok
    b=binof(e['rho']); rk=r*ok/ref*K-mu[b][:,None]*(nack-EPS*sent); T=rk.mean(-1)
    V=gnn(p['v'],o)[...,0].mean(-1).reshape(B,F).mean(1); adv=T-V; adv=(adv-adv.mean())/(adv.std()+1e-8); ra=rk-mlp(p['rv'],z)[...,0]; ra=(ra-ra.mean())/(ra.std()+1e-8)
    oh=jax.nn.one_hot(b,NBIN); bl=(oh*nack.sum(-1,keepdims=True)).sum(0)/((oh*sent.sum(-1,keepdims=True)).sum(0)+1e-6)
    s=lambda x:x.reshape((B,F)+x.shape[1:])
    return dict(f=s(o[0]),c=s(o[1]),a=s(a),l=s(lp(a,m,p['ls'])),adv=adv,T=T,z=z,Rb=Rb,ca=c,cl=jnp.take_along_axis(lg,c[...,None],-1)[...,0],ra=ra,rk=rk),bl,(r*ok).sum(-1).mean()
def loss2(p,d,cw,eps=.2):
    B,F,K=d['f'].shape[:3]; r=lambda x:x.reshape((B*F,)+x.shape[2:]); o=(r(d['f']),r(d['c'])); A=jnp.repeat(d['adv'],F)[:,None]
    q=jnp.exp(lp(r(d['a']),gnn(p['pi'],o),p['ls'])-r(d['l'])); L=-cw*jnp.minimum(q*A,jnp.clip(q,1-eps,1+eps)*A).sum(-1).mean()/jnp.sqrt(K)
    L+=2*((gnn(p['v'],o)[...,0].mean(-1).reshape(B,F).mean(1)-d['T'])**2).mean()
    q=jnp.exp(jnp.take_along_axis(logits(p,d['z'],d['Rb']),d['ca'][...,None],-1)[...,0]-d['cl'])
    return L-jnp.minimum(q*d['ra'],jnp.clip(q,1-eps,1+eps)*d['ra']).mean()+.5*((mlp(p['rv'],d['z'])[...,0]-d['rk'])**2).mean()
@functools.partial(jax.jit,static_argnums=(5,6))
def update2(key,p,s,d,lr,ep,nb,cw,ps):
    idx=jnp.concatenate([jax.random.permutation(k,d['adv'].shape[0]).reshape(nb,-1) for k in jax.random.split(key,ep)])
    def st(c,i):
        p,s=c; g=jax.grad(loss2)(p,jax.tree.map(lambda x:x[i],d),cw); o=p['pi']; p,s=adam(p,g,s,lr)
        return ({**p,'pi':jax.tree.map(lambda a,b:a+ps*(b-a),o,p['pi']),'ls':jnp.clip(p['ls'],-3,0)},s),None
    return jax.lax.scan(st,(p,s),idx)[0]
def train2(seed,p,env,val,upd=200,warm=20,ps=.1,lr0=1e-3,lr1=3e-5,log=20,mu0=None,kap=.5,kdn=.5,mucap=20.,ep=4,nb=8,verbose=False):
    """env(key,u)->wideband batch; val: list of wideband batches"""
    key=jax.random.PRNGKey(seed); s=adam_init(p); mu=jnp.full(NBIN,.5) if mu0 is None else mu0; H=[]
    for u in range(upd+1):
        if u%log==0:
            row=[u]
            for e in val: G,n,on=stats(*act(p,e)); row+=[float(G.mean()),float(n.sum()/on.sum())]
            H.append(row+list(np.asarray(mu)))
            if verbose: print(np.round(H[-1],3),flush=True)
        if u==upd: break
        if u==warm: s=adam_init(p)
        lr=lr1+(lr0-lr1)*.5*(1+np.cos(np.pi*u/upd)); key,a,b,c=jax.random.split(key,4)
        d,bl,_=collect2(b,env(a,u),p,mu); p,s=update2(c,p,s,d,lr,ep,nb,float(u>=warm),ps); er=bl-.095; mu=jnp.clip(mu+jnp.where(er>0,kap,kdn)*er,0,mucap)
    return {**p,'mu':mu},np.array(H)
def env_iid(a,u): return wide(sample_train(a,2048,KS[u%4]))
# ---------------------------------------------------------------- baselines under the same packet-error limit
A_G=np.round(np.arange(-2.6,.41,.1),1); B_G=(-8,-6,-4,-2,-1,0,1)
def lvl(t): return LV[jnp.searchsorted(CQI,t,side='right')]
def bo_rate(e,X,a,b):      # back-off on the SINR in every sub-band, one MCS from the mean rate
    f,B,F,K=flat(e); g=pred(f,X)[0]; return lvl(jnp.log2(1+jnp.exp(a+b*f['tau'])*g).reshape(B,F,K).mean(1))
@jax.jit
def _g2(e,X):
    R=link(e,X)[2]
    def f(ab): G,n,on=stats(bo_rate(e,X,ab[0],ab[1]),R); return G.mean(),n.sum()/on.sum()
    return jax.lax.map(f,jnp.array([[a,b] for a in A_G for b in B_G],dtype=jnp.float32))
def tune2(e,X,tgt=EPS):
    G,bl=map(np.asarray,_g2(e,X)); G=np.where(bl<=tgt,G,-1); i=G.argmax(); return [(a,b) for a in A_G for b in B_G][i]
@functools.partial(jax.jit,static_argnums=(3,))
def ps_prob(key,e,X,n=200):  # success probability of every level under the assumed posterior (errors equal over sub-bands only in power)
    f,B,F,K=flat(e); A=f['S']@X; Q=H_(X)@f['S']@X; L=jnp.linalg.cholesky(Q+1e-6*jnp.eye(K)*jnp.real(diag(Q)).sum(-1)[:,None,None])
    def one(c,k):
        E=cn(k,A.shape)@H_(L); P=jnp.abs(A+jnp.sqrt(f['tau']*f['beta'])[...,None]*E)**2; d=diag(P)
        return c+(jnp.log2(1+d/(P.sum(-1)-d+1)).reshape(B,F,K).mean(1)[...,None]>=LV),None
    return jax.lax.scan(one,jnp.zeros((B,K,16)),jax.random.split(key,n))[0]/n
def ps_rate(pr,c): return LV[jnp.argmax(LV*pr-c*(1-pr)*(LV>0),-1)]
def tune_ps(pr,R,tgt=EPS):
    best=(-1,0.)
    for c in np.concatenate([[0],np.geomspace(.05,60,40)]):
        G,n,on=stats(ps_rate(pr,c),R); v=float(G.mean())
        if float(n.sum()/on.sum())<=tgt and v>best[0]: best=(v,float(c))
    return best[1]

# stronger tuning used in the final tables: wide grid, separate (a,b) and separate error limit in every SNR bin
A_W=np.round(np.arange(-1.6,1.01,.04),2); B_W=np.arange(-8,4.1,.5)
AB_W=jnp.array([[a,b] for a in A_W for b in B_W],dtype=jnp.float32)
@jax.jit
def _gb(e,X):
    f,B,F,K=flat(e); g=pred(f,X)[0]; R=link(e,X)[2]; oh=jax.nn.one_hot(binof(e['rho']),NBIN)
    def h(ab): G,n,on=stats(lvl(jnp.log2(1+jnp.exp(ab[0]+ab[1]*f['tau'])*g).reshape(B,F,K).mean(1)),R); return G@oh,n@oh,on@oh
    return jax.lax.map(h,AB_W)
def tuneb(e,X,tgt=EPS):
    G,n,on=map(np.asarray,_gb(e,X)); ok=n<=tgt*np.maximum(on,1); return AB_W[jnp.asarray(np.where(ok,G,-1).argmax(0))]      # (NBIN,2)
@jax.jit
def bob(e,X,ab):
    f,B,F,K=flat(e); g=pred(f,X)[0]; q=ab[binof(f['rho'])]; return lvl(jnp.log2(1+jnp.exp(q[:,0]+0*q[:,1])[:,None]*jnp.exp(q[:,1][:,None]*f['tau'])*g).reshape(B,F,K).mean(1))
