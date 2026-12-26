"""Stronger baselines: learned rate selection on a fixed robust WMMSE precoder, correction of the reported error power, outer-loop link adaptation (OLLA), soft decoding."""
import rel
from evaluate2 import *
from anchor import actA,anchor,obsA,act2XA
IT=20
RW=jax.jit(lambda f:X_rwmmse(f,IT))
def tcorr(e,s,c):                                          # the BS replaces the reported tau by clip(s tau + c) and recomputes everything that depends on it
    t=jnp.clip(s*e['tau']+c,0,.8); a=jnp.sqrt(1-t); ex=(None,)*(e['S'].ndim-3); A=a[(slice(None),)+ex+(slice(None),)]
    return {**e,'tau':t,'S':e['Sh']*A[...,:,None]*A[...,None,:],'C':e['Ch']*A[...,None,:]}
def wlink(e): X=RW(flat(e)[0]); return link(e,X)
# ---- rate network alone; lk(e) -> predicted rate, features, true rate
def trainR(seed,p,env,val,lk,upd=150,B=2048,lr0=1e-3,lr1=3e-5,log=30,kap=.5,kdn=2.,mucap=1.,mu0=None,ep=4,nb=8):
    q=dict(rp=p['rp'],rv=p['rv']); s=adam_init(q); key=jax.random.PRNGKey(seed+900); mu=jnp.full(NBIN,.2) if mu0 is None else mu0; H=[]
    def ls(q,d):
        w=jnp.exp(jnp.take_along_axis(logits(q,d['z'],d['Rb']),d['ca'][...,None],-1)[...,0]-d['cl']); return -jnp.minimum(w*d['ra'],jnp.clip(w,.8,1.2)*d['ra']).mean()+.5*((mlp(q['rv'],d['z'])[...,0]-d['rk'])**2).mean()
    @jax.jit
    def step(key,q,s,e,mu,lr):
        k=jax.random.split(key,2); Rb,z,R=lk(e); lg=logits(q,z,Rb); c=jax.random.categorical(k[0],lg); r=LV[c]; ok=r<=R; sent=r>0; nack=sent&~ok; b=binof(e['rho']); K=r.shape[1]
        rk=r*ok/Rb.sum(-1,keepdims=True)*K-mu[b][:,None]*(nack-EPS*sent); ra=rk-mlp(q['rv'],z)[...,0]; ra=(ra-ra.mean())/(ra.std()+1e-8)
        d=dict(z=z,Rb=Rb,ca=c,cl=jnp.take_along_axis(lg,c[...,None],-1)[...,0],ra=ra,rk=rk); idx=jnp.concatenate([jax.random.permutation(x,B).reshape(nb,-1) for x in jax.random.split(k[1],ep)])
        def st(c,i): q,s=c; g=jax.grad(ls)(q,jax.tree.map(lambda x:x[i],d)); return adam(q,g,s,lr),None
        (q,s),_=jax.lax.scan(st,(q,s),idx); oh=jax.nn.one_hot(b,NBIN); return q,s,(oh*nack.sum(-1,keepdims=True)).sum(0)/((oh*sent.sum(-1,keepdims=True)).sum(0)+1e-6)
    for u in range(upd+1):
        if u%log==0: o=[stats(*actR(q,e,lk)) for e in val]; H.append([u,float(np.mean([g[0].mean() for g in o])),float(sum(g[1].sum() for g in o)/sum(g[2].sum() for g in o))]+list(np.asarray(mu)))
        if u==upd: break
        key,a,b=jax.random.split(key,3); q,s,bl=step(b,q,s,env(a,u),mu,lr1+(lr0-lr1)*.5*(1+np.cos(np.pi*u/upd))); er=bl-.095; mu=jnp.clip(mu+jnp.where(er>0,kap,kdn)*er,0,mucap)
    return {**q,'mu':mu},np.array(H)
@functools.partial(jax.jit,static_argnums=2)
def actR(p,e,lk): Rb,z,R=lk(e); return LV[jnp.argmax(logits(p,z,Rb),-1)],R
CF={n:case(n) for n in CASES}; CF['under+mp10']=sample_mismatch; NAMES=('under','over','noisy','corr','mp5','under+mp10')
SG=(0.,.25,.5,.75,1.,1.5,2.,2.5,3.,4.); CG=(0.,.05,.1,.2)
def tune_tau(e,verbose=False):                             # scale and shift of the reported tau, chosen together with the back-off; returns (s,c), table (NBIN,2)
    best=(-1,)
    for s in SG:
        for c in CG:
            q=tcorr(e,s,c); X=RW(flat(q)[0]); ab=tuneb(q,X); G,n,on=stats(bob(q,X,ab),link(q,X)[2]); v=float(G.mean())
            if v>best[0]: best=(v,s,c,ab)
    return best[1:]
# ---- sessions: S groups of 8 users that keep tau (true and reported), gain and direction for T slots; fading is new in every slot
@functools.partial(jax.jit,static_argnums=(0,2,3))
def sess(name,key,S,T,K=8,M=32):
    k=jax.random.split(key,9); rp=lambda x:jnp.repeat(x,T,0); tau=jax.random.uniform(k[0],(S,K),maxval=.4); rho=rp(10**(jax.random.uniform(k[1],(S,),maxval=2.))); be=rp(10**(jax.random.uniform(k[2],(S,K),minval=-.8,maxval=0.))); B=S*T
    th={'under':tau/2,'under+mp10':tau/2,'over':2*tau,'noisy':jnp.clip(tau+.1*jax.random.normal(k[7],(S,K)),0,.6)}.get(name,tau); tau,th=rp(tau),rp(th); Z=cn(k[5],(B,K,M)); E=cn(k[6],(B,K,M))
    if name=='corr': L=jnp.linalg.cholesky(.8**jnp.abs(jnp.arange(M)[:,None]-jnp.arange(M)[None,:])+1e-5*jnp.eye(M)).astype(Z.dtype); Z=Z@L.T; E=E@L.T
    if name in('mp5','under+mp10'):
        ang=jnp.deg2rad(jax.random.uniform(k[3],(S,K,1),minval=-60.,maxval=60.)+jax.random.laplace(k[4],(S,K,20))*(5 if name=='mp5' else 10)/np.sqrt(2)); A=rp(jnp.exp(1j*np.pi*jnp.arange(M)*jnp.sin(ang)[...,None])/np.sqrt(20)); Z=jnp.einsum('bkl,bklm->bkm',cn(k[5],(B,K,20)),A); E=jnp.einsum('bkl,bklm->bkm',cn(k[6],(B,K,20)),A)
    s=jnp.sqrt(be)[...,None]; t=tau[...,None]; H=Z*s; return wide(grams(H,jnp.sqrt(1-t)*H+jnp.sqrt(t)*E*s,tau,be,jnp.full((B,),float(M)),rho,th))
DB=np.log(10)/10
def olla_run(pick,R,S,T,step,tgt,o0=0.):                   # pick(t-slice data, offset) -> level; step in dB for a NACK, step*tgt/(1-tgt) for an ACK
    up=step*tgt/(1-tgt)*DB; dn=step*DB
    def f(o,x): r=pick(x[0],o); ok=r<=x[1]; o=jnp.clip(o+jnp.where((r>0)&~ok,-dn,up),-3,3); return o,(r*ok,(r>0)&~ok,r>0)
    return f
@functools.partial(jax.jit,static_argnums=(4,5))
def olla_w(g,lb,R,par,S,T):                                # WMMSE: g predicted SINR, lb = ln of the starting back-off
    q=lambda x:x.reshape((S,T)+x.shape[1:]).swapaxes(0,1); f=olla_run(lambda d,o:lvl(jnp.log2(1+jnp.exp(d[1]+o)*d[0])),None,S,T,par[0],par[1]); return jax.lax.scan(f,jnp.zeros((S,g.shape[1])),((q(g),q(lb)),q(R)))[1]
@functools.partial(jax.jit,static_argnums=(5,6))
def olla_p(p,Rb,z,R,par,S,T):                              # learned rate network with the offset applied to its predicted SINR
    q=lambda x:x.reshape((S,T)+x.shape[1:]).swapaxes(0,1)
    def pick(d,o): g=jnp.exp(o)*(2**d[0]-1); return LV[jnp.argmax(logits(p,d[1].at[...,0].set(jnp.log(g+1e-3)/2),jnp.log2(1+g)),-1)]
    return jax.lax.scan(olla_run(pick,None,S,T,par[0],par[1]),jnp.zeros((S,R.shape[1])),((q(Rb),q(z)),q(R)))[1]
PAR=[(s,t) for s in (.05,.1,.2,.5,1.) for t in (.02,.05,.08,.1)]
def summ(o,t0=0): a,n,on=[x[t0:] for x in o]; return float(a.sum(-1).mean()),float(n.sum()/on.sum()),np.asarray(a.sum(-1).mean(0))
def best_par(fn):                                          # largest goodput over the whole session with at most 10% errors
    v=[(summ(fn(jnp.array(p))),p) for p in PAR]; ok=[x for x in v if x[0][1]<=EPS+1e-4] or [min(v,key=lambda x:x[0][1])]; return max(ok,key=lambda x:x[0][0])[1]
@jax.jit
def policyA(p,e): f,B,F,K=flat(e); an=anchor(p['th'],f); return link(e,act2XA(f,an,gnn(p['pi'],obsA(f,an))))
@jax.jit
def policyB(p,e): f,B,F,K=flat(e); return link(e,act2X(f,gnn(p['pi'],obs(f))))
