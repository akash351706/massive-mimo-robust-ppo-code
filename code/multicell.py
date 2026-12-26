"""Downlink with interference from neighbouring cells.
19 hexagonal sites, path-loss exponent 3.7, 6 dB shadowing, strongest-cell association. The six strongest neighbours are simulated slot by slot:
each is active with probability `load` and serves K users of its own with robust RZF. The other twelve contribute their mean power.
The BS knows only the mean noise-plus-interference power of each user; gains are normalised by it, so the precoders keep their form.
nu = actual / mean noise-plus-interference power (unknown to the BS), kap = interference share of the mean (known)."""
import rel
from rel import *
from learned import unf_X
from functools import partial
def drop(n,seed,al=3.7,sh=6.):
    g=np.random.default_rng(seed); ax=[(a+b/2,b*np.sqrt(3)/2) for a in range(-2,3) for b in range(-2,3) if abs(a+b)<=2]; S=np.array(sorted(ax,key=lambda p:p[0]**2+p[1]**2)); out=[]
    while sum(map(len,out))<n:
        p=g.uniform(-1,1,(4*n,2)); d=np.maximum(np.linalg.norm(p[:,None]-S[None],axis=-1),.05); G=-37*np.log10(d)*al/3.7+sh*g.normal(size=d.shape); k=(G.argmax(1)==0); out.append(10**((G[k]-G[k][:,:1])/10)[:,1:])
    R=-np.sort(-np.concatenate(out)[:n],1); return jnp.asarray(R[:,:6],jnp.float32),jnp.asarray(R[:,6:].sum(1),jnp.float32)
@partial(jax.jit,static_argnums=(1,2,3))
def _mc(key,B,K,M,near,far,load,snr,lb):
    k=jax.random.split(key,12); rho=10**(jnp.where(snr<0,jax.random.uniform(k[0],(B,),maxval=20.),snr)/10); tau=jax.random.uniform(k[1],(B,K),maxval=.4); b=10**(jax.random.uniform(k[2],(B,K),minval=-.8,maxval=0.))
    i=jax.random.randint(k[3],(B,K),0,near.shape[0]); g=near[i]*b[...,None]; gf=far[i]*b                 # (B,K,6), (B,K)
    mean=1+lb*rho[:,None]*(g.sum(-1)+gf);                                                                 # what the BS believes
    on=(jax.random.uniform(k[4],(B,6))<load)
    def cell(c,q):                                                                                         # received power from one neighbour per unit gain
        a=jax.random.split(q,5); t=jax.random.uniform(a[0],(B,K),maxval=.4); be=10**(jax.random.uniform(a[1],(B,K),minval=-.8,maxval=0.))/(1+load*rho[:,None]*(jax.random.permutation(a[4],g.sum(-1)))); s=jnp.sqrt(be)[...,None]
        Hh=cn(a[2],(B,K,M))*s; G=jnp.sqrt(1-t)[...,None]*Hh; e=dict(S=G@H_(G),tau=t,beta=be,rho=rho); X=X_rrzf(e); Q=H_(X)@e['S']@X; L=jnp.linalg.cholesky(Q+1e-5*rho[:,None,None]*jnp.eye(K))
        return c,(jnp.abs(cn(a[3],(B,K,K))@H_(L))**2).sum(-1)
    P=jax.lax.scan(cell,0,jax.random.split(k[5],6))[1]                                                      # (6,B,K)
    inst=1+load*rho[:,None]*gf+jnp.einsum('lbk,bkl,bl->bk',P,g,on.astype(jnp.float32)); be=b/mean; s=jnp.sqrt(be)[...,None]
    H=cn(k[6],(B,K,M))*s; E=cn(k[7],(B,K,M))*s; t=tau[...,None]
    e=wide(grams(H,jnp.sqrt(1-t)*H+jnp.sqrt(t)*E,tau,be,jnp.full((B,),float(M)),rho)); return {**e,'nu':inst/mean,'kap':1-1/mean}
def mc(key,B,pool,load,K=8,M=32,snr=-1.,lb=None): return _mc(key,B,K,M,*pool,load,snr,load if lb is None else lb)
SCEN={'load50':(.5,.5),'load100':(1.,1.),'stale':(.75,.25)}                                              # (true load, load assumed by the BS)
def grow(p):                                                                                               # one more input (interference share), initial weight zero
    q=dict(p)
    for n,pos in (('rp',7),('rv',7)): l=dict(q[n][0]); l['w']=jnp.insert(jnp.asarray(l['w']),pos,0.,axis=0); q[n]=[l]+list(q[n][1:])
    return q
# back-off with a term for the interference share: ln b = a + b tau + c kappa, separate in every SNR interval
def _lv(f,g,q,B,F,K): return lvl(jnp.log2(1+jnp.exp(q[...,0:1]+q[...,1:2]*f['tau']+q[...,2:3]*f['kap'])*g).reshape(B,F,K).mean(1))
@jax.jit
def _g3(e,X,grid):                                                                                         # grid (n,NBIN,3)
    f,B,F,K=flat(e); g=pred(f,X)[0]; R=link(e,X)[2]; b=binof(e['rho']); oh=jax.nn.one_hot(b,NBIN)
    def h(q): G,n,on=stats(_lv(f,g,q[b],B,F,K),R); return G@oh,n@oh,on@oh
    return jax.lax.map(h,grid)
def tune3(e,X,tgt=EPS,kap=True):
    mk=lambda a,b,c:np.array([[x,y,z] for x in a for y in b for z in c],np.float32); G0=np.repeat(mk(np.arange(-2,.61,.2),np.arange(-6,3.1,1.5),np.arange(-4,1.1,.5) if kap else [0.])[:,None],NBIN,1); best=None
    for d in (None,mk(np.arange(-.2,.21,.1),np.arange(-1,1.1,.5),np.arange(-.5,.51,.25) if kap else [0.]),mk(np.arange(-.12,.13,.04),np.arange(-.5,.51,.25),np.arange(-.2,.21,.1) if kap else [0.]),mk(np.arange(-.12,.13,.04),np.arange(-.5,.51,.25),np.arange(-.2,.21,.1) if kap else [0.])):
        g=G0 if d is None else best[None]+d[:,None]; A,n,on=map(np.asarray,_g3(e,X,jnp.asarray(g))); i=np.where(n<=tgt*np.maximum(on,1),A,-1).argmax(0); best=g[i,np.arange(NBIN)]
    return jnp.asarray(best)
@jax.jit
def bo3(e,X,ab): f,B,F,K=flat(e); return _lv(f,pred(f,X)[0],ab[binof(f['rho'])],B,F,K)
