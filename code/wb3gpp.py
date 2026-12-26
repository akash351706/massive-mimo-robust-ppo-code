"""Wideband link over 3GPP TR 38.901 channels: the CSI is a noisy estimate that is 1 ms old; the BS derives the error power from the user speed with Jakes' model."""
from rel import *
from scipy.special import j0 as _j0
S2P=0.02                                                   # relative power of the pilot noise
class Pool:
    def __init__(s,path,n=None):
        z=np.load(path); H=z['H']; v=z['v']; H=H[:n]; v=v[:n]
        H=H/np.sqrt((abs(H[:,:,0])**2).mean((1,2)))[:,None,None,None]      # slow power control: unit mean gain at the estimation instant
        s.h0=jnp.asarray(H[:,:,0].transpose(0,2,1)); s.h1=jnp.asarray(H[:,:,1].transpose(0,2,1)); s.n=len(v)
        s.th=jnp.asarray(1-_j0(2*np.pi*v/3e8*3.5e9*1e-3)**2/(1+S2P),dtype=jnp.float32)
    def batch(s,key,B,K,snr=None): return _batch(key,B,K,s.h0,s.h1,s.th,-1. if snr is None else float(snr))
@functools.partial(jax.jit,static_argnums=(1,2))
def _batch(key,B,K,h0,h1,th,snr):
    k=jax.random.split(key,5); i=jax.random.randint(k[0],(B,K),0,h0.shape[0]); dB=jnp.where(snr<0,jax.random.uniform(k[1],(B,),maxval=20.),snr)
    beta=10**(jax.random.uniform(k[2],(B,K),minval=-.8,maxval=0.)); s=jnp.sqrt(beta)[...,None,None]
    H=jnp.swapaxes(h1[i]*s,1,2); Hh=jnp.swapaxes((h0[i]+np.sqrt(S2P)*cn(k[3],h0[i].shape))/np.sqrt(1+S2P)*s,1,2)      # (B,F,K,M)
    g=jnp.sqrt(1-th[i])[:,None,:,None]*Hh
    return dict(S=g@H_(g),C=H@H_(g),Sh=Hh@H_(Hh),Ch=H@H_(Hh),tau=th[i],beta=beta,M=jnp.full((B,),float(h0.shape[-1])),rho=10**(dB/10))

@jax.jit
def _s1(pi,s,f,lr): 
    g=jax.grad(lambda q:gd_loss({'pi':q},f))(pi); return adam(pi,g,s,lr)
def stage1_site(seed,p,pool,K=8,upd=600,B=256,lr0=1e-3,lr1=3e-5):
    """Stage 1 repeated on the CSI estimates collected at the site: no true channel, no feedback"""
    key=jax.random.PRNGKey(seed+3000); pi=p['pi']; s=adam_init(pi)
    for u in range(upd): key,a=jax.random.split(key); pi,s=_s1(pi,s,flat(pool.batch(a,B,K))[0],lr1+(lr0-lr1)*.5*(1+np.cos(np.pi*u/upd)))
    return {**p,'pi':pi}
def site(seed,p,pool,val,s1=True,upd=200,B=1024,ps=.2,log=20,verbose=False,warm=10):
    p=dict(p); mu=p.pop('mu'); p['ls']=jnp.full(2,-1.6)
    if s1: p=stage1_site(seed,p,pool)
    return train2(seed,p,lambda a,u:pool.batch(a,B,8),val,upd=upd,warm=warm,ps=ps,log=log,mu0=mu+.3,verbose=verbose)
