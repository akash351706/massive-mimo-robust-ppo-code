"""Learning-based precoder baselines, re-implemented in the K x K formulation of this paper, and the mismatch cases."""
from cdppo import *
import cdppo
# (a) supervised multiplier network, after Shi et al. 2021: the network imitates the regularisation and power of converged robust WMMSE
def targets(e):
    X=X_rwmmse(e,30); A=e['S']@X; P2=jnp.abs(A)**2; nv=e['tau']*e['beta']*e['rho'][:,None]+1; T=P2.sum(-1)+nv; I=T-diag(P2); lam=jnp.maximum(1/I-1/T,1e-9)
    al=(lam*nv).sum(-1,keepdims=True)/e['rho'][:,None]/lam; p=jnp.real(jnp.einsum('bik,bij,bjk->bk',jnp.conj(X),e['S'],X))
    return jnp.clip(jnp.log(al/alpha0(e)[:,None]),-4,4),p/e['rho'][:,None]
def sup_loss(p,e,y):
    a=gnn(p['pi'],obs(e)); q=jax.nn.log_softmax(2*a[...,1],-1)
    return (y[1]*(a[...,0]-y[0])**2).sum(-1).mean()+(y[1]*(jnp.log(y[1]+1e-6)-q)).sum(-1).mean()
@jax.jit
def sup_step(p,s,e,lr): g=jax.grad(sup_loss)(p,e,targets(e)); return adam(p,g,s,lr)
def train_sup(seed,upd=2000,B=512):
    key=jax.random.PRNGKey(seed+500); key,k=jax.random.split(key); p=init(k); s=adam_init(p)
    for u in range(upd): key,a=jax.random.split(key); p,s=sup_step(p,s,sample_train(a,B,KS[u%4]),5e-5+(2e-3-5e-5)*.5*(1+np.cos(np.pi*u/upd)))
    return p
# (b) unfolded robust WMMSE, after Hu et al. 2021 and Wang and Liu 2025: T layers, learned scalars per layer
def unf_X(th,e):
    S=e['S']; K=S.shape[-1]; nv=e['tau']*e['beta']+1/e['rho'][:,None]; X=X_rrzf(e)
    for l in range(th.shape[0]):
        A=S@X; P=jnp.real(jnp.einsum('bik,bik->b',jnp.conj(X),A)); d=diag(A); T=jnp.sum(jnp.abs(A)**2,-1)+nv*P[:,None]
        v=d/T; er=jnp.clip(1-jnp.abs(d)**2/T,1e-6,1); u=er**(-jnp.exp(th[l,0])); lam=jnp.maximum(u*jnp.abs(v)**2,1e-9); nu=jnp.sum(lam*nv,-1,keepdims=True)*jnp.exp(th[l,1])
        Y=jnp.linalg.inv(S+((nu/lam)[...,None]*jnp.eye(K)).astype(S.dtype))*(u*v/lam)[:,None,:]
        Y=Y*jnp.sqrt(e['rho']/jnp.real(jnp.einsum('bik,bij,bjk->b',jnp.conj(Y),S,Y)))[:,None,None]
        X=Y+th[l,2]*(Y-X); X=X*jnp.sqrt(e['rho']/jnp.real(jnp.einsum('bik,bij,bjk->b',jnp.conj(X),S,X)))[:,None,None]
    return X
def unf_loss(th,e): return -(jnp.log2(1+pred(e,unf_X(th,e))[0]).sum(-1)/jnp.log2(1+pred(e,X_rrzf(e))[0]).sum(-1)).mean()
@jax.jit
def unf_step(th,s,e,lr): g=jax.grad(unf_loss)(th,e); return adam(th,g,s,lr)
def train_unf(seed,L=3,upd=800,B=512):
    key=jax.random.PRNGKey(seed+700); th=jnp.zeros((L,3)); s=adam_init(th)
    for u in range(upd): key,a=jax.random.split(key); th,s=unf_step(th,s,sample_train(a,B,KS[u%4]),1e-2*(1-u/upd)+1e-4)
    return th
# mismatch cases: K=8, M=32, SNR uniform in 0-20 dB; e['tau'] is what the BS believes
def case(name):
    def f(key,B,K,M):
        k=jax.random.split(key,9); tau=jax.random.uniform(k[0],(B,K),minval=0.,maxval=.4); rho=10**(jax.random.uniform(k[1],(B,),minval=0.,maxval=2.)); beta=10**(jax.random.uniform(k[2],(B,K),minval=-.8,maxval=0.))
        Z=cn(k[5],(B,K,M)); E=cn(k[6],(B,K,M)); th=tau
        if name=='under': th=tau/2
        if name=='over': th=2*tau
        if name=='noisy': th=jnp.clip(tau+.1*jax.random.normal(k[7],(B,K)),0,.6)
        if name=='corr':
            L=jnp.linalg.cholesky(.8**jnp.abs(jnp.arange(M)[:,None]-jnp.arange(M)[None,:])+1e-5*jnp.eye(M)).astype(Z.dtype); Z=Z@L.T; E=E@L.T
        if name=='mp5':
            ang=jnp.deg2rad(jax.random.uniform(k[3],(B,K,1),minval=-60.,maxval=60.)+jax.random.laplace(k[4],(B,K,20))*5/np.sqrt(2)); A=jnp.exp(1j*np.pi*jnp.arange(M)*jnp.sin(ang)[...,None])/np.sqrt(20)
            Z=jnp.einsum('bkl,bklm->bkm',cn(k[5],(B,K,20)),A); E=jnp.einsum('bkl,bklm->bkm',cn(k[6],(B,K,20)),A)
        s=jnp.sqrt(beta)[...,None]; t=tau[...,None]; H=Z*s
        return grams(H,jnp.sqrt(1-t)*H+jnp.sqrt(t)*E*s,tau,beta,jnp.full((B,),float(M)),rho,th)
    return jax.jit(f,static_argnums=(1,2,3))
CASES=('under','over','noisy','corr','mp5')
def use_case(name): jax.clear_caches(); cdppo.sample_mismatch=case(name); return cdppo.sample_mismatch
