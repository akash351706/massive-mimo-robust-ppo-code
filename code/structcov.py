"""Robust precoding with a known, arbitrary error covariance per user.
Family: W = Om^-1 G^H (G Om^-1 G^H + diag(1/lam))^-1 with scaled columns, Om = sum_i lam_i conj(R_i) + (sum_i lam_i / rho) I; 2K free values (lam_k, p_k)."""
import numpy as np, jax, jax.numpy as jnp, functools
from rel import *
def grad_check(n=20,M=12,K=6,rho=10.,seed=0):
    from scipy.optimize import minimize
    g=np.random.default_rng(seed); c=lambda *s:(g.normal(size=s)+1j*g.normal(size=s))/np.sqrt(2); err=[]; served=[]
    jax.config.update('jax_enable_x64',True)
    for _ in range(n):
        t=g.uniform(.02,.4,K); be=10**g.uniform(-.8,0,K); R=[]
        for k in range(K): A=c(M,3); Q=A@A.conj().T+.1*np.eye(M); R.append(Q/np.trace(Q).real*M*be[k]*t[k])                 # strongly coloured, different for every user
        R=np.array(R); G=c(K,M)*np.sqrt(be*(1-t))[:,None]
        def f(x):
            W=(x[:M*K]+1j*x[M*K:]).reshape(M,K); W=W*jnp.sqrt(rho/jnp.sum(jnp.abs(W)**2)); P=jnp.abs(G@W)**2; d=jnp.diag(P); U=jnp.real(jnp.einsum('mk,imn,nk->i',jnp.conj(W),jnp.conj(R),W)); I=P.sum(1)-d+U+1; return -jnp.sum(jnp.log2(1+d/I)),(W,d,I)
        vg=jax.jit(jax.value_and_grad(lambda x:f(x)[0])); W0=np.linalg.solve(G.conj().T@G+np.eye(M),G.conj().T); o=minimize(lambda x:tuple(np.asarray(v,float) for v in vg(x)),np.r_[W0.real.ravel(),W0.imag.ravel()],jac=True,method='L-BFGS-B',options=dict(maxiter=20000,maxfun=40000,ftol=1e-16,gtol=1e-11))
        v,(W,d,I)=f(o.x); W,d,I=map(np.asarray,(W,d,I)); on=d>1e-6; lam=1/I[on]-1/(I[on]+d[on]); Gs=G[on]; Om=np.einsum('i,imn->mn',lam,R[on].conj())+lam.sum()/rho*np.eye(M)
        V=np.linalg.solve(Om,Gs.conj().T); V=V@np.linalg.inv(Gs@V+np.diag(1/lam)); W2=np.zeros_like(W); W2[:,on]=V/np.linalg.norm(V,axis=0)*np.linalg.norm(W[:,on],axis=0)
        v2=f(np.r_[W2.real.ravel(),W2.imag.ravel()])[0]
        al=lam.sum()/rho/lam+np.real(np.trace(R[on],axis1=1,axis2=2)@lam)/M/lam; Vi=Gs.conj().T@np.linalg.inv(Gs@Gs.conj().T+np.diag(al)); W3=np.zeros_like(W); W3[:,on]=Vi/np.linalg.norm(Vi,axis=0)*np.linalg.norm(W[:,on],axis=0)
        v3=f(np.r_[W3.real.ravel(),W3.imag.ravel()])[0]; err.append((abs(v2/v-1),1-float(v3/v))); served.append(int(on.sum()))
    jax.config.update('jax_enable_x64',False); return np.array(err),served
# ---------------- channels with explicit covariance
@functools.partial(jax.jit,static_argnums=(1,2,3,4))
def chan(key,B,K,M,kind):
    k=jax.random.split(key,8); tau=jax.random.uniform(k[0],(B,K),maxval=.4); rho=10**(jax.random.uniform(k[1],(B,),maxval=2.)); be=10**(jax.random.uniform(k[2],(B,K),minval=-.8,maxval=0.))
    if kind=='corr': R=jnp.broadcast_to((.8**jnp.abs(jnp.arange(M)[:,None]-jnp.arange(M)[None,:])).astype(jnp.complex64),(B,K,M,M)); L=jnp.linalg.cholesky(R[0,0]+1e-5*jnp.eye(M)); z=lambda q:cn(q,(B,K,M))@L.T
    else:
        ang=jnp.deg2rad(jax.random.uniform(k[3],(B,K,1),minval=-60.,maxval=60.)+jax.random.laplace(k[4],(B,K,20))*(5. if kind=='mp5' else 10.)/np.sqrt(2)); A=jnp.exp(1j*np.pi*jnp.arange(M)*jnp.sin(ang)[...,None])/np.sqrt(20); R=jnp.einsum('bklm,bkln->bkmn',A,jnp.conj(A)); z=lambda q:jnp.einsum('bkl,bklm->bkm',cn(q,(B,K,20)),A)
    s=jnp.sqrt(be)[...,None]; t=tau[...,None]; H=z(k[5])*s; Hh=jnp.sqrt(1-t)*H+jnp.sqrt(t)*z(k[6])*s; return dict(H=H,G=jnp.sqrt(1-t)*Hh,R=R*(tau*be)[...,None,None],tau=tau,rho=rho)
def quad(W,R): return jnp.real(jnp.einsum('bmk,bimn,bnk->bi',jnp.conj(W),jnp.conj(R),W))
@functools.partial(jax.jit,static_argnums=(1,2))
def solve(e,full,it=30):
    G,rho=e['G'],e['rho']; M=G.shape[-1]; R=e['R']
    if not full: R=(jnp.trace(R,axis1=2,axis2=3)/M)[...,None,None]*jnp.eye(M)
    R=R.astype(jnp.complex64); Gh=H_(G); n2=lambda W:W*jnp.sqrt(rho/jnp.sum(jnp.abs(W)**2,(1,2)))[:,None,None]
    W=n2(jnp.linalg.solve(Gh@G+R.sum(1).conj()+(G.shape[1]/rho)[:,None,None]*jnp.eye(M),Gh))
    def st(W,_):
        A=G@W; d=diag(A); T=jnp.sum(jnp.abs(A)**2,-1)+quad(W,R)+1; v=d/T; u=1/jnp.maximum(1-jnp.abs(d)**2/T,1e-6); lam=jnp.maximum(u*jnp.abs(v)**2,1e-9)
        Q=(Gh*lam[:,None,:])@G+jnp.einsum('bi,bimn->bmn',lam,jnp.conj(R))+(lam.sum(-1)/rho)[:,None,None]*jnp.eye(M); return n2(jnp.linalg.solve(Q,Gh*(u*v)[:,None,:])),None
    W=jax.lax.scan(st,W,None,length=it)[0]; A=jnp.abs(G@W)**2; d=diag(A); g=d/(A.sum(-1)-d+quad(W,R)+1); C=jnp.abs(e['H']@W)**2; c=diag(C); return g,jnp.log2(1+c/(C.sum(-1)-c+1))
