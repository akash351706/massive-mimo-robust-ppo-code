"""WMMSE-anchored policy: the precoder action is a correction to three unfolded robust WMMSE iterations.
Zero action returns the unfolded solution. Everything else (PPO, own credit, error limit, rate network) is as in rel.py."""
import rel
from rel import *
from learned import unf_X, case, CASES
def anchor(th,f):                       # per-user regularisation and power of the unfolded solution, flat batch
    S=f['S']; X=jax.lax.stop_gradient(unf_X(th,f)); P2=jnp.abs(S@X)**2; nv=f['tau']*f['beta']*f['rho'][:,None]+1
    T=P2.sum(-1)+nv; I=T-diag(P2); lam=jnp.maximum(1/I-1/T,1e-9); al=(lam*nv).sum(-1,keepdims=True)/f['rho'][:,None]/lam
    p=jnp.real(jnp.einsum('bik,bij,bjk->bk',jnp.conj(X),S,X)); return jnp.log(jnp.clip(al/alpha0(f)[:,None],1e-2,1e3)),jnp.log(p/f['rho'][:,None]+1e-5)
def obsA(f,an):
    o,c=obs(f); K=o.shape[1]; return jnp.concatenate([o,(an[0]/2)[...,None],((an[1]+jnp.log(K))/2)[...,None]],-1),c
def act2XA(f,an,a):
    a=jnp.clip(a,-3,3); return build(f['S'],alpha0(f)[:,None]*jnp.exp(an[0]+a[...,0]),f['rho'][:,None]*jax.nn.softmax(an[1]+a[...,1],-1))
def initA(key,src,th):                  # rate network from the trained agent, new correction network with zero output
    k=jax.random.split(key,2); return dict(pi=gnn_init(k[0],2,48,fin=8),v=gnn_init(k[1],1,48,fin=8),ls=jnp.full(2,-1.6),rp=src['rp'],rv=src['rv'],th=jnp.asarray(th))
@jax.jit
def actA(p,e):
    f,B,F,K=flat(e); an=anchor(p['th'],f); X=act2XA(f,an,gnn(p['pi'],obsA(f,an))); Rb,z,R=link(e,X); return LV[jnp.argmax(logits(p,z,Rb),-1)],R
@jax.jit
def collectA(key,e,p,mu):
    f,B,F,K=flat(e); k=jax.random.split(key,2); an=anchor(p['th'],f); o=obsA(f,an); m=gnn(p['pi'],o); a=m+jnp.exp(p['ls'])*jax.random.normal(k[0],m.shape); X=act2XA(f,an,a)
    X0=act2XA(f,an,0*a); ref=jnp.log2(1+pred(f,X0)[0]).reshape(B,F,K).mean(1).sum(-1,keepdims=True)
    Rb,z,R=link(e,X); lg=logits(p,z,Rb); c=jax.random.categorical(k[1],lg); r=LV[c]; ok=r<=R; sent=r>0; nack=sent&~ok
    b=binof(e['rho']); rk=r*ok/ref*K-mu[b][:,None]*(nack-EPS*sent); T=rk.mean(-1)
    V=gnn(p['v'],o)[...,0].mean(-1).reshape(B,F).mean(1); adv=T-V; adv=(adv-adv.mean())/(adv.std()+1e-8); ra=rk-mlp(p['rv'],z)[...,0]; ra=(ra-ra.mean())/(ra.std()+1e-8)
    oh=jax.nn.one_hot(b,NBIN); bl=(oh*nack.sum(-1,keepdims=True)).sum(0)/((oh*sent.sum(-1,keepdims=True)).sum(0)+1e-6); s=lambda x:x.reshape((B,F)+x.shape[1:])
    return dict(f=s(o[0]),c=s(o[1]),a=s(a),l=s(lp(a,m,p['ls'])),adv=adv,T=T,z=z,Rb=Rb,ca=c,cl=jnp.take_along_axis(lg,c[...,None],-1)[...,0],ra=ra,rk=rk,gp=(r*ok).sum(-1)),bl
def trainA(seed,p,env,val,upd=200,warm=10,ps=.5,lr0=1e-3,lr1=3e-5,log=20,mu0=None,kap=.5,kdn=2.,mucap=1.,verbose=False):
    key=jax.random.PRNGKey(seed); th=p['th']; q={k:v for k,v in p.items() if k not in('th','mu')}; s=adam_init(q); mu=jnp.full(NBIN,.2) if mu0 is None else mu0; H=[]
    for u in range(upd+1):
        if u%log==0:
            row=[u]
            for e in val: G,n,on=stats(*actA({**q,'th':th},e)); row+=[float(G.mean()),float(n.sum()/on.sum())]
            H.append(row+list(np.asarray(mu)))
            if verbose: print(np.round(H[-1],3).tolist(),flush=True)
        if u==upd: break
        if u==warm: s=adam_init(q)
        lr=lr1+(lr0-lr1)*.5*(1+np.cos(np.pi*u/upd)); key,a,b,c=jax.random.split(key,4)
        d,bl=collectA(b,env(a,u),{**q,'th':th},mu); q,s=update2(c,q,s,d,lr,4,8,float(u>=warm),ps); er=bl-.095; mu=jnp.clip(mu+jnp.where(er>0,kap,kdn)*er,0,mucap)
    return {**q,'th':th,'mu':mu},np.array(H)
