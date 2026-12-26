"""Covariance-aware anchored policy. The BS estimates each user's spatial covariance from NS past CSI estimates (shrunk towards the identity) and scales it
with the reported error power. Precoders are taken from the generalised family of structcov.py; the action corrects (lam_k, p_k) of a short robust WMMSE run."""
from structcov import *
from rel import *
NS,SHR,NIT=64,.1,4
@functools.partial(jax.jit,static_argnums=(1,2,3,4))
def cenv(key,B,K,M,kind):
    """kind: corr | mp5 | mp10u (multipath 10 degrees with the error power reported at half its value)"""
    k=jax.random.split(key,9); tau=jax.random.uniform(k[0],(B,K),maxval=.4); rho=10**(jax.random.uniform(k[1],(B,),maxval=2.)); be=10**(jax.random.uniform(k[2],(B,K),minval=-.8,maxval=0.))
    if kind=='corr': L=jnp.linalg.cholesky(.8**jnp.abs(jnp.arange(M)[:,None]-jnp.arange(M)[None,:])+1e-5*jnp.eye(M)).astype(jnp.complex64); z=lambda q,n:cn(q,(B,K,n,M))@L.T
    else:
        ang=jnp.deg2rad(jax.random.uniform(k[3],(B,K,1),minval=-60.,maxval=60.)+jax.random.laplace(k[4],(B,K,20))*(5. if kind=='mp5' else 10.)/np.sqrt(2)); A=jnp.exp(1j*np.pi*jnp.arange(M)*jnp.sin(ang)[...,None])/np.sqrt(20); z=lambda q,n:cn(q,(B,K,n,20))@A
    s=jnp.sqrt(be)[...,None]; t=tau[...,None]; H=z(k[5],1)[:,:,0]*s; Hh=jnp.sqrt(1-t)*H+jnp.sqrt(t)*z(k[6],1)[:,:,0]*s; th=tau/2 if kind=='mp10u' else tau
    Y=z(k[7],NS); R=jnp.swapaxes(Y,-1,-2)@jnp.conj(Y)/NS; R=(1-SHR)*R+SHR*(jnp.real(jnp.trace(R,axis1=2,axis2=3))/M)[...,None,None]*jnp.eye(M)
    G=jnp.sqrt(1-th)[...,None]*Hh; return dict(H=H,G=G,R=(R*(th*be)[...,None,None]).astype(jnp.complex64),tau=th,beta=be,rho=rho,M=jnp.full((B,),float(M)),S=G@H_(G))
def lam_of(W,e): A=jnp.abs(e['G']@W)**2; d=diag(A); T=A.sum(-1)+quad(W,e['R'])+1; return jnp.maximum(1/(T-d)-1/T,1e-9)
def famW(e,lam,p):                                  # generalised family, eq. (general)
    G,M=e['G'],e['G'].shape[-1]; Gh=H_(G); Q=(Gh*lam[:,None,:])@G+jnp.einsum('bi,bimn->bmn',lam,jnp.conj(e['R']))+(lam.sum(-1)/e['rho'])[:,None,None]*jnp.eye(M)
    V=jnp.linalg.solve(Q,Gh); return V*jnp.sqrt(p/jnp.maximum(jnp.sum(jnp.abs(V)**2,1),1e-20))[:,None,:]
def wm(e,it):
    n2=lambda W:W*jnp.sqrt(e['rho']/jnp.sum(jnp.abs(W)**2,(1,2)))[:,None,None]; G=e['G']; M=G.shape[-1]; Gh=H_(G)
    W=n2(jnp.linalg.solve(Gh@G+e['R'].sum(1).conj()+(G.shape[1]/e['rho'])[:,None,None]*jnp.eye(M),Gh))
    def st(W,_):
        A=G@W; d=diag(A); T=jnp.sum(jnp.abs(A)**2,-1)+quad(W,e['R'])+1; v=d/T; u=1/jnp.maximum(1-jnp.abs(d)**2/T,1e-6); lam=jnp.maximum(u*jnp.abs(v)**2,1e-9)
        Q=(Gh*lam[:,None,:])@G+jnp.einsum('bi,bimn->bmn',lam,jnp.conj(e['R']))+(lam.sum(-1)/e['rho'])[:,None,None]*jnp.eye(M); return n2(jnp.linalg.solve(Q,Gh*(u*v)[:,None,:])),None
    return jax.lax.scan(st,W,None,length=it)[0]
def linkc(e,W):
    A=jnp.abs(e['G']@W)**2; d=diag(A); I=A.sum(-1)-d; U=quad(W,e['R']); own=jnp.real(jnp.einsum('bmk,bkmn,bnk->bk',jnp.conj(W),jnp.conj(e['R']),W)); den=I+U+1; g=d/den
    z=jnp.stack([jnp.log(g+1e-3)/2,5*e['tau'],jnp.log(own/(d+1e-6)+1e-4)/4,(U-own)/den,I/den,jnp.log(den)/2,jnp.log(e['rho'])[:,None]/2*jnp.ones_like(g)-1.2],-1)
    C=jnp.abs(e['H']@W)**2; c=diag(C); return jnp.log2(1+g),z,jnp.log2(1+c/(C.sum(-1)-c+1)),g
def anchorc(e):
    W=wm(e,NIT); lam=lam_of(W,e); p=jnp.sum(jnp.abs(W)**2,1); tr=jnp.real(jnp.trace(e['R'],axis1=2,axis2=3))/W.shape[1]; nu=lam.sum(-1)/e['rho']+(lam*tr).sum(-1)
    return lam,p,(jnp.log(jnp.clip(nu[:,None]/lam/alpha0(e)[:,None],1e-2,1e3)),jnp.log(p/e['rho'][:,None]+1e-5))
def obsc(e,an): o,c=obs(e); K=o.shape[1]; return jnp.concatenate([o,(an[0]/2)[...,None],((an[1]+jnp.log(K))/2)[...,None]],-1),c
def a2W(e,lam,an,a): a=jnp.clip(a,-3,3); return famW(e,lam*jnp.exp(-a[...,0]),e['rho'][:,None]*jax.nn.softmax(an[1]+a[...,1],-1))
@jax.jit
def actC(p,e): lam,_,an=anchorc(e); W=a2W(e,lam,an,gnn(p['pi'],obsc(e,an))); Rb,z,R,_=linkc(e,W); return LV[jnp.argmax(logits(p,z,Rb),-1)],R
@jax.jit
def collectC(key,e,p,mu):
    k=jax.random.split(key,2); lam,_,an=anchorc(e); o=obsc(e,an); m=gnn(p['pi'],o); a=m+jnp.exp(p['ls'])*jax.random.normal(k[0],m.shape); W=a2W(e,lam,an,a)
    ref=linkc(e,a2W(e,lam,an,0*a))[0].sum(-1,keepdims=True); K=a.shape[1]; Rb,z,R,_=linkc(e,W); lg=logits(p,z,Rb); c=jax.random.categorical(k[1],lg); r=LV[c]; ok=r<=R; sent=r>0; nack=sent&~ok
    b=binof(e['rho']); rk=r*ok/ref*K-mu[b][:,None]*(nack-EPS*sent); T=rk.mean(-1); V=gnn(p['v'],o)[...,0].mean(-1); adv=T-V; adv=(adv-adv.mean())/(adv.std()+1e-8); ra=rk-mlp(p['rv'],z)[...,0]; ra=(ra-ra.mean())/(ra.std()+1e-8)
    oh=jax.nn.one_hot(b,NBIN); bl=(oh*nack.sum(-1,keepdims=True)).sum(0)/((oh*sent.sum(-1,keepdims=True)).sum(0)+1e-6); s=lambda x:x[:,None]
    return dict(f=s(o[0]),c=s(o[1]),a=s(a),l=s(lp(a,m,p['ls'])),adv=adv,T=T,z=z,Rb=Rb,ca=c,cl=jnp.take_along_axis(lg,c[...,None],-1)[...,0],ra=ra,rk=rk),bl
def trainC(seed,p,kind,upd=150,B=2048,warm=10,ps=.5,lr0=1e-3,lr1=3e-5,log=10,kap=.5,kdn=2.,mucap=1.,mu0=None,verbose=False):
    key=jax.random.PRNGKey(seed); q={k:v for k,v in p.items() if k not in('th','mu')}; q['ls']=jnp.full(2,-1.5); s=adam_init(q); mu=jnp.full(NBIN,.2) if mu0 is None else mu0; H=[]; V=[cenv(jax.random.PRNGKey(970+i),1000,8,32,kind) for i in range(3)]
    for u in range(upd+1):
        if u%log==0:
            o=[stats(*actC(q,e)) for e in V]; H.append([u,float(np.mean([g[0].mean() for g in o])),float(sum(g[1].sum() for g in o)/sum(g[2].sum() for g in o))]+list(np.asarray(mu)))
            if verbose: print(np.round(H[-1],3).tolist(),flush=True)
        if u==upd: break
        if u==warm: s=adam_init(q)
        lr=lr1+(lr0-lr1)*.5*(1+np.cos(np.pi*u/upd)); key,a,b,c=jax.random.split(key,4); d,bl=collectC(b,cenv(a,B,8,32,kind),q,mu); q,s=update2(c,q,s,d,lr,4,8,float(u>=warm),ps); er=bl-.095; mu=jnp.clip(mu+jnp.where(er>0,kap,kdn)*er,0,mucap)
    return {**q,'mu':mu},np.array(H)
def basec(kind,seed,n,it=30):                       # covariance-aware robust WMMSE; same estimated covariance
    o=[]; f=jax.jit(lambda e:linkc(e,wm(e,it)))
    for j in range(n//1000): e=cenv(jax.random.PRNGKey(seed+j),1000,8,32,kind); Rb,z,R,g=f(e); o.append((g,R,e['tau'],e['rho']))
    return [jnp.concatenate(x) for x in zip(*o)]
def tunec(g,R,t,r):
    oh=jax.nn.one_hot(binof(r),NBIN); G,n,on=map(np.asarray,jax.lax.map(lambda q:(lambda a:(a[0]@oh,a[1]@oh,a[2]@oh))(stats(lvl(jnp.log2(1+jnp.exp(q[0]+q[1]*t)*g)),R)),AB_W)); return AB_W[jnp.asarray(np.where(n<=.1*np.maximum(on,1),G,-1).argmax(0))]
def boc(g,t,r,ab): q=ab[binof(r)]; return lvl(jnp.log2(1+jnp.exp(q[:,:1]+q[:,1:]*t)*g))
