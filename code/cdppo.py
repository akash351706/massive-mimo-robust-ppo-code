
"""Credit-decomposed PPO for CSI-quality-aware downlink precoding and rate selection.
Everything after channel generation works on K x K Gram matrices."""
import jax, jax.numpy as jnp, numpy as np, functools, pickle, time
jax.config.update('jax_default_prng_impl','rbg')
CQI = jnp.array([0.1523,0.3770,0.8770,1.4766,1.9141,2.4063,2.7305,3.3223,3.9023,4.5234,
                 5.1152,5.5547,6.2266,6.9141,7.4063])          # TS 38.214, 256-QAM CQI table
H_ = lambda A: jnp.conj(jnp.swapaxes(A,-1,-2))
diag = lambda A: jnp.diagonal(A,axis1=-2,axis2=-1)
def cn(key,shape):
    a=jax.random.normal(key,shape+(2,)); return (a[...,0]+1j*a[...,1])*np.sqrt(.5)

# ---------------------------------------------------------------- channels
def grams(H,Hh,tau,beta,M,rho,tau_hat=None):
    th = tau if tau_hat is None else tau_hat
    G = jnp.sqrt(1-th)[...,None]*Hh
    return dict(S=G@H_(G), C=H@H_(G), Sh=Hh@H_(Hh), Ch=H@H_(Hh), tau=th, beta=beta, M=M, rho=rho)
@functools.partial(jax.jit,static_argnums=(1,2,3))
def sample_train(key,B,K,Mmax=64):
    k=jax.random.split(key,6)
    Ms=jnp.array([m for m in (16,24,32,48,64) if m>=K],dtype=jnp.float32)
    M=jax.random.choice(k[0],Ms,(B,))
    rho=10**(jax.random.uniform(k[1],(B,),minval=0.,maxval=2.))
    tau=jax.random.uniform(k[2],(B,K),minval=0.,maxval=.4)
    beta=10**(jax.random.uniform(k[3],(B,K),minval=-.8,maxval=0.))
    mask=(jnp.arange(Mmax)[None,:]<M[:,None])[:,None,:]
    s=jnp.sqrt(beta)[...,None]*mask
    H=cn(k[4],(B,K,Mmax))*s; E=cn(k[5],(B,K,Mmax))*s
    t=tau[...,None]
    return grams(H,jnp.sqrt(1-t)*H+jnp.sqrt(t)*E,tau,beta,M,rho)
@functools.partial(jax.jit,static_argnums=(1,2,3,8))
def sample_test(key,B,K,M,rho,tlo,thi,corr,chan='iid',tau_eps=0.):
    """chan: iid | exp (exponential correlation corr) | multipath (ULA, 20 rays, Laplacian spread corr deg)"""
    k=jax.random.split(key,8)
    tau=jax.random.uniform(k[2],(B,K),minval=tlo,maxval=thi)
    beta=10**(jax.random.uniform(k[3],(B,K),minval=-.8,maxval=0.))
    Z=cn(k[4],(B,K,M)); E=cn(k[5],(B,K,M))
    if chan=='exp':
        R=corr**jnp.abs(jnp.arange(M)[:,None]-jnp.arange(M)[None,:]); L=jnp.linalg.cholesky(R+1e-5*jnp.eye(M)).astype(Z.dtype)
        Z=Z@L.T; E=E@L.T
    if chan=='multipath':
        c=jax.random.uniform(k[6],(B,K,1),minval=-60.,maxval=60.); 
        ang=jnp.deg2rad(c+jax.random.laplace(k[7],(B,K,20))*corr/np.sqrt(2))
        A=jnp.exp(1j*np.pi*jnp.arange(M)*jnp.sin(ang)[...,None])/np.sqrt(20)
        Z=jnp.einsum('bkl,bklm->bkm',cn(k[4],(B,K,20)),A); E=jnp.einsum('bkl,bklm->bkm',cn(k[5],(B,K,20)),A)
    s=jnp.sqrt(beta)[...,None]; H=Z*s; E=E*s; t=tau[...,None]
    th=jnp.clip(tau+tau_eps*jax.random.normal(k[0],(B,K)),0,.6)
    return grams(H,jnp.sqrt(1-t)*H+jnp.sqrt(t)*E,tau,beta,jnp.full((B,),float(M)),jnp.full((B,),rho),th)

@functools.partial(jax.jit,static_argnums=(1,2,3))
def sample_mismatch(key,B,K,M):
    '''deployment environment unknown to the BS: multipath ULA channel (spread 10 deg), CSI-error power under-reported by a factor of two'''
    k=jax.random.split(key,7); tau=jax.random.uniform(k[0],(B,K),minval=0.,maxval=.4); rho=10**(jax.random.uniform(k[1],(B,),minval=0.,maxval=2.))
    beta=10**(jax.random.uniform(k[2],(B,K),minval=-.8,maxval=0.))
    ang=jnp.deg2rad(jax.random.uniform(k[3],(B,K,1),minval=-60.,maxval=60.)+jax.random.laplace(k[4],(B,K,20))*10/np.sqrt(2))
    A=jnp.exp(1j*np.pi*jnp.arange(M)*jnp.sin(ang)[...,None])/np.sqrt(20); s=jnp.sqrt(beta)[...,None]; t=tau[...,None]
    H=jnp.einsum('bkl,bklm->bkm',cn(k[5],(B,K,20)),A)*s; E=jnp.einsum('bkl,bklm->bkm',cn(k[6],(B,K,20)),A)*s
    return grams(H,jnp.sqrt(1-t)*H+jnp.sqrt(t)*E,tau,beta,jnp.full((B,),float(M)),rho,tau/2)

# ---------------------------------------------------------------- precoders (W = G^H X)
def build(S,alpha,p):
    K=S.shape[-1]
    X=jnp.linalg.inv(S+(alpha[...,None]*jnp.eye(K)).astype(S.dtype))
    n=jnp.real(jnp.einsum('...ik,...ij,...jk->...k',jnp.conj(X),S,X))
    return X*jnp.sqrt(p/jnp.maximum(n,1e-12))[...,None,:]
def alpha0(e): return e['S'].shape[-1]/e['rho'] + jnp.sum(e['tau']*e['beta'],-1)
def eqp(e): K=e['S'].shape[-1]; return jnp.broadcast_to(e['rho'][:,None]/K,e['tau'].shape)
def sinr(C,X,extra=1.):
    P=jnp.abs(C@X)**2; d=diag(P); return d/(P.sum(-1)-d+extra)
def X_mmse(e): K=e['S'].shape[-1]; return build(e['Sh'],jnp.broadcast_to(K/e['rho'][:,None],e['tau'].shape),eqp(e))
def X_zf(e): return build(e['Sh'],jnp.full(e['tau'].shape,1e-4),eqp(e))
def X_mrt(e):
    S=e['Sh']; K=S.shape[-1]; n=jnp.real(diag(S)); return jnp.eye(K).astype(S.dtype)*jnp.sqrt(eqp(e)/n)[:,None,:]
def X_rrzf(e): return build(e['S'],jnp.broadcast_to(alpha0(e)[:,None],e['tau'].shape),eqp(e))
def X_rule(e,c,eta):      # two-parameter tuned rule on top of the robust constant
    g=jnp.real(diag(e['S'])); w=g**eta; p=e['rho'][:,None]*w/w.sum(-1,keepdims=True)
    return build(e['S'],jnp.broadcast_to(c*alpha0(e)[:,None],e['tau'].shape),p)
def X_rule_conf(e,c,eta): # rule of the conference paper (no knowledge of tau)
    K=e['S'].shape[-1]; g=jnp.real(diag(e['Sh'])); w=g**eta; p=e['rho'][:,None]*w/w.sum(-1,keepdims=True)
    return build(e['Sh'],jnp.broadcast_to(c*K/e['rho'][:,None],e['tau'].shape),p)
def wmmse(S,nv,rho,it):
    """maximise sum log2(1+|[SX]_kk|^2/(sum_j!=k |[SX]_kj|^2 + nv_k*P)), nv_k = tau_k beta_k + 1/rho"""
    K=S.shape[-1]; I=jnp.eye(K).astype(S.dtype)
    X=build(S,jnp.broadcast_to(nv.sum(-1,keepdims=True),nv.shape),jnp.broadcast_to(rho[:,None]/K,nv.shape))
    def step(X,_):
        A=S@X; P=jnp.real(jnp.einsum('bik,bik->b',jnp.conj(X),A)); d=diag(A)
        T=jnp.sum(jnp.abs(A)**2,-1)+nv*P[:,None]
        v=d/T; e=jnp.maximum(1-jnp.abs(d)**2/T,1e-6); u=1/e
        lam=jnp.maximum(u*jnp.abs(v)**2,1e-9); nu=jnp.sum(lam*nv,-1,keepdims=True)
        # column scaling is irrelevant only jointly with u v / lambda
        X=jnp.linalg.inv(S+((nu/lam)[...,None]*jnp.eye(K)).astype(S.dtype))*((u*v/lam))[:,None,:]
        P=jnp.real(jnp.einsum('bik,bij,bjk->b',jnp.conj(X),S,X)); return X*jnp.sqrt(rho/P)[:,None,None],None
    return jax.lax.scan(step,X,None,length=it)[0]
def X_wmmse(e,it=100): return wmmse(e['Sh'],jnp.broadcast_to(1/e['rho'][:,None],e['tau'].shape),e['rho'],it)
def X_rwmmse(e,it=100): return wmmse(e['S'],e['tau']*e['beta']+1/e['rho'][:,None],e['rho'],it)

# ---------------------------------------------------------------- objectives
def pred(e,X):            # lower-bound SINR known at the BS, and link-state features
    P=jnp.abs(e['S']@X)**2; d=diag(P); I=P.sum(-1)-d
    pw=jnp.real(jnp.einsum('bik,bij,bjk->bk',jnp.conj(X),e['S'],X)); U=e['tau']*e['beta']
    den=I+U*pw.sum(-1,keepdims=True)+1; g=d/den
    z=jnp.stack([jnp.log(g+1e-3)/2, 5*e['tau'], jnp.log(U*pw/(d+1e-6)+1e-4)/4,
                 U*(pw.sum(-1,keepdims=True)-pw)/den, I/den, jnp.log(den)/2],-1)
    return g,z
def rates(e,X,hat=False): return jnp.log2(1+sinr(e['Ch'] if hat else e['C'],X))
def mcs(g,lnb):           # highest level whose efficiency does not exceed log2(1+b*g)
    t=jnp.log2(1+jnp.exp(lnb)*g); i=jnp.searchsorted(CQI,t,side='right')
    return jnp.where(i>0,CQI[jnp.maximum(i-1,0)],0.)
def goodput_r(e,X,r,hat=False): ok=r<=rates(e,X,hat); return r*ok, (r>0)&~ok, r>0
def goodput(e,X,g,lnb,hat=False): return goodput_r(e,X,mcs(g,lnb),hat)
def psla(key,e,X,n=200):  # model-based reference: rate maximising r*Pr(success) over n draws from the assumed channel posterior
    A=e['S']@X; K=A.shape[-1]; Q=H_(X)@e['S']@X; L=jnp.linalg.cholesky(Q+1e-6*jnp.eye(K)*jnp.real(diag(Q)).sum(-1)[:,None,None])
    def one(k,c):
        E=cn(k,A.shape)@H_(L); P=jnp.abs(A+jnp.sqrt(e['tau']*e['beta'])[...,None]*E)**2; d=diag(P)
        return c+(jnp.log2(1+d/(P.sum(-1)-d+1))[...,None]>=CQI),None
    c=jax.lax.scan(lambda c,k:one(k,c),jnp.zeros(A.shape[:2]+(15,)),jax.random.split(key,n))[0]
    return CQI[jnp.argmax(CQI*c,-1)]

def blind(e): return {**e,'S':.8*e['Sh'],'C':np.sqrt(.8)*e['Ch'],'tau':jnp.full_like(e['tau'],.2)}   # ablation: BS only knows the mean error power

# ---------------------------------------------------------------- networks
def obs(e):
    S=e['S']; K=S.shape[-1]; n=jnp.real(diag(S)); M=e['M'][:,None]
    c=jnp.abs(S)**2/(n[:,:,None]*n[:,None,:]); c=c*(1-jnp.eye(K))
    o=lambda x: jnp.broadcast_to(x,e['tau'].shape)
    f=jnp.stack([jnp.log(n/M)/1.5, 5*e['tau']-1, o(jnp.log(e['rho'])[:,None]/2-1.2), o(jnp.log(K/M)+1.2),
                 o(jnp.log(alpha0(e))[:,None]/2), jnp.log(c.sum(-1)+1e-3)+1],-1)
    return f, c*M[...,None]
def lin(k,i,o,s=1.): return dict(w=jax.random.orthogonal(k,max(i,o))[:i,:o]*s,b=jnp.zeros(o))
A_=lambda p,x:x@p['w']+p['b']
def gnn_init(key,out,h=48,L=2,fin=6,s=.01):
    k=jax.random.split(key,3*L+2); p=dict(i=lin(k[0],fin,h),o=lin(k[1],h,out,s))
    for l in range(L): p[f'm{l}']=lin(k[3*l+2],3*h,h,1.4)
    return p
def gnn(p,o):
    f,c=o; K=f.shape[-2]; h=jnp.tanh(A_(p['i'],f)); L=sum(q[0]=='m' for q in p)
    for l in range(L):
        a=c@h/K; m=h.mean(-2,keepdims=True); h=h+jnp.tanh(A_(p[f'm{l}'],jnp.concatenate([h,a,jnp.broadcast_to(m,h.shape)],-1)))
    return A_(p['o'],h)
def mlp_init(key,sz,s=.01):
    k=jax.random.split(key,len(sz)); return [lin(k[i],sz[i],sz[i+1],s if i==len(sz)-2 else 1.4) for i in range(len(sz)-1)]
def mlp(p,x):
    for q in p[:-1]: x=jnp.tanh(A_(q,x))
    return A_(p[-1],x)
def init(key,h=48):
    k=jax.random.split(key,4)
    return dict(pi=gnn_init(k[0],2,h),v=gnn_init(k[1],1,h),ls=jnp.array([-.7,-.7]),
                rp=mlp_init(k[2],[8,32,32,1]),rv=mlp_init(k[3],[6,32,32,1]))
def act2X(e,a):
    a=jnp.clip(a,-4,4); al=alpha0(e)[:,None]*jnp.exp(a[...,0]); p=e['rho'][:,None]*jax.nn.softmax(2*a[...,1],-1)
    return build(e['S'],al,p)
def rate_logits(p,z,g):   # one score per MCS level; the prior favours the level just below the predicted rate
    t=jnp.log2(1+g)[...,None]-CQI; f=jnp.concatenate([jnp.broadcast_to(z[...,None,:],t.shape+(z.shape[-1],)),jnp.clip(t,-3,3)[...,None],jnp.broadcast_to(CQI/4,t.shape)[...,None]],-1)
    return jax.nn.log_softmax(-2*jnp.abs(t-.4)+3*mlp(p['rp'],f)[...,0],-1)
@jax.jit
def agent_X(p,e): return act2X(e,gnn(p['pi'],obs(e)))
@jax.jit
def agent_b(p,e,X):
    g,z=pred(e,X); return CQI[jnp.argmax(rate_logits(p,z,g),-1)]

# ---------------------------------------------------------------- PPO
def lp(a,m,ls): return (-.5*((a-m)/jnp.exp(ls))**2-ls).sum(-1)
def adam_init(p): z=jax.tree.map(jnp.zeros_like,p); return (z,z,0)
def adam(p,g,s,lr):
    m,v,t=s; t=t+1; gn=jnp.sqrt(sum(jnp.sum(x**2) for x in jax.tree.leaves(g))); g=jax.tree.map(lambda x:x*jnp.minimum(1,.5/(gn+1e-9)),g)
    m=jax.tree.map(lambda a,b:.9*a+.1*b,m,g); v=jax.tree.map(lambda a,b:.999*a+.001*b**2,v,g)
    return jax.tree.map(lambda p,a,b:p-lr*(a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t))+1e-7),p,m,v),(m,v,t)
@functools.partial(jax.jit,static_argnums=(1,2,3,4,6))
def collect(key,B,K,obj,decomp,p,env='iid'):
    k=jax.random.split(key,3); e=sample_mismatch(k[0],B,K,32) if env=='mm' else sample_train(k[0],B,K)
    if env=='blind': e=blind(e)
    o=obs(e)
    m=gnn(p['pi'],o); a=m+jnp.exp(p['ls'])*jax.random.normal(k[1],m.shape); X=act2X(e,a)
    g0,_=pred(e,X_rrzf(e)); ref=jnp.log2(1+g0).sum(-1,keepdims=True)
    g,z=pred(e,X); lg=rate_logits(p,z,g); c=jax.random.categorical(k[2],lg)
    if obj=='R': r=rates(e,X)/ref
    else: r=goodput_r(e,X,CQI[c])[0]/ref
    V=gnn(p['v'],o)[...,0].mean(-1); R=r.sum(-1); adv=R-V; adv=(adv-adv.mean())/(adv.std()+1e-8)
    rk=r*K                                    # per-user return on O(1) scale
    if decomp: ra=rk-mlp(p['rv'],z)[...,0]
    else: ra=jnp.broadcast_to((R-V)[:,None],rk.shape)
    ra=(ra-ra.mean())/(ra.std()+1e-8)
    return dict(f=o[0],c=o[1],a=a,l=lp(a,m,p['ls']),adv=adv,R=R,z=z,g=g,ca=c,cl=jnp.take_along_axis(lg,c[...,None],-1)[...,0],ra=ra,rk=rk),R.mean()
def loss(p,d,obj,cw=1.,eps=.2):
    o=(d['f'],d['c']); l=lp(d['a'],gnn(p['pi'],o),p['ls']); q=jnp.exp(l-d['l']); A=d['adv'][:,None]
    L=-cw*jnp.minimum(q*A,jnp.clip(q,1-eps,1+eps)*A).sum(-1).mean()/jnp.sqrt(d['a'].shape[1])
    L+=.5*((gnn(p['v'],o)[...,0].mean(-1)-d['R'])**2).mean()*4
    if obj=='G':
        lg=rate_logits(p,d['z'],d['g']); q=jnp.exp(jnp.take_along_axis(lg,d['ca'][...,None],-1)[...,0]-d['cl'])
        L+=-jnp.minimum(q*d['ra'],jnp.clip(q,1-eps,1+eps)*d['ra']).mean()+.5*((mlp(p['rv'],d['z'])[...,0]-d['rk'])**2).mean()
    return L
@functools.partial(jax.jit,static_argnums=(5,6,7))
def update(key,p,s,d,lr,obj,ep,nb,cw=1.,ps=1.):
    B=d['a'].shape[0]
    idx=jnp.concatenate([jax.random.permutation(k,B).reshape(nb,-1) for k in jax.random.split(key,ep)])
    def st(c,i):
        p,s=c; g=jax.grad(loss)(p,jax.tree.map(lambda x:x[i],d),obj,cw); o=p['pi']; p,s=adam(p,g,s,lr); p={**p,'pi':jax.tree.map(lambda a,b:a+ps*(b-a),o,p['pi'])}
        p={**p,'ls':jnp.clip(p['ls'],-3,0)}; return (p,s),None
    return jax.lax.scan(st,(p,s),idx)[0]
def gd_loss(p,e):       # stage 1: model-based, uses only quantities the BS can compute (no true channel)
    X=act2X(e,gnn(p['pi'],obs(e))); ref=jnp.log2(1+pred(e,X_rrzf(e))[0]).sum(-1)
    return -(jnp.log2(1+pred(e,X)[0]).sum(-1)/ref).mean()
@jax.jit
def gd_step(p,s,e,lr): l,g=jax.value_and_grad(gd_loss)(p,e); p,s=adam(p,g,s,lr); return p,s,-l
VAL=[(8,16,0),(8,32,10),(12,32,10),(16,32,20),(8,64,10),(4,16,10)]
def validate(p,obj):
    out=[]
    for i,(K,M,s) in enumerate(VAL):
        e=sample_test(jax.random.PRNGKey(900+i),1024,K,M,10**(s/10),0.,.4,0.); X=agent_X(p,e); X0=X_rwmmse(e,30)
        if obj=='G':
            g0,_=pred(e,X0)
            a=goodput_r(e,X,agent_b(p,e,X))[0].sum(-1).mean(); r=goodput(e,X0,g0,-.05)[0].sum(-1).mean()
        else: a=rates(e,X).sum(-1).mean(); r=rates(e,X0).sum(-1).mean()
        out.append(float(a/r))
    return out
def val_mm(p):
    e=sample_mismatch(jax.random.PRNGKey(950),4096,8,32); X=agent_X(p,e); G,bl,on=goodput_r(e,X,agent_b(p,e,X))
    return [float(G.sum(-1).mean()),float(bl.sum()/on.sum())]
def stage2(p,ls=-1.5): return {**p,'ls':jnp.full(2,ls)}
KS=(4,8,12,16)
def train(seed,obj='G',decomp=True,upd=800,B=4096,ep=4,nb=8,lr0=1e-3,lr1=1e-4,log=20,mode='ppo',Ks=KS,verbose=False,p0=None,h=48,env='iid',warm=0,ps=1.):
    key=jax.random.PRNGKey(seed); key,k=jax.random.split(key); p=init(k,h) if p0 is None else p0; s=adam_init(p); hist=[]; t0=time.time()
    for u in range(upd+1):
        if u%log==0:
            hist.append([u,time.time()-t0]+(validate(p,obj) if env!='mm' else val_mm(p)))
            if verbose: print(hist[-1][0],round(hist[-1][1]),np.round(hist[-1][2:],3),np.round(np.array(p['ls']),2),flush=True)
        if u==upd: break
        if u==warm: s=adam_init(p)
        lr=lr1+(lr0-lr1)*.5*(1+np.cos(np.pi*u/upd)); K=Ks[u%len(Ks)]; key,a,b=jax.random.split(key,3)
        if mode=='gd': e=sample_train(a,B,K); e=blind(e) if env=='blind' else e; p,s,_=gd_step(p,s,e,lr)
        else: d,_=collect(a,B,K,obj,decomp,p,env); p,s=update(b,p,s,d,lr,obj,ep,nb,float(u>=warm),ps)
    return p,np.array(hist)

# ---------------------------------------------------------------- agent of the conference paper (fixed K, no CSI quality in the state)
def conf_obs(e):
    S=e['Sh']; K=S.shape[-1]; n=jnp.real(diag(S)); M=e['M'][:,None]
    c=S*jnp.sqrt(M)[...,None]/jnp.sqrt(n[:,:,None]*n[:,None,:]); i,j=np.where(~np.eye(K,dtype=bool)); c=c[:,i,j]
    return jnp.concatenate([jnp.log10(n/M),jnp.real(c),jnp.imag(c),jnp.log10(e['rho'])[:,None],jnp.log2(M)/4],-1)
def conf_X(e,a):
    K=e['S'].shape[-1]; a=jnp.clip(a,-3,3)
    return build(e['Sh'],K/e['rho'][:,None]*jnp.exp(a[:,:K]),e['rho'][:,None]*jax.nn.softmax(a[:,K:],-1))
@jax.jit
def conf_agent_X(p,e): return conf_X(e,mlp(p['pi'],conf_obs(e)))
def conf_loss(p,d,eps=.2):
    q=jnp.exp(lp(d['a'],mlp(p['pi'],d['o']),p['ls'])-d['l']); A=d['adv']
    return -jnp.minimum(q*A,jnp.clip(q,1-eps,1+eps)*A).mean()+.5*((mlp(p['v'],d['o'])[:,0]-d['r'])**2).mean()*1e-2
@functools.partial(jax.jit,static_argnums=(1,2))
def conf_step(key,B,K,p,s,lr):
    k=jax.random.split(key,3); e=sample_train(k[0],B,K); o=conf_obs(e); m=mlp(p['pi'],o); a=m+jnp.exp(p['ls'])*jax.random.normal(k[1],m.shape)
    r=100*(rates(e,conf_X(e,a)).sum(-1)/rates(e,X_mmse(e)).sum(-1)-1); adv=r-mlp(p['v'],o)[:,0]
    d=dict(o=o,a=a,l=lp(a,m,p['ls']),adv=(adv-adv.mean())/(adv.std()+1e-8),r=r)
    idx=jnp.concatenate([jax.random.permutation(q,B).reshape(8,-1) for q in jax.random.split(k[2],6)])
    def st(c,i):
        p,s=c; g=jax.grad(conf_loss)(p,jax.tree.map(lambda x:x[i],d)); return adam(p,g,s,lr),None
    (p,s),_=jax.lax.scan(st,(p,s),idx); return p,s,r.mean()
def train_conf(seed,K=8,upd=500,B=2048):
    key=jax.random.PRNGKey(seed); key,a,b=jax.random.split(key,3); n=K+2*K*(K-1)+2
    p=dict(pi=mlp_init(a,[n,64,64,2*K]),v=mlp_init(b,[n,64,64,1]),ls=jnp.full(2*K,-1.)); s=adam_init(p); h=[]
    for u in range(upd):
        key,k=jax.random.split(key); lr=1e-4+(1e-3-1e-4)*(1-u/upd); p,s,r=conf_step(k,B,K,p,s,lr); h.append(float(r))
    return p,np.array(h)
