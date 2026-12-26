"""WMMSE-anchored policy on exactly the same test channels as evaluate2.py, paired with re-tuned robust WMMSE and with the first policy."""
from evaluate2 import *
from anchor import *
def run(P,RC,AD,SITE,AW,AX,AY,path,out='results_anchor.csv'):
    rows=[]
    def block(m,e,et,old,new):
        X=XX('RWMMSE',e,P); ab=tuneb(et,XX('RWMMSE',et,P)); G=add(rows,m,'RWMMSE re-tuned',bob(e,X,ab),link(e,X)[2])
        go_=np.mean([add(rows,m,'RC',*act(p,e),i) for i,p in enumerate(old)],0); gn=[add(rows,m,'AW',*actA(p,e),i) for i,p in enumerate(new)]
        paired(rows,m,'AW-RWMMSE',gn,G); paired(rows,m,'AW-RC',gn,go_); print(m,flush=True)
    for n in AX:
        f=sample_mismatch if n=='under+mp10' else case(n); e=wide(f(jax.random.PRNGKey(41000),6000,8,32)); et=wide(f(jax.random.PRNGKey(42000),12000,8,32))
        block(dict(exp='case',case=n),e,et,AD[n],AX[n]); [add(rows,dict(exp='case',case=n),'AW frozen',*actA(p,e),i) for i,p in enumerate(AW)]; jax.clear_caches()
    for scn in ('umi','uma'):
        te=Pool(f'{path}/g_{scn}_test.npz'); tr=Pool(f'{path}/g_{scn}_train.npz')
        for q in (0,10,20):
            e=te.batch(jax.random.PRNGKey(50000+q),4000,8,q); block(dict(exp='3gpp',case=scn,snr=q),e,tr.batch(jax.random.PRNGKey(51000+q),4000,8,q),SITE[scn],AY[scn])
            [add(rows,dict(exp='3gpp',case=scn,snr=q),'AW frozen',*actA(p,e),i) for i,p in enumerate(AW)]
        jax.clear_caches()
    for j,(K,M) in enumerate(((8,16),(8,32),(16,32))):
        for q in (0,10,20):
            g=lambda sd:wide(sample_test(jax.random.PRNGKey(sd+100*j+q),4000,K,M,10**(q/10),0.,.4,0.)); block(dict(exp='rel',case=f'{M},{K}',snr=q),g(20000),g(30000),RC,AW)
        jax.clear_caches()
    d=pd.DataFrame(rows); d.to_csv(out,index=False); return d
