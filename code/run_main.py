"""Driver: Tables 2 and 3, Figs. 3-5 and the conference rule."""
import os,time; c=os.environ['CS_WORKDIR']+'/.cache/'; exec(open(c+'run_head.py').read()); from evaluate import *
P=[load(f'S2_{s}') for s in range(5)]; CF=[load(f'CF_{s}') for s in range(3)]; rows=[]; t0=time.time()
def save(): pd.DataFrame(rows).to_csv('results_main.csv',index=False); print(len(rows),round(time.time()-t0),flush=True); jax.clear_caches()
def run(exp,K,M,snr,x,sd,**k): point(rows,dict(exp=exp,K=K,M=M,snr=snr,x=x),E(1000+sd,K,M,snr,**k),E(5000+sd,K,M,snr,**k),P,CF if K==8 else ())
for K,M in ((8,16),(8,32),(16,32)):
    for i,s in enumerate(range(0,21,4)): run('snr',K,M,s,s,i+100*K+M)
    save()
for i,t in enumerate((0.,.1,.2,.3,.4,.5)): run('tau',16,32,15,t,500+i,tlo=t,thi=t)
for i,t in enumerate((0.,.05,.1,.15)): run('eps',16,32,15,t,600+i,eps=t)
save()
for i,(ch,cr) in enumerate((('iid',0.),('exp',.5),('exp',.8),('multipath',15.),('multipath',5.))): run('chan',8,32,10,f'{ch}{cr:g}',700+i,corr=cr,chan=ch)
save()
for i,M in enumerate((16,24,32,48,64,96,128)): run('M',8,M,10,M,300+i); jax.clear_caches()
save()
for i,K in enumerate((2,4,6,8,10,12,16,20)): run('K',K,32,10,K,400+i); save()
R={'RULE-CONF':jax.jit(X_rule_conf),'RULE-ROB':jax.jit(X_rule)}; rr=[]
for K,M in ((8,16),(8,32),(16,32)):
    for i,s in enumerate(range(0,21,4)):
        sd=i+100*K+M; e=E(1000+sd,K,M,s); et=E(5000+sd,K,M,s)
        for n,f in R.items():
            best=(-1,)
            for cc in (.25,.5,1.,2.,3.,4.,6.):
                for eta in (0.,.25,.5,.75,1.):
                    X=f(et,cc,eta); a,b=tune(et,X,False); v=float(goodput(et,X,pred(et,X)[0],a+b*et['tau'])[0].sum(-1).mean()); best=max(best,(v,cc,eta))
            _,cc,eta=best; a,b=tune(et,f(et,cc,eta)); X=f(e,cc,eta); rec(rr,dict(exp='snr',K=K,M=M,snr=s,x=s,c=cc,eta=eta),n,e,X,mcs(pred(e,X)[0],a+b*e['tau']))
    jax.clear_caches()
pd.DataFrame(rr).to_csv('results_rule.csv',index=False); print('main done',round(time.time()-t0)); open(out+'/main_done','w').write('1')
