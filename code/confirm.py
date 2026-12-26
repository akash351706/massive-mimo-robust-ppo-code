"""Confirmatory test of the six mismatch cases on channels drawn after all design decisions."""
import os; c=os.environ['CS_WORKDIR']+'/.cache/'; exec(open(c+'run_head.py').read()); from evaluate3 import *
P=load_base(load,out); rows=[]
for n in ('under','over','noisy','corr','mp5','under+mp10'):
    f=sample_mismatch if n=='under+mp10' else case(n); e=wide(f(jax.random.PRNGKey(771000),6000,8,32)); et=wide(f(jax.random.PRNGKey(772000),12000,8,32)); m=dict(case=n)
    X=XX('RWMMSE',e,P); G=add(rows,m,'RWMMSE re-tuned',bob(e,X,tuneb(et,XX('RWMMSE',et,P))),link(e,X)[2])
    for t,fn,nm in (('AD2_','act','RC'),('AX_','actA','AW')):
        g=[add(rows,m,nm,*globals()[fn](load(f'{t}{n}_{i}'),e),i) for i in range(3)]; paired(rows,m,nm+'-RWMMSE',g,G)
    jax.clear_caches()
d=pd.DataFrame(rows); d.to_csv('results_confirm.csv',index=False); s=[k for k in d.columns if k in('se','gp_se')][0]
for n in d.case.unique():
    q=d[d.case==n]; print(n,round(q[q.scheme=='RWMMSE re-tuned'].gp.mean(),3),*[(k,round(q[q.scheme==k].gp.mean(),3),round(100*q[q.scheme==k].bler.mean(),1),'gain %.2f%% z %.1f'%(100*v.gp/v.ref,v.gp/v[s])) for k in ('RC','AW') for v in [q[q.scheme==k+'-RWMMSE'].iloc[0]]],flush=True)
