"""Driver: mismatch (Table 4, levels of Fig. 6), ablation, packet-error limit, six cases, 3GPP, anchored policy."""
import os,json,time; c=os.environ['CS_WORKDIR']+'/.cache/'; exec(open(c+'run_head.py').read()); from evaluate3 import *; from evaluate import J,Jps,tune,rec,E
t0=time.time(); L=lambda t,n:[load(f'{t}_{s}') for s in range(n)]
e=sample_mismatch(jax.random.PRNGKey(2950),8000,8,32); et=sample_mismatch(jax.random.PRNGKey(5950),16000,8,32); nom=case('iid')(jax.random.PRNGKey(7950),16000,8,32); v=sample_mismatch(jax.random.PRNGKey(950),4096,8,32)
mm=pd.read_csv('results_mismatch.csv'); lev=json.load(open('adapt_levels.json')); keep={}
def put(lab,G,k,on): mm.loc[mm.scheme==lab,['gp','gp_se','bler']]=[float(G.mean()),float(G.std()/len(G)**.5),float(k.sum()/on.sum())]
for n,x in (('nominal',nom),('retuned',et)):
    for s in ('MMSE','RRZF','RWMMSE'):
        ab=tuneb(wide(x),J[s](x),1.0); Z=J[s](e); G,k,on=stats(bob(wide(e),Z,ab),link(wide(e),Z)[2]); put(f'{s} {n} back-off',G,k,on)
        if s=='RWMMSE': keep[n]=np.asarray(G); Z=J[s](v); lev[n]=float(stats(bob(wide(v),Z,ab),link(wide(v),Z)[2])[0].mean())
mm.to_csv('results_mismatch.csv',index=False); json.dump(lev,open('adapt_levels.json','w'))
ga=np.mean([np.asarray(goodput_r(e,agent_X(p,e),agent_b(p,e,agent_X(p,e)))[0].sum(-1)) for p in L('AD',5)],0)
for n in keep: d=ga-keep[n]; print('adapted over',n,round(100*d.mean()/keep[n].mean(),2),d.mean(),d.std()/8000**.5,flush=True)
print(lev); jax.clear_caches()
ab_=pd.read_csv('results_ablation.csv'); rows=[]
for j,(K,M,s) in enumerate(((8,16,0),(8,32,10),(16,32,20))):
    m=dict(exp='abl',K=K,M=M,snr=s); e1=E(8000+j,K,M,s); e2=E(9000+j,K,M,s); X=J['RWMMSE'](e1); a,b=tune(e2,J['RWMMSE'](e2)); rec(rows,m,'RWMMSE',e1,X,mcs(pred(e1,X)[0],a+b*e1['tau']))
    for i,p in enumerate(L('S1',5)): X=agent_X(p,e1); a,b=tune(e2,agent_X(p,e2)); rec(rows,m,'stage1+BO',e1,X,mcs(pred(e1,X)[0],a+b*e1['tau']),i)
pd.concat([ab_[~ab_.scheme.isin(['RWMMSE','stage1+BO'])],pd.DataFrame(rows)]).to_csv('results_ablation.csv',index=False); print('ablation',round(time.time()-t0),flush=True); jax.clear_caches()
P=load_base(load,out); N=['under','over','noisy','corr','mp5','under+mp10']; RC=L('RC',5); AD={n:L('AD2_'+n,3) for n in N}; SITE={k:L('SITE_'+k,3) for k in ('umi','uma')}
cases(P,RC,AD,N); print('cases',round(time.time()-t0),flush=True); jax.clear_caches(); g3(P,RC,SITE,out); print('3gpp',round(time.time()-t0),flush=True); jax.clear_caches()
nominal(P,RC); print('nominal',round(time.time()-t0),flush=True); jax.clear_caches()
run(P,L('RC',5),AD,SITE,L('AW',3),{n:L('AX_'+n,3) for n in N},{k:L('AY_'+k,3) for k in ('umi','uma')},out); print('rest done',round(time.time()-t0)); open(out+'/rest_done','w').write('1')
