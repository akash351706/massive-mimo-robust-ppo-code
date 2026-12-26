"""On-site training on the measured channels: runs 0053-0055 only, 150 updates of 2048 slots, ACK/NACK feedback."""
import os; exec(open(os.environ['CS_WORKDIR']+'/.cache/run_head.py').read()); from measured import *; from anchor import trainA,actA
P=pool('train'); covpol.cenv=lambda key,B,K,M,kind: mbatch(key,B,K,P)
env=lambda a,u:wide(iso(mbatch(a,2048,8,P))); V=lambda:[wide(iso(mbatch(jax.random.PRNGKey(960),3000,8,P)))]
def job(t,s):
    if t=='MM':
        p=load(f'RC_{s}'); mu=p.pop('mu'); p['ls']=jnp.full(2,-1.5); go(f'MM_{s}',lambda:train2(s,p,env,V(),upd=150,warm=5,ps=.3,log=15,mu0=mu+.2,kdn=2.,mucap=1.))
    if t=='MB': p=load(f'AW_{s}'); p['ls']=jnp.full(2,-1.5); go(f'MB_{s}',lambda:trainA(s,p,env,V(),upd=150,log=15))
    if t=='MD': go(f'MD_{s}',lambda:covpol.trainC(s,load(f'AW_{s}'),'meas',upd=150,log=15))
    jax.clear_caches()

def more(t,s):
    """The cap of one on the multipliers was reached and the error rate on the training runs stayed at 11-13%: 100 more updates with a cap of six."""
    p=load(f'{t}_{s}'); mu=p['mu']; kw=dict(upd=100,lr0=5e-4,log=10,mu0=mu,kdn=2.,mucap=6.)
    if t=='MM': p.pop('mu'); p['ls']=jnp.full(2,-1.8); go(f'MMb_{s}',lambda:train2(s+50,p,env,V(),warm=3,ps=.3,**kw))
    if t=='MB': p['ls']=jnp.full(2,-1.8); go(f'MBb_{s}',lambda:trainA(s+50,p,env,V(),warm=3,ps=.3,**kw))
    if t=='MD': go(f'MDb_{s}',lambda:covpol.trainC(s+50,p,'meas',warm=3,ps=.3,**kw))
    jax.clear_caches()
