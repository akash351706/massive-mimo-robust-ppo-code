"""On-site training of both policies in the multi-cell scenarios (150 updates of 2048 slots, ACK/NACK only)."""
import os; exec(open(os.environ['CS_WORKDIR']+'/.cache/mc_head.py').read())
def job(n,s):
    ld,lb=SCEN[n]; env=lambda a,u:mc(a,2048,PTR,ld,lb=lb); V=[mc(jax.random.PRNGKey(960),4096,PVA,ld,lb=lb)]
    p=grow(load(f'RC_{s}')); mu=p.pop('mu'); p['ls']=jnp.full(2,-1.5)
    go(f'MC_{n}_{s}',lambda:train2(s,p,env,V,upd=150,warm=5,ps=.3,log=10,mu0=mu+.2,kdn=2.,mucap=1.))
    p=grow(load(f'AW_{s}')); p['ls']=jnp.full(2,-1.5)
    go(f'MA_{n}_{s}',lambda:trainA(s,p,env,V,upd=150,log=10)); jax.clear_caches()
