
import os,time; c=os.environ['CS_WORKDIR']+'/.cache/'; exec(open(c+'run_head.py').read()); from rel import *; from learned import *
VP=[(8,16,0),(8,32,10),(16,32,20)]
def nomval(): return [wide(sample_test(jax.random.PRNGKey(900+i),1024,K,M,10**(s/10),0.,.4,0.)) for i,(K,M,s) in enumerate(VP)]
def rc(s): go(f'RC_{s}',lambda:train2(s,init2(jax.random.PRNGKey(200+s),load(f'S2_{s}')),env_iid,nomval(),upd=200,log=40)); jax.clear_caches()
CASEF={n:case(n) for n in CASES}; CASEF['under+mp10']=sample_mismatch
def adapt_case(n,s):
    while not os.path.exists(c+f'RC_{s}.pkl'): time.sleep(5)
    time.sleep(1); p=load(f'RC_{s}'); mu=p.pop('mu'); p['ls']=jnp.full(2,-1.5); f=CASEF[n]
    go(f'AD2_{n}_{s}',lambda:train2(s,p,lambda a,u:wide(f(a,2048,8,32)),[wide(f(jax.random.PRNGKey(950),4096,8,32))],upd=150,warm=5,ps=.3,log=10,mu0=mu+.2,kdn=2.,mucap=1.)); jax.clear_caches()
