
import os,sys,time; sys.path.insert(0,os.getcwd()); c=os.environ['CS_WORKDIR']+'/.cache/'; exec(open(c+'rel_head.py').read()); from anchor import *; from wb3gpp import Pool
TH=pickle.load(open(c+'UNF3.pkl','rb'))
def wait(n):
    while not os.path.exists(c+n+'.pkl'): time.sleep(4)
    time.sleep(1)
def aw(s): go(f'AW_{s}',lambda:trainA(s,initA(jax.random.PRNGKey(300+s),load(f'RC_{s}'),TH),env_iid,nomval(),upd=200,log=40)); jax.clear_caches()
def awc(n,s):
    wait(f'AW_{s}'); p=load(f'AW_{s}'); p['ls']=jnp.full(2,-1.5); f=CASEF[n]
    go(f'AX_{n}_{s}',lambda:trainA(s,p,lambda a,u:wide(f(a,2048,8,32)),[wide(f(jax.random.PRNGKey(950),4096,8,32))],upd=150,log=10)); jax.clear_caches()
def aws(scn,s):
    tr=Pool(c+f'g_{scn}_train.npz'); V=[tr.batch(jax.random.PRNGKey(60+q),1500,8,q) for q in (0,10,20)]
    go(f'AY_{scn}_{s}',lambda:trainA(s,initA(jax.random.PRNGKey(300+s),load(f'RC_{s}'),TH),lambda a,u:tr.batch(a,1024,8),V,upd=200,log=40)); jax.clear_caches()
