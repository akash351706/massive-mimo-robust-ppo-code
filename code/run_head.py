import sys,os,pickle; sys.path.insert(0,os.getcwd()); import cdppo, jax, numpy as np
out=os.path.join(os.environ['CS_WORKDIR'],'.cache'); os.makedirs(out,exist_ok=True)
def go(tag,fn):
    p,h=fn(); pickle.dump((jax.tree.map(np.asarray,p),h),open(f'{out}/{tag}.pkl','wb'))
    print(tag,np.round(h[-1],4) if h.ndim>1 else round(h[-20:].mean(),3),flush=True)

from cdppo import *
load=lambda t:jax.tree.map(jnp.asarray,pickle.load(open(f'{out}/{t}.pkl','rb'))[0])
