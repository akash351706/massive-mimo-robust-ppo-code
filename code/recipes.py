
def s1(seed,env='iid',tag='S1_'): go(f'{tag}{seed}',lambda:train(seed,'R',upd=2000,B=512,mode='gd',log=200,lr0=2e-3,lr1=5e-5,env=env))
def s2(seed,src='S1_',tag='S2_',env='iid',decomp=True):
    p=init(jax.random.PRNGKey(100+seed)); p['pi']=load(f'{src}{seed}')['pi']
    go(f'{tag}{seed}',lambda:train(seed,'G',decomp=decomp,upd=200,B=2048,p0=stage2(p,-1.8),lr0=1e-3,lr1=3e-5,warm=20,ps=.1,env=env))
def ad(seed,tag='AD_',warm=5,decomp=True): go(f'{tag}{seed}',lambda:train(seed,'G',decomp=decomp,upd=200,B=2048,p0=stage2(load(f'S2_{seed}'),-1.5),lr0=1e-3,lr1=3e-5,warm=warm,ps=.3,env='mm',Ks=(8,),log=10))
