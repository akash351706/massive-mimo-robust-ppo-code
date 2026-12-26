"""Multi-user downlink built from measured channels (dichasus-005x, 32-element array, 1.272 GHz, one moving transmitter; users = different instants of the run).
CSI at transmission time is the measurement one sample earlier (typically 5 cm of movement); the BS derives the error power from that displacement with Jakes' model.
Covariance of a user: 16 sub-bands of the NH most recent measurements, shrunk towards a scaled identity."""
import covpol
from covpol import *
from scipy.special import j0 as _j0
NH,S2=8,.02
RUNS=dict(train=('0053','0054','0055'),test=('0056','0057'))
def pool(which,path='data/meas'):
    A=[[],[],[],[]]
    for r in RUNS[which]:
        z=np.load(f'{path}/h{r}.npz'); o=np.argsort(z['time'],kind='stable'); H,P,T=z['H'][o],z['pos'][o],z['time'][o]; d=np.linalg.norm(np.diff(P,axis=0),axis=1); dt=np.diff(T)
        i=np.arange(NH,len(T)); ok=(dt[i-1]<.4)&(d[i-1]<.12)&(T[i]-T[i-NH]<4); i=i[ok]                                     # consecutive samples only
        h0=H[i-1].transpose(0,2,1); g=np.sqrt((abs(h0)**2).mean((1,2)))[:,None,None]; A[0].append(h0/g); A[1].append(H[i].transpose(0,2,1)/g)
        Y=np.stack([H[i-k] for k in range(1,NH+1)],1).transpose(0,1,3,2).reshape(len(i),-1,H.shape[1]); Y=Y/np.sqrt((abs(Y)**2).mean((1,2)))[:,None,None]
        R=np.einsum('nsm,nsk->nmk',Y,Y.conj(),optimize=True)/Y.shape[1]; A[2].append(R.astype(np.complex64)); A[3].append(1-_j0(2*np.pi*d[i-1]/.2357)**2/(1+S2))
    h0,h1,R,t=map(np.concatenate,A); M=h0.shape[-1]; R=(1-SHR)*R+SHR*np.eye(M); return tuple(jnp.asarray(x) for x in (h0,h1,R.astype(np.complex64),t.astype(np.float32)))
@functools.partial(jax.jit,static_argnums=(1,2))
def _mb(key,B,K,h0,h1,R,t,snr):
    k=jax.random.split(key,4); i=jax.random.randint(k[0],(B,K),0,h0.shape[0]); f=jax.random.randint(k[1],(B,1),0,h0.shape[1]); rho=10**(jnp.where(snr<0,jax.random.uniform(k[2],(B,),maxval=20.),snr)/10); be=10**(jax.random.uniform(k[3],(B,K),minval=-.8,maxval=0.)); s=jnp.sqrt(be)[...,None]
    th=t[i]; H=h1[i,f]*s; G=jnp.sqrt(1-th)[...,None]*h0[i,f]*s; return dict(H=H,G=G,R=R[i]*(th*be)[...,None,None],tau=th,beta=be,rho=rho,M=jnp.full((B,),float(h0.shape[-1])),S=G@H_(G))
def mbatch(key,B,K,P,snr=-1.): return _mb(key,B,K,*P,snr)
iso=lambda e:dict(S=e['S'],Sh=e['S']/jnp.sqrt(1-e['tau'])[...,None]/jnp.sqrt(1-e['tau'])[:,None,:],C=e['H']@H_(e['G']),Ch=e['H']@H_(e['G'])/jnp.sqrt(1-e['tau'])[:,None,:],tau=e['tau'],beta=e['beta'],M=e['M'],rho=e['rho'])
