"""3GPP TR 38.901 channels for moving users, generated with Sionna (run in an environment with sionna-no-rt 2.2.1)."""
import numpy as np, torch, sionna
from sionna.phy.channel.tr38901 import PanelArray, UMi, UMa
from sionna.phy.channel import gen_single_sector_topology, cir_to_ofdm_channel
FC=3.5e9; FREQ=torch.tensor([-37.5e6,-12.5e6,12.5e6,37.5e6])
def make(scn,n,seed,nut=25,bs=8,delay=1e-3):
    sionna.phy.config.seed=seed
    bsa=PanelArray(num_rows_per_panel=4,num_cols_per_panel=4,polarization='dual',polarization_type='cross',antenna_pattern='38.901',carrier_frequency=FC)
    uta=PanelArray(num_rows_per_panel=1,num_cols_per_panel=1,polarization='single',polarization_type='V',antenna_pattern='omni',carrier_frequency=FC)
    cm={'umi':UMi,'uma':UMa}[scn](carrier_frequency=FC,o2i_model='low',ut_array=uta,bs_array=bsa,direction='downlink',enable_pathloss=False,enable_shadow_fading=False)
    H=[];V=[]
    while sum(len(v) for v in V)<n:
        tp=gen_single_sector_topology(bs,nut,scn,indoor_probability=0.,min_ut_velocity=3/3.6,max_ut_velocity=48/3.6); cm.set_topology(*tp)
        a,tau=cm(2,1/delay); h=cir_to_ofdm_channel(FREQ,a,tau)          # [b,ut,1,1,32,2,4]
        H.append(h[:,:,0,0].reshape(-1,32,2,4).cpu().numpy().astype(np.complex64)); V.append(torch.linalg.norm(tp[4],dim=-1).reshape(-1).cpu().numpy())
    return np.concatenate(H)[:n],np.concatenate(V)[:n]
