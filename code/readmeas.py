"""Read the DICHASUS dichasus-005x TFRecords (Euchner and Gauger, DaRUS, doi:10.18419/darus-2204, CC BY 4.0) without TensorFlow."""
import struct, numpy as np, json, sys
def records(p):
    with open(p,'rb') as f:
        while (h:=f.read(12)): n=struct.unpack('<Q',h[:8])[0]; b=f.read(n); f.read(4); yield memoryview(b)
def vi(b,i):
    r=s=0
    while 1:
        c=b[i]; i+=1; r|=(c&127)<<s; s+=7
        if c<128: return r,i
def fields(b):
    i=0
    while i<len(b):
        k,i=vi(b,i); w=k&7
        if w==2: n,i=vi(b,i); yield k>>3,b[i:i+n]; i+=n
        elif w==0: v,i=vi(b,i); yield k>>3,v
        elif w==5: yield k>>3,b[i:i+4]; i+=4
        elif w==1: yield k>>3,b[i:i+8]; i+=8
def example(b):
    o={}
    for _,fs in fields(b):
        for _,e in fields(fs):
            d=dict(fields(e)); (kind,v),=list(fields(d[2])); 
            for _,x in fields(v): o[bytes(d[1]).decode()]=(kind,x)
    return o
def tensor(x,dt):
    sh=[];c=b''
    for k,v in fields(x):
        if k==2: sh=[dict(fields(s)).get(1,0) for kk,s in fields(v) if kk==2]
        if k==4: c=v
    return np.frombuffer(c,dt).reshape(sh)
def load(p,nb=16):
    H,S,P,T=[],[],[],[]
    for b in records(p):
        e=example(b); c=tensor(e['csi'][1],np.float32); h=(c[...,0]+1j*c[...,1]); H.append(h.astype(np.complex64)[:,np.linspace(64,960,nb).astype(int)]); S.append(tensor(e['snr'][1],np.float32)); P.append(tensor(e['pos-lidar'][1],np.float64)); t=e['time'][1]; T.append(np.frombuffer(t,np.float32)[0])
    return map(np.array,(H,S,P,T))
