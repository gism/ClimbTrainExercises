import json,struct,numpy as np
from paths import SOURCE as D
T={'weld':'<u2','uv':'<u2','indices':'<u2','spans':'u1','bones':'u1','bind':'<f4'}
def rig(n):
    h=json.load(open(f'{D}rigs/{n}.json')); b=open(f'{D}rigs/{n}.bin','rb').read()
    r={k:np.frombuffer(b,T[k],v[1]//np.dtype(T[k]).itemsize,v[0]).copy() for k,v in h['layout'].items()}
    r['h']=h; r['uv']=r['uv'].reshape(-1,2); r['indices']=r['indices'].reshape(-1,3); r['bind']=r['bind'].reshape(-1,4)
    r['start']=np.r_[0,np.cumsum(r['spans'])]; r['own']=np.repeat(np.arange(len(r['spans'])),r['spans']); r['tri']=r['weld'][r['indices']]; return r
