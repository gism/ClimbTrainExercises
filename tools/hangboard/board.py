import numpy as np,json,fast_simplification as fs
from paths import OUT,STL
b=open(STL,'rb').read(); t=np.frombuffer(b,np.dtype([('n','<f4',3),('v','<f4',(3,3)),('a','<u2')]),int.from_bytes(b[80:84],'little'),84)['v'].astype(np.float64); c=(t.reshape(-1,3).min(0)+t.reshape(-1,3).max(0))/2
V,I=np.unique((t.reshape(-1,3)-c).round(4),axis=0,return_inverse=True); F=I.reshape(-1,3)
F=F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]
v,f=fs.simplify(V.astype(np.float32),F.astype(np.int32),target_count=16000,agg=3); v=v/1000
n=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); ar=np.linalg.norm(n,axis=1); ok=ar>1e-12; f,n=f[ok],n[ok]; u=n/ar[ok][:,None]
# split normals at edges sharper than 35 degrees
from collections import defaultdict
at=defaultdict(list)
for i,q in enumerate(f):
    for k in q: at[k].append(i)
key={};P=[];N=[];T=np.zeros_like(f)
for i,q in enumerate(f):
    for j,k in enumerate(q):
        g=[m for m in at[k] if u[m]@u[i]>np.cos(np.radians(35))]; w=n[g].sum(0); w/=np.linalg.norm(w); h=(k,*w.round(2))
        if h not in key: key[h]=len(P); P.append(v[k]); N.append(w)
        T[i,j]=key[h]
P,N=np.array(P,'<f4'),np.array(N,'<f4'); print(len(F),'->',len(f),'verts',len(P),P.min(0),P.max(0)); assert len(P)<65536
b=P.tobytes()+N.tobytes()+T.astype('<u2').tobytes(); a=P.nbytes
h=dict(layout=dict(positions=[0,a],normals=[a,a],indices=[2*a,T.size*2]),counts=[int(T.size)],colors=[13950174])
D=OUT; import os; os.makedirs(D+'equipment',exist_ok=True); open(D+'equipment/hangboard.bin','wb').write(b); json.dump(h,open(D+'equipment/hangboard.json','w'))
