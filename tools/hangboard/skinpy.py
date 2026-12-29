import numpy as np
from arm import *
from rig import rig,T
def merge(sex):
    A,B=rig('body-palm-flat-'+sex),rig('body-overhead-'+sex); J=A['h']['joints']; hand={J.index(n+s) for n in('fore1','fore2','grip') for s in 'LR'}
    sp,bo,bi=[],[],[]
    for v in range(len(A['spans'])):
        a=slice(A['start'][v],A['start'][v+1]); b=slice(B['start'][v],B['start'][v+1]); q,X=(a,A) if hand&set(A['bones'][a].tolist()) else (b,B)
        sp.append(q.stop-q.start); bo.append(X['bones'][q]); bi.append(X['bind'][q])
    A['spans']=np.array(sp,'u1'); A['bones']=np.concatenate(bo).astype('u1'); A['bind']=np.concatenate(bi).astype('<f4').copy()
    A['start']=np.r_[0,np.cumsum(sp)]; A['own']=np.repeat(np.arange(len(sp)),sp); return A
def qmul(a,b):
    ax,ay,az,aw=np.moveaxis(a,-1,0); bx,by,bz,bw=np.moveaxis(b,-1,0)
    return np.stack([ax*bw+aw*bx+ay*bz-az*by,ay*bw+aw*by+az*bx-ax*bz,az*bw+aw*bz+ax*by-ay*bx,aw*bw-ax*bx-ay*by-az*bz],-1)
def rests(R,sex):
    J=R['h']['joints']; _,C=consts(sex,True); r=[];o=[]
    for n in J:
        if n.startswith('grip'): r.append(C[n[-1]][2]); o.append(C[n[-1]][3])
        else: r.append(np.eye(3)); o.append(np.zeros(3))
    return np.array(r),np.array(o)
def skin(R,M,sex):
    n=len(R['spans']); own,b,B=R['own'],R['bones'],R['bind'].astype(float); r,o=rests(R,sex); J=R['h']['joints']; w=B[:,3:]
    lin=np.zeros((n,3)); np.add.at(lin,own,np.einsum('nij,nj->ni',M[b][:,:,:3],B[:,:3])+M[b][:,:,3]*w)
    rest=np.zeros((n,3)); np.add.at(rest,own,np.einsum('nij,nj->ni',r[b],B[:,:3])+o[b]*w)
    isarm=np.array([x.startswith(('upper','fore')) for x in J]); arm=np.zeros(n,bool); np.logical_or.at(arm,own,isarm[b]&(B[:,3]>0)); arm&=R['spans']>1
    Rj=np.einsum('nij,nkj->nik',M[:,:,:3],r); q=Rn.from_matrix(Rj).as_quat(); t=M[:,:,3]-np.einsum('nij,nj->ni',Rj,o); d=qmul(np.c_[t/2,np.zeros(len(t))],q)
    first=R['start'][:-1]; ref=q[b[first]][own]; sg=np.sign((q[b]*ref).sum(1,keepdims=True)); sg[sg==0]=1
    a=np.zeros((n,4)); e=np.zeros((n,4)); np.add.at(a,own,w*sg*q[b]); np.add.at(e,own,w*sg*d[b]); L=np.linalg.norm(a,axis=1,keepdims=True); a/=L; e/=L
    tt=2*qmul(e,a*[-1,-1,-1,1])[:,:3]; dq=Rn.from_quat(a).apply(rest)+tt
    return np.where(arm[:,None],dq,lin),rest,arm
from scipy.sparse import coo_matrix,diags
from scipy.spatial import cKDTree
def smooth_wrist(R,M,sex,dy,band,its=40):
    """Even out the fold where hand and forearm meet, in pose M, and store it in the body."""
    X,rest,arm=skin(R,M,sex); J=R['h']['joints']; r,_=rests(R,sex); t=R['tri']; n=len(X)
    e=np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]); es=np.sort(e,1); u,c=np.unique(es,axis=0,return_counts=True); bd=np.unique(u[c==1]); D_=np.zeros((n,3)); q=Rn.from_matrix(np.einsum('nij,nkj->nik',M[:,:,:3],r))
    for s in 'LR':
        g=M[J.index('grip'+s)][:,3]; near=(np.sign(X[:,0])==np.sign(g[0]))&(abs(X[:,1]-g[1]-dy)<band)&(np.linalg.norm(X[:,[0,2]]-g[[0,2]],axis=1)<.09)
        k=np.where(near)[0]; b=[i for i in bd if near[i]]; ex=[]
        if len(b)>8:
            tr=cKDTree(X[b]); d,i=tr.query(X[b],k=4); adj={tuple(x) for x in u[c==1].tolist()}
            for a in range(len(b)):
                for m in range(1,4):
                    p=tuple(sorted((b[a],b[i[a,m]])))
                    if p not in adj and d[a,m]<.012: ex.append(p)
        ed=np.concatenate([u[near[u].all(1)]]+([np.array(ex)] if ex else [])); A=coo_matrix((np.ones(2*len(ed)),(np.r_[ed[:,0],ed[:,1]],np.r_[ed[:,1],ed[:,0]])),(n,n)).tocsr()[k][:,k]; W=diags(1/np.maximum(1,np.asarray(A.sum(1)).ravel()))@A
        f=1-np.abs(X[k,1]-g[1]-dy)/band; f=np.clip(f*1.8,0,1)[:,None]; Y=X[k].copy()
        for _ in range(its): Y+=f*.5*(W@Y-Y); Y-=f*.42*(W@Y-Y)
        if len(b)>8:   # two separate edges: slide the narrower one under the wider one
            from scipy.sparse.csgraph import connected_components as cc
            be=u[c==1]; be=be[near[be].all(1)]; _,l=cc(coo_matrix((np.ones(len(be)),(be[:,0],be[:,1])),(n,n)),False); pos={v:i for i,v in enumerate(k)}; L=[[pos[v] for v in b if l[v]==i] for i in np.unique(l[b])]; L=[x for x in L if len(x)>8]
            rad=lambda x:np.linalg.norm(X[k][x][:,[0,2]]-X[k][x][:,[0,2]].mean(0),axis=1).mean(); L.sort(key=rad)
            ce=Y[L[0]].mean(0); Y[L[0],1]+=.008; Y[L[0]][:,[0,2]]; Y[np.ix_(L[0],[0,2])]=ce[[0,2]]+(Y[np.ix_(L[0],[0,2])]-ce[[0,2]])*.94
        D_[k]=Y-X[k]; print('   wrist',s,len(k),'joined',len(ex),'moved max mm',(1000*np.linalg.norm(D_[k],axis=1).max()).round(1))
    dom=np.zeros(n,int); w=R['bind'][:,3]; o=np.lexsort((w,R['own'])); dom[R['own'][o]]=R['bones'][o]
    dr=np.zeros((n,3)); m=np.abs(D_).sum(1)>0; dr[m]=q[dom[m]].inv().apply(D_[m]); b=R['bones']; own=R['own']
    R['bind'][:,:3]+=(np.einsum('nji,nj->ni',r[b],dr[own])*w[:,None]).astype('<f4')
