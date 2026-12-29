"""Bend the open hand of a TalktoFit body into a half-crimp. Hand axes: y to the fingertips, -z out of the palm."""
import numpy as np
from rig import rig
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import minimize
ss=lambda t:(lambda t:t*t*(3-2*t))(np.clip(t,0,1))
CFG={'male':dict(cut=.080,th=.0085,web=.066),'female':dict(cut=.066,th=.0072,web=.056)}
def rotx(P,a,c):  # flex by a about x through c=(y,z): +y turns to -z
    y,z=P[:,1]-c[0],P[:,2]-c[1]; ca,sa=np.cos(a),np.sin(a); Q=P.copy(); Q[:,1]=c[0]+y*ca+z*sa; Q[:,2]=c[1]-y*sa+z*ca; return Q
def rotz(P,a,c):
    x,y=P[:,0]-c[0],P[:,1]-c[1]; ca,sa=np.cos(a),np.sin(a); Q=P.copy(); Q[:,0]=c[0]+x*ca-y*sa; Q[:,1]=c[1]+x*sa+y*ca; return Q
def hand(R,name):
    j=R['h']['joints'].index(name); m=(R['bones']==j)&(R['bind'][:,3]>.999); return np.where(m)[0]
def fingers(R,sex,name):
    e=hand(R,name); X=R['bind'][e,:3].astype(float); s=1 if name=='gripL' else -1; X[:,0]*=s
    v=R['own'][e]; loc=-np.ones(len(R['spans']),int); loc[v]=np.arange(len(v))
    c=CFG[sex]; t=loc[R['tri']]; t=t[(t>=0).all(1)]; up=X[:,1]>c['cut']; k=t[up[t].all(1)]
    E=np.concatenate([k[:,[0,1]],k[:,[1,2]]]); n,l=connected_components(coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),(len(X),)*2),False)
    ids=[i for i in np.unique(l[up]) if ((l==i)&up).sum()>25]; F=[np.where((l==i)&up)[0] for i in ids]; F.sort(key=lambda f:X[f,0].mean())
    return e,X,F,t,s
def bones(X,F,sex):
    out=[]
    for f in F:
        P=X[f]; c=P.mean(0); u=np.linalg.svd(P-c)[2][0]; u*=np.sign(u[1]); tip=((P-c)@u).max(); 
        out.append((c,u,tip))
    return out
if __name__=='__main__':
    for sex in CFG:
        for n in('gripL','gripR'):
            R=rig(f'body-palm-flat-{sex}'); e,X,F,t,s=fingers(R,sex,n); print(sex,n,len(F),[len(f) for f in F])
            for c,u,tip in bones(X,F,sex): 
                print('  c',c.round(3),'u',u.round(2),'tip',(c+u*tip).round(3))
            for f in F: P=X[f]; print('  width',np.ptp(P[:,0]).round(4),'thick',np.ptp(P[:,2]).round(4))

LAST={}
mid_x=lambda t:t.mean()
def crimp(R,sex,name,spacing,lead=50,rad=np.radians,off=(0,0,0,0),again=4,dz=(0,0,0,0)):
    """Returns new hand vertices, and where the pads end up: height of the edge and depth range of the tips (hand axes)."""
    e,X,F,t,s=fingers(R,sex,name); m=sex=='male'
    B=np.array([.044,.049,.045,.036] if m else [.037,.042,.038,.029]); cut,th=CFG[sex]['cut'],CFG[sex]['th']
    Tp=np.array([X[f,1].max() for f in F])-th*.9
    # centre line of each finger over y
    line=[]
    for f in F:
        P=X[f]; lo,hi=P[:,1].min(),P[:,1].max()-th; ys=np.linspace(lo+.004,hi,7); C=[]
        for y in ys: q=P[abs(P[:,1]-y)<.005]; C.append((q.min(0)+q.max(0))/2 if len(q)>3 else [np.nan]*3)
        C=np.array(C); ok=~np.isnan(C[:,0]); line.append((np.polyfit(ys[ok],C[ok,0],1),np.polyfit(ys[ok],C[ok,2],2 if ok.sum()>3 else 1)))
    def cx(i,y): return np.polyval(line[i][0],y)
    def cz(i,y):
        y0=cut+.004; p=line[i][1]; return np.where(y>y0,np.polyval(p,y),np.polyval(p,y0)+(y0-y)*.10)
    mx=np.array([cx(i,B[i]) for i in range(4)]); mid=(mx[0]+mx[3])/2; tx=mid+(np.arange(4)-1.5)*spacing
    L=Tp-B; p,q=.46*L,.28*L; d=L-p-q
    z0=np.array([float(cz(i,cut+.012)) for i in range(4)])
    # common height of the pads
    H=B[1]+p[1]*np.cos(rad(lead)); A=[]
    for i in range(4):
        Hi=H+off[i]; c=(Hi-B[i])/p[i]
        if c<np.cos(rad(8)): a1=np.arccos(c); a2=rad(88)-a1; a3=rad(3)
        else:
            a1=rad(8); g=np.clip((Hi-B[i]-p[i]*np.cos(a1))/q[i],-1,1); a2=np.arccos(g)-a1; a3=rad(91)-a1-a2
        A.append((a1,a2,a3))
    def bend(i,P):
        y=P[:,1]; Q=P.copy(); w=ss((y-(B[i]-.004))/(p[i]*.9+.004))
        Q[:,0]+= w*(tx[i]-cx(i,y))+0; Q[:,2]+= ss((y-B[i])/(cut-B[i]))*(z0[i]-cz(i,y))
        soft=.007 if m else .006; J=[B[i],B[i]+p[i],B[i]+p[i]+q[i]]; back=.003  # joints sit a little towards the back of the finger
        for k in(2,1,0):
            h=soft*(1.9 if k==0 else 1); a=A[i][k]*ss((y-(J[k]-h))/(2*h)); Q=rotx(Q,a,(J[k],z0[i]+back))
        Q[:,2]-=dz[i]*ss((y-(B[i]-.012))/(p[i]+.012)); return Q
    owner=-np.ones(len(X),int)
    for i,f in enumerate(F): owner[f]=i
    tm=np.array([-.045,-.012]) if m else np.array([-.040,-.012]); tip=X[np.argmin(X[:,0]+0*X[:,1]),:2]; u=(tip-tm)/np.linalg.norm(tip-tm)
    # thumb: everything outside the line from its root to the index web
    x_out=(-.047 if m else -.044); thumb=(owner<0)&(X[:,0]<x_out+ .10*np.clip(X[:,1]-.02,0,1))&(X[:,1]>-.03)
    N=X.copy(); free=owner<0; W=np.exp(-((X[free][:,None,0]-np.stack([cx(i,X[free,1]) for i in range(4)],1))/(.0085 if m else .0075))**2/2); W/=W.sum(1,keepdims=True)+1e-9
    N[free]=sum(W[:,i,None]*bend(i,X[free]) for i in range(4))
    N[thumb]=X[thumb]
    for i,f in enumerate(F): N[f]=bend(i,X[f])
    along=(X[:,:2]-tm)@u; side=ss((-(X[:,0]+.030+.022*ss(X[:,1]/.035)))/.022); w=ss(along/.055)*side*(owner<0)
    ang=-rad(30 if m else 34); c,sn=np.cos(w*ang),np.sin(w*ang); dx,dy=N[:,0]-tm[0],N[:,1]-tm[1]
    N[:,0],N[:,1]=tm[0]+dx*c-dy*sn,tm[1]+dx*sn+dy*c; N[:,2]+=w*(.012 if m else .012)
    pads=[]
    for i,f in enumerate(F):
        k=f[X[f,1]>B[i]+p[i]+.5*q[i]+0*.0]; P=N[k]; pads.append((np.percentile(P[:,1],4),P[:,2].min(),P[:,0].min(),P[:,0].max()))
    pads=np.array(pads)
    if again: return crimp(R,sex,name,spacing,lead,rad,tuple(np.array(off)-(pads[:,0]-pads[1,0])),again-1,tuple(np.clip(np.array(dz)+pads[:,1]-(pads[1,1]+.016),0,.026)))
    W1=np.zeros((len(X),5)); y=X[:,1]; own4=np.where(owner[:,None]==np.arange(4),1.,0.); own4[free]=W*(~thumb[free])[:,None]
    prox=(own4*np.stack([ss((y-(B[i]-.010))/.024) for i in range(4)],1)); mid=own4*np.stack([ss((y-(B[i]+p[i]-.007))/.014) for i in range(4)],1)
    mid[free]=0; W1[:,1:]=mid; W1[:,0]=np.clip(prox.sum(1)-mid.sum(1),0,1); W1[along>.012]*=(owner[along>.012]>=0)[:,None]
    pip=np.array([[tx[i]*s,B[i]+p[i]*np.cos(A[i][0]),z0[i]-p[i]*np.sin(A[i][0])-dz[i]+.002] for i in range(4)]); mcp=np.array([mid_x(tx)*s,B.mean(),z0.mean()+.002])
    LAST[name]=dict(e=e,w=W1,pip=pip,mcp=mcp)
    N2=N.copy(); N2[:,0]*=s
    return e,N2,np.array(pads),t,np.degrees(A),s
if __name__=='__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig=plt.figure(figsize=(22,11)); np.set_printoptions(precision=4,suppress=True)
    for r,sex in enumerate(CFG):
        R=rig(f'body-palm-flat-{sex}'); e,N,pads,t,A,s=crimp(R,sex,'gripL',.0195 if sex=='male' else .0178); print(sex,pads,A.round())
        for c,(el,az) in enumerate(((0,-90),(0,90),(0,0),(0,180),(35,-60))):
            ax=fig.add_subplot(2,5,r*5+c+1,projection='3d'); T=N[t][:,:,[0,2,1]]; n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); n/=np.linalg.norm(n,axis=1)[:,None]+1e-12
            v=np.array([np.cos(np.radians(az))*np.cos(np.radians(el)),np.sin(np.radians(az))*np.cos(np.radians(el)),np.sin(np.radians(el))+.5]); sh=np.clip(.35+.55*abs(n@v)/np.linalg.norm(v),0,1)
            ax.add_collection3d(Poly3DCollection(T,facecolors=np.c_[sh,sh*.9,sh*.8])); ax.set_xlim(-.1,.1);ax.set_ylim(-.12,.08);ax.set_zlim(-.06,.14); ax.view_init(el,az); ax.set_box_aspect((1,1,1)); ax.set_proj_type('ortho')
    plt.tight_layout(); plt.savefig('hand2.png',dpi=65)
