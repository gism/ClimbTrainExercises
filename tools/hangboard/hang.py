import numpy as np,json,hashlib,struct,os
from arm import *; from rig import rig; from hand import crimp,LAST,ss; from skinpy import merge,smooth_wrist,skin
from paths import OUT; [os.makedirs(OUT+x,exist_ok=True) for x in('clips','rigs')]
un=lambda v:v/np.linalg.norm(v); ap=lambda m,x:m[:,:3]@x+m[:,3]
def about(R,c): m=np.zeros((3,4)); m[:,:3]=R; m[:,3]=c-R@c; return m
def mul(a,b): m=np.zeros((3,4)); m[:,:3]=a[:,:3]@b[:,:3]; m[:,3]=a[:,:3]@b[:,3]+a[:,3]; return m
rx=lambda d:Rn.from_euler('x',d,degrees=True).as_matrix()
PX,LIP,FLOOR,FRONT=.2095,-.0161,-.004,.030   # pocket centre, lip height, back wall and front face of the board, metres in board axes
FACE_Z=None
def region(name,sex):
    for c in json.load(open(D+'catalog.json')):
        h,b,o=head(c['id'],sex)
        if name+'L' in h['layout'] and name+'R' in h['layout']: return [b[o+h['layout'][name+s][0]:][:h['layout'][name+s][1]] for s in 'LR']
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Slerp
inv=lambda m:np.c_[m[:,:3].T,-m[:,:3].T@m[:,3]]
def mixR(a,b,t): return a if t<=0 else b if t>=1 else Slerp([0,1],Rn.from_matrix(np.stack([a,b])))(t).as_matrix()
def mix(a,b,t,c):
    R=mixR(a[:,:3],b[:,:3],t); p=ap(a,c)*(1-t)+ap(b,c)*t; return np.c_[R,p-R@c]
FJ=[f'grip{n}{s}' for s in 'LR' for n in('P','A','B','C','D')]
def add_fingers(R,J):
    """Share the finger vertices of each hand between the palm and five finger joints. All use the axes of the hand."""
    sp,bo,bi=[],[],[]; info={}
    for s in 'LR':
        g=LAST['grip'+s]; v=R['own'][g['e']]
        for i,q in enumerate(v): info[q]=(s,g['w'][i])
    for v in range(len(R['spans'])):
        a=slice(R['start'][v],R['start'][v+1]); b=R['bones'][a]; m=R['bind'][a]
        if v in info and info[v][1].sum()>1e-3:
            s,w=info[v]; x=m[0,:3]; w=np.r_[1-w.sum(),w]; j=[J.index('grip'+s)]+[J.index(f'grip{n}{s}') for n in 'PABCD']; k=np.argsort(-w)[:3]; k=k[w[k]>.004]; ww=w[k]/w[k].sum()
            b=np.array([j[i] for i in k],'u1'); m=np.array([[*(x*q),q] for q in ww],'<f4')
        sp.append(len(b)); bo.append(b); bi.append(m)
    R['spans']=np.array(sp,'u1'); R['bones']=np.concatenate(bo).astype('u1'); R['bind']=np.concatenate(bi).astype('<f4'); R['start']=np.r_[0,np.cumsum(sp)]; R['own']=np.repeat(np.arange(len(sp)),sp)
def move(sex,H,CG,CP,J,hang,Hand,G,Yb,Zb):
    """Stand, reach, hook the fingers in, take the weight, hang. hang: the approved position for every form."""
    ix=J.index; STAND=('bodyweight-deadlift',52); _,J0,Ps=poses(STAND[0],sex); k0=int(np.argmin([np.linalg.norm(p[J0.index('chest')]-np.c_[np.eye(3),np.zeros(3)])-p[J0.index('gripL')][0,3]*0 for p in Ps])); St=Ps[k0]
    pv=dict(pelvis=[0,.53,0],chest=[0,.60,-.02],head=[0,.855,-.02]); 
    for s,g in(('L',-1),('R',1)): pv.update({'thigh'+s:[g*.052,.52,0],'shin'+s:[g*.052,.28,0],'foot'+s:[g*.052,.045,-.025]})
    pv={k:np.array(v)*H for k,v in pv.items()}; par=dict(chest='pelvis',head='chest'); 
    for s in 'LR': par.update({'thigh'+s:'pelvis','shin'+s:'thigh'+s,'foot'+s:'shin'+s})
    order=['pelvis','chest','head']+[n+s for s in 'LR' for n in('thigh','shin','foot')]
    D=ap(St[ix('pelvis')],pv['pelvis'])[1]-.008-ap(hang['good'][ix('pelvis')],pv['pelvis'])[1]
    Ho={s:Hand[s]+[0,D,0] for s in 'LR'}; ends={}
    for m,M in hang.items():
        M=M.copy(); M[:,1,3]+=D
        for s in 'LR':
            t=mul(M[ix('thigh'+s)],about(rx(-24),pv['thigh'+s])); rel=mul(inv(M[ix('thigh'+s)]),M[ix('shin'+s)]); f=mul(inv(M[ix('shin'+s)]),M[ix('foot'+s)])
            sh=mul(mul(t,rel),about(rx(72),pv['shin'+s])); M[ix('thigh'+s)],M[ix('shin'+s)],M[ix('foot'+s)]=t,sh,mul(sh,f)
        ends[m]=M
    ref=ends['good']; A={}
    for s in 'LR':
        S0,E0=CG[s][:2]; Op,Rp=CP[s][3],CP[s][2]; U,F=ref[ix('upper'+s)],ref[ix('fore0'+s)]; S,E,W=ap(U,S0),ap(U,E0),Ho[s]; Es=ap(St[ix('upper'+s)],E0); Ss=ap(St[ix('upper'+s)],S0); Ws=St[ix('grip'+s)][:,3]
        Fs=St[ix('fore0'+s)][:,:3]
        A[s]=dict(S0=S0,E0=E0,Rp=Rp,ax=un(Op-E0),U=U[:,:3],F=F[:,:3],S=S,E=E,W=W,l1=np.linalg.norm(E-S),l2=np.linalg.norm(W-E),Ss=ap(inv(St[ix('chest')]),Ss),Ws=Ws,ps=Es-Ss,ph=E-S,Gs=St[ix('grip'+s)][:,:3],Srel=ap(inv(ref[ix('chest')]),S))
    fr=lambda x,n:np.stack([un(x),un(n),np.cross(un(x),un(n))],1)
    def key(u,m,sway=0):
        """u: 0 standing, .56 hands at the pockets, .64 fingers in, 1 hanging"""
        end=ends[m]; w=ss((u-.64)/.36); reach=np.clip(u/.56,0,1); drop=ss((u-.70)/.30); M=np.zeros((len(J)+10,3,4))
        up=ss((reach-.25)/.6)*(1-ss((u-.70)/.28))
        for n in order:
            a,b=St[ix(n)],end[ix(n)]
            if n in par: q=par[n]; r=mix(mul(inv(St[ix(q)]),a),mul(inv(end[ix(q)]),b),w,ap(np.c_[np.eye(3),np.zeros(3)],pv[n])); ww=ss((u-.80)/.20) if n[:4]=='foot' else ss((u-.64)/.30) if n[:5] in('thigh','shinL','shinR') else w; r=mix(mul(inv(St[ix(q)]),a),mul(inv(end[ix(q)]),b),ww,pv[n]); X=mul(M[ix(q)],r)
            else: X=mix(a,b,w,pv[n]); X[1,3]+= (ap(b,pv[n])[1]-ap(a,pv[n])[1])*(drop-w)
            if n[:4]=='foot': X=mul(X,about(rx(-14*np.sin(np.pi*np.clip((u-.64)/.24,0,1))**1),pv[n]))
            if n=='head': X=mul(X,about(rx(-13*up),pv[n]))
            M[ix(n)]=X
        if sway:
            t=about(rx(sway),np.array([0,Ho['L'][1],0.])); 
            for n in order: M[ix(n)]=mul(t,M[ix(n)])
        for s,g in(('L',-1),('R',1)):
            a=A[s]; sr=a['Ss']+(a['Srel']-a['Ss'])*ss((reach-.35)/.65); Se=ap(inv(end[ix('chest')]),ap(end[ix('upper'+s)],a['S0'])); sr=sr+(Se-a['Srel'])*w; S=ap(M[ix('chest')],sr)
            if sway: pass
            sy=ap(St[ix('chest')],a['Ss'])[1]; O=Ho[s]; pre=O+[0,-.004,-.075]
            pts=np.array([a['Ws'],[g*.30,sy-.30,.20],[g*.26,sy-.02,.24],[g*.235,(sy+pre[1])/2+.02,.06],pre]); tt=ss(reach)*.55+reach*.45
            T=PchipInterpolator([0,.28,.5,.76,1],pts)(tt); T=T+(O-pre)*ss((u-.56)/.08)
            pol=np.array([a['ps']/np.linalg.norm(a['ps'])+[g*.15,0,-.6],[g*.6,-.5,-.5],[g*.8,-.5,-.1],[g*1.,-.1,.15],a['ph']/np.linalg.norm(a['ph'])]); pole=PchipInterpolator([0,.28,.5,.76,1],pol)(tt)
            v=T-S; d=min(np.linalg.norm(v),(a['l1']+a['l2'])*.9995); if_=np.linalg.norm(v)-d
            if if_>1e-6: miss.append((round(u,2),m,round(if_*1000,1)))
            x=un(v); pole=un(pole-(pole@x)*x); ca=(a['l1']**2+d*d-a['l2']**2)/(2*a['l1']*d); E=S+x*a['l1']*ca+pole*a['l1']*np.sqrt(max(0,1-ca*ca)); W=S+x*d
            n1=np.cross(E-S,W-E); n0=np.cross(a['E']-a['S'],a['W']-a['E']); RU=fr(E-S,n1)@fr(a['E']-a['S'],n0).T@a['U']; RF=fr(W-E,n1)@fr(a['W']-a['E'],n0).T@a['F']
            M[ix('upper'+s)]=np.c_[RU,S-RU@a['S0']]
            # the hand turns with the forearm, and settles on the board
            rh=a['F'].T@G@a['Rp'].T; rs=Rn.from_rotvec(a['ax']*np.radians(-g*TW0)).as_matrix(); rel=mixR(rs,rh,ss((reach-.2)/.75)); Gk=mixR(RF@rel@a['Rp'],G,ss((reach-.55)/.45))
            q=Rn.from_matrix(RF.T@Gk@a['Rp'].T).as_quat(); tw=2*np.arctan2(q[:3]@a['ax'],q[3]); tw=(tw+np.pi)%(2*np.pi)-np.pi
            for i,c in enumerate((0,.42,.84)): r=RF@Rn.from_rotvec(a['ax']*tw*c).as_matrix(); M[ix(f'fore{i}{s}')]=np.c_[r,E-r@a['E0']]
            M[ix('grip'+s)]=np.c_[Gk,W]
            # fingers: straighter when relaxed
            o=1-ss((reach-.45)/.5); h=M[ix('grip'+s)]; g5=LAST['grip'+s]; pp=about(rx(P_OPEN*o),g5['mcp']); base=len(J)+('LR'.index(s))*5; M[base]=mul(h,pp)
            for f in range(4): M[base+1+f]=mul(h,mul(pp,about(rx(M_OPEN[f]*o),g5['pip'][f])))
            if m=='good' and u in(0,1.): log.append((s,'u',u,'elbow',round(np.degrees(np.arccos(un(S-E)@un(W-E)))),'twist',round(np.degrees(tw)),'hand',W.round(3).tolist()))
        return M
    log=[];miss=[]; n1,n2=57,7
    paths={m:[key(u,m) for u in np.linspace(0,1,n1)]+[key(1.,m,1.1*i/(n2-1)) for i in range(1,n2)] for m in ends}
    top=(n1-1)/(n1+n2-2); fps=30; up=np.linspace(0,1,int(3.3*fps)); ease=lambda t:t+0*t; hold=np.arange(int(5.4*fps))/fps
    sw=.5-.5*np.cos(2*np.pi*hold/2.7); dn=np.linspace(1,0,int(2.7*fps)); depth=np.r_[np.zeros(int(.7*fps)),top*up,top+(1-top)*sw,top*dn,np.zeros(int(.5*fps))]
    marks=dict(hang=int(.7*fps)+len(up),end=int(.7*fps)+len(up)+len(hold)-1,frames=len(depth))
    for l in log: print('  ',l)
    print('   short by mm',miss[:4],len(miss),'shift',round(D,3),marks)
    return paths,depth,Yb+D,marks,J+FJ
TW0=-52; P_OPEN=-28; M_OPEN=(-18,-6,-16,-22)
def build(sex):
    f=sex=='female'; H,CG=consts(sex,False); _,CP=consts(sex,True); h0,J,P=poses('dead-hang',sex); ix=J.index
    # --- body with the new hands
    R=merge(sex); info={}
    for s in 'LR':
        e,N,pads,_,A,_=crimp(R,sex,'grip'+s,.0178 if f else .0195); R['bind'][e,:3]=N; info[s]=pads
    print(sex,'pads',info['L'].round(4).tolist(),'angles',A.round().tolist())
    # --- where hands and board go. Hand to world is a half turn about y
    G=np.diag([-1.,1,-1]); pad=info['L']; edge=pad[:,0].mean(); deep=-pad[:,1].min(); near=(pad[0,2]+pad[3,3])/2
    contact=deep-.012; bodyz=0.; Oz=bodyz-contact; Oy=2.16 if f else 2.30
    Hand={'L':np.array([-PX+near,Oy,Oz]),'R':np.array([PX-near,Oy,Oz])}
    Yb=Oy+edge-LIP; Zb=Oz+deep+FLOOR+.002+.0   # world z of a board point is Zb - z
    # --- pose
    def pose(k,body,lift=0,shrug=0,sway=.35):
        """body: 19 matrices for torso, head, legs and the old shoulders. lift raises the body, shrug sinks it between fixed shoulders."""
        base=body[0]+(body[k]-body[0])*sway; M=base.copy(); 
        for j in range(19):
            M[j,1,3]+=lift
        for s in 'LR':
            S0,E0,_,_=CG[s]; Op=CP[s][3]; Rp=CP[s][2]; g=1 if s=='R' else -1
            U,F0=M[ix('upper'+s)],M[ix('fore0'+s)]
            S,E,W=ap(U,S0),ap(U,E0),ap(F0,Op); S=S+np.array([-g*.25*shrug,shrug,0]); target=Hand[s]
            l1,l2=np.linalg.norm(E-(S-np.array([-g*.25*shrug,shrug,0]))),np.linalg.norm(W-E); v=target-S; d=np.linalg.norm(v); d2=min(d,(l1+l2)*.9995); a=un(v)
            if d>d2: miss.append(d-d2)
            o0=un(W-ap(U,S0)); pole=(E-ap(U,S0))-((E-ap(U,S0))@o0)*o0; pole=un(pole)+np.array([0,0,-.25]); pole=un(pole-(pole@a)*a)
            ca=(l1*l1+d2*d2-l2*l2)/(2*l1*d2); E2=S+a*l1*ca+pole*l1*np.sqrt(max(0,1-ca*ca)); W2=target
            fr=lambda x,n:np.stack([un(x),un(n),np.cross(un(x),un(n))],1)
            So=ap(U,S0); n0=np.cross(E-So,W-E); n1=np.cross(E2-S,W2-E2)
            RU=fr(E2-S,n1)@fr(E-So,n0).T@U[:,:3]; RF=fr(W2-E2,n1)@fr(W-E,n0).T@F0[:,:3]
            M[ix('upper'+s),:,:3]=RU; M[ix('upper'+s),:,3]=S-RU@S0
            q=Rn.from_matrix(RF.T@G@Rp.T).as_quat(); ax=un(Op-E0); tw=2*np.arctan2(q[:3]@ax,q[3]); tw=(tw+np.pi)%(2*np.pi)-np.pi
            for i,w in enumerate((0,.42,.84)):
                r=RF@Rn.from_rotvec(ax*tw*w).as_matrix(); M[ix(f'fore{i}{s}'),:,:3]=r; M[ix(f'fore{i}{s}'),:,3]=E2-r@E0
            M[ix('grip'+s),:,:3]=G; M[ix('grip'+s),:,3]=target
            if k==0: log.append((s,'elbow',np.degrees(np.arccos(un(S-E2)@un(W2-E2))).round(),'S',S.round(3).tolist(),'twist',np.degrees(tw).round(),'wrist',np.degrees(np.arccos(np.clip(un(W2-E2)@np.array([0,1,0]),-1,1))).round()))
        return M
    log=[];miss=[]
    S0=ap(P[0][ix('upperR')],CG['R'][0]); E_=ap(P[0][ix('upperR')],CG['R'][1]); W_=ap(P[0][ix('fore0R')],CP['R'][3]); L_=np.linalg.norm(E_-S0)+np.linalg.norm(W_-E_)
    def lift_for(st):  # body height so that the arm is `st` of its full length
        dx=Hand['R']-S0; return dx[1]-np.sqrt((L_*st)**2-dx[0]**2-dx[2]**2)
    K=range(len(P)); act=.010      # shoulders held a little down
    good_l=lift_for(.985)
    neck=poses('dead-hang',sex,'neck')[2]
    def arch(k):
        Q=P.copy()[k]; lum=np.array([0,.585*H,-.03]); 
        X=about(rx(15),lum)   # pelvis and legs turn back about the lower spine
        for n in('pelvis',): Q[ix(n)]=mul(P[k][ix(n)],X)
        for s in 'LR':
            hip=np.array([0,.52*H,0]); knee=np.array([0,.28*H,0])
            t=mul(X,about(rx(5),hip)); Q[ix('thigh'+s)]=mul(P[k][ix('thigh'+s)],t); t2=mul(t,about(rx(12),knee)); Q[ix('shin'+s)]=mul(P[k][ix('shin'+s)],t2); Q[ix('foot'+s)]=mul(P[k][ix('foot'+s)],t2)
        c=about(rx(-8),np.array([0,.62*H,-.02])); Q[ix('chest')]=mul(P[k][ix('chest')],c); 
        return Q
    arched=np.stack([arch(k) for k in [0]])
    paths={'good':[pose(k,P,good_l+act,-act) for k in [0]],'elbows':[pose(k,P,good_l+.13,0) for k in [0]],
           'shoulders':[pose(k,P,lift_for(.997)-.055,.055) for k in [0]],'back':[pose(k,arched,good_l+act,-act) for k in [0]],'neck':[pose(k,neck,good_l+act,-act) for k in [0]]}
    for l in log[::2]: print('  ',l)
    if miss: print('   out of reach',len(miss),max(miss))
    smooth_wrist(R,paths['good'][0],sex,-.070,.034)
    paths,depth,Yb,marks,J=move(sex,H,CG,CP,J,{k:v[0] for k,v in paths.items()},Hand,G,Yb,Zb)
    add_fingers(R,J); R['h']=dict(R['h'],joints=J); json.dump(marks,open(OUT+f'marks-{sex}.json','w'))
    rn=f'body-palm-hangboard-{sex}'; hdr=R['h']; b=b''; lay={}
    for k in('weld','uv','indices','spans','bones','bind'):
        x=R[k].astype(T_[k]).tobytes(); lay[k]=[len(b),len(x)]; b+=x+b'\0'*(-len(x)%4)
    open(OUT+f'rigs/{rn}.bin','wb').write(b); json.dump(dict(hdr,joints=J,layout=lay),open(OUT+f'rigs/{rn}.json','w')); sha=hashlib.sha256(b).hexdigest()
    # --- clip file
    hb,bb,oo=head('dead-hang',sex); sec=lambda k:bb[oo+hb['layout'][k][0]:][:hb['layout'][k][1]]
    S={'depth':depth.astype('<f4').tobytes(),'faces':sec('faces')}
    for k,v in paths.items(): S[k]=np.array(v).astype('<f4').tobytes()
    _,rest,_=skin(R,paths['good'][0],sex); lum=(abs(rest[:,1]/H-.585)<.012)&(rest[:,2]<np.median(rest[abs(rest[:,1]/H-.585)<.012,2]))&(abs(rest[:,0])<.05)
    S['backL'],S['backR']=[np.where(lum&(g*rest[:,0]>=0))[0].astype('<u2').tobytes() for g in(-1,1)]; print('  lumbar',lum.sum())
    for r in('elbows','shoulders'):
        for s,x in zip('LR',region(r,sex)): S[r+s]=x
    for r in ('neck',):
        S['neckL'],S['neckR']=sec('neckL'),sec('neckR')
    pay=b'';lay={}
    for k,x in S.items(): lay[k]=[len(pay),len(x)]; pay+=x+b'\0'*(-len(x)%4)
    top=Yb+.13; back=Zb+.030; steel,wood=13950174,0x8A9199
    parts=[[1,.60,.018,0xC3CACC, 0,Yb-.11,back+.009, 0,top,back+.009]]
    pz=back+.42
    for x in(-.27,.27):
        parts+= [[1,.05,.05,steel, x,0,pz, x,top,pz],[1,.06,.04,steel, x,.02,back-.42, x,.02,pz+.16],
                 [1,.045,.045,steel, x,top-.025,back+.018, x,top-.025,pz],[1,.045,.045,steel, x,Yb-.085,back+.018, x,Yb-.085,pz],
                 [1,.035,.035,steel, x,Yb-.10,back+.16, x,Yb-.42,pz]]
    parts+=[[1,.045,.045,steel,-.27,top-.025,pz,.27,top-.025,pz],[1,.045,.045,steel,-.27,.02,pz+.1,.27,.02,pz+.1]]
    feet=.2; cy=(top+.0)/2; view=un(np.array([.80,.10,-.60])); side=un(np.array([.93,.08,-.36]))
    g=lambda y,z,r,hh:dict(center=[0,round(y,3),z],from_=None,height=hh,width=hh*.72,radius=r)
    def cam(y,z,hh,ww,v,r=None):
        d={'center':[0.0,round(float(y),3),z],'from':[round(float(x),4) for x in v],'height':hh,'width':ww}; 
        if r:d['radius']=r
        return d
    sh=Yb+LIP-edge
    H2=dict(rig=rn,rigHash=sha,fps=hb['fps'],steps=[[0]],paths={k:k for k in paths},counts=hb['counts'],colors=hb['colors'],pieces=[['hangboard',0,round(float(Yb),5),round(float(Zb),5),0,1,0,0]],parts=[[round(float(v),4) if i!=3 else int(v) for i,v in enumerate(p)] for p in parts],
      bounds=[[-.62,0,-.45],[.62,round(float(top),3),round(float(pz+.16),3)]],shadows=[[0,-.02,.42,.10],[-.27,back+.42,.25,.10],[.27,back+.42,.25,.10]],
      camera=cam(cy,.10,round(float(top*1.12),3),1.6,view),
      guides=dict(elbows=cam(sh-.40,0,1.5,1.1,un(np.array([.45,.05,-.9])),.085),shoulders=cam(sh-.52,0,1.35,1.0,un(np.array([.35,.08,-.93])),.085),back=cam(sh-1.0,0,1.9,1.4,side,.12),neck=cam(sh-.60,0,1.3,1.0,side,.07)),layout=lay)
    H2['shadows']=[[round(float(x),3) for x in s] for s in H2['shadows']]
    j=json.dumps(H2,separators=(',',':')).encode(); st=(8+len(j)+15)//16*16
    open(OUT+f'clips/hangboard-hang-{sex}.bin','wb').write(b'TTF1'+struct.pack('<I',st)+j+b' '*(st-8-len(j))+pay)
    print('  board y',Yb.round(3),'z',Zb.round(3),'hand',Hand['R'].round(3),'lift',round(good_l,3))
from rig import T as T_
if __name__=='__main__':
    for s in('male','female'): build(s)
