import json,struct,numpy as np
from paths import SOURCE as D
def head(i,sex='male'):
    b=open(f'{D}clips/{i}-{sex}.bin','rb').read(); s=struct.unpack('<I',b[4:8])[0]; return json.loads(b[8:s]),b,s
def elbows(i,sex='male'):
    h,b,s=head(i,sex); J=json.load(open(f"{D}rigs/{h['rig']}.json"))['joints']
    f=lambda k:np.frombuffer(b,'<f4',h['layout'][k][1]//4,s+h['layout'][k][0])
    P=f('good').reshape(-1,len(J),3,4)[:,:,:,3]; d=f('depth')*(len(P)-1)
    a=np.floor(d).astype(int).clip(0,len(P)-2); t=(d-a)[:,None,None]; X=P[a]*(1-t)+P[a+1]*t
    o=[]
    for S in 'LR':
        u,e,g=[X[:,J.index(n+S)] for n in('upper','fore0','grip')]
        v,w=u-e,g-e; o.append(np.degrees(np.arccos((v*w).sum(1)/np.linalg.norm(v,axis=1)/np.linalg.norm(w,axis=1))))
    return X,np.mean(o,0),X[:,J.index('head'),1]
if __name__=='__main__':
    for i in('pull-ups','chin-ups','wide-grip-pull-up','neutral-grip-pull-up'):
      for s in('male','female'):
        X,a,y=elbows(i,s); t=int(y.argmax()); print(i,s,len(a),'top',t,'plateau',np.where(y>y.max()-.005)[0][[0,-1]],'ang',a.round()[t],'min/max',a.min().round(),a.max().round(),
          {k:int(np.abs(a[t:]-k).argmin()+t) for k in(60,90,120)})
