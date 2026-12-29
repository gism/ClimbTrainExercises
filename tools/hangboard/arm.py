import numpy as np
from clip import head,D
from scipy.spatial.transform import Rotation as Rn
def consts(sex,open_):
    f=sex=='female'; H=1.71 if f else 1.82
    def J(s):
        at=lambda x,y,z:np.array([s*x,y,z])*H
        S=at(.081,.795,-.039) if f else at(.106,.782,-.029); E=at(.132,.646,-.035) if f else at(.162,.641,-.032)
        al=np.array([s*(.38 if open_ else .43 if f else .35),-1,.12 if open_ else .1]); al/=np.linalg.norm(al)
        sd=np.cross(al,[0,0,-1 if open_ else 1]); sd/=np.linalg.norm(sd); R=np.stack([sd,al,np.cross(sd,al)],1)
        O=(at(.184,.541,0) if f else at(.212,.52,-.004))+R@np.array([0,.09,0 if open_ else .015])
        return S,E,R,O
    return H,{'L':J(-1),'R':J(1)}
def poses(i,sex,path='good'):
    import json
    h,b,o=head(i,sex); J=json.load(open(f"{D}rigs/{h['rig']}.json"))['joints']
    P=np.frombuffer(b,'<f4',h['layout'][path][1]//4,o+h['layout'][path][0]).reshape(-1,len(J),3,4).astype(float); return h,J,P
