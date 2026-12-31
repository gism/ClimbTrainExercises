"""Builds fourteen core exercises on the floor and with an ab wheel: side V-up, flutter kicks, lying windshield wiper, plank pull-through, three-point and two-point plank,
high plank with opposite arm and leg raise, long-lever plank, swimming superman, hollow rock, slow mountain climber, ab wheel plank, knee tuck, kneeling and standing rollout.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/floor-core/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63). Needs numpy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data.

Most movements are a few key poses. Where hands, feet or the wheel have to stay on the floor, 36 poses in between are worked out one by one."""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, flow, lib, mistakes
from body import V, X, Y, Z, unit
from flow import AIM, ONE, SIDED, slerp, spread
from gear import RUBBER, STEEL, DARK

N = 36
R = .095            # radius of the ab wheel
M = mistakes.M; add = mistakes.add; half = lambda text, region, f=.45, view='home': mistakes.half(text, region, f, view); mirror = lib.mirror
MAT = lambda z0=-1.5, z1=.45, wide=.62: lambda g: g.mat(z0, z1, wide)


class Body:
    """Looks up where the joints are in a pose, in the metres of the script, and finds the angles that put them where they belong."""
    def __init__(self, sex, rig, base, modes): self.b = build.body(rig, sex)[0]; self.S = self.b.h / 1.82; self.modes = modes; self.base = {**{n + s: v for n, v in SIDED.items() for s in 'LR'}, **ONE, **spread(base)}
    def full(self, key): return {**self.base, **spread(key)}
    def look(self, key):
        modes = self.modes
        if modes.get('arm') in ('flat', 'mix', 'ik'): modes = dict(modes, arm='fk'); u = V(.03, -1, 0) if self.modes['arm'] != 'ik' else V(.0, -.5, 1); key = dict(key, **{n + s: v for s in 'LR' for n, v in (('u', u), ('el', V(1, 0, 0) if self.modes['arm'] == 'ik' else V(.3, 0, -1)), ('eb', 4))})
        f = flow.Flow(self.b, dict(base={}, keys=[key], times=[0], flow=True, modes=modes), 1); M_, w, _ = f.run(); self.M = M_[0]; return {k: v / self.S for k, v in w[0].items() if isinstance(v, np.ndarray) and v.shape == (3,)}
    def foot(self, k, y, z=None):
        """A point of the foot in the last pose: y above the sole, at the toes or z in front of the ankle."""
        b = self.b; a = b.p['ankle' + k]; return self.M[b.rig.joints.index('foot' + k)] @ np.array([a[0], y, b.toe if z is None else a[2] + z, 1]) / self.S
    def solve(self, key, free, off):
        x = np.zeros(len(free)); put = lambda x: {**key, **{n: float(key[n]) + d for names, d in zip(free, x) for n in names}}; f = lambda x: np.array(off(self.look(put(x))))
        for _ in range(14):
            r = f(x)
            if np.abs(r).max() < 4e-4: break
            J = np.stack([f(x + d) - r for d in np.eye(len(x))], 1); x = x - np.clip(np.linalg.lstsq(J, r, rcond=None)[0], -7, 7)
        else: print('       not found', r.round(3), x.round(1))
        return put(x)
    def movement(self, poses, times, free=None, off=None, then=None):
        """poses: key poses. times: [(share of the time, pose)]. free, off: angles that change until off(joints) is 0. then(key): the last changes."""
        Q = [self.full(p) for p in poses]; out = []
        for t in np.arange(N) / N:
            j = max(q for q, (s, _) in enumerate(times) if s <= t + 1e-9); (t0, a), (t1, b) = times[j], times[j + 1]; s = (t - t0) / (t1 - t0); s = s * s * (3 - 2 * s); k = {}
            for n in Q[a]: k[n] = slerp(Q[a][n], Q[b][n], s) if n[:-1] in AIM else np.asarray(Q[a][n], float) * (1 - s) + np.asarray(Q[b][n], float) * s
            if free: k = self.solve(k, free, off)
            out.append(then(k) if then else k)
        return out


# --- the mistakes
def bent(K, w):
    for k in K: k['pin'] = V(*k['pin']) - V(0, .075, 0); k['elL'] = k['elR'] = V(1, .1, -.5)
def turn(k, a): k.update(pturn=float(k['pturn']) + a, twist=float(k['twist']) - a)          # the pelvis turns, the chest stays
BENT = M('bent', 'Elbows bend', 'elbows', 'home', bent); SAG = M('sag', 'Hips sag', 'hips', 'side', add(1, 1, lean=-8, hf=-14)); PIKE = M('pike', 'Hips are too high', 'hips', 'side', add(1, 1, lean=10, hf=18)); ROLL = M('roll', 'Hips turn', 'hips', 'front', lambda K, w: [turn(k, 20 * np.sign(float(k['hfR']) - float(k['hfL'])) * min(1, abs(float(k['hfR']) - float(k['hfL'])) / 9)) for k in K])
NECK = M('neck', 'Head hangs down', 'neck', 'home', add(1, 1, nod=30)); LOOKUP = M('neck', 'Head tips back', 'neck', 'home', add(1, 1, nod=-30)); KNEES = M('knees', 'Knees bend', 'knees', 'home', add(1, 1, kb=38, hf=16)); arch = lambda **d: M('arch', 'Lower back arches', 'back', 'side', add(1, 1, **d))

HOLD = [(0, 0), (.05, 0), (.34, 1), (.62, 1), (.95, 0), (1, 0)]; TURN = [(0, 0), (.04, 0), (.46, 1), (.54, 1), (.96, 0), (1, 0)]; TWO = [(0, 0), (.03, 0), (.18, 1), (.32, 1), (.47, 0), (.53, 0), (.68, 2), (.82, 2), (.97, 0), (1, 0)]
LEGF = dict(leg='fk', lf='w'); FLOOR = dict(root='rest', af='c', on=('pelvis', 'chest'), camera=(1, .24, .5))


def on_back(sex):
    out = []; side = dict(u=(.16, -1, -.06), el=(1, 0, -.2), eb=8, tw=176); lie = dict(lean=-90, nod=4, kb=4, ha=1, ap=26)
    a = dict(hfL=118, hfR=99); b = dict(hfL=99, hfR=118); out.append(('Flutter Kicks', 'co hf.9', [a, b], 1.6, [0, .5], {**lie, **side}, {**FLOOR, **LEGF}, MAT(-1.2, 1.1), [arch(bend=-16, lean=5), M('high', 'Legs kick too high', 'hips', 'side', lambda K, w: [k.__setitem__('hf' + s, 99 + (float(k['hf' + s]) - 99) * 3.2) for k in K for s in 'LR']), KNEES]))
    wide = dict(u=(1, -.02, -.12), el=(0, -1, -.3), eb=5, tw=180); up = dict(lean=-90, hf=90, kb=5, ap=10, ha=0); one = dict(up, pturn=52, twist=-52, lean=-92, haL=0, haR=0, look=6)
    out.append(('Lying Windshield Wiper', 'ob co.9 hf.6', [up, one, mirror(one)], 6.4, TWO, {'nod': 4, 'pin': (0, .042, -.60), **wide}, dict(root='pin', at='back', axes=(0, 1, 1), af='c', leg='fk', lf='p', camera=(.55, .45, 1)), MAT(-1.2, .6, 1.5), [M('lift', 'Shoulder lifts off the floor', 'shoulders', 'front', lambda K, w: [k.__setitem__('twist', float(k['twist']) * .45) for k in K]), half('Only half of the way', 'hips', .45, 'front'), KNEES]))
    hollow = dict(lean=-90, hf=22, bend=22, kb=3, ha=1, ap=30, nod=8, u=(.10, 1, .22), el=(1, 0, .2), eb=7, tw=90)
    out.append(('Hollow Rock', 'co hf.6', [dict(lean=-81, hip=(0, 0, .05)), dict(lean=-103, hip=(0, 0, -.05))], 2.0, [0, .5], hollow, {**FLOOR, 'leg': 'fk', 'lf': 'p', 'camera': (1, .2, .35)}, MAT(-1.2, 1.1), [arch(bend=-24, hf=4), M('knees', 'Knees bend', 'knees', 'side', add(1, 1, kb=55, hf=26)), M('low', 'Shoulders stay on the floor', 'shoulders', 'side', add(1, 1, bend=-20, nod=-6))]))
    return out


def on_side(sex):
    base = dict(pside=90, uL=(.05, -.8, .75), elL=(1, -.5, 0), ebL=88, twL=120, hdR=(.120, .142, .0), elR=(1, -.25, .50), kb=4, ap=22, ha=1); modes = dict(root='rest', on=('pelvis', 'chest', 'upper', 'thigh'), af='c', leg='fk', camera=(.28, .3, 1))
    return [('Side V-Up', 'ob co.7 ab.5', [dict(side=-9, haL=-3, haR=4), dict(side=-32, pside=95, haL=-24, haR=26, hf=4)], 3.2, (.06, .44, .54, .94), base, modes, lambda g: g.box([0, .006, .02], [2.0, .012, .75], 0x4F7FB5, .005), [half('Only a small lift', 'hips', .4), M('roll', 'Body rolls back', 'torso', 'home', add(1, 1, pturn=-24)), KNEES])]


def face_down(sex):
    out = []; sup = dict(lean=90, hf=0, kb=4, ha=4, ap=48, u=(.12, 1, -.06), el=(1, 0, -.2), eb=7, tw=90, nod=-2); lift = dict(uR=(.12, 1, -.30), hfL=-15, bend=-7, twist=-3, nod=-5)
    out.append(('Swimming Superman', 'lb g.8 ub.5 h.4 rd.4', [{}, lift, mirror(spread(lift))], 5.0, TWO, sup, dict(root='rest', on=('pelvis', 'chest', 'thigh'), leg='fk', af='c', camera=(1, .28, .45)), MAT(-1.2, 1.2), [LOOKUP, M('knees', 'Knees bend', 'knees', 'side', add(1, 1, kb=45)), M('high', 'Lower back is pulled too far', 'back', 'side', lambda K, w: [k.update(bend=float(k['bend']) * 3.4) for k in K])]))
    return out


# --- planks
def straight_arms(sex):
    b = build.body('palm-flat', sex)[0]; S = b.h / 1.82; return lambda z: .057 * (1 if sex == 'male' else 1.02) + np.sqrt((.994 * b.arm / S) ** 2 - .018 ** 2 - (z + .090) ** 2)
def high_planks(sex):
    y = straight_arms(sex); at = lambda z: (0, y(z), z); base = dict(h=(.20, 0, 0), el=(.3, 0, -1), nod=-10, ha=3, kb=3, ap=-16, hf=0, lean=76, pin=at(-.055)); modes = dict(root='pin', at='shoulders', leg='fk', arm='flat', camera=(1, .28, .62)); out = []; free = (('lean',),)
    B = Body(sex, 'palm-flat', base, modes); toes = lambda k: (lambda w: [B.foot(k, .004)[1] - .003]); mat = MAT(-1.75, .4)
    p = B.solve(B.full({}), free, toes('L')); lean = float(p['lean'])
    mid = dict(lean=lean, hfL=42, kbL=82, apL=44); climb = dict(hfL=124, kbL=136, apL=42, bend=8); out.append(('Slow Mountain Climber', 'co hf.7 fd.5', B.movement([dict(lean=lean), mid, dict(climb, lean=lean), mirror(spread(mid)), mirror(spread(dict(climb, lean=lean)))], [(0, 0), (.02, 0), (.10, 1), (.20, 2), (.30, 2), (.40, 1), (.48, 0), (.52, 0), (.60, 3), (.70, 4), (.80, 4), (.90, 3), (.98, 0), (1, 0)]), 7.0, None, base, modes, mat, [M('pike', 'Hips go up', 'hips', 'side', lambda K, w: [k.update(lean=float(k['lean']) + 9, hfL=float(k['hfL']) + 17, hfR=float(k['hfR']) + 17) for k in K]), half('Knee comes only half of the way', 'knees'), BENT]))
    q = dict(base, ha=9); B = Body(sex, 'palm-flat', q, modes); lean = float(B.solve(B.full({}), free, toes('L'))['lean']); s = y(-.055)
    reach = dict(lean=lean, hR=(.17, s + .03, .60), elR=(1, 0, 0), hfL=-13, apL=30, kbL=3); out.append(('High Plank with Opposite Arm and Leg Raise', 'co g.7 ob.6 fd.6 lb.4', B.movement([dict(lean=lean), reach, mirror(spread(reach))], TWO), 7.0, None, q, modes, mat, [ROLL, SAG, NECK]))
    # one hand pulls a dumbbell to the other side, then the other hand pulls it back
    q = dict(base, ha=13, fl=1, hw=(.20, 0, 0)); modes = dict(modes, arm='mix', palm=True, camera=(.8, .42, 1)); B = Body(sex, 'palm-flat', q, modes); lean = float(B.solve(B.full({}), free, toes('L'))['lean']); far, back, top_ = .18, -.225, .055; r = lambda x, h, z, **k: dict(lean=lean, hwR=(x, h, z), **k)
    TW = -26; LOW = V(0, y(-.055) - .07, -.055); P = [r(.20, 0, 0), r(.10, .10, -.10), r(-far, top_ + .04, back, twist=TW, pin=LOW), r(-far, top_, back, twist=TW, pin=LOW), r(far + .02, top_, back, pin=at(-.055)), r(far, .10, -.10)]; P = P + [mirror(spread(k)) for k in P]
    T = [(0, 0), (.02, 0), (.08, 1), (.15, 2), (.18, 3), (.38, 4), (.43, 5), (.48, 0), (.52, 0), (.58, 7), (.65, 8), (.68, 9), (.88, 10), (.93, 11), (.98, 0), (1, 0)]
    def bell(g):
        mat(g)
        def x(i):
            t = i / (g.n - 1); w = lambda a, b: float(np.clip((t - a) / (b - a), 0, 1)); e = lambda s: s * s * (3 - 2 * s); return (-far + (2 * far + .02) * e(w(.18, .38)) - (2 * far + .02) * e(w(.68, .88))) * g.S
        z = back * g.S; h = .052
        g.rod(lambda i: V(x(i) - .07, h, z), lambda i: V(x(i) + .07, h, z), .014)
        for s in (-1, 1): g.move(0, .10, .10, RUBBER, lambda i, s=s: V(x(i) + s * .058, h, z), lambda i, s=s: V(x(i) + s * .112, h, z))
    out.append(('Plank Pull-Through', 'co ob.8 la.5 fd.5', B.movement(P, T, free, toes('L')), 6.4, None, q, modes, bell, [M('roll', 'Hips turn', 'hips', 'front', lambda K, w: [turn(k, -18 * (min(1, abs(float(k['hwR'][0]) - .20) / .4) - min(1, abs(float(k['hwL'][0]) - .20) / .4))) for k in K]), SAG, PIKE])); return out


def forearm_planks(sex):
    base = dict(kb=3, ha=3, nod=-8, tw=180, u=(.02, -1, 0), el=(0, 0, -1), eb=90, lean=82, ap=-16, pin=(0, 0, 0))
    y = .060 if sex == 'male' else .056; modes = dict(root='pin', at='elbows', leg='fk', camera=(1, .26, .55)); B = Body(sex, 'palm', dict(base, pin=(0, y, 0)), modes); toes = lambda w: [B.foot('L', .004)[1] - .003]; mat = MAT(-1.65, .5); out = []
    def slope(**k): return float(B.solve(B.full(k), (('lean',),), toes)['lean'])
    th = np.radians(33); far = dict(u=(.02, -np.cos(th), np.sin(th)), el=(0, -np.sin(th), -np.cos(th)), eb=57); long_ = slope(**far); out.append(('Long-Lever Plank', 'co fd.5 la.4 g.4', [dict(far, lean=long_), dict(far, lean=long_ + .4, bend=1)], 4.0, lib.HOLD, dict(base, pin=(0, y, 0)), modes, mat, [M('sag', 'Lower back sags', 'back', 'side', add(1, 1, lean=-8, hf=-12, bend=-6)), PIKE, NECK]))
    flat = slope(); leg = dict(hfL=-13, apL=30, lean=flat); arm = dict(leg, uR=(.10, .06, 1), elR=(1, 0, 0), ebR=6, twR=90); w = B.look(B.full(dict(lean=flat)))
    down = dict(lean=flat); front = dict(leg, uR=(.10, -.75, .8), elR=(.8, -.2, -1), ebR=70, twR=130)
    T = [(0, 0), (.02, 0), (.09, 1), (.19, 1), (.24, 2), (.29, 3), (.40, 3), (.48, 0), (.52, 0), (.59, 4), (.69, 4), (.74, 5), (.79, 6), (.90, 6), (.98, 0), (1, 0)]; P = [down, leg, front, arm]; P = P + [mirror(spread(k)) for k in P[1:]]
    out.append(('Three-Point and Two-Point Plank', 'co ob.7 g.6 fd.6', B.movement(P, T), 9.0, None, dict(base, pin=(0, y, 0)), dict(modes, at='shoulders'), mat, [ROLL, M('sag', 'Hips sag', 'hips', 'side', add(1, 1, lean=-7, hf=-12)), NECK]))
    sh = (w['shoulderL'] + w['shoulderR']) / 2
    for k in out[-1][2]: k['pin'] = V(0, *sh[1:])
    return out


# --- with the wheel
def wheel(g, c, turn=True):
    """An ab wheel: two tyres, a hub, the handles, and spokes that turn as it rolls. c(i): its middle."""
    r = R * g.S; g.rod(lambda i: c(i) - X * .17, lambda i: c(i) + X * .17, .013, STEEL); z0 = g.keep('wheel', lambda: float(g.over(c)[0][2]))
    for s in (-1, 1):
        g.move(0, .062, .062, RUBBER, lambda i, s=s: c(i) + X * s * .05, lambda i, s=s: c(i) + X * s * .05 + X * s * .008)
        g.move(0, 2 * r, 2 * r, DARK, lambda i, s=s: c(i) + X * s * .012, lambda i, s=s: c(i) + X * s * .040)
        for q in (0, np.pi / 3, 2 * np.pi / 3):
            d = lambda i, q=q: (lambda a: V(0, np.cos(a), np.sin(a)))((c(i)[2] - z0) / r + q); g.move(1, .016, .010, 0x9AA3AD, lambda i, s=s, d=d: c(i) + X * s * .044 - d(i) * r * .72, lambda i, s=s, d=d: c(i) + X * s * .044 + d(i) * r * .72)
def rolling(sex):
    b = build.body('grip', sex)[0]; S = b.h / 1.82; reach = (b.arm + np.linalg.norm(b.grip['R'])) / S * .992; out = []; hands = lambda g: (lambda i: g.mid(i) * V(0, 1, 1))
    def arms(B):
        def f(k):
            w = B.look(k); s = (w['shoulderL'] + w['shoulderR']) / 2; dx = w['shoulderR'][0] - .115; k['hL'] = k['hR'] = V(.115, R, s[2] + np.sqrt(max(1e-4, reach ** 2 - dx ** 2 - (s[1] - R) ** 2))); return k
        return f
    kneel = lambda a, **k: dict(lean=a, kb=91 - a, **k); base = dict(pin=(0, .056, 0), hf=0, ha=3, ap=74, nod=-6, th=(-1, 0, 0), el=(1, .35, -.2), bend=5); modes = dict(root='pin', at='knees', leg='fk', arm='ik', hand='w', camera=(1, .26, .5)); B = Body(sex, 'grip', base, modes)
    gear = lambda g: (g.mat(-.6, .35), wheel(g, hands(g))); low = arch(bend=-20, lean=6); pike = M('pike', 'Hips fold', 'hips', 'side', lambda K, w: [k.update(lean=float(k['lean']) + 14, hfL=float(k['hfL']) + 30, hfR=float(k['hfR']) + 30) for k in K])
    out.append(('Ab Wheel Plank', 'co la.5 g.4 fd.4', B.movement([kneel(63), kneel(64, bend=6)], [(0, 0), (.5, 1), (1, 0)], then=arms(B)), 4.0, None, base, modes, gear, [low, pike, NECK]))
    out.append(('Kneeling Ab Wheel Rollout', 'co la.7 tr.4 fd.4', B.movement([kneel(47), kneel(79, bend=2)], TURN, then=arms(B)), 4.4, None, base, modes, gear, [low, pike, half('Only half of the way', 'hips', .45, 'side')]))
    # standing: the legs stay straight and turn over the toes
    base = dict(fw=.075, fo=3, nod=-4, th=(-1, 0, 0), el=(1, .35, -.2), kn=(.05, 0, 1), bend=6); modes = dict(root='fix', arm='ik', hand='w', camera=(1, .24, .45)); B = Body(sex, 'grip', base, modes); leg = (b.thigh + b.shin) / S * .996
    def stand(k):
        for _ in range(3): w = B.look(k); a = (w['ankleL'] + w['ankleR']) / 2; h = (w['hipL'] + w['hipR']) / 2; p = np.radians(float(k['tilt_'])); k['hip'] = V(0, *(V(*k['hip']) + a + leg * V(0, np.cos(p), np.sin(p)) - h)[1:])
        return arms(B)(k)
    B.base['tilt_'] = 0.; K = B.movement([dict(tilt_=-5, lean=122, bend=14, hip=(0, .9, 0)), dict(tilt_=32, lean=104, bend=9, fp=14, hip=(0, .8, .4)), dict(tilt_=85, lean=85, bend=3, fp=64, hip=(0, .3, .8))], [(0, 0), (.04, 0), (.22, 1), (.46, 2), (.54, 2), (.78, 1), (.96, 0), (1, 0)], then=stand)
    for k in K: k.pop('tilt_')
    out.append(('Standing Ab Wheel Rollout', 'co la.8 tr.5 fd.5 hf.4', K, 5.4, None, base, modes, lambda g: wheel(g, hands(g)), [arch(bend=-13, lean=8), M('pike', 'Hips stay high', 'hips', 'side', lambda K, w: [k.update(hip=V(*k['hip']) + V(0, .16, -.05) * w[j], lean=float(k['lean']) + 14 * w[j]) for j, k in enumerate(K)]), half('Only half of the way', 'hips', .45, 'side')]))
    # the top of the feet on the handles
    y = straight_arms(sex); at = lambda z: (0, y(z), z); base = dict(h=(.20, 0, 0), el=(.3, 0, -1), nod=-10, ha=3, kb=4, ap=44, hf=0, lean=80, pin=at(-.055)); modes = dict(root='pin', at='shoulders', leg='fk', arm='flat', camera=(1, .28, .5)); B = Body(sex, 'palm-flat', base, modes)
    on = lambda w: [(B.foot('L', .072, .055)[1] + B.foot('R', .072, .055)[1]) / 2 - R - .013 / B.S]
    def under(g):
        J = g.J; p = lambda i, k: g.M[i][J.index('foot' + k)] @ np.array([g.b.p['ankle' + k][0], .072, g.b.p['ankle' + k][2] + .055, 1]); c = lambda i: V(0, R * g.S, (p(i, 'L') + p(i, 'R'))[2] / 2); wheel(g, c)
    out.append(('Ab Wheel Knee Tuck', 'co hf.7 fd.5 q.3', B.movement([{}, dict(lean=98, hf=112, kb=126, bend=16, pin=at(-.03), ap=34)], TURN, (('lean',),), on), 4.4, None, base, modes, under, [M('sag', 'Hips sag', 'hips', 'side', add(1, 1, lean=-6, hf=-12)), half('Only half of the way', 'hips'), M('back', 'Shoulders drift back', 'shoulders', 'side', lambda K, w: [k.update(pin=V(*k['pin']) + V(0, -.05, -.15) * w[j]) for j, k in enumerate(K)])])); return out
WRONG = {}


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve(); only = os.environ.get('ONLY', '')
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; of = mistakes.of; mistakes.of = lambda e: WRONG[e['id']] if e['set'] == 'floor-core' else of(e)
    for sex in ('male', 'female'):
        for group in (on_back, on_side, face_down, high_planks, forearm_planks, rolling):
            if only and only != group.__name__: continue
            for name, muscles, keys, seconds, times, base, modes, gear, wrong in group(sex):
                sampled = times is None; loop = sampled or isinstance(times[0], (int, float)) and len(times) != 4; modes = dict(modes); camera = modes.pop('camera')
                lib.ex(name, muscles, keys, seconds, [i / N for i in range(N)] if sampled else times, {} if sampled else base, rig={'flat': 'palm-flat', 'mix': 'palm-flat', 'ik': 'grip'}.get(modes.get('arm'), 'palm'), flow=loop, camera=camera, gear=gear, **modes); lib.ALL[-1]['set'] = 'floor-core'; WRONG[lib.ALL[-1]['id']] = wrong; print(build.build((len(lib.ALL) - 1, sex)), flush=True)


if __name__ == '__main__': main()
