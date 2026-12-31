"""Builds twelve core exercises with the feet in the slings: four side planks, pendulum pike, oblique crunch, single-leg side crunch, knee tuck with body saw
and with superman, L-sit to reverse plank, reverse mountain climber and back bridge.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/sling-core/build.py

Uses the movement tools and the slings of talktofit-3d-exercises (commit bb23e63). Needs numpy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data.

A movement is a few poses and the times when they are reached. In between, 36 poses are worked out one by one so that the feet hang from slings that
keep their length: the lean or the roll of the body follows from that."""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, flow, lib, mistakes
from body import V, X, unit
from flow import AIM, ONE, SIDED, slerp, spread
import sets.p_straps as P

N, FOOT, AY = 36, .24, 2.50         # poses in one movement, height of the ankles, height of the anchor
M = mistakes.M


class Body:
    def __init__(self, sex, rig, base, modes, feet, one=False, foot=FOOT):
        self.one, self.foot = one, foot
        self.b = build.body(rig, sex)[0]; self.S = self.b.h / 1.82; self.modes, self.feet = modes, feet; self.base = {**{n + s: v for n, v in SIDED.items() for s in 'LR'}, **ONE, **spread(base)}; self.anchor = None
    def full(self, key): return {**self.base, **spread(key)}
    def look(self, key):
        """The points of the body, in the metres of the script. Arms that reach for the floor hang down here, so that they do not move the shoulders."""
        modes = self.modes
        if modes.get('arm') == 'flat': modes = dict(modes, arm='fk'); key = dict(key, **{n + s: v for s in 'LR' for n, v in (('u', V(.03, -1, 0)), ('el', V(.3, 0, -1)), ('eb', 4))})
        f = flow.Flow(self.b, dict(base={}, keys=[key], times=[0], flow=True, modes=modes), 1); M_, w, _ = f.run(); self.M = M_[0]; return {k: v / self.S for k, v in w[0].items() if isinstance(v, np.ndarray) and v.shape == (3,)}
    def slack(self, w, k):
        """How much too far this foot is from the anchor."""
        return np.linalg.norm(w['ankle' + k] - self.anchor) - self.long[k]
    def feet_off(self, key, w):
        """The same for both feet together. A leg that is bent much more than the other one carries nothing."""
        low = min(float(key['hf' + k]) for k in self.feet); a = [1 / (1 + ((float(key['hf' + k]) - low) / 25) ** 4) if self.one else 1. for k in self.feet]
        return sum(x * (self.slack(w, k) if self.anchor is not None else w['ankle' + k][1] - self.foot) for x, k in zip(a, self.feet)) / sum(a)
    def solve(self, key, free, more=None):
        """Changes the angles in `free` (each one a list of names) until the slings have their length, and `more` is 0."""
        x = np.zeros(len(free)); put = lambda x: {**key, **{n: float(key[n]) + d for names, d in zip(free, x) for n in names}}
        def off(x): q = put(x); w = self.look(q); return np.array([self.feet_off(q, w)] + (list(more(w)) if more else []))
        for _ in range(14):
            r = off(x)
            if np.abs(r).max() < 4e-4: break
            J = np.stack([(off(x + d) - r) for d in np.eye(len(x))], 1); x = x - np.clip(np.linalg.lstsq(J, r, rcond=None)[0], -7, 7)
        else: print('       not found', r.round(3), x.round(1))
        return put(x)
    def movement(self, poses, times, free=(('lean',),), ends={}, first=None):
        """poses: key poses. times: [(share of the time, pose)]. ends: {pose: (free, more)} for poses with one more condition, solved first."""
        Q = [self.full(p) for p in poses]; Q[0] = self.solve(Q[0], first or free); w = self.look(Q[0]); a = np.mean([w['ankle' + k] for k in self.feet], 0); self.anchor = V(a[0], AY, a[2]); self.long = {k: np.linalg.norm(w['ankle' + k] - self.anchor) for k in self.feet}
        for i, (f, more, *aim) in ends.items():
            Q[i] = self.solve(Q[i], f, more)
            for name, point, to in aim * 6:          # turns the arm `name` until this point of it is at `to`
                off = lambda u: self.look({**Q[i], name: unit(u)}); u = Q[i][name]; w = off(u); e = w[point] - to(w); J = np.stack([(lambda v: v[point] - to(v) - e)(off(u + d)) / .02 for d in np.eye(3) * .02], 1); Q[i][name] = unit(u - np.clip(np.linalg.lstsq(J, e, rcond=.05)[0], -.5, .5))
        out, last = [], np.zeros(len(free))
        for t in np.arange(N) / N:
            j = max(q for q, (s, _) in enumerate(times) if s <= t + 1e-9); (t0, a), (t1, b) = times[j], times[j + 1]; s = (t - t0) / (t1 - t0); s = s * s * (3 - 2 * s); k = {}
            for n in Q[a]: k[n] = slerp(Q[a][n], Q[b][n], s) if n[:-1] in AIM else np.asarray(Q[a][n], float) * (1 - s) + np.asarray(Q[b][n], float) * s
            out.append(self.solve({**k, **{n: float(k[n]) + d for names, d in zip(free, last) for n in names}}, free)); last = np.array([float(out[-1][names[0]]) - float(k[names[0]]) for names in free])
        return out


def slings(feet, wide=.95, mat=None):
    def g_(g):
        a = np.mean([g.at('ankle' + k) for k in feet], 0); A = P.frame(g, a[2], AY + .04 / g.S, wide) + V(a[0], 0, 0)
        if abs(a[0]) > .1: g.box([a[0], A[1] + .02, a[2]], [.06, .05, .06], P.DARK)
        for k in feet:
            p = lambda i, k=k: g.sole(k, i, -.035, -.03); x = lambda i, k=k: g.M[i][g.J.index('foot' + k)][:, :3] @ X; c = lambda i, p=p: p(i) + unit(A - p(i)) * .16; g.move(1, .024, .006, P.YEL, lambda i: A, c); b = lambda s, p=p, x=x, k=k: (lambda i: g.sole(k, i, .006, -.03) + x(i) * s * .055)
            for s in (-1, 1): g.move(1, .024, .006, P.STRAP, c, b(s))
            g.move(1, .03, .008, P.STRAP, b(-1), b(1))
        if mat: g.mat(*mat)
    return g_


# --- the mistakes
half = lambda text, region, f=.45, view='home': mistakes.half(text, region, f, view); add = mistakes.add
def bent(K, w):
    for k in K: k['pin'] = V(*k['pin']) - V(0, .075, 0); k['elL'] = k['elR'] = V(1, .1, -.5)
def knees(K, w):
    for k in K[1:]:
        for s in 'LR': k['kb' + s] = float(k['kb' + s]) + 42 * min(1, abs(float(k['hf' + s]) - float(K[0]['hf' + s])) / 60)
BENT = M('bent', 'Elbows bend', 'elbows', 'home', bent); SAG = M('sag', 'Hips sag', 'hips', 'side', add(1, 1, lean=-9, hf=-16)); KNEES = M('knees', 'Knees bend', 'knees', 'home', knees)
DROP = M('sag', 'Hips drop', 'hips', 'front', add(1, 1, side=17, pside=-9)); NECK = M('neck', 'Head drops forward', 'neck', 'home', add(1, 1, nod=30)); ROLL = M('roll', 'Chest rolls forward', 'torso', 'home', add(1, 1, twist=26)); LOW = M('sag', 'Hips drop', 'hips', 'side', add(1, 1, lean=10, hf=18))

# --- the movements
HOLD = [(0, 0), (.05, 0), (.34, 1), (.64, 1), (.95, 0), (1, 0)]; TURN = [(0, 0), (.05, 0), (.42, 1), (.52, 1), (.95, 0), (1, 0)]
SIDES = [(0, 0), (.03, 0), (.20, 1), (.36, 1), (.50, 0), (.53, 0), (.70, 2), (.86, 2), (1, 0)]; SWING = [(0, 0), (.03, 0), (.20, 1), (.28, 1), (.48, 0), (.53, 0), (.70, 2), (.78, 2), (.98, 0), (1, 0)]
def flip(k):
    k = lib.mirror(k); return k


def side_planks(sex):
    base = dict(pside=84, uL=(0, -1, 0), elL=(0, 0, -1), ebL=90, twL=180, ha=0, kb=3, ap=20, pin=(-.73, .070 if sex == 'male' else .050, 0), uR=(0, 1, .02), elR=(1, 0, -.2), ebR=5, twR=90); modes = dict(root='pin', at='elbowL', leg='fk'); free = (('pside',),)
    B = lambda feet='LR': Body(sex, 'palm', base, modes, feet); under = dict(uR=(.30, -.92, .05), elR=(0, .40, 1), ebR=94, twR=90); front = dict(uR=(.05, .10, 1), elR=(.15, 1, .2), ebR=98, twR=90)
    below = (free, None, ('uR', 'elbowR', lambda w: w['shoulderR'] + .29 * unit(V(.15, -1, -.30))), ('elR', 'wristR', lambda w: w['elbowR'] + .26 * unit(V(.12, .06, -1))))
    turned = [(0, 0), (.05, 0), (.24, 1), (.42, 2), (.55, 2), (.76, 1), (.95, 0), (1, 0)]
    out = [('Sling Side Plank with Rotation', 'ob co.8 ab.5 fd.3', B().movement([{}, dict(front, twist=22), dict(under, twist=52, nod=6)], turned, free, {2: below}), 4.6, base, modes, 'LR', [DROP, half('Arm reaches only half of the way', 'shoulders'), NECK])]
    b = B(); touch = lambda w: [np.linalg.norm(w['shoulderR'] - w['kneeL']) - .335]
    tuck = dict(hfL=122, kbL=118, apL=14, bend=30, elR=(.3, -.6, .8), ebR=115, twR=90, nod=10, twist=32)
    out.append(('Sling Side Plank with Knee Tuck', 'ob co.9 hf.6 ab.5', b.movement([dict(uR=(-1, .12, .42), elR=(.3, .8, 1)), tuck], HOLD, free, {1: ((('pside',), ('bend',), ('twist',), ('hfL',)), touch, ('uR', 'elbowR', lambda w: w['kneeL'] + V(-.02, .085, 0)))}), 5.0, base, modes, 'LR', [DROP, half('Elbow and knee do not meet', 'knees'), ROLL]))
    out.append(('Sling Side Plank with Rotating Crunch', 'ob co.9 hf.6 ab.5', B().movement([{}, dict(front, twist=16, pturn=10, hf=50, kb=55), dict(under, twist=30, pturn=26, side=-10, hf=106, kb=108, ap=14, bend=16, nod=10)], [(0, 0), (.04, 0), (.20, 1), (.34, 2), (.64, 2), (.80, 1), (.96, 0), (1, 0)], free, {2: below}), 5.4, base, modes, 'LR', [DROP, half('Only half of the way', 'hips'), NECK]))
    out.append(('Sling Side Plank with Leg Raise', 'ab ob.9 co.7 g.4', B('L').movement([{}, dict(haR=36)], TURN, free), 3.6, base, modes, 'L', [DROP, half('Leg lifts only a little', 'hips'), ROLL])); return out


def straight_arms(sex, rig='palm-flat'):
    """How high the shoulders are over straight arms, when they are at z."""
    b = build.body(rig, sex)[0]; S = b.h / 1.82; return lambda z: .057 * (1 if sex == 'male' else 1.02) + np.sqrt((.994 * b.arm / S) ** 2 - .018 ** 2 - (z + .090) ** 2)
def planks(sex):
    y = straight_arms(sex); at = lambda z: (0, y(z), z); base = dict(h=(.20, 0, 0), el=(.3, 0, -1), nod=-10, ha=2, kb=4, ap=30, hf=0, lean=80, pin=at(-.055)); modes = dict(root='pin', at='shoulders', leg='fk', arm='flat'); free = (('lean',),); W = ' fd.5'
    B = lambda feet='LR': Body(sex, 'palm-flat', base, modes, feet); out = []
    pike = dict(lean=128, hf=88, kb=5, pturn=60, twist=-54, pin=(0, y(.02) - .02, .02), nod=-16, bend=6); out.append(('Sling Pendulum Pike', 'co ob.9 hf.7' + W, B().movement([{}, pike, flip(pike)], SIDES, free), 9.0, base, modes, 'LR', [BENT, half('Only half of the way', 'hips'), KNEES]))
    cr = dict(lean=100, hf=112, kb=128, pturn=48, twist=-46, pin=(0, y(-.04) - .012, -.04), bend=12, nod=-6); out.append(('Sling Oblique Crunch', 'ob co.9 hf.7' + W, B().movement([{}, cr, flip(cr)], SWING, free), 5.6, base, modes, 'LR', [SAG, half('Knees stay far from the elbows', 'knees'), BENT]))
    low = (0, y(-.055) - .06, -.055); roll = dict(pturn=74, twist=-56, hfL=10, kbL=6, haL=-9, apL=30, nod=-8, pin=low); kick = dict(pturn=94, twist=-70, hfL=80, kbL=3, apL=24, haL=-8, nod=-6, pin=low); out.append(('Sling Single-Leg Side Crunch', 'ob co.9 hf.6' + W, Body(sex, 'palm-flat', base, modes, 'R', foot=.34).movement([dict(hfL=2, haL=4), roll, kick], [(0, 0), (.04, 0), (.20, 1), (.36, 2), (.64, 2), (.80, 1), (.96, 0), (1, 0)], free), 5.0, base, modes, 'R', [SAG, half('Leg stays low', 'hips'), BENT]))
    tuck = dict(lean=96, hf=112, kb=134, bend=8, pin=at(-.03)); two = [(0, 0), (.02, 0), (.14, 1), (.34, 1), (.48, 0), (.52, 0), (.66, 2), (.86, 2), (.98, 0), (1, 0)]
    away = dict(pin=at(-.33), nod=-4); out.append(('Sling Knee Tuck + Superman', 'co hf.6 fd.5 la.5', B().movement([{}, tuck, away], two, free), 9.0, base, modes, 'LR', [SAG, half('Only half of the way', 'hips'), BENT]))
    # the forearms go to the floor where the hands are, and the body goes back and forth over the elbows
    low = lambda z: dict(pin=(0, .336 - .30 * (z + .33) ** 2 * 3, z), el=(.15, -1, -.6), nod=-6); saw = [(0, 0), (.02, 0), (.12, 1), (.28, 1), (.39, 0), (.42, 0), (.51, 2), (.55, 2), (.65, 3), (.80, 3), (.88, 2), (.90, 2), (.99, 0), (1, 0)]
    out.append(('Sling Knee Tuck + Body Saw', 'co hf.6 fd.5 la.5', B().movement([{}, tuck, low(-.31), low(-.50)], saw, free), 12.0, base, modes, 'LR', [SAG, half('Only half of the way', 'hips'), M('pike', 'Hips are too high', 'hips', 'side', add(1, 1, lean=10, hf=18))]))
    return out


def face_up(sex):
    y = straight_arms(sex); at = lambda z: (0, y(z), z); base = dict(h=(.21, 0, 0), el=(.25, 0, -1), nod=4, ha=2, kb=3, ap=16, hf=0, lean=-76, pin=at(-.055)); modes = dict(root='pin', at='shoulders', leg='fk', arm='flat'); B = lambda one=False: Body(sex, 'palm-flat', base, modes, 'LR', one); out = []
    sit = dict(lean=24, hf=112, sh=(0, -.034, 0), pin=at(-.03), bend=8, nod=2); under = dict(lean=-28, hf=74, sh=(0, -.034, 0), pin=at(-.055), bend=10); up = dict(lean=-77, hf=0, pin=at(-.09))
    out.append(('Sling L-Sit to Reverse Plank', 'co g.7 hf.6 tr.5 fd.5', B().movement([up, under, sit], [(0, 2), (.04, 2), (.20, 1), (.36, 0), (.64, 0), (.80, 1), (.96, 2), (1, 2)], (('hfL', 'hfR'),), first=(('lean',),)), 6.5, base, modes, 'LR', [BENT, half('Hips stay low', 'hips'), M('neck', 'Head falls back', 'neck', 'side', add(1, .3, nod=-32))]))
    knee = dict(hfL=84, kbL=138, apL=10); out.append(('Sling Reverse Mountain Climber', 'co g.8 hf.7 h.5 fd.4', B(True).movement([up, {**up, **knee}, flip({**up, **knee})], SWING), 6.0, base, modes, 'LR', [LOW, half('Knee comes only half of the way', 'knees'), BENT]))
    return out
def bridge(sex):
    base = dict(pin=(0, .042, -1.03), u=(.34, -.015, 1), el=(1, 0, -.1), eb=10, tw=175, ha=2, kb=4, ap=-6, nod=4, lean=-91, hf=98); modes = dict(root='pin', at='back', axes=(0, 1, 1), leg='fk', lf='w'); B = Body(sex, 'palm', base, modes, 'LR'); free = (('hfL', 'hfR'),)
    keys = B.movement([{}, dict(lean=-108, hf=90, nod=20)], HOLD, free); return [('Sling Back Bridge', 'g h.8 lb.7 co.4', keys, 5.0, base, modes, 'LR', [half('Hips stay low', 'hips', .45, 'side'), M('knees', 'Knees bend', 'knees', 'side', add(1, 1, kb=34, hf=22)), M('neck', 'Head lifts off the floor', 'neck', 'side', add(1, 1, nod=24))])]
WRONG = {}


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve(); only = os.environ.get('ONLY', '')
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; of = mistakes.of; mistakes.of = lambda e: WRONG[e['id']] if e['set'] == 'sling-core' else of(e)
    for sex in ('male', 'female'):
        for group, camera, wide, mat in ((side_planks, (.30, .24, 1), 1.55, None), (planks, (1, .30, .62), .95, None), (face_up, (1, .24, -.45), .95, None), (bridge, (1, .22, -.45), .95, (-1.5, -.2))):
            if only and only != group.__name__: continue
            for name, muscles, keys, seconds, base, modes, feet, wrong in group(sex):
                lib.ex(name, muscles, keys, seconds, [i / N for i in range(N)], {}, rig='palm-flat' if modes.get('arm') == 'flat' else 'palm', flow=True, camera=camera, gear=slings(feet, wide, mat), **modes); lib.ALL[-1]['set'] = 'sling-core'; WRONG[lib.ALL[-1]['id']] = wrong; print(build.build((len(lib.ALL) - 1, sex)), flush=True)


if __name__ == '__main__': main()
