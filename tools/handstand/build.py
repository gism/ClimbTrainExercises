"""Builds the vertical push-ups: elevated-pike-push-up, wall-handstand-push-up-lowering-only, wall-handstand-push-up and wall-handstand-push-up-on-parallettes.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/handstand/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63). Needs numpy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data.

A pose says where the shoulders are over the hands. The slope of the body follows from the toes, which slide on the wall or stay on the box.
How low the shoulders go follows from the head, which stops just over the floor."""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, flow, lib, mistakes
from body import V, unit

# Metres for a body of 1.82 m, everything grows and shrinks with the body. The fingers point to +z, the wall or the box is at -z, where the belly looks.
WALL = -.30                     # from the middle of the hands
BAR, HALF = .165, .235          # height of the bars, and half of the distance between the hands
BOX, TOES = .72, -.93            # height of the box, and where the toes are on it
M, WOOD, PAINT = mistakes.M, 0xC9A97C, 0xD5DADD


def solve(f, a, b):
    """Where f is 0"""
    fa = f(a); assert fa * f(b) < 0, (fa, f(b))
    for _ in range(22): m = (a + b) / 2; a, b = (m, b) if f(m) * fa > 0 else (a, m)
    return (a + b) / 2


class Poser:
    """Solves key poses on one body."""
    def __init__(self, sex, rig, base, modes): self.b = build.body(rig, sex)[0]; self.base, self.modes, self.S = base, modes, self.b.h / 1.82
    def look(self, key):
        f = flow.Flow(self.b, dict(base=self.base, keys=[key], times=[0], flow=True, modes=self.modes), 1); M_, w, _ = f.run(); w = w[0]
        return dict(tips=f.point('tips', w, M_[0], w['pose']) / self.S, toe=flow.skin_part(self.b, ('foot',), 1).pose(M_[0])[:, 2].min() / self.S, head=flow.skin_part(self.b, ('head',), 2).pose(M_[0])[:, 1].min() / self.S, arm=max(np.linalg.norm(w['shoulder' + k] - w['pose']['hands'][k][0]) for k in 'LR') / self.S)
    def body(self, key, y):
        """The straight body with the shoulders at this height and the toes at the wall."""
        at = lambda t: dict(key, lean=t, pin=(0, y, key['pin'][2])); return at(solve(lambda t: self.look(at(t))['toe'] - WALL, 145, 200))
    def pike(self, key, y):
        """The shoulders at this height, the toes on the box: the slope of the back and the bend of the hips."""
        def bent(t):
            at = lambda f: dict(key, lean=t, hf=t - f, ap=66 - f - key['kb'], pin=(0, y, key['pin'][2])); return at(solve(lambda f: self.look(at(f))['tips'][1] - BOX, 20 - key['kb'] / 2, 178 - key['kb'] / 2))          # f: the slope of the thighs, 90 is level. The foot stands on its toes
        far = lambda t: self.look(bent(t))['tips'][2] - TOES; t = 200
        while far(t) > 0: t -= 10          # there are two such bodies, this is the one with the hips up
        return bent(solve(far, t, t + 10))
    def top(self, key, reach, how='body'): f = getattr(self, how); return f(key, solve(lambda y: self.look(f(key, y))['arm'] - reach, .35 + self.low, .75 + self.low))
    def bottom(self, key, gap, how='body'): f = getattr(self, how); return f(key, solve(lambda y: self.look(f(key, y))['head'] - gap, .32, .60))


# --- the things around
def wall(g): S = g.S; g.box([0, 1.20 * S, WALL * S - .04], [1.5, 2.40 * S, .08], PAINT, .006)
def bars(g):
    wall(g)
    for k in 'LR':
        x, y, z = g.grip(k, 0); g.tube([x, y, z - .19], [x, y, z + .19], .0175, WOOD)
        for t in (-.15, .15): g.beam([x, .02, z + t], [x, y - .012, z + t], .030, .040, WOOD); g.box([x, .014, z + t], [.24, .028, .045], WOOD, .005)
def box(g):
    S = g.S; g.box([0, BOX * S / 2, (TOES - .16) * S], [.75, BOX * S, .50 * S], WOOD, .015)


# --- the mistakes
def flare(K, w):
    for k in K[1:]: k['elL'] = k['elR'] = V(1, 0, -.12)
def banana(worse):
    def f(K, w):
        for k, q in zip(K, worse): k['lean'], k['bend'], k['hfL'], k['hfR'] = q['lean'], q['bend'], q['hf'], q['hf']
    return M('arch', 'Body arches', 'back', 'side', f)
def looks(K, w):
    for k in K: k['nod'] = float(k['nod']) - 34
def sink(worse):
    def f(K, w):
        for k, q in zip(K, worse):
            k['lean'] = q['lean']
            for s in 'LR': k['hf' + s], k['kb' + s], k['ap' + s] = q['hf'], q['kb'], q['ap']
    return M('hips', 'Hips sink, the back is not over the hands', 'hips', 'side', f)
FLARE = M('flare', 'Elbows point to the sides', 'elbows', 'front', flare); LOOK = M('neck', 'Head looks at the floor', 'neck', 'side', looks)
SHORT = mistakes.half('Only half of the way down', 'elbows', .45, 'side')

IN = (.22, .05, -1)              # the elbows look to the wall
UPDOWN = (.05, .47, .52, .90); DOWN = [(0, 0), (.06, 0), (.72, 1), (.79, 1), (.96, 0), (1, 0)]
def hold(k, sw, p): return V((-1 if k == 'L' else 1) * HALF, BAR, 0) * p['S'], V(0, 0, 1)


def moves(sex):
    up = dict(sh=(-.006, .034, 0)); down = dict(sh=(0, .012, 0)); straight = dict(h=(HALF, 0, 0), el=IN, hf=0, kb=3, ha=1.5, ap=38, nod=2, hy=-4); toes = dict(root='pin', at='shoulders', leg='fk'); cam = (1, .06, .55)
    P = Poser(sex, 'palm-flat', straight, dict(toes, arm='flat')); P.low = 0; arm = .508 if sex == 'male' else .497
    top = P.top(dict(pin=(0, 0, .0), **up), arm); low = P.bottom(dict(pin=(0, 0, .135), **down), .030); floor = P.bottom(dict(pin=(0, 0, .135), **down), .002)
    B = Poser(sex, 'grip', straight, dict(toes, arm='on', hold=hold)); B.low = BAR; btop = B.top(dict(pin=(0, 0, .0), **up), .994 * (B.b.arm + np.linalg.norm(B.b.grip['R'])) / B.S); blow = B.bottom(dict(pin=(0, 0, .12), **down), .030)
    pike = dict(straight, kb=2, nod=0); on = dict(root='pin', at='shoulders', leg='fk', arm='flat'); E = Poser(sex, 'palm-flat', pike, on); E.low = 0; key = lambda z, kb=2, **m: dict(pin=(0, 0, z), kb=kb, **m)
    ptop, plow = E.top(key(.02, **up), arm, 'pike'), E.bottom(key(.150, **down), .030, 'pike'); worse = [E.pike(key(q['pin'][2], 40), q['pin'][1]) for q in (ptop, plow)]
    ptop, plow = (dict(q, pin=(0, BOX, TOES)) for q in (ptop, plow)); on = dict(on, at='tips')
    arched = lambda P, *keys: banana([P.body(dict(k, bend=-18, hf=4), k['pin'][1]) for k in keys])
    MU = 'fd tr.8 sd.6 tp.5 co.4'
    return (('Elevated Pike Push-Up', MU, [ptop, plow], 4.0, UPDOWN, pike, on, box, (1, .12, .45), [FLARE, sink(worse), SHORT]),
            ('Wall Handstand Push-Up Lowering Only', 'fd tr.8 sd.6 tp.6 co.5', [top, floor], 7.6, DOWN, straight, dict(toes, arm='flat'), wall, cam, [FLARE, arched(P, top, floor), LOOK]),
            ('Wall Handstand Push-Up', 'fd tr.8 sd.6 tp.6 co.5', [top, low], 4.2, UPDOWN, straight, dict(toes, arm='flat'), wall, cam, [FLARE, arched(P, top, low), LOOK]),
            ('Wall Handstand Push-Up on Parallettes', 'fd tr.9 sd.6 tp.6 co.5', [btop, blow], 4.6, UPDOWN, straight, dict(toes, arm='on', hold=hold, rig='grip'), bars, cam, [FLARE, arched(B, btop, blow), LOOK]))
WRONG = {}


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve()
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; of = mistakes.of; mistakes.of = lambda e: WRONG[e['id']] if e['set'] == 'handstand' else of(e)
    for sex in ('male', 'female'):
        for name, muscles, keys, seconds, times, base, modes, gear, camera, wrong in moves(sex):
            lib.ex(name, muscles, keys, seconds, times, base, gear=gear, camera=camera, **modes); lib.ALL[-1]['set'] = 'handstand'; WRONG[lib.ALL[-1]['id']] = wrong; print(build.build((len(lib.ALL) - 1, sex)), [(round(float(k['lean'])), round(float(k['pin'][1]), 2)) for k in keys], flush=True)


if __name__ == '__main__': main()
