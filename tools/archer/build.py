"""Builds the pull-ups that load one arm at a time: archer-pull-up, archer-chin-up, ring-archer-pull-up, typewriter-pull-up and square-pull-up.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/archer/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63). Needs numpy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data."""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, lib, mistakes, shapes
import sets.l_pulls as pulls
from body import V, unit
from gear import FRAME

HIGH = 2.30                     # height of the bar for a body of 1.82 m. It grows and shrinks with the body
SOFT = .993                     # a straight arm is this share of its full length: long, but the elbow is not locked


def hold(half, thumb, open_):
    """Where each hand is, and its thumb. On the straight arm (fl = 1) the hand rolls over the bar, because the arm gets nearly parallel to it."""
    def at(k, sw, p):
        s = -1 if k == 'L' else 1; S = p['S']; a = np.radians(open_) * p['fl' + k]
        return V(s * half * S, HIGH * S, 0), V(s * thumb * np.cos(a), 0, -thumb * np.sin(a))
    return at


def arc(flow, w, M, pose):
    """The middle of the shoulders, moved so that an arm with sw > 0 stays straight: its shoulder goes around its wrist in an arc."""
    b, p = flow.b, pose['p']; mid = (w['shoulderL'] + w['shoulderR']) / 2; goal = V(*p['pin']) * flow.S; fix = V(0, 0, 0)
    for _ in range(4):
        moves, total = V(0, 0, 0), 0.
        for k in 'LR':
            how = float(np.clip(10 * p['sw' + k] - 1.5, 0, 1))
            if how <= 0: continue
            at, turn = flow.g['hold'](k, 0, p)[0], pose['hands'][k][1]; wrist = at - turn(unit(at - w['shoulder' + k])) @ b.grip[k]
            d = goal + fix + w['shoulder' + k] - mid - wrist; moves = moves + how * (SOFT * b.arm * unit(d) - d); total += how
        fix = fix + moves / max(1., total)
    return mid - fix


def with_pose():
    """Lets `arc` see the parameters of the pose it works on."""
    old = pulls.Flow.pose if hasattr(pulls, 'Flow') else lib.Flow.pose
    def pose(self, i, hips): out = old(self, i, hips); out['p'] = self.P[i]; return out
    lib.Flow.pose = pose


def side(**m):
    """The top on the left of the body: the left hand (R in the tools) pulls, the right arm stays straight."""
    return dict({'swL': 1, 'flL': 1}, **m)


PULL = dict(half=.49, thumb=-1, open=28, start=dict(sw=.25, pin=(0, HIGH - .545, -.075), lean=-6, nod=0, el=(.5, -.6, -.6)),
            top=side(pin=(.27, HIGH - .07, -.215), side=5, lean=-13, nod=-10, elR=(.45, -1, -.2), elL=(.3, -.5, -1)))
PULL['female'] = dict(top={**PULL['top'], 'pin': (.27, HIGH - .035, -.21)})
CHIN = dict(half=.47, thumb=1, open=28, start=dict(sw=.25, pin=(0, HIGH - .545, -.075), lean=-6, nod=0, el=(.4, -1, -.2)),
            top=side(pin=(.27, HIGH - .075, -.22), side=5, lean=-13, nod=-10, elR=(.3, -1, .1), elL=(.1, -1, -.2)))
CHIN['female'] = dict(top={**CHIN['top'], 'pin': (.27, HIGH - .035, -.22)})

# --- on gymnastics rings: the ring of the straight arm swings out on its strap
INSIDE, THICK, BEAM = .09, .014, 3.05; MIDDLE = INSIDE + THICK
WOOD, STRAP, BUCKLE = 0xD9B07C, 0x2F3B46, 0xBAC1C2


def swing(half, out):
    """Where the hands are on the rings. fl: from hanging straight down (0) to `out` metres to the side (1). The strap keeps its length."""
    def at(k, sw, p):
        s = -1 if k == 'L' else 1; S = p['S']; x = float(p['fl' + k]) * out * S; long = BEAM - HIGH * S
        return V(s * (half * S + x), BEAM - np.sqrt(long ** 2 - x ** 2), 0), V(0, 0, -1)
    return at


def ring_mesh():
    """A wooden ring with its buckle. The origin is the middle of its lowest part, where the hand is."""
    def draw(m):
        shapes.torus(m, [0, MIDDLE, 0], [1, 0, 0], MIDDLE, THICK, WOOD, 56, 16); top = 2 * MIDDLE
        for t in (-1, 1): shapes.beam(m, [t * (THICK + .003), top - .008, 0], [t * (THICK + .003), top + .012, 0], .003, .030, STRAP); shapes.beam(m, [t * (THICK + .003), top + .012, 0], [t * .003, top + .085, 0], .003, .030, STRAP)
        shapes.rounded_box(m, [0, top + .11, 0], [.016, .045, .038], .004, BUCKLE)
    return shapes.make(draw)


def rings(half):
    def gear(g):
        z = g.grip('L', 0)[2]
        for s, k in pulls.SIDES_:
            pivot = V(s * half * g.S, BEAM, z)
            def place(i, k=k, pivot=pivot):
                p = np.array(g.grip(k, i)); u = unit(pivot - p); return np.stack([V(u[1], -u[0], 0), u, V(0, 0, 1)], 1), p
            g.carry('ring-on-strap', place); g.move(1, .005, .030, STRAP, lambda i, f=place: (lambda R, p: p + R @ V(0, 2 * MIDDLE + .08, 0))(*f(i)), lambda i, q=pivot: q)
            g.box([s * .92, .025, z], [.08, .05, 1.0]); g.beam([s * .92, 0, z], [s * .92, BEAM + .035, z], .07)
        g.beam([-.92, BEAM, z], [.92, BEAM, z], .07)
    return gear


# --- the mistakes
M = mistakes.M
def helps(K, w):
    for k in K[1:]:
        for s in 'LR':
            if float(k['sw' + s]) > .5: k['sw' + s] = 0.; k['fl' + s] = 0.; k['pin'] = V(.42 * k['pin'][0], *k['pin'][1:])
def high(k): return float(k['pin'][1]) > HIGH - .2          # a key pose at the top
def sink(K, w):
    for k in K:
        if high(k): k['pin'] = V(k['pin'][0], k['pin'][1] - .17, k['pin'][2] + .01)
def short(K, w):
    for k in K: k['pin'] = V(.42 * k['pin'][0], *k['pin'][1:]); k['flL'] = k['flR'] = 0.
KICK = M('kick', 'Legs kick to help', 'hips', 'side', mistakes.add(1, 0, hf=48, kb=30, lean=-7)); HALF = lambda what: mistakes.half(f'Chin stays below the {what}', 'elbows', .5)
BENT = M('bent', 'Straight arm bends and helps', 'elbows', 'home', helps); SINK = M('sink', 'Chin drops below the bar', 'elbows', 'home', sink); SHORT = M('short', 'Stopping before the hand', 'elbows', 'home', short)

ARCHER = dict(wrong=[BENT, HALF('bar'), KICK])
RING = dict(half=.38, hold=swing(.38, .17), gear=rings(.38), wrong=[BENT, HALF('rings'), KICK], start=dict(sw=.25, pin=(0, HIGH - .53, -.05), lean=-5, nod=0, el=(.3, -1, .1)),
            top=side(pin=(.22, HIGH - .06, -.215), side=5, lean=-13, nod=-10, elR=(.35, -1, -.2), elL=(.2, -1, -.6)))
RING['female'] = dict(top={**RING['top'], 'pin': (.22, HIGH - .035, -.205)})

# Typewriter: up in the middle, along the bar to the left and to the right with the chin over it, back to the middle and down.
def typewriter(up, back, far):
    top = dict(pin=(0, HIGH - up, -back), lean=-14, nod=-12, el=(1, -.7, -.1)); left = dict(pin=(far, HIGH - up, -back), side=4, lean=-13, nod=-10, elR=(.45, -1, -.2), elL=(.3, -.5, -1), flL=1)
    return [PULL['start'], top, left, lib.mirror(left)]
TYPE = dict(half=.49, thumb=-1, open=28, keys=typewriter(.06, .21, .245), female=dict(keys=typewriter(.03, .20, .20)), seconds=10., wrong=[SINK, SHORT, KICK],
            times=[(0, 0), (.02, 0), (.14, 1), (.17, 1), (.30, 2), (.41, 2), (.62, 3), (.73, 3), (.85, 1), (.87, 1), (.98, 0), (1, 0)])

# Square: to the left, up next to the left hand, across, down next to the right hand. Then the same way back.
def square(up, back, low):
    start = dict(pin=(0, HIGH - low, -.09), lean=-6, nod=0, el=(.6, -.7, -.4)); down = dict(pin=(.14, HIGH - low + .085, -.105), side=3, lean=-7, el=(.6, -.7, -.4), flL=.6); left = dict(pin=(.26, HIGH - up, -back), side=4, lean=-13, nod=-10, elR=(.6, -1, -.2), elL=(.5, -.5, -1), flL=.8)
    return [start, down, left, lib.mirror(left), lib.mirror(down)]
SQUARE = dict(half=.39, thumb=-1, open=28, keys=square(.06, .215, .545), female=dict(keys=square(.03, .205, .515)), seconds=12.6, wrong=[SINK, SHORT, KICK],
              times=[(0, 0), (.01, 0), (.07, 1), (.19, 2), (.21, 2), (.33, 3), (.35, 3), (.45, 4), (.50, 0), (.51, 0), (.57, 4), (.69, 3), (.71, 3), (.83, 2), (.85, 2), (.95, 1), (1, 0)])

MOVES = (('Archer Pull-Up', 'la bi.9 fa.8 ub.7 ob.5 rd.4', {**PULL, **ARCHER}), ('Archer Chin-Up', 'la bi fa.7 ub.6 ob.5 ch.3', {**CHIN, **ARCHER}), ('Ring Archer Pull-Up', 'la bi.9 fa.8 ub.7 ob.5 rd.4', RING),
         ('Typewriter Pull-Up', 'la ub.9 bi.8 tp.6 fa.6 ob.4', TYPE), ('Square Pull-Up', 'la ub.8 bi.8 tp.6 fa.6 rd.5', SQUARE))
HOW = {}


def add(name, muscles, how, sex='male'):
    how = {**how, **how.get(sex, {})}; keys = how.get('keys') or [how['start'], how['top'], lib.mirror(how['top'])]
    lib.ex(name, muscles, keys, how.get('seconds', 6.4), how.get('times', lib.ALT), pulls.LEGSP, arm='on', hold=how.get('hold') or hold(how['half'], how['thumb'], how['open']), root='pin', at=arc,
           leg='fk', rig='grip', gear=how.get('gear', pulls.rack), camera=(.55, .10, 1)); lib.ALL[-1]['set'] = 'archer'; HOW[lib.ALL[-1]['id']] = how


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve()
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; ring = ring_mesh(); v, _, t, _, _ = ring.merged(); surface = build.surface; build.surface = lambda name: build.spread(v, t.reshape(-1, 3), .03) if name == 'ring-on-strap' else surface(name); ring.save(out / 'equipment', 'ring-on-strap'); with_pose(); of = mistakes.of; mistakes.of = lambda e: HOW[e['id']]['wrong'] if e['set'] == 'archer' else of(e)
    for name, muscles, how in MOVES:
        for sex in ('male', 'female'): add(name, muscles, how, sex); print(build.build((len(lib.ALL) - 1, sex)))


if __name__ == '__main__': main()
