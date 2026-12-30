"""Builds the one-arm pull-ups: overhand, underhand and neutral, with a band for the free hand, and with a dumbbell in the free hand.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/one-arm/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63). Needs numpy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data."""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, lib, mistakes
import sets.l_pulls as pulls
from body import V
from gear import BAND

HIGH = 2.30                     # height of the bar for a body of 1.82 m. It grows and shrinks with the body
# The left hand pulls: R in the tools, at positive x. It is at x = 0, so that the body hangs under it.
BESIDE = -.32                   # where the band hangs, to the side of the pulling hand


def hold(thumb):
    """The pulling hand on the bar, and the free hand on the band. swL: how far the band is stretched, in metres below the bar."""
    def at(k, sw, p):
        S = p['S']
        if k == 'R': return V(0, HIGH * S, 0), V(*thumb)
        return V(BESIDE * S, (HIGH - float(p['swL'])) * S, .015 * S), V(1, 0, 0)
    return at


def bar(g):
    y, z = g.grip('R', 0)[1:]; g.tube([-.78, y, z], [.78, y, z], .0155)
    for s in (-1, 1): g.beam([s * .78, 0, z], [s * .78, y + .06, z], .07); g.box([s * .78, .025, z], [.08, .05, 1.0])


def bar_along(g):
    """A bar from front to back, for the neutral grip."""
    x, y, z = g.grip('R', 0); g.tube([x, y, z - .62], [x, y, z + .62], .0155)
    for t in (-1, 1): g.beam([x, 0, z + t * .62], [x, y + .04, z + t * .62], .055); g.box([x, .02, z + t * .62], [.62, .04, .08])


def band(g):
    """A loop band over the bar. The free hand holds its lower end like a handle."""
    bar(g); y, z = g.grip('R', 0)[1:]; x = BESIDE * g.S; f = lambda i: g.grip('L', i); side = lambda i: g.across('L', i)
    for t in (-1, 1):
        g.beam([x + t * .016, y + .019, z - .017], [x + t * .016, y + .019, z + .017], .028, .006, BAND)
        for u in (-1, 1): g.stretch(V(x + t * .016, y + .019, z + u * .019), lambda i, t=t: f(i) + side(i) * t * .056, .024)
    g.rod(lambda i: f(i) - side(i) * .060, lambda i: f(i) + side(i) * .060, .013, BAND)


# pin: the left shoulder, (to the side of the hand, up from the floor, in front of the bar)
def keys(low, up, out0=.03, out1=.05, back0=-.05, back1=-.21, **m):
    return [dict(pin=(out0, HIGH - low, back0), pside=9, side=6, turn=-6, lean=-4, nod=0, **m.get('a', {})), dict(pin=(out1, HIGH - up, back1), pside=7, side=5, turn=-9, lean=-13, nod=-11, **m.get('b', {}))]
FREE = dict(uL=(.17, -1, .10), elL=(.3, 0, -1), ebL=24, twL=80)            # the free arm, close to the body
LOAD = dict(uL=(.25, -1, .04), elL=(.3, 0, -1), ebL=7, twL=88)             # and with the weight
PULL = dict(thumb=(-1, 0, 0), base=dict(FREE, elR=(.5, -1, -.1)), keys=keys(.598, .035), female=dict(keys=keys(.583, .015)))
CHIN = dict(thumb=(1, 0, 0), base=dict(FREE, elR=(.2, -1, .35)), keys=keys(.598, .035, back1=-.23), female=dict(keys=keys(.583, .015, back1=-.22)))
NEUTRAL = dict(thumb=(0, 0, -1), base=dict(FREE, elR=(.6, -1, .3)), keys=keys(.598, .075, out0=.0, out1=-.075, back1=-.19), female=dict(keys=keys(.583, .055, out0=.0, out1=-.07, back1=-.18)), gear=bar_along, camera=(1, .10, .5))
grab = lambda low, up, h0, h1: keys(low, up, a=dict(swL=h0), b=dict(swL=h1))
ASSIST = dict(thumb=(-1, 0, 0), base=dict(elR=(.5, -1, -.1), elL=(.8, -1, -.1)), keys=grab(.598, .035, .45, .31), female=dict(keys=grab(.583, .015, .46, .31)), gear=band, modes=dict(armL='on'))
heavy = lambda low, up: keys(low, up, out0=.10, out1=.12, back1=-.20)
WEIGHT = dict(PULL, keys=heavy(.590, .035), female=dict(keys=heavy(.575, .015)), base=dict(LOAD, elR=(.5, -1, -.1)), modes=dict(prop='dumbbell', held='L'))

M = mistakes.M
WRONG = [mistakes.half('Chin stays below the bar', 'elbows', .5), M('twist', 'Body turns around the arm', 'torso', 'home', mistakes.add(1, .3, turn=-42)), M('kick', 'Legs kick to help', 'hips', 'side', mistakes.add(1, 0, hf=48, kb=30, lean=-7))]
MOVES = (('One-Arm Pull-Up', 'la bi.9 fa.8 ub.7 ob.6 rd.4', PULL), ('One-Arm Chin-Up', 'bi la fa.7 ub.6 ob.6 ch.4', CHIN), ('One-Arm Neutral Pull-Up', 'la bi.9 fa.8 ub.7 ob.6', NEUTRAL),
         ('Assisted One-Arm Pull-Up', 'la bi.9 fa.8 ub.7 ob.5 rd.4', ASSIST), ('Weighted One-Arm Pull-Up', 'la bi fa.9 ub.8 ob.7 rd.4', WEIGHT))


def add(name, muscles, how, sex='male'):
    how = {**how, **how.get(sex, {})}
    lib.ex(name, muscles, how['keys'], 3.8, (.05, .46, .52, .93), {**pulls.LEGSP, **how['base']}, hold=hold(how['thumb']), root='pin', at='shoulderR', leg='fk', rig='grip',
           gear=how.get('gear', bar), camera=how.get('camera', (.55, .10, 1)), **{'armR': 'on', 'armL': 'fk', **how.get('modes', {})}); lib.ALL[-1]['set'] = 'one-arm'


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve()
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; of = mistakes.of; mistakes.of = lambda e: WRONG if e['set'] == 'one-arm' else of(e)
    for name, muscles, how in MOVES:
        for sex in ('male', 'female'): add(name, muscles, how, sex); print(build.build((len(lib.ALL) - 1, sex)))


if __name__ == '__main__': main()
