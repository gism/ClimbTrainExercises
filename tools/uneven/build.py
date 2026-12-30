"""Builds the clips uneven-grip-pull-up, uneven-grip-chin-up and uneven-grip-neutral-pull-up: two bars, one hand on each, 30 cm apart in height.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/uneven/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63). Needs numpy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data."""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, lib
import sets.l_pulls as pulls
from body import V

GAP = .30                       # metres between the bars, the same for both bodies
AHEAD = .19                     # how far the lower bar is in front of the upper one, like an overhang: the upper arm passes behind it
HIGH = 2.36                     # height of the upper bar for a body of 1.82 m. It grows and shrinks with the body
# The right hand (L in the tools, at negative x) holds the upper bar.


def hold(half, thumb):
    """Where each hand is: its place in the room and the direction of its thumb."""
    def at(k, sw, p):
        s = -1 if k == 'L' else 1; S = p['S']
        return V(s * half * S, HIGH * S - (GAP if k == 'R' else 0), AHEAD * S if k == 'R' else 0), V(s * thumb, 0, 0)
    return at


def bars(g):
    """Two bars from post to post. The lower one is on arms that hold it further forward."""
    (_, y1, z1), (_, y2, z2) = g.grip('L', 0), g.grip('R', 0)
    for y, z in ((y1, z1), (y2, z2)): g.tube([-.78, y, z], [.78, y, z], .0155)
    for s in (-1, 1):
        g.beam([s * .78, 0, z1], [s * .78, y1 + .06, z1], .07); g.box([s * .78, .025, (z1 + z2) / 2], [.08, .05, 1.0 + abs(z2 - z1)]); g.beam([s * .78, y2, z1], [s * .78, y2, z2 + .03], .055)


def beside(half):
    """Where the hands are when the bars run from front to back, one next to each shoulder: the palms look at each other."""
    def at(k, sw, p):
        s = -1 if k == 'L' else 1; S = p['S']
        return V(s * half * S, HIGH * S - (GAP if k == 'R' else 0), 0), V(0, 0, -1)
    return at


def rails(g):
    """Two bars from front to back, each on its own two posts."""
    for k in 'LR':
        x, y, z = g.grip(k, 0); g.tube([x, y, z - .62], [x, y, z + .62], .0155)
        for t in (-1, 1): g.beam([x, 0, z + t * .62], [x, y + .04, z + t * .62], .055); g.box([x, .02, z + t * .62], [.42, .04, .08])


# pin: the middle of the shoulders, (to the side, up from the floor, forward). It moves towards the upper hand.
def keys(hang, back0, side0, back1, top=.045):
    return [dict(pin=(-.05, HIGH - hang, -back0), side=-9, lean=-5, nod=0), dict(pin=(-side0, HIGH - top, -back1), side=-6, lean=-14, nod=-12)]


PULL = dict(half=.25, thumb=-1, el=(1, -.7, -.1), keys=keys(.632, .055, .09, .215), female=dict(keys=keys(.618, .045, .09, .205, .022)))
CHIN = dict(half=.19, thumb=1, el=(.25, -1, .5), keys=keys(.632, .055, .07, .245), female=dict(el=(.4, -1, 0), keys=keys(.618, .045, .07, .215, .025)))
# With the bars next to the shoulders, the body goes straight up between them. The elbows (el, for each side and for the start
# and the top) were searched for, so that both bars stay clear of the body over their whole length.
NEUTRAL = dict(half=0.27, hold=beside, gear=rails,
    keys=[dict(pin=(0.019, HIGH - 0.625, -0.031), side=-7.35, lean=-1.586, elL=(1.49, -0.23, 2.14), elR=(-0.5, -1.47, -2.4)),
          dict(pin=(-0.096, HIGH - 0.106, -0.18), side=0, lean=-11.867, nod=-10, elL=(0.45, -0.36, 0.62), elR=(-1.16, -1.02, -1.54))],
    female=dict(half=0.27, keys=[dict(pin=(-0.005, HIGH - 0.612, -0.04), side=-7.9, lean=-3.719, elL=(1.7, -0.33, 2.12), elR=(-0.33, -2.77, -2.81)),
                      dict(pin=(-0.09, HIGH - 0.076, -0.182), side=-0.132, lean=-3.374, nod=-10, elL=(0.39, -0.51, 0.89), elR=(-1.67, -1.68, -1.77))]))
MOVES = (('Uneven-Grip Pull-Up', 'la bi.8 ub.8 fa.6 rd.4 ob.4 tp.3', PULL), ('Uneven-Grip Chin-Up', 'la bi ub.7 fa.6 ob.4 ch.2', CHIN),
         ('Uneven-Grip Neutral Pull-Up', 'la bi.9 ub.8 fa.6 ob.4 rd.3', NEUTRAL))


def add(name, muscles, how, sex='male'):
    how = {**how, **how.get(sex, {})}
    lib.ex(name, muscles, how['keys'], 3.4, (.05, .44, .50, .93), {**pulls.LEGSP, **({'el': how['el']} if 'el' in how else {})}, arm='on', hold=how['hold'](how['half']) if 'hold' in how else hold(how['half'], how['thumb']), root='pin', at='shoulders',
           leg='fk', rig='grip', gear=how.get('gear', bars), camera=(.8, .10, 1)); lib.ALL[-1]['set'] = 'l_pulls'


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve()
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out
    for name, muscles, how in MOVES:
        for sex in ('male', 'female'): add(name, muscles, how, sex); print(build.build((len(lib.ALL) - 1, sex)))


if __name__ == '__main__': main()
