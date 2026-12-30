"""Builds the one-arm lock-offs, overhand, underhand and neutral: up with both hands, over to one hand, let go with the other and hold. Then the other side.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/one-arm-lock-off/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63). Needs numpy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data."""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, lib, mistakes
import sets.l_pulls as pulls
from body import V, unit

HIGH = 2.30                     # height of the bar for a body of 1.82 m. It grows and shrinks with the body
# On the left side the left hand holds: R in the tools, at positive x.


def hold(half, thumb):
    """Both hands. fl: 0 on the bar, 1 hanging next to the body. In between the hand comes off to the front and goes down in an arc."""
    def at(k, sw, p):
        s = -1 if k == 'L' else 1; S = p['S']; f = float(p['fl' + k]); a = np.pi * f
        on = V(s * half, HIGH, 0); free = V(*p['pin']) + V(s * .335, -.585, .055); way = on + (V(s * .16, .06, .14) if thumb == 0 else V(s * .05, .0, .30))
        # The thumb turns to the front while the arm goes down.
        turn = np.radians(75 if thumb < 0 else 50) * f ** 1.5
        t = V(0, np.sin(a), -np.cos(a)) if thumb == 0 else unit(V(s * thumb * np.cos(turn), 0, np.sin(turn)))
        return ((1 - f) ** 2 * on + 2 * f * (1 - f) * way + f ** 2 * free) * S, t
    return at


def keys(half, low, up, back, turn=-7, el=(1, -.7, -.1), hang=-.05):
    """Hang, top in the middle, over to the left hand, right hand free. Then the same on the other side."""
    start = dict(pin=(0, HIGH - low, hang), lean=-4, nod=0, el=el); top = dict(pin=(0, HIGH - up + .02, -back), lean=-13, nod=-11, el=el)
    left = dict(pin=(half - .15, HIGH - up, -back), pside=5, side=4, turn=turn, lean=-13, nod=-10, elR=(.5, -1, -.1), elL=(.8, -.8, -.3))
    alone = {**left, 'pside': 7, 'side': 5, 'pin': (half - .135, HIGH - up - .008, -back), 'flL': 1, 'elL': (.3, 0, -1)}
    return [start, top, left, alone] + [lib.mirror(k) for k in (left, alone)]
TIMES = [(0, 0), (.01, 0), (.10, 1), (.105, 1), (.155, 2), (.205, 3), (.35, 3), (.395, 2), (.435, 1), (.495, 0), (.51, 0), (.60, 1), (.605, 1), (.655, 4), (.705, 5), (.85, 5), (.895, 4), (.935, 1), (.995, 0), (1, 0)]

M = mistakes.M
def lone(k): return max(float(k['flL']), float(k['flR'])) > .5
def sink(K, w):
    for k in K:
        if lone(k): k['pin'] = V(k['pin'][0], k['pin'][1] - .19, k['pin'][2] + .03)
def twist(K, w):
    for k in K:
        if lone(k): k['turn'] = 6 * float(k['turn'])
WRONG = [M('sink', 'The elbow opens and the body sinks', 'elbows', 'home', sink), M('twist', 'Body turns around the arm', 'torso', 'home', twist), mistakes.shrug(.045, 0., 'Shoulders creep up to the ears')]
OVER = dict(half=.28, thumb=-1, keys=keys(.28, .60, .11, .245), female=dict(keys=keys(.28, .58, .085, .24)))
UNDER = dict(half=.20, thumb=1, keys=keys(.20, .605, .10, .245, el=(.2, -1, .4)), female=dict(keys=keys(.20, .585, .08, .235, el=(.2, -1, .4))))
NEUTRAL = dict(half=.22, thumb=0, keys=keys(.22, .605, .12, .235, el=(.3, -1, .15)), female=dict(keys=keys(.22, .585, .10, .23, el=(.3, -1, .15))), gear=pulls.neutral_rack, camera=(.7, .10, 1))
MOVES = (('One-Arm Lock-Off Overhand', 'la bi.9 ub.8 ob.7 fa.7 co.5', OVER), ('One-Arm Lock-Off Underhand', 'bi la.9 fa.7 ob.7 ub.6 ch.5', UNDER), ('One-Arm Lock-Off Neutral', 'la bi fa.8 ub.7 ob.7 co.5', NEUTRAL))


def add(name, muscles, how, sex='male'):
    how = {**how, **how.get(sex, {})}
    lib.ex(name, muscles, how['keys'], 13.0, TIMES, pulls.LEGSP, arm='on', hold=hold(how['half'], how['thumb']), root='pin', at='shoulders', leg='fk', rig='grip', gear=how.get('gear', pulls.rack), camera=how.get('camera', (.5, .10, 1)))
    lib.ALL[-1]['set'] = 'one-arm-lock-off'


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve()
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; of = mistakes.of; mistakes.of = lambda e: WRONG if e['set'] == 'one-arm-lock-off' else of(e)
    for name, muscles, how in MOVES:
        for sex in ('male', 'female'): add(name, muscles, how, sex); print(build.build((len(lib.ALL) - 1, sex)))


if __name__ == '__main__': main()
