"""Builds the clips archer-pull-up and archer-chin-up: a wide pull-up to one hand while the other arm stays straight, then to the other side.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/archer/build.py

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
    for k in 'LRLRLR':
        how = float(np.clip(10 * p['sw' + k] - 1.5, 0, 1))
        if how <= 0: continue
        at, turn, _ = pose['hands'][k]; wrist = at - turn(unit(at - w['shoulder' + k])) @ b.grip[k]
        d = goal + fix + w['shoulder' + k] - mid - wrist; fix = fix + how * (SOFT * b.arm * unit(d) - d)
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
MOVES = (('Archer Pull-Up', 'la bi.9 fa.8 ub.7 ob.5 rd.4', PULL), ('Archer Chin-Up', 'la bi fa.7 ub.6 ob.5 ch.3', CHIN))

M = mistakes.M
def helps(K, w):
    for k in K[1:]:
        for s in 'LR':
            if float(k['sw' + s]) > .5: k['sw' + s] = 0.; k['fl' + s] = 0.; k['pin'] = V(.42 * k['pin'][0], *k['pin'][1:])
WRONG = [M('bent', 'Straight arm bends and helps', 'elbows', 'home', helps), mistakes.half('Chin stays below the bar', 'elbows', .5), M('kick', 'Legs kick to help', 'hips', 'side', mistakes.add(1, 0, hf=48, kb=30, lean=-7))]


def add(name, muscles, how, sex='male'):
    how = {**how, **how.get(sex, {})}
    lib.ex(name, muscles, [how['start'], how['top'], lib.mirror(how['top'])], 6.4, lib.ALT, pulls.LEGSP, arm='on', hold=hold(how['half'], how['thumb'], how['open']), root='pin', at=arc,
           leg='fk', rig='grip', gear=how.get('gear', pulls.rack), camera=(.55, .10, 1)); lib.ALL[-1]['set'] = 'archer'


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve()
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; with_pose(); of = mistakes.of; mistakes.of = lambda e: WRONG if e['set'] == 'archer' else of(e)
    for name, muscles, how in MOVES:
        for sex in ('male', 'female'): add(name, muscles, how, sex); print(build.build((len(lib.ALL) - 1, sex)))


if __name__ == '__main__': main()
