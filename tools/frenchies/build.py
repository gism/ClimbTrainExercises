"""Builds the Frenchies: pull-ups with holds at 45, 90 and 120 degrees in the elbow. With both hands, and lowering on one arm with each grip.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/frenchies/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63) and the hands of tools/one-arm-lock-off. Needs numpy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data. `python3 tools/frenchies/build.py angles` looks for the heights in DEEP again."""
import importlib.util, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, lib, mistakes
import sets.l_pulls as pulls
from body import V, unit
_ = importlib.util.spec_from_file_location('one', Path(__file__).resolve().parents[1] / 'one-arm-lock-off/build.py'); one = importlib.util.module_from_spec(_); _.loader.exec_module(one)

HIGH, ANGLES, M = one.HIGH, (45, 90, 120), mistakes.M
# How far the shoulders are under the bar (metres, for a body of 1.82 m) so that the elbow is at 45, 90 and 120 degrees.
DEEP = {'both': dict(male=(0.113, 0.438, 0.53), female=(0.13, 0.425, 0.515)),
        'over': dict(male=(0.119, 0.497, 0.597), female=(0.134, 0.493, 0.583)),
        'under': dict(male=(0.08, 0.467, 0.578), female=(0.08, 0.454, 0.563)),
        'neutral': dict(male=(0.081, 0.468, 0.576), female=(0.08, 0.45, 0.559))}
mix = lambda a, b, t: a + (b - a) * t


def two(deep, low, back, el):
    """hang, and the three heights: each hold has a key where it starts and one where it ends (late)."""
    start = dict(pin=(0, HIGH - low, -.05), lean=-4, nod=0, el=el); K = [start]
    for d in deep:
        t = (low - d) / (low - deep[0]); K += [dict(pin=(0, HIGH - d, -mix(.05, back, t)), lean=mix(-4, -13, t), nod=mix(0, -11, t), el=el, late=0.)]; K += [{**K[-1], 'late': 1.}]
    return K
def lone(half, deep, low, up, back, el, turn=-7):
    """0 hang, 1 top with both hands, 2 over to the left hand; 3-8 the holds of the left arm, 9 both hands again, on the way up; 10-17 the other side."""
    start = dict(pin=(0, HIGH - low, -.05), lean=-4, nod=0, el=el); top = dict(pin=(0, HIGH - up, -back), lean=-13, nod=-11, el=el)
    left = dict(pin=(half - .15, HIGH - up - .02, -back), pside=5, side=4, turn=turn, lean=-13, nod=-10, elR=(.5, -1, -.1), elL=(.8, -.8, -.3)); side = [left]
    for d in deep:
        t = (low - d) / (low - deep[0]); a = {**left, 'pside': 7, 'side': 5, 'pin': (half - mix(.165, .135, t), HIGH - d, -mix(.05, back, t)), 'lean': mix(-4, -13, t), 'nod': mix(-2, -10, t), 'flL': 1, 'elL': (.3, 0, -1), 'late': 0.}; side += [a, {**a, 'late': 1.}]
    side += [dict(pin=(half * .20, HIGH - deep[1] + .03, -back * .6), pside=1, side=1, turn=-1, lean=-8, nod=-5, el=el)]
    return [start, top, *side, *[lib.mirror(k) for k in side]]


def clock(steps):
    """[(key, seconds to get there)] -> the length and the times as shares"""
    t = np.cumsum([s for _, s in steps]); return float(t[-1]), [(float(x / t[-1]), k) for x, (k, _) in zip(t, steps)]
HOLD = 2.0          # shorter than the 5 and 3 seconds of the exercise
BOTH = clock([(0, 0), (0, .3), (1, 1.3), (2, HOLD), (0, 1.5), (0, .25), (1, 1.3), (1, .15), (3, .9), (4, HOLD), (0, .9), (0, .25), (1, 1.3), (1, .15), (5, 1.3), (6, HOLD), (0, .6), (0, .2)])
arm = lambda i: [(1, .0), (i, .6), (i + 1, .8), (i + 2, HOLD), (i + 3, .9), (i + 4, HOLD), (i + 5, .7), (i + 6, HOLD), (i + 7, 1.2)]
LONE = clock([(0, 0), (0, .2), (1, 1.2), *arm(2)[1:], (1, 1.1), *arm(10)[1:], (0, .5), (0, .2)])


def sink(K, w):
    for k in K:
        if float(k.get('late', 0)) > .5: k['pin'] = V(k['pin'][0], max(k['pin'][1] - .15, min(K[0]['pin'][1], k['pin'][1])), k['pin'][2] + .03)
def twist(K, w):
    for k in K:
        if max(float(k.get('flL', 0)), float(k.get('flR', 0))) > .5: k['turn'] = 6 * float(k['turn'])
def kick(K, w):
    for k, a in ((K[1], 1.), (K[2], .5)):       # K[1] is the top of each of the three pulls
        for s in 'LR': k['hf' + s] = float(k['hf' + s]) + 52 * a; k['kb' + s] = float(k['kb' + s]) + 25 * a
        k['lean'] = float(k['lean']) - 7 * a
SINK = M('sink', 'The elbow opens during the hold', 'elbows', 'home', sink); SHRUG = mistakes.shrug(.045, 0., 'Shoulders creep up to the ears'); TWIST = M('twist', 'Body turns around the arm', 'torso', 'home', twist); KICK = M('kick', 'Legs kick to help', 'hips', 'side', kick)
def how(kind, half, thumb, m, f, el, back, **more):
    """m, f: how far the shoulders are under the bar in the hang and in the top position, man and woman"""
    make = (lambda sex, a: two(DEEP[kind][sex], a[0], back[sex], el)) if kind == 'both' else (lambda sex, a: lone(half, DEEP[kind][sex], *a, back[sex], el))
    return dict(kind=kind, half=half, thumb=thumb, keys=make('male', m), female=dict(keys=make('female', f)), clock=BOTH if kind == 'both' else LONE, wrong=[SINK, KICK if kind == 'both' else TWIST, SHRUG], **more)
b = lambda m, f: dict(male=m, female=f)
def moves():
    return (('Frenchies', 'la ub.8 bi.8 fa.6 rd.4 tp.4 co.3', how('both', .25, -1, (.60, .10), (.585, .08), (1, -.7, -.1), b(.235, .225))),
            ('Negative One-Arm Frenchies Overhand', 'la bi.9 ub.8 ob.7 fa.8 co.5', how('over', .28, -1, (.60, .09), (.58, .065), (1, -.7, -.1), b(.245, .24))),
            ('Negative One-Arm Frenchies Underhand', 'bi la.9 fa.8 ob.7 ub.6 ch.4', how('under', .20, 1, (.605, .08), (.585, .06), (.2, -1, .4), b(.245, .235))),
            ('Negative One-Arm Frenchies Neutral', 'la bi fa.8 ub.7 ob.7 co.5', how('neutral', .22, 0, (.605, .10), (.585, .08), (.3, -1, .15), b(.235, .23), gear=pulls.neutral_rack, camera=(.7, .10, 1))))
HOW = {}


def add(name, muscles, how, sex='male'):
    how = {**how, **how.get(sex, {})}; seconds, times = how['clock']
    lib.ex(name, muscles, how['keys'], seconds, times, pulls.LEGSP, arm='on', hold=one.hold(how['half'], how['thumb']), root='pin', at='shoulders', leg='fk', rig='grip', gear=how.get('gear', pulls.rack), camera=how.get('camera', (.5, .10, 1)))
    lib.ALL[-1]['set'] = 'frenchies'; HOW[lib.ALL[-1]['id']] = how


def elbows(move, sex):
    """The angle of the holding elbow in the middle of the three holds of the left arm."""
    add(*move, sex); ex = lib.ALL.pop(); body = build.body('grip', sex)[0]; W = build.solve(body, ex, ex['spec'], 200)[1]; kind = move[2]['kind']; T = move[2]['clock'][1]; out = []
    for first in ((1, 3, 5) if kind == 'both' else (3, 5, 7)):
        i = next(i for i in range(len(T) - 1) if T[i][1] == first and T[i + 1][1] == first + 1); w = W[round(199 * (T[i][0] + T[i + 1][0]) / 2)]
        out.append(np.degrees(np.arccos(np.clip(unit(w['shoulderR'] - w['elbowR']) @ unit(w['wristR'] - w['elbowR']), -1, 1))))
    return np.array(out)


def angles():
    """Secant search for the heights."""
    for n in range(4):
        for sex in ('male', 'female'):
            d0 = np.array(DEEP[moves()[n][2]['kind']][sex], float); kind = moves()[n][2]['kind']; a0 = elbows(moves()[n], sex); d1 = d0 + .02
            for _ in range(5):
                DEEP[kind][sex] = tuple(d1); a1 = elbows(moves()[n], sex); slope = np.where(abs(a1 - a0) > .2, (d1 - d0) / np.where(abs(a1 - a0) > .2, a1 - a0, 1), .0035); slope = np.clip(slope, .001, .008); d0, a0, d1 = d1, a1, np.clip(d1 + slope * (np.array(ANGLES) - a1), .08, .60)
                if abs(a1 - ANGLES).max() < .5: break
            print(kind, sex, tuple(round(float(x), 3) for x in d0), a0.round(1), flush=True)


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve()
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; of = mistakes.of; mistakes.of = lambda e: HOW[e['id']]['wrong'] if e['set'] == 'frenchies' else of(e)
    for move in moves():
        for sex in ('male', 'female'): add(*move, sex); print(build.build((len(lib.ALL) - 1, sex)), flush=True)


if __name__ == '__main__': angles() if sys.argv[1:] == ['angles'] else main()
