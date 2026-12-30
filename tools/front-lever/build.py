"""Builds the five stages of the front lever: tuck, advanced tuck, one leg, straddle and full.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/front-lever/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63). Needs numpy, and numba to be fast. Copy `clips` and `equipment` from OUT into app/data.

The arms are straight and the body hangs from the bar, so its centre of mass is always under the bar. That decides where the shoulders are: the
further the legs reach out, the further the shoulders go behind the bar."""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, lib, mistakes
import sets.l_pulls as pulls
from body import V

HIGH, HALF, RATE, M = 2.30, .21, 12, mistakes.M          # height of the bar for a body of 1.82 m, half the distance of the hands, key poses per second
ARM = dict(male=.611, female=.602)                       # shoulder to fist
TRUNK, THIGH, SHANK = .508, .43, .44                     # metres
ease = lambda t: (t := np.clip(t, 0, 1)) * t * (3 - 2 * t)


def balance(p, arm):
    """How far the shoulders are behind the bar and under it, with the centre of mass under the bar."""
    t = np.radians(p['lean']); u, f = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])          # up the body and out of the chest, as (y, z)
    total = u * (.08 * .20 - .50 * .25); hip = -u * TRUNK
    for s in 'LR':
        a, b, w = np.radians(p['hf' + s]), np.radians(p['hf' + s] - p['kb' + s]), np.cos(np.radians(p['ha' + s])); d, e = (-u * np.cos(q) + f * np.sin(q) for q in (a, b))
        total = total + .10 * (hip + d * w * THIGH * .43) + .0465 * (hip + d * w * THIGH + e * w * SHANK * .43) + .0145 * (hip + d * w * THIGH + e * w * (SHANK + .07))
    back = float(np.clip(total[1] / .95, -.2, .5)); long = np.sqrt(arm ** 2 - (HALF - .185) ** 2); return back, float(np.sqrt(long ** 2 - back ** 2))


def pose(lean, hf, kb, ha=2.5, lev=1., nod=9, bend=0.):
    two = lambda v: v if isinstance(v, tuple) else (v, v); p = dict(lean=float(lean), nod=float(nod), lev=float(lev), bend=float(bend))
    for n, v in (('hf', hf), ('kb', kb), ('ha', ha)): p[n + 'L'], p[n + 'R'] = map(float, two(v))
    return p
HANG, TUCK = pose(-2, 4, 10, lev=0., nod=0), pose(-90, 122, 136, bend=6)
STAGES = (('Front Lever Tuck', [TUCK]), ('Front Lever Advanced Tuck', [pose(-90, 90, 92)]), ('Front Lever One Leg', [pose(-90, (92, 0), (96, 3)), pose(-90, (0, 92), (3, 96))]),
          ('Front Lever Straddle', [pose(-90, 0, 3, 42)]), ('Front Lever Full', [pose(-90, 0, 3)]))
HOLD = 2.4          # shorter than the 8 to 12 seconds of the exercise


def path(stages):
    """[(pose, seconds to get there)], and the key poses along it"""
    way = [(HANG, 0), (HANG, .5), (TUCK, 1.7)] + ([] if stages[0] is TUCK else [(stages[0], .9)])
    for n, s in enumerate(stages): way += ([(s, 1.0)] if n else []) + [(s, HOLD if len(stages) == 1 else 1.8)]
    way += ([] if stages[-1] is TUCK else [(TUCK, .9)]) + [(HANG, 1.7), (HANG, .3)]; T = np.cumsum([s for _, s in way]); n = round(T[-1] * RATE); out = []
    for t in np.arange(n) * T[-1] / n:
        i = min(int(np.searchsorted(T, t, 'right')) - 1, len(way) - 2); q = ease((t - T[i]) / max(T[i + 1] - T[i], 1e-9)); out.append({k: v + (way[i + 1][0][k] - v) * q for k, v in way[i][0].items()})
    return float(T[-1]), out


def keys(stages, sex):
    seconds, way = path(stages); K = []
    for p in way: back, low = balance(p, ARM[sex]); K.append({**p, 'pin': (0, HIGH - low, -back)})
    return seconds, K


def hold(k, sw, p): s = -1 if k == 'L' else 1; return V(s * HALF, HIGH, 0) * p['S'], V(-s, 0, 0)
def frame(g):
    """The posts are behind the head, nothing is in front of the body."""
    S = g.S; y, wide, back = HIGH * S, .60, -1.12 * S; g.tube([-wide, y, 0], [wide, y, 0], .0155)
    for s in (-1, 1): g.box([s * wide, .025, back + .45], [.08, .05, 1.5]); g.beam([s * wide, 0, back], [s * wide, y + .035, back], .07); g.beam([s * wide, y, back], [s * wide, y, .06], .07); g.beam([s * wide, y - .45, back + .02], [s * wide, y - .02, back + .45], .05)
    g.beam([-wide, y, back], [wide, y, back], .07)


def arch(K, w):
    for k in K: v = float(k['lev']); k['bend'] = float(k['bend']) - 26 * v; k['lean'] = float(k['lean']) + 16 * v
def bent(K, w):
    for k in K: v = float(k['lev']); p = V(*k['pin']); k['pin'] = p + (V(0, HIGH, 0) - p) * .27 * v
WRONG = [M('arch', 'Lower back arches and the hips drop', 'back', 'side', arch), M('bent', 'Arms bend', 'elbows', 'side', bent), mistakes.shrug(.045, 0., 'Shoulders creep up to the ears')]


def add(name, stages, sex):
    seconds, K = keys(stages, sex)
    lib.ex(name, 'la co.9 ub.7 rd.5 tr.5 tp.5', K, seconds, None, {**pulls.LEGSP, 'el': (1, -.35, -.35), 'ap': 28}, arm='on', hold=hold, root='pin', at='shoulders', leg='fk', rig='grip', gear=frame, camera=(1, .12, .42), flow=True); lib.ALL[-1]['set'] = 'front-lever'


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve()
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; of = mistakes.of; mistakes.of = lambda e: WRONG if e['set'] == 'front-lever' else of(e)
    for name, stages in STAGES:
        for p in stages: print(name, 'shoulders behind and under the bar: %.2f %.2f' % balance(p, ARM['male']))
        for sex in ('male', 'female'): add(name, stages, sex); print(build.build((len(lib.ALL) - 1, sex)), flush=True)


if __name__ == '__main__': main()
