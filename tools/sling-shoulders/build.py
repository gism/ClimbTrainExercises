"""Builds six shoulder exercises in the slings: sling-lambda-fly, sling-snow-angel, sling-external-rotation, sling-cuban-rotation, sling-cuban-press and sling-wall-slide.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/sling-shoulders/build.py

Uses the movement tools and the slings of talktofit-3d-exercises (commit bb23e63). Needs numpy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data.

The slings keep their length. So the slope of the body in every key pose follows from the place of the hands."""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, lib, mistakes
from body import V, unit
import sets.p_straps as P

M = mistakes.M
WALLS = 1.40                     # the sling of the wall slide
ARM = .600                       # a straight arm
def slope(h, L, anchor, lo, hi):
    """The lean with which the hand is as far from the anchor (up, to the front of the ankles) as the sling is long."""
    def far(t): t = np.radians(t); u, f = V(0, np.cos(t), np.sin(t)), V(0, -np.sin(t), np.cos(t)); return np.linalg.norm(V(.185 + h[0], .08, 0) + u * (P.BODYL + h[1]) + f * h[2] - V(0, *anchor)) - L
    g = np.linspace(lo, hi, 400); v = np.array([far(x) for x in g]); i = np.nonzero(v[:-1] * v[1:] < 0)[0]; assert len(i), (h, L, anchor); return float(g[i[-1]])
def pose(facing, h, th, el, L, anchor):
    """One key pose. h: the hand from the shoulder, in the axes of the trunk: out, to the head, to the front."""
    t = slope(h, L, anchor, -62, 20) if facing else slope(h, L, anchor, 2, 76); return dict(h=h, th=th, el=el, lean=t, ap=(-t * .55 if t < 0 else 0) if facing else -min(t, 28))
def arm(out, up, front=.05): d = unit(V(out, up, front)) * ARM; return tuple(float(x) for x in d)
def arc(points, times, n=28):
    """The straight arm swings through these directions. times: when it is at which one, 0 to 1. Returns the place of the hand in n equal steps."""
    from flow import slerp
    out = []
    for t in np.arange(n) / n:
        i = max(j for j, (q, _) in enumerate(times) if q <= t); (t0, a), (t1, b) = times[i], times[i + 1]; x = (t - t0) / (t1 - t0); x = x * x * (3 - 2 * x); out.append(tuple(float(v) for v in slerp(points[a], points[b], x) * ARM))
    return out
def inward(h):          # the thumb of a hand that pulls to the back: across the arm, to the body
    a = unit(V(*h)); t = unit(V(-1, 0, 0) - a * (a @ V(-1, 0, 0)) + 1e-6); return tuple(t)


# --- the mistakes
def bends(K, w):
    for k in K:
        for s in 'LR':
            h = V(*k['h' + s]); x = 1 - max(0, h[2] / ARM); k['h' + s] = h * V(1 - .36 * x, 1 - .36 * x, 1) + V(0, 0, .10 * x); k['el' + s] = unit(V(.6 + .4 * (1 - x), -.8, -.3))
def drop(d):
    def f(K, w):
        for k in K:
            for s in 'LR': k['h' + s] = V(*k['h' + s]) + V(*d)
    return f
def away(K, w):
    for k in K:
        for s in 'LR': k['h' + s] = V(*k['h' + s]) + V(.15, .07, .02); k['el' + s] = V(1, -.6, -.1)
SAG = next(m for m in mistakes.of(next(e for e in lib.ALL if e['id'] == 'suspension-row')) if m[0] == 'sag'); SHRUG = mistakes.shrug(.045, .3, 'Shoulders creep up to the ears'); HALF = mistakes.half('Only half of the way', 'shoulders', .5)
BENT = M('bent', 'Elbows bend', 'elbows', 'home', bends); AWAY = M('away', 'Elbows leave the body', 'elbows', 'home', away); LOW = M('low', 'Elbows drop below the shoulders', 'elbows', 'home', drop((-.03, -.16, 0))); ARCH = mistakes.arch(-14, .4, 'Lower back arches', 0)


HOLD1, HOLD2 = (.05, .34, .62, .93), [(0, 0), (.04, 0), (.24, 1), (.34, 1), (.52, 2), (.68, 2), (.80, 1), (.84, 1), (.98, 0), (1, 0)]
def moves():
    ahead = (-.05, .03, .587); over = (-1, 0, 0); down = arm(.62, -1, .02); high, side, low = arm(.60, 1, .04), arm(1, .02, .06), arm(.55, -1, .04)
    FAR, HIGH, AWAY_ = (2.0, 2.0), P.AB, (2.5, 0.)          # where the slings hang from: far away for the hands that go down, near for the others, and over the back
    fly = lambda h, el, L=2.5: pose(True, h, inward(h), el, L, FAR)
    # elbows at the sides and bent by 90 degrees, or as high as the shoulders
    near, turned = (.03, -.275, .33), (.315, -.275, .10); front, up, top = (.295, -.02, .325), (.315, .300, .045), (.13, .585, .06); E90 = (1, -.05, -.05)
    rot = lambda h, th, el, L: pose(True, h, th, el, L, HIGH)
    goal, slid = (.300, .285, .06), (.155, .575, .08); wall = lambda h: pose(False, h, over, (1, -.5, -.05), WALLS, AWAY_)
    elbow = lambda h: unit(V(1, .1 - .45 * max(0, V(*h)[2] / ARM), -.3)); swing = lambda points, times, L: [fly(h, elbow(h), L) for h in arc(points, times)]
    return (('Sling Lambda Fly', 'tp ub.9 rd.8 co.4', swing([ahead, down], [(0, 0), (.05, 0), (.38, 1), (.60, 1), (.95, 0), (1, 0)], 2.4), 3.8, None, FAR, [BENT, HALF, SAG]),
            ('Sling Snow Angel', 'rd ub.9 tp.8 sd.5 co.5', swing([side, high, low], [(0, 1), (.03, 1), (.25, 0), (.251, 0), (.47, 2), (.53, 2), (.73, 0), (.731, 0), (.97, 1), (1, 1)], 2.5), 6.0, None, FAR, [BENT, SHRUG, SAG]),
            ('Sling External Rotation', 'rd ub.6 co.3', [rot(near, (0, 1, 0), (.12, -1, -.25), 1.62), rot(turned, (0, 1, 0), (.12, -1, -.25), 1.62)], 3.8, HOLD1, HIGH, [AWAY, HALF, SAG]),
            ('Sling Cuban Rotation', 'rd sd.6 tp.6 ub.6 co.3', [rot(front, over, E90, 1.60), rot(up, over, E90, 1.60)], 3.8, HOLD1, HIGH, [LOW, HALF, SAG]),
            ('Sling Cuban Press', 'rd sd.8 tp.7 ub.6 tr.4 co.4', [rot(front, over, E90, 1.60), rot(up, over, E90, 1.60), rot(top, over, (1, -.3, -.05), 1.60)], 6.0, HOLD2, HIGH, [LOW, SHRUG, SAG]),
            ('Sling Wall Slide', 'fd sd.7 tp.7 co.5', [wall(goal), wall(slid)], 4.0, (.05, .44, .54, .94), AWAY_, [ARCH, HALF, SHRUG]))
WRONG = {}


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve()
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; of = mistakes.of; mistakes.of = lambda e: WRONG[e['id']] if e['set'] == 'sling-shoulders' else of(e)
    for name, muscles, keys, seconds, times, anchor, wrong in moves():
        facing = keys[0]['lean'] < 0
        base = {**P.ST, 'pin': (0, .088, 0), 'nod': 4} if facing else {**P.ST, 'pin': (0, .020, .16), 'nod': -6}; how = {**P.SK, 'gear': P.straps(anchor[1], y=anchor[0] + .04), 'far': 1.}
        if facing: how['camera'] = (1, .16, -.62)          # from the back, where the muscles are, and no post is in front of the body
        else: how['at'] = 'balls'
        lib.ex(name, muscles, keys, seconds, times, base, flow=times is None, **how); lib.ALL[-1]['set'] = 'sling-shoulders'; WRONG[lib.ALL[-1]['id']] = wrong
        for sex in ('male', 'female'): print(build.build((len(lib.ALL) - 1, sex)), [round(k['lean']) for k in keys], flush=True)


if __name__ == '__main__': main()
