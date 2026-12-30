"""Builds the six rows on gymnastics rings with the heels on a box: ring-row, wide-ring-row, ring-archer-row, ring-archer-row-arm-in,
ring-archer-row-arm-up and one-arm-ring-row.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/ring-rows/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63) and the ring of tools/archer. Needs numpy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data.

The straps keep their length. So the place of the hands on the body decides how far the body comes up: see `lean`."""
import importlib.util, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, lib, mistakes
from body import V, unit
_ = importlib.util.spec_from_file_location('archer', Path(__file__).resolve().parents[1] / 'archer/build.py'); archer = importlib.util.module_from_spec(_); _.loader.exec_module(archer)

# Metres for a body of 1.82 m, everything grows and shrinks with the body. The head is at -z, the feet at +z, the face up.
BOX, ANKLE = .42, .075          # height of the box, and of the ankles over it
BODY, SHOULDER = 1.38, .185    # ankles to shoulders, middle to shoulder
BEAM = 2.75                     # the straps hang from here
M = mistakes.M
def size(sex):
    """The straight arm, shoulder to fist, and the straps: in the hang the body is level under them."""
    global ARM, LONG; ARM = dict(male=.594, female=.570)[sex]; LONG = BEAM - BOX - ANKLE - ARM
size('male')


def shoulder(lean): t = np.radians(lean); return V(0, BOX + ANKLE + BODY * np.cos(t), BODY + BODY * np.sin(t)), V(0, np.cos(t), np.sin(t)), V(0, -np.sin(t), np.cos(t))
def solve(f, a, b):
    """Where f is 0"""
    fa = f(a); assert fa * f(b) < 0, (fa, f(b))
    for _ in range(50): m = (a + b) / 2; a, b = (m, b) if f(m) * fa > 0 else (a, m)
    return a
def pull(half, h):
    """The slope of the body with the hands at h from the shoulders (out, towards the head, to the front), and where they are: out and towards the feet from under the beam."""
    at = lambda t: (lambda c, u, f: V(SHOULDER + h[0], 0, 0) + c + u * h[1] + f * h[2])(*shoulder(t)); t = solve(lambda t: np.linalg.norm(at(t) - V(half, BEAM, 0)) - LONG, -89.9, -45); p = at(t); return t, p[0] - half, p[2]
def straight(half, t, way):
    """The straight arm goes this way (out, towards the head) and as much to the front as the strap asks for."""
    c, u, f = shoulder(t); d = V(way[0], 0, 0) + u * way[1]; d = unit(d)
    at = lambda a: V(SHOULDER, 0, 0) + c + ARM * .955 * (d * np.cos(a) + f * np.sin(a)); a = solve(lambda a: np.linalg.norm(at(a) - V(half, BEAM, 0)) - LONG, -.3, 1.2); p = at(a); return p[0] - half, p[2], np.degrees(a)


def hold(half):
    """fl: the ring is so far out, sw: so far towards the feet. tn: 0 the thumb points to the head, 1 to the other hand."""
    long = LONG
    def at(k, sw, p):
        s = -1 if k == 'L' else 1; x, z = float(p['fl' + k]), float(p['sw' + k]); a = np.pi / 2 * float(p.get('tn' + k, 0))
        return V(s * (half + x), BEAM - np.sqrt(long ** 2 - x * x - z * z), z) * p['S'], V(-s * np.sin(a), 0, -np.cos(a))
    return at


def gear(half, hands='LR'):
    def g_(g):
        S = g.S; wide, back, top = .62, -1.02 * S, BEAM * S; g.box([0, BOX * S / 2, (BODY + .05) * S], [.62, BOX * S, .36], 0xC9A97C)
        # The posts are behind the head, so that nothing is in front of the body. Two arms reach forward to the beam over the rings.
        for s in (-1, 1): g.box([s * wide, .025, back + .30], [.08, .05, 1.5]); g.beam([s * wide, 0, back], [s * wide, top + .035, back], .07); g.beam([s * wide, top, back], [s * wide, top, .12], .07); g.beam([s * wide, top - .50, back + .02], [s * wide, top - .02, back + .50], .05)
        for z in (back, 0): g.beam([-wide, top, z], [wide, top, z], .07)
        for k in hands:
            pivot = V((-1 if k == 'L' else 1) * half, BEAM, 0) * S
            def place(i, k=k, pivot=pivot):
                p = np.array(g.grip(k, i)); u = unit(pivot - p); w = g.across(k, i); w = w if w[2] > 0 or abs(w[2]) < .25 and w[0] * (-1 if k == 'L' else 1) > 0 else -w; w = unit(w - u * (w @ u)); return np.stack([np.cross(u, w), u, w], 1), p
            g.carry('ring-on-strap', place); g.move(1, .005, .030, archer.STRAP, lambda i, f=place: (lambda R, p: p + R @ V(0, 2 * archer.MIDDLE + .08, 0))(*f(i)), lambda i, q=pivot: q)
    return g_


# --- the mistakes
def sag(K, w):
    for k in K:         # the hips go down between the shoulders and the heels, which stay where they are
        k['lean'] = float(k['lean']) + 13
        for s in 'LR': k['hf' + s] = float(k['hf' + s]) + 21
def helps(K, w):
    for k in K[1:]:
        for s, o in ('LR', 'RL'):
            if float(k['st' + s]) > .5:
                for n in ('fl', 'sw'): k[n + s] = float(k[n + s]) * .25 + float(k[n + o]) * .55
                k['tn' + s] = 0.; k['el' + s] = k['el' + o]
def roll(K, w):
    for k in K[1:]: k['twist'] = float(k['twist']) + 24
SAG = M('sag', 'Hips sag', 'hips', 'side', sag); HALF = mistakes.half('The chest stays low', 'chest', .5, 'side'); SHRUG = mistakes.shrug(.045, 0., 'Shoulders creep up to the ears'); BENT = M('bent', 'Straight arm bends and helps', 'elbows', 'home', helps); ROLL = M('roll', 'Body rolls to one side', 'torso', 'home', roll)

START = dict(lean=-90, nod=3, sh=(0, 0, .02), flL=0., flR=0., swL=0., swR=0., tnL=0., tnR=0., stL=0., stR=0.); BACK = dict(sh=(-.008, -.008, -.02), nod=8)
ROW, NEAR = (.085, -.20, .135), (.40, -.55, -1)
def both(half, h, el):
    t, x, z = pull(half, h); return [dict(START, el=el), {**START, **BACK, 'lean': t, 'flL': x, 'flR': x, 'swL': z, 'swR': z, 'el': el}]
def bow(half, way, turn, el, h=ROW):
    """The left hand rows, the right arm (L in the tools) stays straight."""
    t, x, z = pull(half, h); a, b, _ = straight(half, t, way); top = {**START, **BACK, 'lean': t, 'flR': x, 'swR': z, 'elR': NEAR, 'flL': a, 'swL': b, 'elL': el, 'tnL': turn, 'stL': 1.}
    other = {**lib.mirror(top), **{n + a: top[n + b] for n in ('tn', 'st') for a, b in ('LR', 'RL')}}; return [dict(START, elL=NEAR, elR=NEAR), top, other]
TWO, ONE = dict(seconds=4.2, times=(.05, .40, .66, .96)), dict(seconds=7.6, times=[(0, 0), (.02, 0), (.18, 1), (.31, 1), (.49, 0), (.52, 0), (.68, 2), (.81, 2), (.99, 0), (1, 0)])

def alone():
    k = both(.21, ROW, NEAR); return [{**{n: v for n, v in q.items() if n != 'el'}, 'elR': NEAR, 'uL': d, 'elL': (.5, -1, 0), 'ebL': 14, 'twL': 80} for q, d in zip(k, ((.30, .10, 1), (.30, -.32, .95)))]
def moves(sex):
    size(sex)
    return (('Ring Row', 'la ub.9 rd.7 bi.6 tp.5 co.4', dict(TWO, half=.24, keys=both(.24, ROW, NEAR), wrong=[SAG, HALF, SHRUG])),
            ('Wide Ring Row', 'rd ub.9 la.7 tp.6 bi.4 co.4', dict(TWO, half=.24, keys=both(.24, (.27, -.02, .25), (1, -.05, -.45)), wrong=[SAG, HALF, SHRUG])),
            ('Ring Archer Row', 'la ub.9 rd.8 bi.6 ob.5 co.4', dict(ONE, half=.24, keys=bow(.24, (1, .0), 0., (.2, -.3, -1)), wrong=[BENT, SAG, HALF])),
            ('Ring Archer Row Arm In', 'la ub.9 rd.8 bi.6 tr.4 ob.5 co.5', dict(ONE, half=.24, keys=bow(.24, (.22, -1), 1., (1, 0, -.4)), wrong=[BENT, SAG, HALF])),
            ('Ring Archer Row Arm Up', 'la ub.9 rd.8 bi.6 tp.6 ob.5 co.5', dict(ONE, half=.24, keys=bow(.24, (.18, 1), 1., (1, 0, -.4), (.085, -.155, .195)), wrong=[BENT, SAG, HALF])),
            ('One-Arm Ring Row', 'la ub.9 bi.8 ob.7 rd.6 fa.6 co.6', dict(TWO, half=.21, hands='R', keys=alone(), base=dict(ha=9), modes=dict(arm='fk', armR='on', armL='fk'), wrong=[ROLL, SAG, HALF])))
HOW = {}


def add(name, muscles, how, sex='male'):
    lib.ex(name, muscles, how['keys'], how['seconds'], how['times'], {**dict(pin=(0, BOX + ANKLE, BODY), hf=0, kb=3, ha=2.5, ap=-8, bend=-2, twist=0), **how.get('base', {})}, hold=hold(how['half']), root='pin', at='feet', leg='fk', rig='grip',
           gear=gear(how['half'], how.get('hands', 'LR')), camera=(1, .42, .45), **{'arm': 'on', **how.get('modes', {})}); lib.ALL[-1]['set'] = 'ring-rows'; HOW[lib.ALL[-1]['id']] = how


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve()
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; ring = archer.ring_mesh(); v, _, t, _, _ = ring.merged(); surface = build.surface; build.surface = lambda name: build.spread(v, t.reshape(-1, 3), .03) if name == 'ring-on-strap' else surface(name); ring.save(out / 'equipment', 'ring-on-strap')
    of = mistakes.of; mistakes.of = lambda e: HOW[e['id']]['wrong'] if e['set'] == 'ring-rows' else of(e)
    for n in range(6):
        for sex in ('male', 'female'): add(*moves(sex)[n], sex); print(build.build((len(lib.ALL) - 1, sex)), flush=True)


if __name__ == '__main__': main()
