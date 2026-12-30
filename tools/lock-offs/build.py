"""Builds wide-grip-chin-up, towel-pull-up and climbing-wall-lock-off. The first two are also shown as lock-offs, paused at the top.

    TALKTOFIT=/path/to/talktofit-3d-exercises RIGS=app/data/rigs OUT=out python3 tools/lock-offs/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63) and tools/power (hands that open; run its hands.py before).
Needs numpy, and numba to be fast. Copy `clips` and `equipment` from OUT into app/data."""
import importlib.util, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, lib, mistakes
import sets.l_pulls as pulls
from body import V, unit
from shapes import rounded_box, placed
_ = importlib.util.spec_from_file_location('power', Path(__file__).resolve().parents[1] / 'power/build.py'); power = importlib.util.module_from_spec(_); _.loader.exec_module(power)

HIGH = 2.30; M = mistakes.M; HALF = lambda t: mistakes.half(t, 'elbows', .5); KICK = M('kick', 'Legs kick to help', 'hips', 'side', mistakes.add(1, 0, hf=48, kb=30, lean=-7)); SHRUG = mistakes.shrug(.045, 0., 'Shoulders creep up to the ears')
TWICE = (.05, .44, .50, .93)


# --- wide chin-up
def wide(k, sw, p): s = -1 if k == 'L' else 1; return V(s * .40, HIGH, 0) * p['S'], V(s, 0, 0)
WIDE = dict(keys=[dict(pin=(0, HIGH - .555, -.05), lean=-4, nod=0, el=(.35, -1, 0)), dict(pin=(0, HIGH - .07, -.235), lean=-14, nod=-11, el=(.15, -1, .25))],
            female=dict(keys=[dict(pin=(0, HIGH - .515, -.05), lean=-4, nod=0, el=(.35, -1, 0)), dict(pin=(0, HIGH - .045, -.225), lean=-14, nod=-11, el=(.15, -1, .25))]), hold=wide, wrong=[HALF('Chin stays below the bar'), KICK, SHRUG])

# --- towel: one rolled towel over the bar, an end in each hand, the left hand a little higher
BAR = HIGH + .30; CLOTH = 0x6FA3C7
SLANT = lambda s: unit(V(-s * .30, .62, -.72))       # the cloth goes through the fist at a slant, so that the wrist stays nearly straight
def towel_hands(k, sw, p): s = -1 if k == 'L' else 1; return V(s * .062, HIGH + s * .045, .0) * p['S'], SLANT(s)
def towel(g):
    y, z = BAR * g.S, g.grip('L', 0)[2]; r = .019; g.tube([-.78, y, z], [.78, y, z], .0155)
    for s in (-1, 1): g.beam([s * .78, 0, z], [s * .78, y + .06, z], .07); g.box([s * .78, .025, z], [.08, .05, 1.0])
    a, b = g.grip('L', 0), g.grip('R', 0); top = [V(-.045, y - .03, z - .034), V(-.030, y + .018, z - .028), V(0, y + .036, z), V(.030, y + .018, z + .028), V(.045, y - .03, z + .034)]
    p, q = SLANT(-1), SLANT(1); way = [a - p * .06 - V(0, .15, 0), a - p * .055, a + p * .05, *top, b + q * .05, b - q * .055, b - q * .06 - V(0, .15, 0)]
    for p, q in zip(way, way[1:]): g.tube(p, q, r, CLOTH)
    for q in way[1:-1]: placed(g.mesh, np.eye(3), q, lambda m: rounded_box(m, [0, 0, 0], [2 * r, 2 * r, 2 * r], r * .98, CLOTH))
TOWEL = dict(keys=[dict(pin=(0, HIGH - .560, -.06), side=11, lean=-4, nod=0, el=(1, -.6, .1)), dict(pin=(.13, HIGH - .115, -.215), side=6, lean=-14, nod=-9, el=(.8, -1, .05))],
             female=dict(keys=[dict(pin=(0, HIGH - .535, -.06), side=11, lean=-4, nod=0, el=(1, -.6, .1)), dict(pin=(.12, HIGH - .09, -.205), side=6, lean=-14, nod=-9, el=(.8, -1, .05))]), hold=towel_hands, gear=towel, camera=(.75, .10, 1), wrong=[HALF('Chin stays below the hands'), KICK, SHRUG])

# --- climbing wall: s up along the wall from the footholds, d out of it
STEEP = np.radians(33); UPWALL, OUT = V(0, np.cos(STEEP), -np.sin(STEEP)), V(0, -np.sin(STEEP), -np.cos(STEEP)); FEET = V(0, .42, .62)
at = lambda x, s, d: V(x, 0, 0) + FEET + UPWALL * s + OUT * d
GRIPS, TOUCH = 1.61, 1.99
def wall_hands(k, sw, p):
    """fl: 0 on the hold, 1 the open hand touches the wall high up"""
    s = -1 if k == 'L' else 1; f = float(p['fl' + k]); a, c, b = at(s * .22, GRIPS, .075), at(s * .20, (GRIPS + TOUCH) / 2 + .02, .22), at(s * .13, TOUCH + float(p['bz']), .030)
    return ((1 - f) ** 2 * a + 2 * f * (1 - f) * c + f * f * b) * p['S'], V(-s, 0, 0)
def steps(k, sw, p): s = -1 if k == 'L' else 1; return (at(s * .21, 0, .055) + V(0, .012, -.085)) * p['S'], unit(V(0, 1, -.12)), unit(V(s * .22, 0, 1))
def wall(g):
    S = g.S; X_ = V(1, 0, 0); R = np.stack([X_, UPWALL, np.cross(X_, UPWALL)], 1); mid = .86
    placed(g.mesh, R, at(0, mid, -.021) * S, lambda m: rounded_box(m, [0, 0, 0], [1.50, 2.85 * S, .042], .008, 0xC9A97C))
    for s in (-1, 1):       # a frame behind it
        a, b = at(s * .66, -.50, -.077) * S, at(s * .66, 2.12, -.077) * S; back = a[2] + 1.05; g.beam(a, b, .07); g.beam(V(s * .66, .05, back), b - UPWALL * .25 + V(0, 0, .02), .07); g.box([s * .66, .025, (b[2] - .25 + back) / 2], [.08, .05, back - b[2] + .35])
    for s in (-1, 1):
        h = at(s * .22, GRIPS, .075) * S; g.tube(h - X_ * .068, h + X_ * .068, .0155, 0xE0703A)
        placed(g.mesh, R, at(s * .22, GRIPS - .012, .030) * S, lambda m: rounded_box(m, [0, 0, 0], [.15, .055, .062], .02, 0xE0703A)); [placed(g.mesh, R, h - OUT * .025 + X_ * t * .062, lambda m: rounded_box(m, [0, 0, 0], [.022, .034, .075], .010, 0xE0703A)) for t in (-1, 1)]
        placed(g.mesh, R, at(s * .21, -.014, .040) * S, lambda m: rounded_box(m, [0, 0, 0], [.13, .045, .082], .018, 0x3D7EA6))
    for x, s_, c in ((-.45, 1.05, 0x5E9E6E), (.48, .62, 0xE0703A), (.02, .80, 0x3D7EA6), (-.46, 1.86, 0x3D7EA6), (.47, 1.42, 0x5E9E6E), (.50, 2.0, 0x3D7EA6), (-.5, .30, 0xD9B84A), (.40, .12, 0x5E9E6E)): placed(g.mesh, R, at(x, s_, .018) * S, lambda m: rounded_box(m, [0, 0, 0], [.09, .055, .045], .018, c))
SHO = lambda x, s, d: tuple(at(x, s, d))
def wall_keys(reach, back):
    start = dict(pin=SHO(0, GRIPS - .46, .42), lean=-26, nod=8, el=(.45, -1, -.5), kn=(1, .6, .25)); high = dict(pin=SHO(0, GRIPS - .185, back), lean=-34, nod=2, el=(.30, -1, -.55), kn=(1, .55, .1)); left = dict(high, pin=SHO(.075, GRIPS - .17, back), side=5, pside=2, turn=-5)
    alone = dict(left, pin=SHO(.085, GRIPS - .16, back + .01), side=8, turn=-9, flL=1, bz=reach, elL=(1, -.4, -.5), look=6, nod=-4)
    return [start, high, left, alone, lib.mirror(left), lib.mirror(alone)]
CLIMB = [(0, 0), (.02, 0), (.12, 1), (.125, 1), (.16, 2), (.215, 3), (.37, 3), (.42, 2), (.45, 1), (.52, 0), (.53, 0), (.62, 1), (.625, 1), (.66, 4), (.715, 5), (.87, 5), (.92, 4), (.945, 1), (1, 0)]
def alone(k): return max(float(k['flL']), float(k['flR'])) > .5
def sink(K, w):
    for k in K:
        if alone(k): k['pin'] = V(*k['pin']) - UPWALL * .13 + OUT * .10; k['bz'] = float(k['bz']) - .22
def hips(K, w):
    for k in K: k['lean'] = float(k['lean']) + 15; k['pin'] = V(*k['pin']) + OUT * .02
def turn(K, w):
    for k in K:
        if alone(k): k['bz'] = float(k['bz']) - .08; k['turn'] = 4.2 * float(k['turn']); k['pin'] = V(*k['pin']) + OUT * .05
WALL = dict(keys=wall_keys(-.02, .27), female=dict(keys=wall_keys(-.045, .26)), hold=wall_hands, gear=wall, camera=(1, .12, -.80), seconds=13., times=CLIMB, base=dict(kn=(1, .6, .2)), modes=dict(leg='on', step=steps),
            wrong=[M('sink', 'The elbow opens and the body sinks', 'elbows', 'home', sink), M('hips', 'Hips hang away from the wall', 'hips', 'home', hips), M('turn', 'Body swings open like a door', 'torso', 'home', turn)])

MOVES = (('Wide-Grip Chin-Up', 'la bi.9 ub.7 rd.5 fa.5 co.3', WIDE), ('Towel Pull-Up', 'la fa bi.8 ub.7 tp.4 co.4', TOWEL), ('Climbing Wall Lock-Off', 'la bi.9 fa.9 ub.7 co.8 ob.7', WALL)); HOW = {}


def add(name, muscles, how, sex='male'):
    how = {**how, **how.get(sex, {})}
    lib.ex(name, muscles, how['keys'], how.get('seconds', 3.4), how.get('times', TWICE), {**pulls.LEGSP, **how.get('base', {})}, arm='on', hold=how['hold'], root='pin', at='shoulders', rig='grip', gear=how.get('gear', pulls.rack), camera=how.get('camera', (.8, .10, 1)), **{'leg': 'fk', **how.get('modes', {})})
    lib.ALL[-1]['set'] = 'lock-offs'; HOW[lib.ALL[-1]['id']] = how


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve(); rigs = Path(os.environ['RIGS'])
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; of = mistakes.of; mistakes.of = lambda e: HOW[e['id']]['wrong'] if e['set'] == 'lock-offs' else of(e)
    for name, muscles, how in MOVES:
        for sex in ('male', 'female'):
            add(name, muscles, how, sex); print(build.build((len(lib.ALL) - 1, sex)))
            if how is WALL:         # the free hand opens while it is off its hold
                n = 196; P = build.Flow(build.body('grip', sex)[0], lib.ALL[-1]['spec'], n).P; e = power.ease; power.opened(out / f"clips/{lib.ALL[-1]['id']}-{sex}.bin", [dict(openL=float(e(p['flL'] / .3)), openR=float(e(p['flR'] / .3))) for p in P], rigs)


if __name__ == '__main__': main()
