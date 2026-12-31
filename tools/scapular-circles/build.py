"""Builds the circles of the shoulder blades: quadruped-scapular-circles, plank-scapular-circles, sling-plank-scapular-circles and ring-plank-scapular-circles.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/scapular-circles/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63) and the rings of tools/ring-press. Needs numpy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data.

The arms stay straight and the hands stay where they are, so the shoulder joints hardly move: the trunk goes around them. In every key pose the trunk
is placed so that the shoulders are over the hands and the toes, knees or slings carry the other end."""
import importlib.util, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, flow, lib, mistakes
from body import V
_ = importlib.util.spec_from_file_location('ringpress', Path(__file__).resolve().parents[1] / 'ring-press/build.py'); R = importlib.util.module_from_spec(_); _.loader.exec_module(R)
from sets.p_straps import straps, FY

M, N, WIDE = mistakes.M, 16, .20
# One circle: to the front and to the ears, to the hips, back with the chest low, and to the ears again. (to the ears, to the front of the chest) from the middle
OVER = .055                      # the shoulders are over the wrists, so far behind the middle of the hands
UP, FRONT, BACK = .034, .046, .034
def blades(a):
    """a: 0 front and up, 1/4 front and down, 1/2 back and down, 3/4 back and up"""
    f, u = np.cos(2 * np.pi * a - np.pi / 4), np.cos(2 * np.pi * a + np.pi / 4); return dict(sh=(-.012 * max(f, 0) - .004 * f, UP * u, (FRONT if f > 0 else BACK) * f))


class Poser:
    def __init__(self, sex, rig, base, modes): self.b = build.body(rig, sex)[0]; self.base, self.modes, self.S = base, modes, self.b.h / 1.82
    def look(self, key, point, arms=False):
        """arms=False: the arms hang straight down and reach for nothing, so that they do not move the shoulders."""
        base, modes = (self.base, self.modes) if arms else ({**self.base, 'u': (.03, -1, 0), 'el': (.3, 0, -1), 'eb': 4}, dict(self.modes, arm='fk'))
        f = flow.Flow(self.b, dict(base=base, keys=[{k: v for k, v in key.items() if arms or k != 'el'}], times=[0], flow=True, modes=modes), 1); M_, w, _ = f.run(); return {n: f.point(n, w[0], M_[0], w[0]['pose']) / self.S for n in ('shoulders', point)}, w[0]
    def place(self, make, start, goal, point):
        """The two numbers with which make(numbers) puts the shoulders at goal (up, forward). point stays at its place."""
        x = np.array(start, float); f = lambda x: self.look(make(x), point)[0]['shoulders'][1:] - goal
        for _ in range(9):
            r = f(x)
            if np.abs(r).max() < 2e-4: break
            J = np.stack([(f(x + d) - r) / .5 for d in np.eye(2) * .5], 1); x = x - np.clip(np.linalg.solve(J, r), -8, 8)
        else: print('      not found', r, x)
        return x
    def arm(self, key, z):
        """How high the shoulders are at z over straight arms."""
        _, w = self.look(key, 'shoulders', True); h, s = w['wristR'] / self.S, w['shoulderR'] / self.S; return h[1] + np.sqrt((.994 * self.b.arm / self.S) ** 2 - (h[0] - s[0]) ** 2 - (h[2] - z) ** 2)


# --- the mistakes
def lower(n):          # the trunk goes down between bent arms
    def f(K, w):
        for k in K: k['lean'] = float(k['lean']) + n; k['elL'] = k['elR'] = V(1, .1, -.5)
    return M('bent', 'Elbows bend', 'elbows', 'home', f)
def fixed():
    """The shoulders hardly move: the trunk stays in its middle position."""
    def f(K, w):
        m = {n: np.mean([np.asarray(k[n], float) for k in K], 0) for n in ('lean', 'pin', 'apL', 'apR', 'hfL', 'hfR', 'kbL', 'kbR', 'shL', 'shR')}
        for k in K:
            for n, v in m.items(): k[n] = v + .25 * (np.asarray(k[n], float) - v) if n in ('shL', 'shR', 'pin') else float(v + .25 * (float(k[n]) - v))
    return M('half', 'Shoulders hardly move', 'shoulders', 'home', f)
SAG = M('sag', 'Hips sag', 'hips', 'side', mistakes.add(1, 1, lean=-8, hf=-14)); ROUND = M('sag', 'Lower back sags', 'back', 'side', mistakes.add(1, 1, bend=-18, lean=12))


def moves(sex):
    A = [i / N for i in range(N)]; times = [i / N for i in range(N)]; out = []; MU = 'ub tp.7 fd.5 co.5'
    neutral = dict(sh=(0, 0, .004))
    def circle(P, make, start, point, z):
        y = P.arm(make(start, neutral), z); keys = []; x = start
        for a in A: b = blades(a); x = P.place(lambda q: make(q, b), x, np.array([y, z]), point); keys.append(make(x, b))
        print('     ', point, 'shoulders', round(y, 3), 'numbers', np.array([[k['lean']] for k in keys]).ravel().round(1).tolist()[::4]); return keys
    # on hands and knees
    base = dict(h=(WIDE, 0, .485), el=(.3, 0, -1), hy=0, ha=1, ap=62, pin=(0, .056, 0), nod=-10); modes = dict(root='pin', at='knees', leg='fk', arm='flat'); P = Poser(sex, 'palm-flat', base, modes)
    keys = circle(P, lambda q, b: dict(b, lean=q[0], hf=q[0] - q[1], kb=90 - q[1]), (90, 0), 'knees', .485 - OVER); out.append(('Quadruped Scapular Circles', MU, keys, base, dict(modes, gear=lambda g: g.mat(-.75, .95), rig='palm-flat'), [lower(9), fixed(), ROUND]))
    # plank on the toes: the feet roll over the toes
    base = dict(h=(WIDE, 0, 0), el=(.3, 0, -1), hf=0, kb=3, ha=2.5, nod=-10, pin=(0, 0, -1.375)); modes = dict(root='pin', at='tips', leg='fk', arm='flat'); P = Poser(sex, 'palm-flat', base, modes)
    keys = circle(P, lambda q, b: dict(b, lean=q[0], ap=q[1] - q[0]), (75, 66), 'tips', -OVER); out.append(('Plank Scapular Circles', MU.replace('co.5', 'co.7'), keys, base, dict(modes, rig='palm-flat'), [lower(4.2), fixed(), SAG]))
    # the feet in the slings, which swing a little
    base = dict(h=(WIDE, 0, .0), el=(.3, 0, -1), hf=0, kb=4, ha=2, ap=34, nod=-10); modes = dict(root='pin', at='feet', leg='fk', arm='flat'); P = Poser(sex, 'palm-flat', base, modes)
    keys = circle(P, lambda q, b: dict(b, lean=q[0], pin=(0, FY, q[1] / 100)), (84, -137), 'feet', -OVER); out.append(('Sling Plank Scapular Circles', MU.replace('co.5', 'co.8'), keys, base, dict(modes, rig='palm-flat', gear=straps(None, '', 'LR')), [lower(4.2), fixed(), SAG]))
    # hands on rings
    half, x = .40, -.135; hold = R.hold(half, R.FLOOR_RING); base = dict(R.both(fl=x, sw=0., tn=0.), el=(.45, .2, -1), hf=0, kb=3, ha=2.5, nod=-10, pin=(0, 0, -1.36)); modes = dict(root='pin', at='tips', leg='fk', arm='on', hold=hold); P = Poser(sex, 'grip', base, modes)
    keys = circle(P, lambda q, b: dict(b, lean=q[0], ap=q[1] - q[0]), (70, 66), 'tips', 0); out.append(('Ring Plank Scapular Circles', MU.replace('co.5', 'co.8'), keys, base, dict(modes, rig='grip', gear=R.gear(half, -1.72)), [lower(4.2), fixed(), SAG]))
    return times, out
WRONG = {}


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve()
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; ring = R.archer.ring_mesh(); v, _, t, _, _ = ring.merged(); surface = build.surface; build.surface = lambda name: build.spread(v, t.reshape(-1, 3), .03) if name == 'ring-on-strap' else surface(name); ring.save(out / 'equipment', 'ring-on-strap')
    of = mistakes.of; mistakes.of = lambda e: WRONG[e['id']] if e['set'] == 'scapular' else of(e)
    for sex in ('male', 'female'):
        times, exercises = moves(sex)
        for name, muscles, keys, base, modes, wrong in exercises:
            lib.ex(name, muscles, keys, 6.4, times, base, flow=True, camera=(1, .30, .62), **modes); lib.ALL[-1]['set'] = 'scapular'; WRONG[lib.ALL[-1]['id']] = wrong; print(build.build((len(lib.ALL) - 1, sex)), flush=True)


if __name__ == '__main__': main()
