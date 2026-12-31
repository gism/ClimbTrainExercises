"""Builds the push-ups and dips on gymnastics rings: ring-push-up, ring-revolver-push-up, ring-pseudo-planche-push-up, ring-bulgarian-push-up,
ring-archer-push-up, ring-dip, ring-bulgarian-dip, ring-archer-dip, ring-dip-turned-out and ring-support-turned-out.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/ring-press/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63) and the ring of tools/archer. Needs numpy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data.

The straps keep their length: a hand that goes away from under the beam also goes up. A pose says where the hands are, how far they are turned,
and either how high the shoulders are over the hands or that the arms are straight. The slope of the body follows from that."""
import importlib.util, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, flow, lib, mistakes
from body import V, unit, rot
_ = importlib.util.spec_from_file_location('archer', Path(__file__).resolve().parents[1] / 'archer/build.py'); archer = importlib.util.module_from_spec(_); _.loader.exec_module(archer)

# Metres for a body of 1.82 m, everything grows and shrinks with the body. The face looks to +z, or the head points there.
BEAM = 2.75                     # the straps hang from here
FLOOR_RING, HIP_RING = .115, 1.02          # height of the hands: rings 10 cm over the floor, and at the hips
SOFT = .994                     # a straight arm is this share of its full length
M = mistakes.M


# --- hands and rings
def hold(half, high):
    """fl: the hand is so far out from under its strap, sw: so far to the front. tn: how far the hand is turned out, in degrees, 0 is neutral."""
    def at(k, sw, p):
        s = -1 if k == 'L' else 1; x, z = float(p['fl' + k]), float(p['sw' + k]); a = np.radians(float(p.get('tn' + k, 0)))
        return place(half, high, s, x, z) * p['S'], V(s * np.sin(a), 0, np.cos(a))
    return at
def place(half, high, s, x, z): return V(s * (half + x), BEAM - np.sqrt((BEAM - high) ** 2 - x * x - z * z), z)


def lean(g, k, places):
    """The forearm goes up through the ring and pushes it to the side. How far the ring tips around the hand in every key pose, in degrees: as little as
    possible, and always to the outside of the arm."""
    part = flow.skin_part(g.b, ('grip' + k, 'fore0' + k, 'fore1' + k, 'fore2' + k, 'upper' + k), 3); A = np.arange(0, 64, 2.); need = {}
    for side in ((1,) if k == 'L' else (-1,)):
        out = []
        for i, (R, p) in enumerate(places):
            q = (part.pose(g.M[i]) - p) @ R; q = q[(np.linalg.norm(q, axis=1) < .34) & (q[:, 1] > .050)]; best = A[-1]
            for a in A:
                x, y, z = (q @ rot(V(0, 0, 1), side * a)).T; away = np.hypot(y - archer.MIDDLE, z); on = (abs(away - archer.MIDDLE) < archer.THICK + .003) | ((abs(z) < .022) & (y > 2 * archer.MIDDLE))
                if not on.any() or (side * x[on]).min() > archer.THICK - .002: best = a; break
            out.append(best)
        need[side] = np.array(out)
    d = need[side]; n = len(d); d = np.max([np.roll(d, j) for j in (-1, 0, 1)], 0); f = np.hanning(7)[1:-1]; f /= f.sum(); d = sum(f[j + 2] * np.roll(d, j) for j in range(-2, 3)); print('     ', k, 'ring tips', round(d.min()), '..', round(d.max()), 'side', side); return side * d


def gear(half, front):
    """front: how far the posts are to the front. They stand behind the back, or behind the feet."""
    def g_(g):
        S = g.S; wide, far, top, way = .66, front * S, BEAM * S, np.sign(front)
        for s in (-1, 1): g.box([s * wide, .025, far - way * .42], [.08, .05, 1.5]); g.beam([s * wide, 0, far], [s * wide, top + .035, far], .07); g.beam([s * wide, top, far], [s * wide, top, -way * .12], .07); g.beam([s * wide, top - .50, far - way * .02], [s * wide, top - .02, far - way * .50], .05)
        for z in (far, 0): g.beam([-wide, top, z], [wide, top, z], .07)
        for k in 'LR':
            pivot = V((-1 if k == 'L' else 1) * half, BEAM, 0) * S; seen = {}
            def straight(i, k=k, pivot=pivot):
                """The ring in line with its strap."""
                p = np.array(g.grip(k, i)); u = unit(pivot - p); w = g.across(k, i); w = w if w[2] > 0 else -w; w = unit(w - u * (w @ u)); return np.stack([np.cross(u, w), u, w], 1), p
            def at(i, k=k, straight=straight, seen=seen):
                if id(g.M) not in seen: seen[id(g.M)] = lean(g, k, [straight(j) for j in range(g.n)])
                R, p = straight(i); return R @ rot(V(0, 0, 1), seen[id(g.M)][i]), p
            g.carry('ring-on-strap', at); g.move(1, .005, .030, archer.STRAP, lambda i, f=at: (lambda R, p: p + R @ V(0, 2 * archer.MIDDLE + .08, 0))(*f(i)), lambda i, q=pivot: q)
    return g_


# --- poses
def middle(f, w, M_, pose): return (w['shoulderL'] + w['shoulderR']) / 2
def solve(f, a, b):
    """Where f is 0"""
    fa = f(a); assert fa * f(b) < 0, (fa, f(b))
    for _ in range(22): m = (a + b) / 2; a, b = (m, b) if f(m) * fa > 0 else (a, m)
    return (a + b) / 2


class Poser:
    """Solves key poses on one body."""
    def __init__(self, sex, half, high, base, modes):
        self.b = build.body('grip', sex)[0] if isinstance(build.body('grip', sex), tuple) else build.body('grip', sex); self.half, self.high, self.base, self.modes = half, high, base, modes; self.S = self.b.h / 1.82; self.arm = (self.b.arm + np.linalg.norm(self.b.grip['R'])) / self.S
    def look(self, key):
        """Shoulders of a key pose, in the metres of the script."""
        f = flow.Flow(self.b, dict(base=self.base, keys=[key], times=[0], flow=True, modes=dict(self.modes, arm='on', hold=hold(self.half, self.high))), 1); _, w, _ = f.run(); f.girdle = {}; return {k: w[0]['shoulder' + k] / self.S for k in 'LR'}
    def hand(self, key, k): return place(self.half, self.high, -1 if k == 'L' else 1, float(key.get('fl' + k, key.get('fl', 0))), float(key.get('sw' + k, key.get('sw', 0))))
    def press(self, key, up=None, a=50., b=96.):
        """The slope of a push-up. up: the shoulders are so far over the working hand, None: the arm is straight. The feet stay where they are."""
        k = 'R'; tilt = lambda t: dict(key, lean=t, ap=66 - t)
        f = (lambda t: np.linalg.norm(self.look(tilt(t))[k] - self.hand(key, k)) - SOFT * self.arm) if up is None else (lambda t: self.look(tilt(t))[k][1] - self.hand(key, k)[1] - up)
        return tilt(solve(f, a, b))
    def dip(self, key, up=None):
        """The height of a dip: the middle of the shoulders is at `pin`."""
        k = 'R'; at = lambda y: dict(key, pin=(key['pin'][0], y, key['pin'][2])); h = self.hand(key, k)
        f = (lambda y: np.linalg.norm(self.look(at(y))[k] - h) - SOFT * self.arm) if up is None else (lambda y: self.look(at(y))[k][1] - h[1] - up)
        return at(solve(f, h[1] + .02, h[1] + .75))
    def out(self, key, back):
        """The other arm (L) straight out to the side: its hand is `back` behind the shoulder and as high as the strap wants it."""
        s = self.look(key)['L']; z = s[2] - back; reach = np.sqrt((SOFT * self.arm) ** 2 - back ** 2)
        def f(x): h = place(self.half, self.high, -1, x, z); return np.hypot(h[0] - s[0], h[1] - s[1]) - reach
        return dict(key, flL=solve(f, -.05, 1.0), swL=z)


# --- the mistakes
def legs(K, w):
    for k in K:
        for s in 'LR': k['hf' + s] = float(k['hf' + s]) + 42
def helps(K, w):
    """The straight arm (its hand is far out) bends."""
    for k in K[1:]:
        for s, o in ('LR', 'RL'):
            if float(k['fl' + s]) > float(k['fl' + o]) + .12: k['fl' + s] = float(k['fl' + s]) * .45 + float(k['fl' + o]) * .55; k['el' + s] = V(.35, .55, -1)
def closed(K, w):
    for k in K: k['tnL'] = k['tnR'] = -20.
def early(K, w):
    for k in K[1:]: k['tnL'] = k['tnR'] = 0.
def soft(K, w):
    for k in K: k['pin'] = V(k['pin'][0], k['pin'][1] - .055, k['pin'][2]); k['elL'] = k['elR'] = V(.8, .1, -1)
def away(K, w):
    for k in K[1:]:
        for s in 'LR': k['fl' + s] = float(k['fl' + s]) + .17; k['el' + s] = V(1, .4, -.35)
def upright(K, w):
    d = K[0]['pin'][2]
    for k in K: k['pin'] = V(k['pin'][0], k['pin'][1], k['pin'][2] - .19)
SAG = M('sag', 'Hips sag', 'hips', 'side', mistakes.add(1, 1, lean=-10, hf=-18, nod=-5)); PIKE = M('pike', 'Hips are too high', 'hips', 'side', mistakes.add(1, 1, lean=12, hf=23))
PHALF = mistakes.half('Only half of the way down', 'chest', .5, 'side'); DHALF = mistakes.half('Only half of the way down', 'elbows', .5, 'side'); SHRUG = mistakes.shrug(.045, .7, 'Shoulders creep up to the ears')
WIDE = M('wide', 'Hands drift away from the body', 'elbows', 'home', away); BENT = M('bent', 'Straight arm bends and helps', 'elbows', 'home', helps); LEGS = M('legs', 'Legs swing to the front', 'hips', 'side', legs)
CLOSED = M('turn', 'Hands turn in, the straps lean on the arms', 'wrists', 'front', closed); EARLY = M('turn', 'Hands turn back to neutral', 'wrists', 'front', early); SOFT_ = M('soft', 'Elbows stay bent', 'elbows', 'home', soft); BEHIND = M('behind', 'Shoulders stay over the hands', 'shoulders', 'side', upright)


# --- the movements
UPDOWN, HOLD2 = (.05, .44, .52, .92), dict(seconds=5.0, times=[(0, 0), (.12, 0), (.32, 1), (.72, 1), (.92, 0), (1, 0)])
TURNS = dict(seconds=8.0, times=[(0, 0), (.03, 0), (.21, 1), (.27, 1), (.45, 0), (.53, 0), (.71, 2), (.77, 2), (.95, 0), (1, 0)])
LOW, NARROW = -.075, (-.05, .75, -1)     # the hands and elbows at the bottom of a push-up
IN, OUT_ = (.45, .25, -1), (-.10, .1, -1)              # where the elbows look with neutral and with turned-out hands
def both(**d): return {n + k: v for n, v in d.items() for k in 'LR'}
def swap(k):
    m = lib.mirror(k); m.update({n + a: k[n + b] for n in ('tn',) for a, b in ('LR', 'RL') if n + b in k}); return m


def pushups(sex):
    half, x = .40, -.135; toes = -1.36; base = dict(pin=(0, 0, toes), hf=0, kb=3, ha=2.5, nod=-10); modes = dict(root='pin', at='tips', leg='fk'); P = Poser(sex, half, FLOOR_RING, base, modes)
    how = lambda keys, wrong, **k: dict(half=half, high=FLOOR_RING, base=base, modes=modes, front=-1.72, keys=keys, wrong=wrong, camera=(1, .32, .62), **k)
    top = P.press(dict(both(fl=x, sw=0., tn=45., el=OUT_), sh=(-.008, 0, .022))); squeeze = dict(sh=(-.012, 0, -.020))
    low = P.press({**both(fl=LOW, sw=-.03, tn=0., el=NARROW), **squeeze}, .135)
    intop = P.press(dict(both(fl=x, sw=0., tn=-45., el=(1, .1, -.35)), sh=(-.008, 0, .022))); rlow = P.press({**both(fl=LOW, sw=-.03, tn=45., el=NARROW), **squeeze}, .135)
    wide = P.press({**both(fl=.150, sw=.02, tn=0., el=(1, .75, -.25)), **squeeze}, .125)
    far = {**base, 'pin': (0, 0, toes + .20)}; ptop = P.press({**both(fl=x, sw=-.03, tn=45., el=OUT_), 'pin': far['pin'], 'sh': (-.008, 0, .022)}); plow = P.press({**both(fl=x + .01, sw=-.10, tn=45., el=(.10, .6, -1)), 'pin': far['pin'], **squeeze}, .15)
    a = P.press({**both(fl=LOW, sw=-.02, tn=0., el=NARROW), **squeeze}, .155); a = P.out(a, .03); a.update(elL=(.25, .6, -1), tnL=0.)
    return (('Ring Push-Up', 'ch tr.8 fd.7 co.5', how([top, low], [SAG, WIDE, PHALF], seconds=4.0, times=UPDOWN)),
            ('Ring Revolver Push-Up', 'ch tr.8 fd.7 co.5', how([intop, rlow], [SAG, EARLY, PHALF], seconds=4.2, times=UPDOWN)),
            ('Ring Pseudo Planche Push-Up', 'fd ch.9 tr.8 bi.4 co.6', how([ptop, plow], [BEHIND_P(), EARLY, SAG], seconds=4.2, times=UPDOWN)),
            ('Ring Bulgarian Push-Up', 'ch fd.8 tr.6 co.5', how([top, wide], [SAG, PHALF, SHRUG], seconds=4.2, times=UPDOWN)),
            ('Ring Archer Push-Up', 'ch tr.8 fd.8 ob.4 co.6', how([top, a, swap(a)], [BENT, SAG, PHALF], **TURNS)))
def BEHIND_P():
    def f(K, w):
        for k in K: k['pin'] = V(k['pin'][0], k['pin'][1], k['pin'][2] - .19)
    return M('behind', 'Shoulders stay over the hands', 'shoulders', 'side', f)


def dips(sex):
    half, x = .42, -.145; base = dict(hf=2, kb=88, ha=2, hr=0, ap=24, nod=-2); modes = dict(root='pin', at=middle, leg='fk'); P = Poser(sex, half, HIP_RING, base, modes)
    how = lambda keys, wrong, **k: dict(half=half, high=HIP_RING, base=base, modes=modes, front=-1.02, keys=keys, wrong=wrong, camera=(.95, .16, .85), **k)
    down = dict(sh=(0, -.020, 0)); top = P.dip({**both(fl=x, sw=0., tn=45., el=OUT_), 'pin': (0, 0, .02), 'lean': 2, **down}); neutral = P.dip({**both(fl=x, sw=0., tn=0., el=IN), 'pin': (0, 0, .02), 'lean': 2, **down})
    low = P.dip({**both(fl=x + .015, sw=-.01, tn=0., el=(-.15, .3, -1)), 'pin': (0, 0, .075), 'lean': 13, **down}, .215)
    wide = P.dip({**both(fl=.075, sw=0., tn=0., el=(1, .15, -.12)), 'pin': (0, 0, .015), 'lean': 5, **down}, .275)
    turned = P.dip({**both(fl=x + .035, sw=0., tn=45., el=(-.25, .3, -1)), 'pin': (0, 0, .070), 'lean': 13, **down}, .215)
    a = P.dip({**both(fl=x + .015, sw=0., tn=0., el=(-.15, .3, -1)), 'pin': (0, 0, .055), 'lean': 9, **down}, .235); a = P.out(a, .03); a.update(elL=(.25, .4, -1))
    return (('Ring Dip', 'ch tr.9 fd.6', how([top, low], [DHALF, SHRUG, LEGS], seconds=4.0, times=UPDOWN)),
            ('Ring Bulgarian Dip', 'ch tr.8 fd.8 co.3', how([top, wide], [DHALF, SHRUG, LEGS], seconds=4.2, times=UPDOWN)),
            ('Ring Archer Dip', 'ch tr.9 fd.7 ob.4 co.5', how([top, a, swap(a)], [BENT, SHRUG, LEGS], **TURNS)),
            ('Ring Dip Turned Out', 'ch tr.9 fd.7 bi.5', how([top, turned], [EARLY, DHALF, LEGS], seconds=4.0, times=UPDOWN)),
            ('Ring Support Turned Out', 'tr fd.5 bi.5 la.4 co.4', how([neutral, top], [SOFT_, SHRUG, LEGS], **HOLD2)))
HOW = {}


def add(name, muscles, how):
    lib.ex(name, muscles, how['keys'], how['seconds'], how['times'], how['base'], hold=hold(how['half'], how['high']), arm='on', rig='grip', gear=gear(how['half'], how['front']), camera=how['camera'], **how['modes']); lib.ALL[-1]['set'] = 'ring-press'; HOW[lib.ALL[-1]['id']] = how


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve()
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; ring = archer.ring_mesh(); v, _, t, _, _ = ring.merged(); surface = build.surface; build.surface = lambda name: build.spread(v, t.reshape(-1, 3), .03) if name == 'ring-on-strap' else surface(name); ring.save(out / 'equipment', 'ring-on-strap')
    of = mistakes.of; mistakes.of = lambda e: HOW[e['id']]['wrong'] if e['set'] == 'ring-press' else of(e); only = os.environ.get('ONLY', '')
    for sex in ('male', 'female'):
        for group in (pushups, dips):
            for name, muscles, how in group(sex):
                if only in name: add(name, muscles, how); print(build.build((len(lib.ALL) - 1, sex)), [round(float(k['lean'])) for k in how['keys']], flush=True)


if __name__ == '__main__': main()
