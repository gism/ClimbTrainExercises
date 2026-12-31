"""Builds the thirteen exercises on the campus board: ladders, double dynos, drops, switching hands, grabs and one-arm lunges, on big or small rungs and with the feet on.

    TALKTOFIT=/path/to/talktofit-3d-exercises APP=app/data RIGS=app/data/rigs OUT=out python3 tools/campus/build.py [name ...]

Uses the movement tools of talktofit-3d-exercises (commit bb23e63), the hands that open of tools/power and the half-crimp of tools/max-lift and tools/hangboard.
Needs numpy and scipy, and numba to be fast. Copy `clips` and `equipment` from OUT into app/data.

A movement is a row of phases for the height of the shoulders: pulls that speed the body up evenly, flights, and arms or legs that brake it evenly.
Everything runs at 1 / SLOW of the real speed. On the small rungs the hands are put on the edge afterwards: the fingers stay as they are on the rung, and
the hand turns over them at the knuckles together with the forearm."""
import importlib.util, json, os, struct, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, gear, lib, mistakes
from body import V, unit
from shapes import rounded_box, placed
def other(name, file): s = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
power = other('power', 'power/build.py')

M = mistakes.M; SLOW, G, RATE = 1.3, 9.81, 24
ease = lambda t: (t := np.clip(t, 0, 1)) * t * (3 - 2 * t)
# --- the board. Rung 1 is at FIRST, the others follow up along the board, which leans over the climber (who looks to z+)
LEAN = np.radians(15); UP, OUT_ = V(0, np.cos(LEAN), -np.sin(LEAN)), V(0, -np.sin(LEAN), -np.cos(LEAN)); HALF = .20
class Board:
    def __init__(self, first, space, big, feet=None, rungs=6): self.first, self.space, self.big, self.feet, self.rungs = first, space, big, feet, rungs
    def rung(self, r): return V(0, self.first, 0) + UP * self.space * (r - 1)
    def draw(self, g):
        S = g.S; R = np.stack([V(1, 0, 0), UP, np.cross(V(1, 0, 0), UP)], 1); off = .070 if self.big else .0; top = self.rung(self.rungs)[1] + .16; low = self.rung(1)[1] - .20 if self.feet is None else self.feet - .16; at = lambda x, y, d: self.rung(1) + UP * ((y - self.first) / np.cos(LEAN)) + OUT_ * d + V(x, 0, 0)
        box = lambda x, y, d, size, c, r=.006: placed(g.mesh, R, at(x, y, d) * S, lambda m: rounded_box(m, [0, 0, 0], [size[0], size[1] * S, size[2]], r, c))
        L = (top - low) / np.cos(LEAN); box(0, (top + low) / 2, -off - .012, (1.0, L, .024), 0xD2B48A)
        for s in (-1, 1):
            a, b = at(s * .42, low, -off - .055) * S, at(s * .42, top, -off - .055) * S; g.beam(a, b, .06); back = b[2] + 1.15; g.beam(V(s * .42, .05, back), at(s * .42, top - .35, -off - .055) * S, .06); g.beam(V(s * .42, .04, a[2] + .02), a, .06); g.box([s * .42, .025, (back + a[2]) / 2 - .1], [.08, .05, abs(back - a[2]) + .5])
        for r in range(1, self.rungs + 1):
            p = self.rung(r)
            if self.big:
                g.tube((p - V(.44, 0, 0)) * S, (p + V(.44, 0, 0)) * S, .0165, 0xB9824C)
                for x in (-.44, 0, .44): placed(g.mesh, R, (p + V(x, 0, 0) - OUT_ * off / 2) * S, lambda m: rounded_box(m, [0, 0, 0], [.030, .040, off * S + .030], .008, 0x8A5A34))
            else: placed(g.mesh, R, p * S + OUT_ * .0125 - UP * .011, lambda m: rounded_box(m, [0, 0, 0], [.90, .022, .027], .005, 0xB9824C))
        if self.feet is not None: placed(g.mesh, R, at(0, self.feet, .025 - off) * S, lambda m: rounded_box(m, [0, 0, 0], [.90, .040, .075], .008, 0x3D7EA6))
        if self.feet is None: g.box([0, .02, -.25], [1.5, .04, 1.5], 0x4F7FB5, .012)


# --- the rhythm
class Seq:
    """y: height of the shoulders. Each phase takes the hands along: {hand: (rung, start, end)} with start and end as shares of the phase."""
    def __init__(self, board, L=1, R=1, low=.50, one=None): self.B = board; self.at = dict(L=L, R=R); self.one = one; self.t = 0.; self.v = 0.; self.y = self.low(low); self.rows = []; self.moves = {'L': [], 'R': []}; self.phases = []; self.ground = []
    def height(self, r): return self.B.rung(r)[1]
    def low(self, d): return (max if self.one is None else lambda q: q[0])([self.height(self.at[k]) for k in (self.one or 'LR')]) - d
    def add(self, T, f, name, hands={}):
        self.phases.append((self.t, T, f, name))
        for k, (r, a, b) in hands.items(): self.moves[k].append((self.t + a * T, self.t + b * T, self.at[k], r)); self.at[k] = r
        self.t += T; self.y = f(T); return self
    def wait(self, T): y = self.y; return self.add(T, lambda t: y, 'hang')
    def glide(self, y1, T, hands={}, name='pull'): y0 = self.y; self.v = 0; return self.add(T, lambda t: y0 + (y1 - y0) * ease(t / T), name, hands)
    def pull(self, y1, v): y0 = self.y; T = 2 * (y1 - y0) / v; self.v = v; return self.add(T, lambda t: y0 + v / T * t * t / 2, 'pull')
    def fly(self, T, hands={}): y0, v0 = self.y, self.v; self.v = v0 - G * T; return self.add(T, lambda t: y0 + v0 * t - G * t * t / 2, 'air', hands)
    def brake(self, y1): y0, v0 = self.y, self.v; T = 2 * (y1 - y0) / v0; self.v = 0; return self.add(T, lambda t: y0 + v0 * t - v0 / T * t * t / 2, 'catch')
    # whole moves
    def dyno(self, up, reach=-.10, catch=.33, low=.49):
        """Both hands at once to the rung `up` higher."""
        r = self.at['L']; y0 = self.height(r) + reach; y1 = self.height(r + up) - catch; T = .24 + .055 * up; v = (y1 - y0 + G * T * T / 2) / T; return self.pull(y0, v).fly(T, dict(L=(r + up, 0, 1), R=(r + up, 0, 1))).brake(self.height(r + up) - low)
    def drop(self, low=.50, hands='LR'):
        r = self.at[hands[0]]; T = np.sqrt(2 * self.B.space * np.cos(LEAN) / G); self.v = 0; return self.fly(T, {k: (r - 1, 0, 1) for k in hands}).brake(self.height(r - 1) - low)
    def jump_down(self, r=1, stand=1.45, low=.50):
        """Lets go, lands on the feet, and jumps back up to rung r."""
        self.v = 0; T = np.sqrt(2 * (self.y - stand) / G); self.fly(T, {k: (None, 0, min(1, .38 / T)) for k in 'LR'}); a = self.t; self.brake(1.12).wait(.10)
        v = np.sqrt(2 * G * (self.height(r) - .53 - stand - .02)); self.pull(stand + .02, v); self.ground.append((a, self.t)); self.fly(v / G + .04, {k: (r, .05, 1) for k in 'LR'}); return self.glide(self.height(r) - low, .40, name='hang')


def sample(q, how):
    """Key poses of a whole round. how: dict(late, one)"""
    B = q.B; n = round(q.t * SLOW * RATE); T = np.arange(n) / n * q.t; Y = np.array([next(f(t - a) for a, d, f, _ in reversed(q.phases) if t >= a - 1e-9) for t in T]); name = [next(m for a, d, f, m in reversed(q.phases) if t >= a - 1e-9) for t in T]
    down = np.zeros(n); legs = np.zeros(n)
    for a, b in q.ground: legs = np.maximum(legs, ease((T - a + .16) / .16) * ease((b + .14 - T) / .14))
    pos, open_, air = {}, {}, {}
    ref = np.zeros((n, 3)); track = {}
    for k in 'LR':
        s = -1 if k == 'L' else 1; P = np.zeros((n, 4)); start = q.moves[k][0][2] if q.moves[k] else q.at[k]
        for i, t in enumerate(T):
            r, u, r2 = start, 0., None
            for a, b, r0, r1 in q.moves[k]:
                if t >= b: r = r1
                elif t >= a: r, r2, u = r0, r1, (t - a) / (b - a); break
            P[i] = [np.nan if r is None else r, u, np.nan if r2 is None else r2, 1 if u > 0 else 0]
        track[k] = P
    mean = np.zeros(n)
    for i in range(n):          # the middle of the rungs that are held, for how far the body is from the board
        z = []
        for k in (q.one or 'LR'):
            r, u, r2, m = track[k][i]; a = r if np.isfinite(r) else 1; b = r2 if np.isfinite(r2) else 1; z.append(a * (1 - ease(u)) + b * ease(u) if m else a)
        mean[i] = np.mean(z)
    ker = np.hanning(7); ker /= ker.sum(); wrap = lambda x: np.convolve(np.r_[x[-3:], x, x[:3]], ker, 'valid'); mean = wrap(mean); K = []
    for i, t in enumerate(T):
        hold = B.rung(mean[i]); d = Y[i] - hold[1]; f = ease((d + .58) / .34); feet = B.feet is not None; one = q.one
        late = .075 * (1 - f) if how.get('late') and name[i] in ('catch', 'hang', 'pull') else 0.
        g = legs[i]; z = hold[2] - .055 - .245 * f - (.10 if feet else 0 if B.big else .09); z = z * (1 - g) + (-.27) * g; y = Y[i] - late * (1 - g)
        k = dict(pin=V(0, y, z), lean=(-4 - 11 * f) * (1 - g), nod=-9 * f * (1 - g) + 4, phase={'hang': 0., 'pull': 1., 'air': 2., 'catch': 3.}[name[i]])
        side = 0.; hands = {}
        for h in 'LR':
            s = -1 if h == 'L' else 1; r, u, r2, m = track[h][i]; free = one and h != one; pin = V(0, y, z)
            loose = pin + V(s * .27, -.42, .16) if not free else pin + V(s * .30, -.36, .13)
            if free: p, o = loose, .75
            elif not m: p, o = (loose, .75) if not np.isfinite(r) else (B.rung(r) + V(s * HALF, 0, 0), 0.)
            else:
                a = loose if not np.isfinite(r) else B.rung(r) + V(s * HALF, 0, 0); b = loose if not np.isfinite(r2) else B.rung(r2) + V(s * HALF, 0, 0); w = ease(u); p = a * (1 - w) + b * w + OUT_ * np.sin(np.pi * u) * ((.085 if B.big else .12) if np.isfinite(r) and np.isfinite(r2) else .05) + (0 if np.isfinite(r) and np.isfinite(r2) else V(s * .34 * np.sin(np.pi * u), 0, 0))
                e = ease(u / .22) if np.isfinite(r) else 1; e2 = ease((1 - u) / .25) if np.isfinite(r2) else 1; o = min(e, e2) if np.isfinite(r) and np.isfinite(r2) else .75 * ease(u / .3) if np.isfinite(r) else min(.75 + .25 * ease(u / .4), ease((1 - u) / .2))
            hands[h] = p; k['pos' + h] = p; k['open' + h] = float(o)
            low = float(ease((y - .02 - p[1]) / .30)); th = V(-s, 0, 0) * (1 - low) + V(-s * .25, .25, 1) * low; k['thu' + h] = unit(th); k['el' + h] = unit(V(.62, -1, -.12) * (1 - low) + V(.5, -.2, -1) * low); on = not (free or m or not np.isfinite(r)); k['on' + h] = 1. if on else 0.
        if one: k['pin'] = k['pin'] + V((-1 if one == 'L' else 1) * (HALF - .13) , 0, 0) * (1 - g)
        K.append(k)
    # the body goes a little to the hand that holds
    if not q.one:
        x = np.array([(k['onR'] - k['onL']) for k in K]); ker = np.hanning(9); ker /= ker.sum(); x = np.convolve(np.r_[x[-4:], x, x[:4]], ker, 'valid')
        for k, a in zip(K, x): k['pin'] = k['pin'] + V(.045 * a, 0, 0); k['side'] = -5 * a; k['twist'] = -7 * a
    return K, legs


# --- legs
def leg_keys(K, legs, b, feet):
    """In the air they hang a little bent. On the floor the hips are as high as the shoulders allow, and the knees bend."""
    S = b.h / 1.82; l1, l2, foot = b.thigh / S, b.shin / S, b.p['ankleR'][1] / S; trunk = (b.p['shoulderR'][1] - b.p['hipR'][1]) / S
    for k, g in zip(K, legs):
        y = float(k['pin'][1]); air = dict(hf=0. + 2, kb=26., ap=28., lean=float(k['lean']))
        if g > 0:
            for _ in range(8):          # the lower the shoulders, the more the trunk leans
                short = max(0, trunk + l1 + l2 + foot - y - .005); lean = min(38, 62 * short); hip = y - trunk * np.cos(np.radians(lean)); d = min(hip - foot, (l1 + l2) * .998)
            back = .30 * short * np.sin(np.radians(lean)) + .02; D = min(np.hypot(d, back), (l1 + l2) * .999); knee = np.pi - np.arccos(np.clip((l1 * l1 + l2 * l2 - D * D) / (2 * l1 * l2), -1, 1)); tip = np.arccos(np.clip((l1 * l1 + D * D - l2 * l2) / (2 * l1 * D), -1, 1)) + np.arctan2(back, d); th = np.degrees(tip); kb = np.degrees(knee); lift = max(0, hip - foot - (l1 + l2) * .998)
            floor = dict(hf=th + lean, kb=kb, ap=th - kb + min(35, 160 * lift), lean=lean); air = {n: air[n] * (1 - g) + floor[n] * g for n in air}
        k.update(air)


# --- the exercises: name, muscles, board, rhythm
BIG = Board(2.30, .22, True); SMALL = Board(2.30, .22, False); FEET = Board(1.86, .175, True, feet=.60, rungs=5)
def ladder(B, top=5, T=.46):
    q = Seq(B); q.wait(.25); k = 'LR'
    for r in range(2, top + 1): q.glide(q.height(r) - .455, T, {k[r % 2]: (r, .30, .94)}); q.glide(q.height(r) - .495, .10, name='catch')
    q.glide(q.height(top) - .47, .40, {k[(top + 1) % 2]: (top, .15, .85)}); return q.wait(.12).jump_down()
def dynos(B, top=4):
    q = Seq(B); q.wait(.30)
    for r in range(1, top): q.dyno(1)
    return q.wait(.15).jump_down()
def drops(B):
    q = Seq(B, 2, 2, .42); q.wait(.20)
    for r in (2, 3): q.glide(q.height(r) - .30, .36); q.drop().dyno(2, -.03, .36, .46)
    return q.wait(.15).jump_down(2, low=.42)
def switches(B):
    q = Seq(B, 2, 1, .56); low = q.y
    for a, b in ((1, 2), (2, 1)): T = .30; q.pull(q.height(1) - .06, G * T / 2); q.fly(T, dict(L=(a, 0, 1), R=(b, 0, 1))); q.brake(low)
    return q
def grabs(B):
    q = Seq(B, 1, 1); q.wait(.30)
    for h, o in (('L', 'R'), ('R', 'L')):
        q.glide(q.height(1) - .16, .46, {h: (2, .34, .95)}); q.glide(q.height(1) - .20, .10, name='catch'); q.glide(q.height(1) - .02, .46, {h: (3, .30, .95)}); q.glide(q.height(1) - .05, .12, name='catch').wait(.22); q.jump_down().wait(.15)
    return q
def lunge(B):
    q = Seq(B, 2, 1, .44, one='L'); q.wait(.35); q.glide(q.height(2) - .28, .55); q.drop(.49, 'L'); T = .27; y0, y1 = q.height(1) - .15, q.height(2) - .34; v = (y1 - y0 + G * T * T / 2) / T; q.pull(y0, v); q.fly(T, dict(L=(2, 0, 1))); q.brake(q.height(2) - .47); return q.glide(q.height(2) - .44, .25, name='hang')
def feet_ladder(B, T=.46, back=.62, top=4):
    q = Seq(B); q.wait(.2); k = 'LR'
    for r in range(2, top + 1): q.glide(q.height(r) - .465, T, {k[r % 2]: (r, .30, .94)}); q.glide(q.height(r) - .490, .10, name='catch')
    q.wait(.25)
    for h, r in [(k[t % 2], max(t - 2, 1)) for t in range(top, 1, -1)]: q.glide(q.height(max(r, q.at[k[1 - k.index(h)]])) - .485, back, {h: (r, .15, .80)}, 'hang')
    return q.glide(q.height(1) - .50, .15, name='hang')
def feet_dynos(B, top=3):
    q = Seq(B); q.wait(.25)
    for r in range(1, top): q.dyno(1, -.23, .44)
    q.wait(.25)
    for r in range(top, 1, -1): q.glide(q.height(r) - .32, .34, name='hang'); q.drop()
    return q.glide(q.height(1) - .50, .15, name='hang')
MOVES = {
    'Campus Ladder, Big Rungs': ('la bi.8 ub.8 fa.6 rd.4 co.4', BIG, ladder), 'Campus Ladder, Small Rungs': ('fa la.9 bi.8 ub.7 co.4', SMALL, ladder),
    'Campus Double Dyno, Big Rungs': ('la bi.8 ub.8 fa.7 co.4', BIG, dynos), 'Campus Double Dyno, Small Rungs': ('fa la.9 bi.8 ub.7 co.4', SMALL, dynos),
    'Campus Drop Double Dyno, Jugs': ('la bi.9 ub.8 fa.8 co.4', BIG, drops), 'Campus Drop Double Dyno, Small Rungs': ('fa la.9 bi.9 ub.7 co.4', SMALL, drops),
    'Campus Switch-Hands, Jugs': ('la bi.9 ub.7 fa.7 co.4', BIG, switches), 'Campus Switch-Hands, Small Rungs': ('fa la.9 bi.9 ub.7 co.4', SMALL, switches),
    'Campus Grabs': ('la fa.9 bi.9 ub.8 co.5', SMALL, grabs), 'Campus One-Arm Lunge': ('fa la.9 bi.9 ub.7 co.6 ob.5', SMALL, lunge),
    'Campus Ladder, Feet On': ('la bi.8 ub.7 fa.7 co.6', FEET, feet_ladder), 'Campus Ladder, Feet On for Time': ('fa la.8 bi.8 ub.7 co.6', FEET, lambda B: feet_ladder(B, .62, .62)), 'Campus Double Dyno, Feet On': ('la bi.8 ub.8 fa.7 co.6', FEET, feet_dynos)}


def hold(k, sw, p): return V(*p['pos' + k]) * p['S'], unit(V(*p['thu' + k]))
def steps(B):
    def f(k, sw, p): s = -1 if k == 'L' else 1; q = B.rung(1) + UP * ((B.feet - B.first) / np.cos(LEAN)) + OUT_ * (-.070 + .055); return V(s * .15, q[1] + .022, q[2] - .075) * p['S'], unit(V(0, 1, -.10)), unit(V(s * .18, 0, 1))
    return f
def keys(name, b, small=None, **how):
    _, B, rhythm = MOVES[name]; K, legs = sample(rhythm(B), how); leg_keys(K, legs, b, B.feet)
    if B.feet is not None:
        for k in K: rise = (float(k['pin'][1]) - 1.36) / .52; k.update(lean=-20 - 6 * rise, nod=6, kn=V(1, .35, .5), hf=0, kb=5, ap=0)
    if small is not None:          # the hand joint is below the edge
        for k in K:
            for s in 'LR': k['pos' + s] = k['pos' + s] - small * float(ease(1 - (0 if k['on' + s] else k['open' + s])))
    return K, legs
def spoil(name, b, small, **how):
    def f(K, w):
        for k, a in zip(K, keys(name, b, small, **how)[0]): k.update({n: v for n, v in lib.spread_(a).items()})
    return f
def swinging(K, w):
    n = len(K); q = 2 * np.pi * max(1, round(n / RATE / 2.2)) / n; g = [float(k['phase_g']) for k in K]
    for i, k in enumerate(K): a = np.sin(q * i) * (1 - g[i]); k['lean'] = float(k['lean']) + 15 * a; k['pin'] = V(*k['pin']) + V(0, 0, -.03 * abs(a)); [k.update({'hf' + s: float(k['hf' + s]) + 14 * a}) for s in 'LR']
def kicking(K, w):
    x = 0.; amount = []
    for k in K: x += ((1. if k['phase'] in (1., 2.) and k['phase_g'] < .05 else 0.) - x) * .35; amount.append(x * (1 - float(k['phase_g'])))
    for k, x in zip(K, amount): k['lean'] = float(k['lean']) - 6 * x; [k.update({'hf' + s: float(k['hf' + s]) + 24 * x, 'kb' + s: float(k['kb' + s]) + 58 * x}) for s in 'LR']
def away(K, w):
    for k in K: a = 1 - .75 * float(np.clip((float(k['pin'][1]) - 1.36) / .45, 0, 1)); k['lean'] = float(k['lean']) + 24 * a; k['pin'] = V(*k['pin']) + V(0, -.03, -.03 * a)
lib.spread_ = __import__('flow').spread


# --- the half-crimp on the small rungs
def lifts(kept=[]):
    if not kept: own = sys.modules.pop('rig'); kept.append(other('maxlift', 'max-lift/build.py')); sys.modules['rig'] = own          # another module of that name
    return kept[0]
class Crimp:
    def __init__(self, sex):
        L = self.L = lifts(); self.arm = sys.modules['arm']; self.F = F = L.G; self.sex = sex; _, H, self.J, self.names, _ = F.body(sex); self.H = H; from scipy.spatial.transform import Rotation as Rn; self.Rn = Rn
        pose, up, deep, mid, yaw, on, roll = L.crimp(H); self.pose, self.mid = pose, mid; self.local = {s: Rn.from_euler('y', -g * yaw, degrees=True).as_matrix() @ F.rz(-g * roll) for s, g in (('L', -1), ('R', 1))}; base = np.diag([-1., 1, -1]); self.yaw = yaw; k = H.k['L']; self.grid = np.arange(-70, 71, 5.); self.at = []
        for phi in self.grid:          # where the pads are, seen from the hand joint, when the forearm leans phi and the knuckles make up for it
            P = H.points(self.bent(phi)) @ (F.rx(phi) @ base @ self.local['L']).T; pads = [P[(k['own'] == i) & (k['W'][:, 3 + 3 * i] > .8)] for i in range(4)]; self.at.append([0, np.mean([np.percentile(p[:, 1], 6) for p in pads[:3]]), max(p[:, 2].max() for p in pads)])
        self.at = np.array(self.at); print('   crimp', sex, 'pads at', self.at[len(self.grid) // 2].round(3), 'yaw', yaw, 'roll', roll)
    def bent(self, phi): return dict(self.pose, bend=[[a[0] - np.clip(phi, -45, 45), a[1], a[2]] for a in self.pose['bend']])
    def offset(self, phi): return np.array([np.interp(phi, self.grid, self.at[:, j]) for j in range(3)])
    def finish(self, path, tracks, S):
        """Turns a clip with open hands into one with the half-crimp. tracks: for each key pose and hand the middle of the rung edge, how open the hand is, and if it holds."""
        F, H, Rn = self.F, self.H, self.Rn; C = self.arm; _, CG = C.consts(self.sex, False); _, CP = C.consts(self.sex, True)
        raw = path.read_bytes(); st = struct.unpack('<I', raw[4:8])[0]; h = json.loads(raw[8:st]); parts = {k: raw[st + o:st + o + n] for k, (o, n) in h.pop('layout').items()}; J, names = self.J, self.names; ix = J.index; fr = lambda a, n: np.stack([unit(a), unit(n), np.cross(unit(a), unit(n))], 1); worst = 0; cache = {}
        for mode in set(h['paths'].values()):
            A = np.frombuffer(parts[mode], '<f4').reshape(-1, len(J), 3, 4).astype(float); B = np.zeros((len(A), len(names), 3, 4)); B[:, :len(J)] = A
            for s, g in (('L', -1), ('R', 1)):
                S0, E0 = CG[s][:2]; Op = CP[s][3]; axis = unit(Op - E0); edge, open_, on = (np.array([interp_row(tracks[s][q], i / max(1, len(A) - 1)) for i in range(len(A))]) for q in ('edge', 'open', 'on'))
                for i in range(len(A)):
                    U, F0, Gk = A[i, ix('upper' + s)], A[i, ix('fore0' + s)], A[i, ix('grip' + s)]; ap = F.ap; Sh, E, W = ap(U, S0), ap(U, E0), Gk[:, 3].copy(); l1, l2 = np.linalg.norm(E - Sh), np.linalg.norm(W - E); E2, W2, RF = E, W, np.eye(3); w = on[i]; G1 = Gk[:, :3]
                    for _ in range(4):
                        y = G1[:, 1]; phi = float(np.degrees(np.arctan2(y[2], y[1]))) if w > 0 else 0.
                        if w <= 0: break
                        goal = W * (1 - w) + (edge[i] * S - self.offset(phi)) * w; v = goal - Sh; d = min(np.linalg.norm(v), (l1 + l2) * .9995); worst = max(worst, (np.linalg.norm(v) - d) * w if mode == 'good' else 0); a = unit(v); pole = E - Sh; pole = unit(pole - (pole @ a) * a); ca = (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d); E2 = Sh + a * l1 * ca + pole * l1 * np.sqrt(max(0, 1 - ca * ca)); W2 = Sh + a * d; n0, n1 = np.cross(E - Sh, W - E), np.cross(E2 - Sh, W2 - E2); RU = fr(E2 - Sh, n1) @ fr(E - Sh, n0).T; RF = fr(W2 - E2, n1) @ fr(W - E, n0).T; G1 = RF @ Gk[:, :3]
                    if w > 0:
                        r = RU @ U[:, :3]; B[i, ix('upper' + s)] = np.c_[r, Sh - r @ S0]
                    t = float(ease(1 - open_[i])); turn = -g * self.yaw * t
                    for c, q in enumerate((0, .42, .84)): f = A[i, ix(f'fore{c}{s}')]; r = RF @ f[:, :3] @ Rn.from_rotvec(axis * np.radians(turn * q)).as_matrix(); B[i, ix(f'fore{c}{s}')] = np.c_[r, E2 - r @ E0]
                    loc = Rn.from_euler('y', turn, degrees=True).as_matrix() @ F.rz(-g * 10 * t); hand = np.c_[G1 @ loc, W2]; B[i, ix('grip' + s)] = hand; T = H.turns(F.between(F.REST, self.bent(phi * w), t))
                    if s == 'R': T = T * np.array([[1, -1, -1, -1], [-1, 1, 1, 1], [-1, 1, 1, 1]])
                    for k, nme in enumerate(F.FINGER): B[i, names.index(nme + s)] = F.mul(hand, T[k])
            parts[mode] = B.astype('<f4').tobytes()
        ref = json.loads(json.dumps(self.L.clip_head(f'{F.APP}clips/hangboard-hang-sloper-{self.sex}.bin'))); h['rig'] = f'body-palm-fingers-{self.sex}'; h['rigHash'] = ref['rigHash']; layout, out = {}, b''
        for k, x in parts.items(): layout[k] = [len(out), len(x)]; out += x + b'\0' * (-len(x) % 4)
        text = json.dumps({**h, 'layout': layout}, separators=(',', ':')).encode(); st = -(-(8 + len(text)) // 16) * 16; path.write_bytes(b'TTF1' + struct.pack('<I', st) + text.ljust(st - 8) + out); print(f'   hands on the rungs, farthest reach {1000 * worst:.0f} mm short')
def interp_row(X, t): x = t * (len(X) - 1); i = min(int(x), len(X) - 2); return X[i] * (1 - (x - i)) + X[i + 1] * (x - i)


WRONG = {}
def main():
    out = Path(os.environ.get('OUT', 'out')).resolve(); rigs = Path(os.environ['RIGS']); want = sys.argv[1:]
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; build.FPS = 2 * RATE; of = mistakes.of; mistakes.of = lambda e: WRONG[e['id']] if e['set'] == 'campus' else of(e)
    for sex in ('male', 'female'):
        crimp = Crimp(sex) if any(not MOVES[n][1].big for n in want or MOVES) else None
        for name in want or MOVES:
            muscles, B, _ = MOVES[name]; rig = 'grip' if B.big else 'palm'; b = build.body(rig, sex)[0]; S = b.h / 1.82; small = None if B.big else crimp.offset(0) / S * V(0, 1, 1) + V(0, 0, 0); K, legs = keys(name, b, small)
            for k, g in zip(K, legs): k['phase_g'] = float(g)
            feet = B.feet is not None; modes = dict(leg='on', step=steps(B)) if feet else dict(leg='fk')
            lib.ex(name, muscles, K, len(K) / RATE, None, dict(ha=3, kb=5), flow=True, arm='on', hold=hold, root='pin', at='shoulders', rig=rig, gear=B.draw, camera=(1, .06, -.75), fast=200, **modes); e = lib.ALL[-1]; e['set'] = 'campus'
            WRONG[e['id']] = [M('straight', 'Catching the rung with straight arms', 'elbows', 'home', spoil(name, b, small, late=True)), M('away', 'Hips hang away from the board', 'hips', 'home', away) if feet else M('swing', 'Body swings', 'hips', 'home', swinging), M('shrug', 'Shoulders creep up to the ears', 'shoulders', 'home', mistakes.add(1, 1, sh=(.006, .055, .008))) if feet else M('kick', 'Legs kick to help', 'hips', 'home', kicking)]
            CLIP.clear(); print(build.build((len(lib.ALL) - 1, sex)), flush=True); path = out / f"clips/{e['id']}-{sex}.bin"
            if B.big: power.opened(path, K, rigs)
            else:
                plain, _ = keys(name, b); loop = [*plain, plain[0]]; mid = CLIP['dz']
                crimp.finish(path, {s: dict(edge=np.array([k['pos' + s] + V(0, 0, mid / S - .001) for k in loop]), open=np.array([k['open' + s] for k in loop]), on=np.array([float(ease((1 - k['open' + s]) / .5)) if not k['on' + s] else 1. for k in loop])) for s in 'LR'}, S)


CLIP = {}
def noted(self, dz, old=gear.Gear.shift): CLIP.setdefault('dz', dz); old(self, dz)
gear.Gear.shift = noted          # the builder moves everything over the middle of the floor: how far


if __name__ == '__main__': main()
