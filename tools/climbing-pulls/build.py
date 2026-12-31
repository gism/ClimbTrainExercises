"""Builds the front lever row (advanced tuck and full), the rope climb, the Bachar ladder and the compression squeeze with a big ball.

    TALKTOFIT=/path/to/talktofit-3d-exercises RIGS=app/data/rigs OUT=out python3 tools/climbing-pulls/build.py [name ...]

Uses the movement tools of talktofit-3d-exercises (commit bb23e63), the balance of tools/front-lever, the rhythm of tools/campus and the hands that open of tools/power.
Needs numpy, and numba to be fast. Copy `clips` and `equipment` from OUT into app/data."""
import importlib.util, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, flow, lib, mistakes
import sets.l_pulls as pulls
from body import V, unit
from gear import BLUE
def other(name, file): s = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
lever, C, palms = other('lever', 'front-lever/build.py'), other('campus', 'campus/build.py'), other('palms', 'holds-and-tempo/build.py')
M, add, SET, RATE = mistakes.M, mistakes.add, 'climbing-pulls', 24
def whole(k): return {**{n + s: v for n, v in flow.SIDED.items() for s in 'LR'}, **flow.ONE, **flow.spread(k)}
def new(*a, **k): lib.ex(*a, **k); return lib.ALL.pop()
SHRUG = mistakes.shrug(.045, 0., 'Shoulders creep up to the ears')


# --- front lever row: the balance stays the same, the bar comes to the body
def row(sex, name, stage):
    way = [(lever.HANG, 0, 0), (lever.HANG, 0, .4), (lever.TUCK, 0, 1.6), (stage, 0, .9)] + [(stage, a, t) for _ in range(2) for a, t in ((0, .35), (1, 1.1), (1, .5), (0, 1.5))] + [(stage, 0, .3), (lever.TUCK, 0, .9), (lever.HANG, 0, 1.6), (lever.HANG, 0, .3)]; T = np.cumsum([t for *_, t in way]); n = round(T[-1] * 12); K = []
    for t in np.arange(n) * T[-1] / n:
        i = min(int(np.searchsorted(T, t, 'right')) - 1, len(way) - 2); q = lever.ease((t - T[i]) / max(T[i + 1] - T[i], 1e-9)); p = {k: v + (way[i + 1][0][k] - v) * q for k, v in way[i][0].items()}; p['pull'] = way[i][1] + (way[i + 1][1] - way[i][1]) * q; back, low = lever.balance(p, lever.ARM[sex])
        K.append({**p, 'pin': V(0, lever.HIGH - low + (low - .235) * p['pull'], -back), 'el': unit(V(1, -.35, -.35) * (1 - p['pull']) + V(.75, -1, -.35) * p['pull'])})
    e = new(name, 'la ub.9 co.9 bi.7 rd.6 fa.5', K, float(T[-1]), None, {**pulls.LEGSP, 'ap': 28}, arm='on', hold=lever.hold, root='pin', at='shoulders', leg='fk', rig='grip', gear=lever.frame, camera=(1, .12, .42), flow=True)
    def half(K, w):
        for k in K: k['pin'] = V(*k['pin']) - V(0, .17, 0) * float(k['pull'])
    e['wrong'] = [M('half', 'The bar stays far from the body', 'elbows', 'side', half), M('arch', 'Lower back arches and the hips drop', 'back', 'side', lever.arch), SHRUG]; return e


# --- rope: arms only, hand over hand, up and down again
STEP, FIRST, OUT_ = .30, 2.02, .235
def rope(sex):
    def gear(g):
        S = g.S; top = 3.62 * S; g.tube([0, .10, 0], [0, top, 0], .0155, 0xC8AD7F); g.beam([-.75, top, 0], [.75, top, 0], .08)
        for s in (-1, 1): g.beam([s * .75, 0, 0], [s * .75, top + .04, 0], .08); g.box([s * .75, .025, 0], [.10, .05, 1.3])
        g.box([0, .03, 0], [1.3, .06, 1.3], BLUE, .012)
    plan = [(1, .85)] * 4 + [(0, .5)] + [(-1, 1.1)] * 4 + [(0, .5)]; hand = {'L': FIRST, 'R': FIRST + STEP}; y = FIRST + STEP - .505; K = []; t0 = 0
    for d, T in plan:
        n = round(T * RATE); k0 = min(hand, key=hand.get) if d > 0 else max(hand, key=hand.get); a = hand[k0]; b = a + 2 * STEP * d
        for i in range(n):
            u = i / n; rise = float(lever.ease(u / .92 if d < 0 else (u - .02) / .80)); m = float(lever.ease((u - .40) / .55 if d > 0 else u / .60)); K.append(dict(t=t0 + i / RATE, y=y + STEP * d * rise, who=k0 if d else None, m=m, a=a, b=b, hands=dict(hand)))
        t0 += T
        if d: hand[k0] = b; y += STEP * d
    out = []
    for q in K:
        k = dict(pin=V(0, q['y'], -OUT_), lean=-6, nod=-6, hf=34, kb=48, ha=9, ap=30, side=0., phase=q['t'])
        for s, g in (('L', -1), ('R', 1)):
            p, o = V(0, q['hands'][s], 0), 0.
            if q['who'] == s: m = q['m']; p = V(g * .11 * np.sin(np.pi * m), q['a'] + (q['b'] - q['a']) * m, -.07 * np.sin(np.pi * m)); o = float(min(1, np.sin(np.pi * m) * 2.2))
            k.update({'pos' + s: p, 'open' + s: o, 'on' + s: 1. if o < .02 else 0., 'thu' + s: V(g * .10, 1, 0), 'el' + s: unit(V(.85, -1, -.25))})
        top = 1 if q['hands']['R'] > q['hands']['L'] else -1; k['twist'] = 0.; out.append(whole(k))
    lean = np.array([(q['hands']['R'] - q['hands']['L']) for q in K]) / STEP; ker = np.hanning(17); ker /= ker.sum(); lean = np.convolve(np.r_[lean[-8:], lean, lean[:8]], ker, 'valid')
    for k, x in zip(out, lean): k['twist'] = -6. * float(np.clip(x, -1, 1)); k['side'] = -3. * float(np.clip(x, -1, 1))
    e = new('Rope Climb', 'la bi.9 fa.9 ub.7 co.6 hf.3', out, len(out) / RATE, None, {}, flow=True, arm='on', hold=C.hold, root='pin', at='shoulders', leg='fk', rig='grip', gear=gear, camera=(.85, .06, .75), fast=200)
    def swing(K, w):
        for k in K: a = np.sin(2 * np.pi * float(k['phase']) / 2.1); k['lean'] = float(k['lean']) + 14 * a; [k.update({'hf' + s: 26 + 16 * a}) for s in 'LR']
    def kick(K, w):
        for k in K:
            a = np.sin(2 * np.pi * float(k['phase']) / .85); [k.update({'hf' + s: 30 + 30 * a * g, 'kb' + s: 50 + 26 * a * g}) for s, g in (('L', 1), ('R', -1))]
    e['wrong'] = [M('swing', 'Body swings', 'hips', 'side', swing), M('kick', 'Legs kick to help', 'knees', 'home', kick), SHRUG]; e['hands'] = out; return e


# --- Bachar ladder: rungs on two straps that lean over the climber. The rhythm of the campus board, up and down again
def ladder(sex):
    C.LEAN = np.radians(32); C.UP, C.OUT_ = V(0, np.cos(C.LEAN), -np.sin(C.LEAN)), V(0, -np.sin(C.LEAN), -np.cos(C.LEAN)); B = C.Board(2.16, .30, True, rungs=6)
    def draw(g):
        S = g.S; at = lambda r, x: (B.rung(r) + V(x, 0, 0)) * S; low, high = -4.2, 7.1
        for r in range(-3, 8 - 1): g.tube(at(r, -.27), at(r, .27), .0165, 0xE9E6DE)
        for s in (-1, 1): a, b = at(low, s * .25), at(high, s * .25); g.beam(a, b, .008, .032, 0x2F3B46); g.beam([s * .95, 0, b[2]], [s * .95, b[1] + .05, b[2]], .08); g.box([s * .95, .025, b[2]], [.10, .05, 1.2])
        b = at(high, 0); a = at(low, 0); g.beam([-.95, b[1], b[2]], [.95, b[1], b[2]], .08); g.beam([-.40, max(.03, a[1]), a[2]], [.40, max(.03, a[1]), a[2]], .06); [g.beam([s * .36, 0, a[2]], [s * .36, max(.03, a[1]), a[2]], .05) for s in (-1, 1)]; g.box([0, .03, -.55], [1.1, .06, 2.0], BLUE, .012)
    q = C.Seq(B); q.wait(.3); k = 'LR'
    for r in range(2, 5): q.glide(q.height(r) - .455, .75, {k[r % 2]: (r, .30, .94)}); q.glide(q.height(r) - .490, .12, name='catch')
    q.wait(.3)
    for h, r in [(k[t % 2], max(t - 2, 1)) for t in range(4, 1, -1)]: q.glide(q.height(max(r, q.at[k[1 - k.index(h)]])) - .485, .95, {h: (r, .15, .80)}, 'hang')
    q.glide(q.height(1) - .50, .2, name='hang'); b = build.body('grip', sex)[0]; K, legs = C.sample(q, {}); C.leg_keys(K, legs, b, None)
    for i, a in enumerate(K): a['phase_g'] = 0.; sway = np.sin(2 * np.pi * i / len(K) * 4); a['side'] = float(a.get('side', 0)) + 1.6 * sway
    e = new('Bachar Ladder', 'la bi.9 fa.8 ub.8 co.7', K, len(K) / RATE, None, dict(ha=3, kb=5), flow=True, arm='on', hold=C.hold, root='pin', at='shoulders', leg='fk', rig='grip', gear=draw, camera=(1, .12, -.28), fast=200)
    def low(K, w):
        for k in K: k['pin'] = V(*k['pin']) - V(0, .075, 0)
    e['wrong'] = [M('swing', 'Body swings', 'hips', 'home', C.swinging), M('loose', 'Hanging on loose, straight arms', 'elbows', 'home', low), SHRUG]; e['hands'] = K; return e


# --- compression: a big ball between the hands
def squeeze(sex):
    BALL, y, z = .29, 1.20, .43
    def gear(g):
        c = lambda i: g.mid(i); wide = lambda i: np.linalg.norm(g.grip('L', i) - g.grip('R', i)) / 2 - .020; g.move(2, 2 * BALL * g.S, 2 * BALL * g.S, BLUE, lambda i: c(i) - V(wide(i), 0, 0), lambda i: c(i) + V(wide(i), 0, 0))
    a, b = BALL + .022, BALL - .034; base = dict(fw=.095, fo=12, kn=(.16, 0, 1), th=(0, 1, -.15), el=(1, -.55, -.35)); K = [dict(h=(a, y, z), drop=.03, lean=3), dict(h=(b, y, z), drop=.034, lean=4, sh=(-.012, -.004, .018))]
    e = new('Compression Squeeze', 'ch fd.7 bi.7 co.5 fa.4', K, 8.0, [(0, 0), (.08, 0), (.22, 1), (.76, 1), (.92, 0), (1, 0)], base, arm='ik', hand='w', rig='palm', gear=gear, camera=(.70, .22, 1)); e['fingers'] = (0, .15, 1)
    e['wrong'] = [mistakes.half('Only a light press', 'wrists', .35, 'front'), SHRUG, M('back', 'Upper body leans back', 'back', 'side', add(1, 0, lean=-15, bend=-6))]; return e


MOVES = dict(tuck=lambda s: row(s, 'Front Lever Row', lever.pose(-90, 90, 92)), full=lambda s: row(s, 'Front Lever Row Full', lever.pose(-90, 0, 3)), rope=rope, ladder=ladder, squeeze=squeeze)
def main():
    out = Path(os.environ.get('OUT', 'out')).resolve(); WRONG = {}
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; of = mistakes.of; mistakes.of = lambda e: WRONG[e['id']] if e['set'] == SET else of(e)
    for sex in ('male', 'female'):
        for name in sys.argv[1:] or MOVES:
            e = MOVES[name](sex); WRONG[e['id']] = e.pop('wrong'); palms.FINGERS[0] = e.pop('fingers', None); hands = e.pop('hands', None); e['set'] = SET; lib.ALL.append(e); print(build.build((len(lib.ALL) - 1, sex)), flush=True)
            if hands: C.power.opened(out / f"clips/{e['id']}-{sex}.bin", hands, Path(os.environ['RIGS']))


if __name__ == '__main__': main()
