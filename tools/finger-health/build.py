"""Builds the finger extension with a rubber band, the tendon glides, the wide pinch with wrist extension, the recruitment pull, the low-intensity hang,
the one-arm hang on an edge, the one-arm tension hold in a door frame, the full crimp hang and the hang on a small edge.

    TALKTOFIT=/path/to/talktofit-3d-exercises APP=app/data OUT=out python3 tools/finger-health/build.py [name ...]

The hands with finger joints come from tools/hangboard/grips.py, the hands on an edge from tools/campus. The wide pinch and the recruitment pull start from
the clips `max-lift-*` in APP, the low-intensity hang from `repeaters`. The rest uses the movement tools of talktofit-3d-exercises (commit bb23e63).
Needs numpy and scipy, and numba to be fast. Copy `clips` and `equipment` from OUT into app/data.

Hand axes: x to the little finger, y to the fingertips, -z out of the palm (left hand, x is mirrored for the right)."""
import importlib.util, sys
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rn
def other(name, file): s = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
F = other('fingers', 'finger-curls/build.py'); L, G, B, lib, mistakes, V, un, ss, OUT, M = F.L, F.G, F.B, F.lib, F.mistakes, F.V, F.un, F.ss, F.OUT, F.M
C = other('campus', 'campus/build.py'); C.lifts = lambda: L          # the same tools for the hands, loaded once
from flow import ONE, SIDED, spread
from gear import FRAME
SET, WRONG = 'finger-health', {}
sized = lambda sex: L.h_of(sex) / 1.82
def whole(base): return {**{n + s: v for n, v in SIDED.items() for s in 'LR'}, **ONE, **spread(base)}


# --- exercises where only the fingers of one hand move. `pose` gives the hand for each row, `bend` the wrist
def by_hand(sex, name, base, rows, cam, close, more=None, parts=None):
    """rows: {path: [(pose, wrist), ...]}. more(m, T) gives the ends of the parts for a hand m with the finger joints T."""
    hands = F.Hands(sex); tmp = OUT / 'tmp'; full = whole(base); ident = name.lower().replace(' ', '-')
    lib.ex(name, 'fa', [full, dict(full)], 2.0, None, {}, rig='palm', flow=True, camera=cam); lib.ALL[-1]['set'] = SET; WRONG[ident] = [M('a', 'a', 'wrists', 'home', lambda K, w: [k.update(nod=float(k['nod']) + .01) for k in K])]
    print(B.build((len(lib.ALL) - 1, sex))); h, sec = F.read(tmp / f'clips/{ident}-{sex}.bin'); nj = len(hands.J); A = np.frombuffer(sec['good'], '<f4').reshape(-1, nj, 3, 4).astype(float)[0]; g = A[hands.J.index('gripL')]; arrays = dict(faces=sec['faces']); wrist = G.ap(g, V(0, -L.WRIST, 0))
    for path, R in rows.items():
        out = np.zeros((len(R), len(hands.names), 3, 4)); out[:, :nj] = A; ends = []
        for i, (pose, bend) in enumerate(R):
            m = G.mul(F.around(bend, g[:, 0], wrist), g); hands.put(out[i], 'L', m, pose); hands.put(out[i], 'R', A[hands.J.index('gripR')], G.REST)
            if more: ends.append([[*G.ap(m, a), *G.ap(m, b)] for a, b in more(hands.H, pose)])
        arrays[path] = out.astype('<f4')
        if more: arrays[path + 'Parts'] = F.ends(ends)
    c = g[:, 3] + g[:, 1] * .05; h.update(rig=f'body-palm-fingers-{sex}', rigHash=F_sha(sex), parts=parts or [], paths={k: k for k in rows}); return h, arrays, c, ident
F_sha = lambda sex: L.clip_head(f'{G.APP}clips/hangboard-hang-sloper-{sex}.bin')['rigHash']
def line(poses, n):
    """Dense rows through a list of (pose, wrist), n between two of them."""
    out = [poses[0]]
    for a, b in zip(poses, poses[1:]): out += [(G.between(a[0], b[0], float(t)), a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n + 1)[1:]]
    return out


# --- rubber band around the fingertips and the thumb
SHUT = dict(bend=[(44, 34, 14), (46, 36, 14), (46, 36, 14), (44, 34, 14)], spread=[-1, 0, 1, 3], thumb=[((-.50, .62, -.60), (.6, .1, -.6)), ((-.22, .80, -.56), (.7, .2, -.5)), ((-.05, .92, -.38), (.7, .1, -.5))])
OPEN = dict(bend=[(4, 12, 8), (2, 12, 8), (3, 12, 8), (6, 14, 8)], spread=[15, 5, -6, -19], thumb=[((-.90, .42, -.12), (.4, .1, -.9)), ((-.86, .50, -.06), (.45, .1, -.9)), ((-.84, .54, .0), (.45, .1, -.9))])
def rubber(H, pose, n=36):
    """The band lies outside around the five fingers, at the last joints but one."""
    T = H.turns(pose); c = [G.ap(T[3 * i + 1], H.J[f][1] * .25 + H.J[f][2] * .75) for i, f in enumerate('ABCD')] + [G.ap(T[13], H.J['T'][1] * .2 + H.J['T'][2] * .8)]; c = np.array(c); r = np.array([.0098, .0100, .0096, .0088, .0112]) * (1 if H.sex == 'male' else .90)
    o = c.mean(0); _, _, W = np.linalg.svd(c - o); q = (c - o) @ W.T; a = np.linspace(0, 2 * np.pi, 24, endpoint=False); P = np.concatenate([np.c_[q[i, 0] + r[i] * np.cos(a), q[i, 1] + r[i] * np.sin(a), np.full(24, q[i, 2])] for i in range(5)]); P = P[ConvexHull(P[:, :2]).vertices]
    P = np.r_[P, P[:1]]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, s[-1], n + 1); P = np.array([np.interp(t, s, P[:, j]) for j in range(3)]).T @ W + o; return list(zip(P, P[1:]))
def band(sex):
    base = dict(fw=.075, fo=9, lean=1, look=-8, nod=8, uL=(.16, -1, .12), elL=(.25, -.1, -1), ebL=84, twL=92, uR=(.24, -1, .05), elR=(.3, 0, -1), ebR=14, twR=72); n = 20; close = (.9, .5, .75)
    part = G.between(SHUT, OPEN, .4); lazy = dict(OPEN, thumb=SHUT['thumb'])
    h, A, c, i = by_hand(sex, 'Band Finger Extension', base, dict(good=line([(SHUT, 0), (OPEN, 0)], n), half=line([(SHUT, 0), (part, 0)], n), wrist=line([(SHUT, 0), (OPEN, -38)], n), thumb=line([(SHUT, 0), (lazy, 0)], n)), (-.6, .2, 1), close, rubber, [[0, .0062, .0062, 0xD9482B]] * 36)
    A.update(depth=F.cycle([(0, 0), (0, .4), (1, 1.0), (1, .8), (0, 1.8), (0, .3)]), **F.seeds(sex, 'wrists')); h.update(camera=F.view(c, .60, close, 1.1), guides={k: F.view(c, .50, close, 1.1, .055) for k in ('half', 'wrist', 'thumb')}); F.write(i, sex, h, A)


# --- tendon glides: straight, hook, fist, table, straight fist
ON_TOP, BESIDE = [((-.42, .72, -.56), (.6, .1, -.7)), ((-.10, .70, -.70), (.6, .3, -.6)), ((.30, .62, -.72), (.5, .5, -.6))], F.THUMB_SIDE
def fingers(a, b, c, thumb=BESIDE, spread=(2, 1, -1, -2)): return dict(bend=[(a, b, c)] * 4, spread=list(spread), thumb=thumb)
STRAIGHT, HOOK, FIST, TABLE, FLAT = fingers(0, 3, 2), fingers(2, 98, 58), dict(bend=[(76, 100, 44), (80, 103, 44), (82, 103, 44), (82, 100, 44)], spread=[2, 1, -1, -2], thumb=ON_TOP), fingers(84, 4, 3), dict(bend=[(82, 94, 4), (84, 96, 4), (84, 96, 4), (82, 94, 4)], spread=[2, 1, -1, -2], thumb=BESIDE)
def glides(sex):
    base = dict(fw=.075, fo=9, lean=1, look=-10, nod=6, uL=(.75, -1, .25), elL=(.5, -1, -.15), ebL=118, twL=90, uR=(.24, -1, .05), elR=(.3, 0, -1), ebR=14, twR=72); n = 9; close = (.25, .12, 1)
    way = [STRAIGHT, HOOK, STRAIGHT, FIST, STRAIGHT, TABLE, FLAT, STRAIGHT]; soft = lambda p: p if p is STRAIGHT else G.between(STRAIGHT, p, .55); knuckle = lambda p: dict(p, bend=[(48, 80, 40)] * 4) if p is HOOK else p
    h, A, c, i = by_hand(sex, 'Tendon Glides', base, dict(good=line([(p, 0) for p in way], n), wrist=line([(p, 0 if p is STRAIGHT else 40) for p in way], n), half=line([(soft(p), 0) for p in way], n), knuckles=line([(knuckle(p), 0) for p in way], n)), (-.6, .2, 1), close)
    k = len(way) - 1; stops = [(0, 0), (0, .8)]
    for j in range(1, k + 1): stops += [(j / k, 1.1), (j / k, 1.2 if way[j] is not STRAIGHT else .5)]
    A.update(depth=F.cycle(stops), **F.seeds(sex, 'wrists')); h.update(camera=F.view(c, .56, close, 1.1), guides={q: F.view(c, .48, close, 1.1, .055) for q in ('wrist', 'half', 'knuckles')}); F.write(i, sex, h, A)


# --- wide pinch: up from the floor, then the wrist bends back
def lifted(sex, clip):
    hands = F.Hands(sex); h, sec = F.read(f'{G.APP}clips/{clip}-{sex}.bin'); names = hands.names; get = lambda k, *s: np.frombuffer(sec[k], '<f4').reshape(81, *s).astype(float); R = {}
    for k in ('good', 'elbows', 'back', 'torso'): R[k] = (get(k, len(names), 3, 4), get(k + 'Parts', -1, 6), get(k + 'Rigid', 3, 7))
    faces = sec['faces'][:h['counts'][1] // 3 * 2]; h.update(counts=[sum(h['counts']) - h['counts'][1], h['counts'][1]], colors=h['colors'][:2]); return hands, h, sec, R, faces
def wide_pinch(sex):
    hands, h, sec, R, faces = lifted(sex, 'max-lift-wide-pinch'); g = hands.names.index('gripR'); T = np.r_[np.zeros(41), np.linspace(0, 1, 13)[1:]]; arrays = dict(faces=faces); fing = [hands.names.index(n + 'R') for n in G.FINGER]
    for path, src, tilt in (('good', 'good', 34.), ('wrist', 'good', -30.), ('elbows', 'elbows', 34.), ('torso', 'torso', 34.)):
        A, P, Q = (np.concatenate([x[40::-1], np.repeat(x[:1], 12, 0)]) for x in R[src])
        for i in np.flatnonzero(T > 0):
            m = A[i, g].copy(); w = G.ap(m, V(0, -L.WRIST, 0)); turn = F.around(-tilt * ss(T[i]), m[:, 0], w)
            for j in [g, *fing]: A[i, j] = G.mul(turn, A[i, j])
            low = P[i, 1, :3].copy(); d = G.ap(turn, low) - low; Q[i, 0, :3] = G.ap(turn, Q[i, 0, :3]); Q[i, 0, 3:] = (Rn.from_matrix(turn[:, :3]) * Rn.from_quat(Q[i, 0, 3:])).as_quat(); Q[i, 1:, :3] += d; P[i, 0] += np.r_[d, d]; P[i, 1] += np.r_[d, d]
        arrays[path], arrays[path + 'Parts'], arrays[path + 'Rigid'] = A.astype('<f4'), F.ends(P), F.ends(Q)
    a = 1 / 52; arrays['depth'] = F.cycle([(0, 0), (0, .3), (20 * a, 1.7), (20 * a, .3), (40 * a, 1.4), (1, 1.0), (1, 4.0), (40 * a, .8), (20 * a, 1.4), (20 * a, .3), (0, 1.5), (0, .3)]); arrays.update(F.seeds(sex, 'wrists', 'elbows')); arrays.update({k: sec[k] for k in ('torsoL', 'torsoR') if k in sec})
    c = R['good'][0][0, g][:, 3]; side = (-1, .18, .55); h.update(paths={k: k for k in ('good', 'wrist', 'elbows', 'torso')}, guides=dict(wrist=F.view(c + V(0, -.02, 0), .70, side, .9, .055), elbows=h['guides']['elbows'], torso=h['guides']['torso'])); h['camera'] = dict(h['camera'], **{'from': un(V(-.75, .14, 1)).round(4).tolist()}); F.write('wide-pinch-with-wrist-extension', sex, h, arrays)


# --- recruitment pull: the edge is tied to the floor
def anchor(m): L.shapes.rounded_box(m, [0, .006, 0], [.16, .012, .16], .004, L.IRON) if hasattr(L.shapes, 'rounded_box') else C.rounded_box(m, [0, .006, 0], [.16, .012, .16], .004, L.IRON); L.shapes.torus(m, [0, .026, 0], [0, 0, 1], .016, .004, L.STEEL, 28, 10)
SLACK, TIGHT = 5.2, 3.2          # places in the key poses of the lift
def recruit(sex):
    hands, h, sec, R, faces = lifted(sex, 'max-lift-half-crimp'); X = np.linspace(SLACK, TIGHT, 25); arrays = dict(faces=faces); at = lambda x, t: x[int(t)] * (1 - t % 1) + x[int(t) + 1] * (t % 1); n = 10
    ring = lambda P: P[0, 3:]; top = ring(at(R['good'][1], TIGHT)); long = np.linalg.norm(top - V(top[0], .042, top[2])); rope = [[0, .0085, .0085, L.CORD]] * n; print('recruitment pull', sex, 'the edge is tied at', top.round(3).tolist(), 'and starts', round(1000 * (top[1] - ring(at(R['good'][1], SLACK))[1])), 'mm lower')
    for path in ('good', 'elbows', 'back', 'torso'):
        A, P, Q = (np.array([at(x, t) for t in X]) for x in R[path]); d = top - ring(P[-1]); rows = []          # in every version the rope is tight at the end
        for i in range(len(X)):
            q, r = P[i], Q[i].copy(); r[1] = [top[0], 0, top[2], 0, 0, 0, 1]; a, b = ring(q), V(top[0], .042, top[2]); w = np.linalg.norm(a - b); sag = np.sqrt(max(0, 3 / 8 * w * (long - w))); u = np.linspace(0, 1, n + 1); curve = [a + (b - a) * t + V(4 * sag * t * (1 - t), 0, 0) for t in u]
            rows.append([*q[1:], *[[*e, *f] for e, f in zip(curve, curve[1:])]]); Q[i] = r
        arrays[path], arrays[path + 'Parts'], arrays[path + 'Rigid'] = A.astype('<f4'), F.ends(rows), F.ends(Q)
    d = F.cycle([(0, 0), (0, .8), (1, .8), (1, 3.6), (0, 1.0), (0, 1.0)]); t = np.arange(len(d)) / 30; on = ss((t - 1.5) / .3) * (1 - ss((t - 5.0) / .2)); d = d - (.035 + .025 * np.sin(2 * np.pi * 7 * t) * np.sin(2 * np.pi * 1.7 * t)) * on          # a small tremble
    arrays['depth'] = np.clip(d, 0, 1).astype('<f4'); arrays.update({k: sec[k] for k in sec if k[-1] in 'LR' and k[:-1] in ('back', 'elbows', 'torso')}); h.update(parts=h['parts'][1:] + rope, rigid=['finger-board', 'floor-anchor', 'pin-eye'], paths={k: k for k in ('good', 'elbows', 'back', 'torso')}); F.write('recruitment-pull', sex, h, arrays)


# --- low-intensity hang: the fingers take a part of the weight, both feet stay on the floor
def easy_hang(sex):
    hands = F.Hands(sex); H, names, ix = hands.H, hands.names, hands.J.index; h, sec = F.read(f'{G.APP}clips/repeaters-{sex}.bin'); _, _, old = G.old(sex); pose, up, deep, mid, yaw, on, roll = L.crimp(H); s = sized(sex); X = .225; at = lambda A, x: A[min(int(x), 61)] * (1 - (x - min(int(x), 61))) + A[min(int(x), 61) + 1] * (x - min(int(x), 61))
    g = G.GRIPS['hangboard-hang-open-hand']; o, up2, deep2, mid2, yaw2, _ = G.edge(H, g); path = lambda k: G.moved(old[k], sex, hands.J, H, names, pose, X - mid, -yaw, roll=roll); go = lambda more: np.r_[np.arange(37), 36 + np.linspace(0, 1, 13)[1:] * more]
    good, loose, shrug = path('good'), G.moved(old['good'], sex, hands.J, H, names, o, X - mid2, -yaw2, roll=g['roll'], drop=up - up2, depth=deep - deep2), path('shoulders'); P = dict(good=(good, 1.6), load=(good, 20), grip=(loose, 1.6), shrug=(shrug, 9))
    a = 36 / 48; arrays = dict(faces=sec['faces'], depth=F.cycle([(0, 0), (0, .3), (a, 2.4), (1, .8), (1, 6.0), (a, .7), (0, 2.2), (0, .3)]))
    for k, (A, more) in P.items(): arrays[k] = np.array([at(A, x) for x in go(more)]).astype('<f4'); arrays[k + 'Parts'] = np.repeat(np.frombuffer(sec['goodParts'], '<f4').reshape(63, -1, 6)[:1], 49, 0); arrays[k + 'Rigid'] = np.repeat(np.frombuffer(sec['goodRigid'], '<f4').reshape(63, -1, 7)[:1], 49, 0)
    top = float(arrays['goodRigid'][0, 0, 1]); home = h['camera']['from']; arrays.update(F.seeds(sex, 'hips', 'wrists', 'shoulders')); h.update(paths={k: k for k in P}, guides=dict(load=F.view((0, 1.10 * s, .05), 2.3 * s, home, .7, .12), grip=F.view((.225, top - .02, 0), .55, (.75, .20, -.65), 1., .055), shrug=h['guides']['shoulders'])); F.write('low-intensity-hang', sex, h, arrays)


# --- hangs of 7 seconds: with a full crimp, and with a half-crimp on an edge of 10 mm
def small_board(m): L.prism(m, [(-.055, 0), (.085, 0), (.085, -.018), (-.055, -.018)], .30, .005, L.WOOD); L.prism(m, [(-.024, .010), (0, .010), (0, -.004), (-.024, -.004)], .29, .003, 0xB58F5E)
def hang(sex, name):
    hands = F.Hands(sex); H = hands.H; h, sec = F.read(f'{G.APP}clips/repeaters-{sex}.bin'); _, _, old = G.old(sex); S, X = sized(sex), .225; half = L.crimp(H); full = L.full_crimp(H); g = G.GRIPS['hangboard-hang-open-hand']; o = G.edge(H, g); opened = (*o[:5], None, g['roll']); ix = hands.J.index
    lift = next(i for i in range(57) if old['good'][i][ix('footL')][1, 3] - old['good'][0][ix('footL')][1, 3] > .002 or i > 41); w = ss((np.arange(63) - lift) / (56 - lift)); print(name, sex, 'bends', [[round(float(a)) for a in b] for b in full[0]['bend']], 'mm on the edge', full[5])
    def path(M, grip, rise):
        pose, up, deep, mid, yaw, _, roll = grip; M = M.copy(); M[:, :, 1, 3] += (rise * w)[:, None]; return G.moved(M, sex, hands.J, H, hands.names, pose, X - mid, -yaw, roll=roll, drop=half[1] - up - rise * w, depth=half[2] - deep)
    crimped = name == 'max-hang-full-crimp'; own, other_ = (full, half) if crimped else (half, opened); low = lambda q: .021 * S - (q[1] - half[1]); P = {'good': path(old['good'], own, low(own)), 'straight': path(old['good'], own, low(own) - .025), 'shoulders': path(old['shoulders'], own, half[1] - own[1]), 'grip': path(old['good'], other_, low(other_))}
    arrays = dict(depth=F.cycle([(0, 0), (0, .3), (56, 2.6), (62, 1.8), (56, 1.7), (62, 1.8), (56, 1.7), (0, 2.2), (0, .3)]) / 62, faces=sec['faces'])
    for k, m in P.items(): arrays[k] = m.astype('<f4'); arrays[k + 'Parts'] = sec['goodParts']; arrays[k + 'Rigid'] = sec['goodRigid']
    arrays.update(F.seeds(sex, 'elbows', 'shoulders', 'wrists')); top = float(np.frombuffer(sec['goodRigid'], '<f4').reshape(63, -1, 7)[0, 0, 1])
    h.update(rigid=['hangboard-20-mm' if crimped else 'hangboard-10-mm'], paths={k: k for k in P}, guides=dict(straight=dict(h['guides']['elbows']), shoulders=h['guides']['shoulders'], grip=F.view((.225, top - .02, 0), .55, (.75, .20, -.65), 1., .055))); F.write(name, sex, h, arrays)


# --- one arm on an edge of 20 mm. The climber looks to z+, the edge ends at z = 0
RATE, HALF = 24, .20
HIGH = dict(edge=2.30, door=2.16)
def edge_board(g, y): g.box([0, y - .035 * 1, .012], [.62, .17, .024], 0xC9A97C, .005); g.box([0, y - .011, -.012], [.60, .022, .026], 0xB58F5E, .004)
def wall(g):
    y = HIGH['edge'] * g.S; edge_board(g, y); g.beam([-.48, y - .03, .055], [.48, y - .03, .055], .06, .06)
    for s in (-1, 1): g.beam([s * .48, 0, .055], [s * .48, y + .10, .055], .06); g.box([s * .48, .025, -.05], [.08, .05, 1.1])
DOOR = .40          # half of the opening
def door(g):
    y = HIGH['door'] * g.S; edge_board(g, y); w, d = .09, .13; x = DOOR * g.S
    for s in (-1, 1): g.box([s * (x + w / 2), (y + .10) / 2, .024 + d / 2], [w, y + .10, d], 0xE4DFD3, .006); g.box([s * (x + w / 2 + .32), (y + .22) / 2, .024 + d / 2], [.55, y + .22, d - .03], 0xF2EFE8, .006)
    g.box([0, y + .045, .024 + d / 2], [2 * x + 2 * w, .15, d + .004], 0xE4DFD3, .006); g.box([0, .006, -.15], [1.5, .012, 1.4], 0xB9B4A8, .004)
def one_arm(sex, crimp, kind):
    """Both hands, let go with one, hold, take the edge again. Then the other side."""
    high = HIGH[kind]; feet = kind == 'door'; low = .605 if feet else .615; back = -.17 if feet else -.115; plan = [(0, .0), (0, .7), (1, 1.1), (1, 4.0), (0, 1.1), (0, .7), (-1, 1.1), (-1, 4.0), (0, 1.1)]; T = np.cumsum([s for _, s in plan]); n = round(T[-1] * RATE); K = []
    edge = {s: V(g * HALF, high, 0) for s, g in (('L', -1), ('R', 1))}
    for i in range(n):
        t = i / n * T[-1]; j = min(int(np.searchsorted(T, t, 'right')) - 1, len(plan) - 2); u = float(np.clip((t - T[j]) / max(T[j + 1] - T[j], 1e-9), 0, 1)); a0, a1 = plan[j][0], plan[j + 1][0]; lean = lambda x: a0 + (a1 - a0) * float(ss(x)); away = abs(a1) > abs(a0); go = lean(u / .62) if away else lean((u - .38) / .62)          # first the weight, then the hand
        sway = .4 * np.sin(2 * np.pi * t / 3.1) * abs(go); k = dict(pin=V((.055 if feet else .085) * go, high - low - .008 * abs(go), back), lean=-6 if feet else -4, nod=2, side=(-3 if feet else -5) * go, pside=(-2 if feet else -5) * go, turn=(5 if feet else 9) * go + sway)
        for s, g in (('L', -1), ('R', 1)):
            free = max(0., -g * (a0 + (a1 - a0) * (float(ss((u - .35) / .65)) if away else float(ss(u / .65))))); loose = V(*k['pin']) + V(g * .31, -.56, .03); w = free; p = (1 - w) ** 2 * edge[s] + 2 * w * (1 - w) * (edge[s] + V(g * .20, 0, -.16)) + w * w * loose; a = np.radians(75) * w ** 1.5; o = float(C.ease(w / .16)) * (1 - .25 * float(C.ease((w - .5) / .5)))
            k.update({'pos' + s: p, 'open' + s: o, 'on' + s: 1. if w <= 0 else 0., 'thu' + s: V(-g * np.cos(a), 0, np.sin(a)), 'el' + s: un(V(.75, -1, -.12) * (1 - w) + V(.3, -.1, -1) * w)})
        k['free'] = abs(go); k['way'] = go; K.append({**whole(dict(ha=3, kb=22 if not feet else 5, hf=2, ap=28)), **{n_: v for n_, v in spread(k).items()}})
    b = B.body('palm', sex)[0]; S = b.h / 1.82; small = crimp.offset(0) / S * V(0, 1, 1); plain = [{**k} for k in K]
    for k in K:
        for s in 'LR': k['pos' + s] = k['pos' + s] - small * float(C.ease(1 - (0 if k['on' + s] else k['open' + s])))
    name = 'One-Arm Tension Hold' if feet else 'One-Arm Edge Hang'; ident = name.lower().replace(' ', '-')
    def step(k, sw, p): g = -1 if k == 'L' else 1; slip = float(p.get('slip', 0.)) if k == 'L' else 0.; n_ = un(V(-g * .80, .60, 0)); return V(g * (DOOR - .036 - .16 * slip), .21 - .10 * slip, .085 - .10 * slip) * p['S'], n_, un(V(g * .10, 0, 1))
    modes = dict(leg='on', step=step) if feet else dict(leg='fk')
    for k in K: k['slip'] = 0.
    lib.ex(name, 'fa la.7 co.8 ob.7 ab.5' if feet else 'fa la.7 ob.5 co.4 ub.4', K, len(K) / RATE, None, {}, flow=True, arm='on', hold=C.hold, root='pin', at='shoulders', rig='palm', gear=door if feet else wall, camera=(.75, .10, -1), fast=200, **modes); lib.ALL[-1]['set'] = SET
    def slack(K, w):
        for k in K: f = float(k['free']); g = float(k['way']); k['pin'] = V(*k['pin']) + V(0, -.030 * f, 0); s = 'R' if g > 0 else 'L'; k['sh' + s] = V(0, .055 * f, 0)
    def spin(K, w): [k.update(turn=float(k['turn']) + (30 if feet else 34) * float(k['way'])) for k in K]
    def swing(K, w): [k.update(lean=float(k['lean']) - 10 * np.sin(2 * np.pi * i / RATE / 2.0) * float(k['free']), **{'hf' + s: 2 + 14 * np.sin(2 * np.pi * i / RATE / 2.0) * float(k['free']) for s in 'LR'}) for i, k in enumerate(K)]
    def slip(K, w): [k.update(slip=float(k['free'])) for k in K]
    WRONG[ident] = [M('slack', 'a', 'shoulders', 'home', slack), M('spin', 'a', 'torso', 'home', spin), M('slip', 'a', 'feet', 'home', slip) if feet else M('swing', 'a', 'hips', 'home', swing)]
    C.CLIP.clear(); print(B.build((len(lib.ALL) - 1, sex)), flush=True); path = OUT / f'tmp/clips/{ident}-{sex}.bin'; loop = [*plain, plain[0]]; mid = C.CLIP['dz']
    crimp.finish(path, {s: dict(edge=np.array([k['pos' + s] + V(0, 0, mid / S - .001) for k in loop]), open=np.array([k['open' + s] for k in loop]), on=np.array([float(C.ease((1 - k['open' + s]) / .5)) if not k['on' + s] else 1. for k in loop])) for s in 'LR'}, S); path.replace(OUT / f'clips/{ident}-{sex}.bin')
    for f in (OUT / 'tmp/equipment').iterdir(): (OUT / 'equipment' / f.name).write_bytes(f.read_bytes())


def main():
    tmp = OUT / 'tmp'; want = sys.argv[1:] or ['band', 'glides', 'pinch', 'recruit', 'easy', 'edge', 'door', 'full', 'small']
    for d in ('clips', 'equipment', 'tmp/clips', 'tmp/equipment'): (OUT / d).mkdir(parents=True, exist_ok=True)
    B.DATA = tmp; of = mistakes.of; mistakes.of = lambda e: WRONG[e['id']] if e['set'] == SET else of(e); L.shapes.make(anchor).save(OUT / 'equipment', 'floor-anchor'); L.shapes.make(small_board).save(OUT / 'equipment', 'hangboard-10-mm')
    for sex in ('male', 'female'):
        for name, make in (('band', band), ('glides', glides), ('pinch', wide_pinch), ('recruit', recruit), ('easy', easy_hang)):
            if name in want: make(sex)
        if 'full' in want: hang(sex, 'max-hang-full-crimp')
        if 'small' in want: hang(sex, 'minimum-edge-hang')
        if {'edge', 'door'} & set(want):
            crimp = C.Crimp(sex); [one_arm(sex, crimp, k) for k in ('edge', 'door') if k in want]


if __name__ == '__main__': main()
