"""Builds the hangboard repeaters: 7 seconds hanging, 3 seconds with the feet on the floor, on an edge of 20 mm, with less or more weight.

    TALKTOFIT=/path/to/talktofit-3d-exercises APP=app/data OUT=out python3 tools/repeaters/build.py

The movement of the body is the one of `hangboard-hang` in APP, the hands and the half-crimp come from tools/hangboard/grips.py and tools/max-lift/build.py.
Copy `clips` and `equipment` from OUT into app/data. The board, the belt, the pulleys and the plates are drawn here from scratch."""
import importlib.util, json, os, struct
from pathlib import Path
import numpy as np
spec = importlib.util.spec_from_file_location('maxlift', Path(__file__).resolve().parents[1] / 'max-lift' / 'build.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rn
G, OUT, V, un, ss, shapes = L.G, L.OUT, L.V, L.un, L.ss, L.shapes
WOOD, CORD, IRON, RED, STEEL, BELT, FRAME = L.WOOD, L.CORD, L.IRON, L.RED, L.STEEL, 0x3A4048, 13950174
DEEP = .020                                                             # the edge
KG = {'repeaters-30': -4, 'repeaters-40': -3, 'repeaters-60': -1, 'repeaters': 0, 'repeaters-80': 1}   # plates of 10 kg: how many the pulley takes off, or hang from the belt. As in the texts: 70 kg, and 30 kg more in the test
REACH = .225                                                            # the middle of the hands


# --- equipment. The edge of the board: y = 0 is its top, z = 0 the wall behind it, z+ to the climber
def board(m):
    L.prism(m, [(-.055, 0), (.085, 0), (.085, -.018), (-.055, -.018)], .30, .005, WOOD)
    L.prism(m, [(-.024, DEEP), (0, DEEP), (0, -.004), (-.024, -.004)], .29, .0035, 0xB58F5E)
def disc(m, y, r=.115, t=.030, c=RED): shapes.lathe(m, V(0, y, 0), V(0, 1, 0), [(0, .014), (0, r - .006), (.006, r), (t - .006, r), (t, r - .006), (t, r - .022), (t - .004, r - .027), (t - .004, .036), (t, .032), (t, .014)], c, 48)
def stack(n):
    """Plates on a pin, hanging from its eye at y = 0."""
    def draw(m):
        low = -.16 - .032 * n; shapes.lathe(m, V(0, low - .012, 0), V(0, 1, 0), [(0, .0), (0, .045), (.010, .045), (.012, .011), (-low - .012, .011), (-low - .012, 0)], IRON, 24); shapes.torus(m, [0, -.004, 0], [0, 0, 1], .012, .0032, STEEL, 28, 10)
        for i in range(n): disc(m, low + .032 * i, c=RED if i % 2 == 0 else IRON)
    return draw
def hung(m):
    """One plate on edge, hanging from a cord through its hole."""
    shapes.lathe(m, V(0, 0, -.015), V(0, 0, 1), [(0, .016), (0, .109), (.006, .115), (.024, .115), (.030, .109), (.030, .093), (.026, .088), (.026, .038), (.030, .034), (.030, .016)], RED, 48)
def wheel(m): shapes.lathe(m, V(-.008, 0, 0), V(1, 0, 0), [(0, 0), (0, .034), (.003, .034), (.007, .028), (.009, .028), (.013, .034), (.016, .034), (.016, 0)], IRON, 32)
def around(sex):
    """The belt: around the waist of both bodies, the muscular and the neutral one. Returns its outline (x, z) and its height."""
    y = .575 * L.h_of(sex); P = []
    for body in ('', 'soft-'):
        r = json.load(open(f'{G.APP}rigs/{body}body-palm-fingers-{sex}.json')); b = open(f'{G.APP}rigs/{body}body-palm-fingers-{sex}.bin', 'rb').read(); a = {k: np.frombuffer(b, G.TYPES[k], v[1] // np.dtype(G.TYPES[k]).itemsize, v[0]) for k, v in r['layout'].items()}
        own = np.repeat(np.arange(len(a['spans'])), a['spans']); B = a['bind'].reshape(-1, 4); X = np.zeros((len(a['spans']), 3)); arm = np.array([n.startswith(('grip', 'fore', 'upper')) for n in r['joints']]); off = np.zeros(len(X), bool); np.logical_or.at(off, own, arm[a['bones']]); np.add.at(X, own, B[:, :3]); on = ~off & (abs(X[:, 1] - y) < .024); P.append(X[on][:, [0, 2]])
        print(f'    waist {body or "muscular"} {sex}: {np.ptp(P[-1][:, 0]):.3f} wide, {np.ptp(P[-1][:, 1]):.3f} deep')
    P = np.concatenate(P); c = (P.min(0) + P.max(0)) / 2; H = P[ConvexHull(P).vertices] - c; a = np.linspace(0, 2 * np.pi, 72, endpoint=False); d = np.c_[np.cos(a), np.sin(a)]; r = (d @ H.T).max(1)          # its width in every direction
    r += .002; edge = [d[i] * r[i] + V(-d[i][1], d[i][0]) * (r[(i + 1) % 72] - r[i - 1]) / (4 * np.pi / 72) for i in range(72)]; return np.array(edge) + c, y
def belt(sex):
    E, y = around(sex)
    def draw(m):
        n = np.roll(E, -1, 0) - np.roll(E, 1, 0); n = np.c_[n[:, 1], -n[:, 0]]; n /= np.linalg.norm(n, axis=1, keepdims=True); h, t = .022, .005
        ring = lambda out, up: np.c_[E[:, 0] + n[:, 0] * out, np.full(72, y + up), E[:, 1] + n[:, 1] * out]
        L.loops(m, [ring(0, -h), ring(t * .7, -h), ring(t, -h + .003), ring(t, h - .003), ring(t * .7, h), ring(0, h), ring(0, -h)], BELT)
    return draw, V(0, y, E[:, 1].max() + .008), E[:, 0].max()


# --- the rhythm at 30 pictures a second: 7 s without the feet on the floor, 3 s with
def timeline(up):
    """up: the key pose in which the feet leave the floor. 56 is the hang, up to 62 the body sways a little."""
    fps, t = 30, np.arange(210) / 30; hang = np.interp(t, [0, .75, 6.35, 7.], [up, 56, 56, up]); m = (t > .75) & (t < 6.35); hang[m] += 6 * (.5 - .5 * np.cos(2 * np.pi * (t[m] - .75) / 2.8))
    low = 21; t = np.arange(90) / 30; way = up + (low - up) * ss(t / 1.05) * (1 - ss((t - 1.95) / 1.05)); way += 1.1 * np.sin(2 * np.pi * 2.6 * (t - .95)) * ss((t - .9) / .15) * (1 - ss((t - 1.95) / .15))
    return (np.r_[hang, way] / 62).astype('<f4')


def build(sex):
    R, H, J, names, _ = G.body(sex); h, sec, old = G.old(sex); h = dict(h); keep = [k for k in old if k != 'neck']; ix = J.index; size = L.h_of(sex); Yb0, Zb0 = h['pieces'][0][2:4]; sha = L.clip_head(f'{G.APP}clips/hangboard-hang-sloper-{sex}.bin')['rigHash']
    end = old['good'][56][ix('gripR')][:, 3]; pose, up, deep, mid, yaw, on, roll = L.crimp(H); print('repeaters', sex, 'bends', [[round(float(a)) for a in b] for b in pose['bend']], 'mm on the edge', [round(o - 32 + 1000 * DEEP) for o in on])
    top, wall = end[1] + up, end[2] + deep + .001; frame = G.shift(h['parts'], top - G.LIP - Yb0, wall + .027 - h['parts'][0][6]); paths = {k: G.moved(old[k], sex, J, H, names, pose, REACH - mid, -yaw, roll=roll) for k in keep}
    draw, hook, half = belt(sex); shapes.make(draw).save(OUT / 'equipment', f'belt-{sex}')
    bar = next(p for p in frame if p[3] == FRAME and p[4] < 0 and p[5] == p[8] and p[6] < .1 and 1 < p[5] < top); yb = bar[5]; z1, z2 = .29, .70          # the lower beams at the side carry the pulleys
    lift = next(i for i in range(57) if old['good'][i][ix('footL')][1, 3] - old['good'][0][ix('footL')][1, 3] > .002 or i > 41); print('    the feet leave the floor at', lift)
    for name, n in KG.items():
        P = {k: v.copy() for k, v in paths.items()}; pv = lambda s, y: V((-1 if s == 'L' else 1) * .052, y, 0) * size
        if n > 0:          # the plate needs room in front of the thighs: they hang straight down
            for M in P.values():
                for i in range(len(M)):
                    w = ss((min(i, 56) / 56 - .64) / .30)
                    for s in 'LR':
                        T, S, F = (M[i, ix(q + s)].copy() for q in ('thigh', 'shin', 'foot')); inv = lambda m: np.c_[m[:, :3].T, -m[:, :3].T @ m[:, 3]]; T2 = G.mul(T, G.about(G.rx(20 * w), pv(s, .52))); S2 = G.mul(T2, G.mul(G.mul(inv(T), S), G.about(G.rx(-14 * w), pv(s, .28)))); M[i, ix('thigh' + s)], M[i, ix('shin' + s)], M[i, ix('foot' + s)] = T2, S2, G.mul(S2, G.mul(inv(S), F))
        arrays = {'depth': timeline(lift), 'faces': sec('faces')}; rigid = ['hangboard-20-mm'] + ([f'belt-{sex}'] if n else []) + (['pulley-wheel'] * 2 + [f'counterweight-{-n}0'] if n < 0 else ['belt-plate'] if n > 0 else []); parts = None
        for k, M in P.items():
            rods, rows = [], []
            for m in M:
                r = [[*p[:4], V(*p[4:7]), V(*p[7:10])] for p in frame]; q = [[0, top, wall, 0, 1, 0, 0]]; pel = m[ix('pelvis')]; at = G.ap(pel, hook); pr = Rn.from_matrix(pel[:, :3]).as_quat()
                if n: q.append([*pel[:, 3], *pr])
                if n < 0:
                    c, a = yb - .070, .031; way = [at, V(0, c, z1 - a), V(0, c + a * .7, z1 - a * .7), V(0, c + a, z1), V(0, c + a, z2), V(0, c + a * .7, z2 + a * .7), V(0, c, z2 + a)]; first = np.linalg.norm(way[1] - G.ap(P['good'][56][ix('pelvis')], hook)); low = c - .95 + np.linalg.norm(way[1] - at) - first; way.append(V(0, low + .010, z2 + a))
                    r += [[1, .045, .045, FRAME, V(-.27, yb, z), V(.27, yb, z)] for z in (z1, .46)] + [[1, .045, .045, FRAME, V(0, yb, z1), V(0, yb, z2 + .03)]] + [[1, .006, .026, IRON, V(g * .013, yb - .02, z), V(g * .013, c - .010, z)] for z in (z1, z2) for g in (-1, 1)] + [[0, .008, .008, CORD, u, v] for u, v in zip(way, way[1:])]
                    q += [[0, c, z, 0, 0, 0, 1] for z in (z1, z2)] + [[0, low, z2 + a, 0, 0, 0, 1]]
                if n > 0:
                    mid_ = at + V(0, -.30 * size / 1.82, 0); mid_[0] = 0; mid_[2] = PLATE[sex][k][len(rows)]; hole = mid_ + V(0, .012, 0); r += [[0, .008, .008, CORD, G.ap(pel, hook + V(g * .055, -.012, -.006)), hole] for g in (-1, 1)]; q.append([*mid_, 0, 0, 0, 1])
                rods.append([[*u, *v] for *_, u, v in r]); rows.append(q); parts = [p[:4] for p in r]
            arrays[k] = M.astype('<f4'); arrays[k + 'Parts'] = np.array(rods, '<f4'); arrays[k + 'Rigid'] = np.array(rows, '<f4')
        for k in h['layout']:
            if k[-1] in 'LR' and k[:-1] in P: arrays[k] = sec(k)
        head = {**h, 'rig': f'body-palm-fingers-{sex}', 'rigHash': sha, 'parts': parts, 'rigid': rigid, 'paths': {k: k for k in P}, 'guides': {k: v for k, v in h['guides'].items() if k in P}}; head.pop('pieces', None); head.pop('stationary', None)
        head['camera'] = dict(center=[0, 1.13 * size / 1.82, .22 if n < 0 else .08], height=2.42 * size / 1.82, width=1.5 if n < 0 else 1.25, **{'from': un(V(.93, .10, -.36)).round(4).tolist()}); head['bounds'] = [[-.62, 0, -.45], [.62, 2.3, .90]]
        lay, pay = {}, b''
        for k, x in arrays.items(): x = x if isinstance(x, bytes) else x.tobytes(); lay[k] = [len(pay), len(x)]; pay += x + b'\0' * (-len(x) % 4)
        j = json.dumps({**head, 'layout': lay}, separators=(',', ':')).encode(); st = (8 + len(j) + 15) // 16 * 16; (OUT / 'clips' / f'{name}-{sex}.bin').write_bytes(b'TTF1' + struct.pack('<I', st) + j + b' ' * (st - 8 - len(j)) + pay)


PLATE = {}
def room(sex):
    """How far in front the plate hangs: just in front of the belt and the thighs of the muscular body."""
    h, sec, old = G.old(sex); PLATE[sex] = {k: np.interp(np.arange(63), [0, 36, 56, 62], [.150, .150, .235, .235]) for k in old}


def main():
    for d in ('clips', 'equipment'): (OUT / d).mkdir(parents=True, exist_ok=True)
    for name, draw in {'hangboard-20-mm': board, 'pulley-wheel': wheel, 'belt-plate': hung, **{f'counterweight-{n}0': stack(n) for n in (1, 3, 4)}}.items(): shapes.make(draw).save(OUT / 'equipment', name)
    for sex in ('male', 'female'): room(sex); build(sex)


if __name__ == '__main__': main()
