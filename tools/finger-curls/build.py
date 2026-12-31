"""Builds the exercises where only the fingers work: finger curl with dumbbells, edge finger curl, hand gripper, and the light pulls for the rehab of a finger pulley.

    TALKTOFIT=/path/to/talktofit-3d-exercises APP=app/data OUT=out python3 tools/finger-curls/build.py [name ...]

The hands with finger joints come from tools/hangboard/grips.py. The edge curl starts from `max-lift-half-crimp` in APP, the rehab from `hangboard-hang-open-hand`,
the other two from the movement tools of talktofit-3d-exercises (commit bb23e63). Needs numpy and scipy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data. The bodies are the ones of grips.py.

Hand axes: x to the little finger, y to the fingertips, -z out of the palm (left hand, x is mirrored for the right)."""
import importlib.util, json, os, struct, sys
from pathlib import Path
import numpy as np
spec = importlib.util.spec_from_file_location('maxlift', Path(__file__).resolve().parents[1] / 'max-lift' / 'build.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
from scipy.spatial.transform import Rotation as Rn
G, OUT, V, un, ss, B, lib, mistakes = L.G, L.OUT, L.V, L.un, L.ss, L.B, L.lib, L.mistakes
M, FPS, IRON, STEEL = mistakes.M, 30, L.IRON, L.STEEL
FLIPX = np.array([[1, -1, -1, -1], [-1, 1, 1, 1], [-1, 1, 1, 1]])          # a joint of the left hand, for the right one


# --- clips
def read(path):
    b = Path(path).read_bytes(); n = struct.unpack('<I', b[4:8])[0]; h = json.loads(b[8:n]); return h, {k: b[n + o:n + o + l] for k, (o, l) in h.pop('layout').items()}
def write(name, sex, head, arrays):
    lay, pay = {}, b''
    for k, x in arrays.items(): x = x if isinstance(x, bytes) else np.asarray(x).tobytes(); lay[k] = [len(pay), len(x)]; pay += x + b'\0' * (-len(x) % 4)
    j = json.dumps({**head, 'layout': lay}, separators=(',', ':')).encode(); st = (8 + len(j) + 15) // 16 * 16; (OUT / 'clips' / f'{name}-{sex}.bin').write_bytes(b'TTF1' + struct.pack('<I', st) + j + b' ' * (st - 8 - len(j)) + pay)
def sha(sex): return L.clip_head(G.APP + f'clips/hangboard-hang-sloper-{sex}.bin')['rigHash']
def seeds(sex, *names):
    b = B.body('palm', sex)[0]; s = B.spots(b.rig, b); return {n + k: s[n + k].astype('<u2') for n in names for k in 'LR'}
def view(center, height, way, wide=1., radius=None): d = dict(center=[round(float(c), 3) for c in center], height=height, width=round(height * wide, 3), **{'from': un(V(*way)).round(4).tolist()}); return {**d, 'radius': radius} if radius else d
def ends(points): return np.array(points, '<f4')


class Hands:
    def __init__(self, sex): self.sex = sex; self.R, self.H, self.J, self.names, _ = G.body(sex); self.k = self.H.k['L']; self.own = self.k['own']; self.W = self.k['W']
    def put(self, row, s, hand, pose):
        """Writes the hand and its finger joints into one key pose."""
        T = self.H.turns(pose); T = T * FLIPX if s == 'R' else T; row[self.names.index('grip' + s)] = hand
        for k, n in enumerate(G.FINGER): row[self.names.index(n + s)] = G.mul(hand, T[k])
    def skin(self, pose, thumb=False): P = self.H.points(pose); return P if thumb else P[self.W[:, 13:].sum(1) < .3]
def blend(a, b, t): return G.between(a, b, float(t))
def around(angle, axis, c): r = Rn.from_rotvec(np.radians(angle) * un(V(*axis))).as_matrix(); return G.about(r, V(*c))


# --- finger curl: the handle rolls between the palm and the fingertips
R_BAR = .0145
SPREAD = [4, 1, -2, -5]
def curl_pose(t):
    """t: 0 closed around the handle, 1 open, the handle on the last bones of the fingers."""
    shut, open_ = [(72, 92, 52), (76, 96, 52), (78, 96, 52), (78, 92, 50)], [(14, 26, 44), (14, 28, 46), (15, 28, 46), (18, 28, 44)]
    e = t ** 1.0; return dict(bend=[[a + (b - a) * e for a, b in zip(p, q)] for p, q in zip(shut, open_)], spread=[s * (.5 + .5 * t) for s in SPREAD], thumb=G.between(dict(bend=[(0,) * 3] * 4, spread=[0] * 4, thumb=THUMB_ON), dict(bend=[(0,) * 3] * 4, spread=[0] * 4, thumb=G.REST['thumb']), min(1, t * 1.6))['thumb'])
THUMB_ON = [((-.62, .62, -.48), (.6, -.1, -.75)), ((-.30, .72, -.62), (.6, .2, -.75)), ((.10, .66, -.74), (.4, .5, -.75))]
def on_fingers(H, pose, r, y0, x=(-.04, .04), upper=9.):
    """The palm looks up and a round bar lies in the hand at y0: how high is its middle (z of the hand)."""
    P = H.skin(pose); P = P[(P[:, 0] > x[0]) & (P[:, 0] < x[1]) & (abs(P[:, 1] - y0) < r)]; top = P[:, 2] - np.sqrt(r * r - (P[:, 1] - y0) ** 2); return top
def bar_path(H):
    """Where the middle of the handle is for each opening of the hand."""
    out = []; T = np.linspace(0, 1, 21)
    for t in T:
        pose = curl_pose(t); mats = H.H.turns(pose); J = H.H.J; joint = lambda f, n: G.ap(mats['ABCD'.index(f) * 3 + min(n, 2)], J[f][n]); q = np.mean([[joint(f, n) for n in range(4)] for f in 'BC'], 0)          # the joints of the two middle fingers
        s = .62 + 1.98 * t; i = min(int(s), 2); c = q[i] + (q[i + 1] - q[i]) * (s - i); d = un((q[i + 1] - q[i]) * V(0, 1, 1)); side = V(0, d[2], -d[1]); side = side if side[2] < 0 or d[1] < 0 else -side; th = .0095 if H.sex == 'male' else .0085; P = H.skin(pose); P = P[abs(P[:, 0] - c[0]) < .03]
        m = c + side * (th + R_BAR)
        for _ in range(12):          # out of the skin
            v = m - P; v[:, 0] = 0; l = np.linalg.norm(v, axis=1); k = l < R_BAR - .0015
            if not k.any(): break
            m = m + (v[k] / l[k, None]).mean(0) * (R_BAR - l[k].min()) * .6
        out.append(m * V(0, 1, 1))
    out = np.array(out); ker = np.array([.25, .5, .25])
    for _ in range(2): out[1:-1] = out[:-2] * .25 + out[1:-1] * .5 + out[2:] * .25
    return lambda t: V(*[np.interp(t, T, out[:, j]) for j in range(3)])
def dumbbell(m, ax):
    """Handle and two heads around the middle m along ax."""
    e = [(m - ax * .058, m + ax * .058)] + [(m + ax * s * .058, m + ax * s * .085) for s in (-1, 1)] + [(m + ax * s * .085, m + ax * s * .105) for s in (-1, 1)]; return [[*a, *b] for a, b in e]
DUMB = [[0, 2 * R_BAR, 2 * R_BAR, STEEL], [0, .078, .078, IRON], [0, .078, .078, IRON], [0, .066, .066, IRON], [0, .066, .066, IRON]]
def openness(n, a=.05, b=.42, c=.50, d=.92): t = np.arange(n) / (n - 1); return ss((t - a) / (b - a)) * (1 - ss((t - c) / (d - c)))
def finger_curl(sex, tmp):
    import sets.j_arms as A
    hands = Hands(sex); path = bar_path(hands); N = 36; seconds = 3.6; K = [dict(part=float(1 - u)) for u in openness(N + 1)[:-1]]; base = {**A.WR, 'tw': 2, 'wr': -4}
    def wrist(K, w): [k.update({'wr' + s: float(k['wr' + s]) + 46 * float(k['part']) - 12 for s in 'LR'}) for k in K]
    def lift(K, w): [k.update({'eb' + s: float(k['eb' + s]) + 26 * float(k['part']) for s in 'LR'}) for k in K]
    def same(K, w): [k.update(nod=float(k['nod']) + .01) for k in K]
    from flow import ONE, SIDED, spread
    full = {**{n + s: v for n, v in SIDED.items() for s in 'LR'}, **ONE, **spread(base)}; lib.ex('Finger Curl', 'fa', [{**full, **k} for k in K], seconds, None, {}, rig='palm', flow=True, camera=(1, .24, .7), gear=A.bench_seat, root='fix'); lib.ALL[-1]['set'] = 'finger-curls'
    WRONG['finger-curl'] = [M('wrist', 'Wrist curls too', 'wrists', 'home', wrist), M('half', 'Fingers open only a little', 'wrists', 'home', same), M('lift', 'Forearms lift off the legs', 'elbows', 'side', lift)]; print(B.build((len(lib.ALL) - 1, sex))); h, sec = read(tmp / f'clips/finger-curl-{sex}.bin'); nj = len(hands.J); arrays = {}
    for mode in h['paths']:
        A_ = np.frombuffer(sec[mode], '<f4').reshape(-1, nj, 3, 4).astype(float); out = np.zeros((len(A_), len(hands.names), 3, 4)); out[:, :nj] = A_; u = openness(len(A_)) * (.38 if mode == 'half' else 1); rows = []
        for i in range(len(A_)):
            row = []; pose = curl_pose(u[i])
            for s, g in (('L', 1), ('R', -1)):
                m = A_[i, hands.J.index('grip' + s)]; hands.put(out[i], s, m, pose); c = path(u[i]); row += dumbbell(G.ap(m, c * V(g, 1, 1) + V(g * .002, 0, 0)), m[:, 0])
            rows.append(row)
        arrays[mode] = out.astype('<f4'); arrays[mode + 'Parts'] = ends(rows)
    W = A_[0, hands.J.index('gripL')][:, 3]; mid = V(0, np.mean([np.frombuffer(sec['good'], '<f4').reshape(-1, nj, 3, 4)[0, hands.J.index('gripL'), 1, 3]]), np.frombuffer(sec['good'], '<f4').reshape(-1, nj, 3, 4)[0, hands.J.index('gripL'), 2, 3])
    for k in sec:
        if k not in arrays: arrays[k] = sec[k]
    close = (.9, .62, .75); h.update(rig=f'body-palm-fingers-{sex}', rigHash=sha(sex), parts=DUMB * 2, camera=view(mid + V(.02, .03, -.10), .78, close, 1.1)); h['guides'] = dict(wrist=view(mid + V(0, .02, -.06), .62, close, 1.1, .055), half=view(mid + V(0, .02, -.03), .55, close, 1.1, .055), lift=view(mid + V(0, .02, -.12), .85, (1, .25, .3), 1.1, .09)); write('finger-curl', sex, h, arrays)
    if h.get('stationary'): [(OUT / 'equipment' / (h['stationary'] + e)).write_bytes((tmp / 'equipment' / (h['stationary'] + e)).read_bytes()) for e in ('.bin', '.json')]


# --- edge finger curl: the block of the max lifts, in the left hand of the body
def level(H, u, shut, free, roll):
    """The fingers between the open hand and the half-crimp, with all pads on one level. Returns the pose, and how far the pads are along the hand and out of it."""
    lean = G.rz(roll); k = H.k['L']; bend = [[a + (b - a) * u for a, b in zip(p, q)] for p, q in zip(shut['bend'], free['bend'])]; spread = np.array(shut['spread']) * (1 - u) + np.array(free['spread']) * u; total = [sum(b) for b in bend]
    def pad(i, a2): bend[i][1] = a2; bend[i][2] = total[i] - bend[i][0] - a2; q = (H.points(dict(bend=bend, spread=spread, thumb=G.BESIDE)) @ lean.T)[(k['own'] == i) & (k['W'][:, 3 + 3 * i] > .8)]; return np.percentile(q[:, 1], 6), -q[:, 2].min()
    goal = np.mean([pad(i, bend[i][1])[0] for i in range(3)]); deep = []
    for i in range(4):
        lo, hi = 5., 105.
        for _ in range(13): a = (lo + hi) / 2; lo, hi = (a, hi) if pad(i, a)[0] > goal else (lo, a)
        y, z = pad(i, lo)
        if i < 3: deep.append(z)
    return dict(bend=bend, spread=spread, thumb=G.BESIDE), float(goal), float(np.mean(deep))
def cycle(parts):
    """Times and places in the key poses -> depth. parts: [(place, seconds to get there)]"""
    T = np.cumsum([s for _, s in parts]); t = np.arange(round(T[-1] * FPS)) / FPS; i = np.clip(np.searchsorted(T, t, 'right') - 1, 0, len(T) - 2); p = np.array([a for a, _ in parts], float); q = ss((t - T[i]) / np.maximum(T[i + 1] - T[i], 1e-9)); return (p[i] + (p[i + 1] - p[i]) * q).astype('<f4')
def edge_curl(sex):
    hands = Hands(sex); H = hands.H; names = hands.names; h, sec = read(G.APP + f'clips/max-lift-half-crimp-{sex}.bin'); arr = lambda k, *s: np.frombuffer(sec[k], '<f4').reshape(81, *s).astype(float)
    shut = L.crimp(H); roll = shut[6]; free = G.edge(H, dict(G.GRIPS['hangboard-hang-open-hand'], first=(2, 12, 8, 2), end=(62, 68, 66, 62), roll=roll))[0]; N = 25; U = np.linspace(0, 1, N); S = [level(H, u, shut[0], free, roll) for u in U]; print('edge curl', sex, 'the block moves', [round(1000 * (s[1] - S[0][1])) for s in S[::6]], 'mm along the hand,', [round(1000 * (s[2] - S[0][2])) for s in S[::6]], 'mm out of it')
    g = names.index('gripR'); point = lambda y, z: V(-1, 1, 1) * (np.linalg.inv(G.rz(roll)) @ V(0, y, -z)); arrays = dict(depth=cycle([(0, 0), (0, .5), (1, 2.0), (1, .5), (0, 1.6), (0, .4)]), faces=sec['faces'][:h['counts'][1] // 3 * 2]); h.update(counts=[sum(h['counts']) - h['counts'][1], h['counts'][1]], colors=h['colors'][:2]); print('   the plates hang', round(1000 * arr('goodRigid', 3, 7)[0, 1, 1]), 'mm over the floor')
    for mode, old in (('good', 'good'), ('wrist', 'good'), ('half', 'good'), ('elbows', 'elbows')):
        M0 = arr(old, len(names), 3, 4)[0]; P0 = arr(old + 'Parts', -1, 6)[0]; R0 = arr(old + 'Rigid', 3, 7)[0]; out = np.repeat(M0[None], N, 0); Ps, Rs = [], []; hand = M0[g]; at = G.ap(hand, point(S[0][1], S[0][2])); wrist = G.ap(hand, V(0, -L.WRIST, 0))
        for i, u in enumerate(U):
            u = u * .40 if mode == 'half' else u; pose, y, z = (S[i] if mode != 'half' else level(H, u, shut[0], free, roll)); m = hand; tilt = 0.
            if mode == 'wrist': tilt = 34 * (1 - u); m = G.mul(around(tilt, hand[:, 0], wrist), hand)
            hands.put(out[i], 'R', m, pose); now = G.ap(m, point(y, z)); d = now - at; Ps.append(P0 + np.r_[d, d]); r = R0.copy(); r[:, :3] += d; Rs.append(r)
        arrays[mode] = out.astype('<f4'); arrays[mode + 'Parts'] = ends(Ps); arrays[mode + 'Rigid'] = ends(Rs)
    c = arr('good', len(names), 3, 4)[0][g][:, 3] - V(0, .06, 0); close = (1, .30, .75); arrays.update(seeds(sex, 'wrists', 'elbows')); h.update(paths={k: k for k in ('good', 'wrist', 'half', 'elbows')}, camera=view(c + V(0, .02, 0), .86, close, .9), guides=dict(wrist=view(c + V(0, .05, 0), .62, close, .9, .055), half=view(c, .55, close, .9, .055), elbows=view(c + V(0, .18, 0), 1.0, close, .9, .09))); write('edge-finger-curl', sex, h, arrays)


# --- hand gripper
def gripper(sex, tmp):
    from flow import ONE, SIDED, spread
    hands = Hands(sex); H = hands.H; base = dict(fw=.075, fo=9, lean=1, look=-8, nod=8, uL=(.16, -1, .12), elL=(.25, -.1, -1), ebL=84, twL=92, uR=(.24, -1, .05), elR=(.3, 0, -1), ebR=14, twR=72); full = {**{n + s: v for n, v in SIDED.items() for s in 'LR'}, **ONE, **spread(base)}; N = 30; K = [{**full, 'part': float(u)} for u in squeeze(N + 1)[:-1]]
    def wrist(K, w): [k.update(wrL=float(k['wrL']) + 44 * float(k['part'])) for k in K]
    def same(K, w): [k.update(nod=float(k['nod']) + .01) for k in K]
    def shoulder(K, w): [k.update(shL=(.006, .05 * float(k['part']), .008), uL=V(.16 + .40 * float(k['part']), -1, .12)) for k in K]
    lib.ex('Hand Gripper', 'fa', K, 3.4, None, {}, rig='palm', flow=True, camera=(-.6, .2, 1)); lib.ALL[-1]['set'] = 'finger-curls'; WRONG['hand-gripper'] = [M('wrist', 'Wrist bends', 'wrists', 'home', wrist), M('half', 'Handles do not touch', 'wrists', 'home', same), M('shoulder', 'Shoulder helps', 'shoulders', 'home', shoulder)]
    print(B.build((len(lib.ALL) - 1, sex))); h, sec = read(tmp / f'clips/hand-gripper-{sex}.bin'); nj = len(hands.J); arrays = {}; size = 1 if sex == 'male' else .88
    shut = dict(bend=[(74, 100, 40), (80, 104, 38), (82, 104, 38), (82, 100, 38)], spread=[2, 1, -1, -2], thumb=THUMB_SIDE); wide = dict(bend=[(30, 50, 30), (28, 56, 30), (28, 58, 32), (30, 60, 32)], spread=[2, 1, -1, -2], thumb=THUMB_SIDE); r = .0125 * size
    def touch(pose, f):
        """Middle of a handle that lies on the middle bone of finger f."""
        T = H.turns(pose); i = 'ABCD'.index(f); J = H.J[f]; a, b = G.ap(T[3 * i + 1], J[1]), G.ap(T[3 * i + 1], J[2]); d = un((b - a) * V(0, 1, 1)); return (a + b) / 2 + V(0, d[2], -d[1]) * (r + (.0095 if sex == 'male' else .0085))
    grid = np.linspace(0, 1, 13); T_ = [np.array([touch(blend(wide, shut, u), f) for f in 'ABCD']) for u in grid]; palm = V(0, .012 * size, -(.021 if sex == 'male' else .018) - r); pivot = V(-.098 * size, palm[1] + .012, palm[2] - .012 * size); print('gripper', sex, 'fingers at', T_[0].round(3).tolist(), 'closed', T_[-1].round(3).tolist())
    end = lambda c: pivot + un(c - pivot) * .150 * size
    for mode in h['paths']:
        A_ = np.frombuffer(sec[mode], '<f4').reshape(-1, nj, 3, 4).astype(float); out = np.zeros((len(A_), len(hands.names), 3, 4)); out[:, :nj] = A_; q = squeeze(len(A_)) * (.55 if mode == 'half' else 1); rows = []
        for i in range(len(A_)):
            m = A_[i, hands.J.index('gripL')]; hands.put(out[i], 'L', m, blend(wide, shut, q[i])); hands.put(out[i], 'R', A_[i, hands.J.index('gripR')], G.REST); f = np.array([[np.interp(q[i], grid, [t[a, b] for t in T_]) for b in range(3)] for a in range(4)]).mean(0); a0, b0 = palm, f; w = lambda p: G.ap(m, p); row = []
            for c in (a0, b0): e = end(c); s = pivot + un(c - pivot) * .036 * size; row += [[*w(s), *w(e)], [*w(pivot + un(c - pivot) * .010), *w(s)]]
            n = un(np.cross(palm - pivot, f - pivot)); u1 = un(-(un(palm - pivot) + un(f - pivot))); u2 = np.cross(n, u1); ring = [pivot + .013 * size * (np.cos(t) * u1 + np.sin(t) * u2) for t in np.linspace(0, 2 * np.pi, 13)]
            for k in (-.0055, .0, .0055): row += [[*w(a + n * k), *w(b + n * k)] for a, b in zip(ring, ring[1:])]
            rows.append(row)
        arrays[mode] = out.astype('<f4'); arrays[mode + 'Parts'] = ends(rows)
    for k in sec:
        if k not in arrays: arrays[k] = sec[k]
    c = np.frombuffer(sec['good'], '<f4').reshape(-1, nj, 3, 4)[0, hands.J.index('gripL')][:, 3]; close = (.55, .45, 1); parts = [[0, 2 * r, 2 * r, IRON], [0, .0065, .0065, STEEL]] * 2 + [[0, .005, .005, STEEL]] * 36
    h.update(rig=f'body-palm-fingers-{sex}', rigHash=sha(sex), parts=parts, camera=view(c + V(.02, 0, -.06), .62, close, 1.1), guides=dict(wrist=view(c + V(0, 0, -.04), .55, close, 1.1, .055), half=view(c, .46, close, 1.1, .055), shoulder=view(c + V(.05, .22, -.1), 1.15, (-.3, .15, 1), 1., .10))); write('hand-gripper', sex, h, arrays)
THUMB_SIDE = [((-.70, .50, -.50), (.6, -.1, -.75)), ((-.52, .70, -.50), (.7, 0, -.7)), ((-.34, .85, -.40), (.75, 0, -.65))]
def squeeze(n): t = np.arange(n) / (n - 1); return ss((t - .06) / .30) * (1 - ss((t - .58) / .34))


# --- rehab: both feet stay on the floor, the open hand takes only a little weight
def rehab(sex):
    hands = Hands(sex); H = hands.H; names = hands.names; h, sec = read(G.APP + f'clips/hangboard-hang-open-hand-{sex}.bin'); h0, sec0, old = G.old(sex); A = {k: np.frombuffer(sec[k], '<f4').reshape(-1, len(names), 3, 4).astype(float) for k in h['paths']}
    at = lambda M, x: M[min(int(x), len(M) - 2)] * (1 - (x - min(int(x), len(M) - 2))) + M[min(int(x), len(M) - 2) + 1] * (x - min(int(x), len(M) - 2)); go = np.r_[np.arange(37), 36 + np.linspace(0, 1, 13)[1:] * 1.6]; hang = np.r_[np.arange(37), 36 + np.linspace(0, 1, 13)[1:] * 20]
    foot = names.index('footL'); print('rehab', sex, 'feet rise', [round(1000 * (at(A['good'], x)[foot][1, 3] - A['good'][0][foot][1, 3])) for x in (36, 38, 39.4, 42, 56)], 'mm')
    full = dict(L.crimp(H)[0]); full['bend'] = [[a + 14, b + 14, -26] for a, b, _ in full['bend']]; full['bend'][3] = [full['bend'][2][0] + 10, full['bend'][2][1] + 4, -24]; full['thumb'] = [((-.45, .80, -.40), (.6, -.1, -.8)), ((-.05, .93, -.36), (.7, .1, -.7)), ((.35, .90, -.22), (.6, .2, -.75))]; k = H.k['L']
    pads = lambda pose: (lambda q: (np.percentile(q[:, 1], 6), q[:, 2].min(), q[:, 0].mean()))(np.concatenate([H.points(pose)[(k['own'] == i) & (k['W'][:, 3 + 3 * i] > .8)] for i in range(3)])); o = pads(G.edge(H, G.GRIPS['hangboard-hang-open-hand'])[0]); c = pads(full); print('   pads open', np.round(o, 3), 'full crimp', np.round(c, 3)); g = G.GRIPS['hangboard-hang-open-hand']
    crimped = G.moved(old['good'], sex, hands.J, H, names, full, g['x'] - c[2], 0, drop=o[0] - c[0] + .004); rest = {'good': np.array([at(A['good'], x) for x in go]), 'load': np.array([at(A['good'], x) for x in hang]), 'crimp': np.array([at(crimped, x) for x in go]), 'shrug': np.array([at(A['shoulders'], x) for x in np.r_[np.arange(37), 36 + np.linspace(0, 1, 13)[1:] * 9]])}
    n = len(go) - 1; arrays = dict(depth=cycle([(0, 0), (0, .4), (36 / n, 2.8), (1, 1.2), (1, 4.6), (36 / n, .9), (0, 2.4), (0, .3)]), faces=sec['faces'][:h['counts'][1] // 3 * 2]); h.update(counts=[sum(h['counts']) - h['counts'][1], h['counts'][1]], colors=h['colors'][:2]); arrays.update({q: m.astype('<f4') for q, m in rest.items()}); arrays.update(seeds(sex, 'hips', 'wrists', 'shoulders')); s = L.h_of(sex) / 1.82
    top = h['camera']['center'][1]; home = (.80, .10, -.60); h.update(paths={q: q for q in rest}, camera=view((0, 1.16 * s, .06), 2.42 * s, home, .66), guides=dict(load=view((0, 1.10 * s, .05), 2.3 * s, home, .7, .12), crimp=view((.20 * s, top + .30, 0), .55, (.75, .20, -.65), 1.0, .055), shrug=view((0, top - .15, 0), 1.35, (.35, .08, -.93), .8, .085))); write('finger-pulley-rehab-isometrics', sex, h, arrays)


WRONG = {}
def main():
    tmp = OUT / 'tmp'; want = sys.argv[1:] or ['finger-curl', 'edge', 'gripper', 'rehab']
    for d in ('clips', 'equipment', 'tmp/clips', 'tmp/equipment'): (OUT / d).mkdir(parents=True, exist_ok=True)
    B.DATA = tmp; of = mistakes.of; mistakes.of = lambda e: WRONG[e['id']] if e['set'] == 'finger-curls' else of(e)
    for sex in ('male', 'female'):
        if 'finger-curl' in want: finger_curl(sex, tmp)
        if 'gripper' in want: gripper(sex, tmp)
        if 'edge' in want: edge_curl(sex)
        if 'rehab' in want: rehab(sex)


if __name__ == '__main__': main()
