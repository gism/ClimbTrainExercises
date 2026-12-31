"""Hangs with other grips than the half-crimp: open hand, three and two fingers, sloper and pinches.

    TALKTOFIT=/path/to/talktofit-3d-exercises APP=app/data OUT=out python3 tools/hangboard/grips.py

First it builds body-palm-fingers-* (the player looks for `-palm-` in the name): hands with three joints in each finger and in the thumb. Then it takes the movement of `hangboard-hang` from APP,
moves the hands to the other holds of the board, or to pinch blocks, and closes the fingers around them.

Hand axes: x to the little finger, y to the fingertips, -z out of the palm. Angles in degrees, 0 = straight, positive = bent."""
import hashlib, json, os, struct
import numpy as np
from scipy.spatial.transform import Rotation as Rn, Slerp
import hand
from arm import consts
from paths import OUT
from rig import T as TYPES
from skinpy import merge, skin, smooth_wrist

APP = os.path.join(os.path.abspath(os.environ['APP']), '')
ss = lambda t: (t := np.clip(t, 0, 1)) * t * (3 - 2 * t)
un = lambda v: v / np.linalg.norm(v)
ap = lambda m, x: m[..., :3] @ x + m[..., 3]
def about(R, c): return np.c_[R, c - R @ c]
def mul(a, b): return np.c_[a[:, :3] @ b[:, :3], a[:, :3] @ b[:, 3] + a[:, 3]]
rx = lambda d: Rn.from_euler('x', d, degrees=True).as_matrix()
rz = lambda d: Rn.from_euler('z', d, degrees=True).as_matrix()
FINGER = [f'grip{f}{k}' for f in 'ABCD' for k in '123'] + [f'gripT{k}' for k in '123']       # A index, B middle, C ring, D little finger, T thumb


class Hand:
    """The open hand of one body: joints of the fingers and what each point of the skin follows. Everything for the left hand, x is mirrored for the right."""
    def __init__(self, R, sex):
        self.sex = sex; m = sex == 'male'; self.R = R; self.e = {}; self.k = {}
        for s in 'LR':
            e, X, F, t, sg = hand.fingers(R, sex, 'grip' + s); self.e[s] = e
            self.X, self.F, self.sg = X, F, sg; self.k[s] = self.measure(X, F, m)
        self.J = self.k['L']['J']

    def measure(self, X, F, m):
        B = np.array([.044, .049, .045, .036] if m else [.037, .042, .038, .029]); cut, th = hand.CFG[self.sex]['cut'], hand.CFG[self.sex]['th']
        top = np.array([X[f, 1].max() for f in F]); L = top - th * .5 - B; own = -np.ones(len(X), int)
        for i, f in enumerate(F): own[f] = i
        J = {}; ys = []
        for i, f in enumerate(F):
            P = X[f]; lo, hi = P[:, 1].min(), top[i] - th; g = np.linspace(lo + .004, hi, 7); C = []
            for y in g: q = P[abs(P[:, 1] - y) < .005]; C.append((q.min(0) + q.max(0)) / 2 if len(q) > 3 else [np.nan] * 3)
            C = np.array(C); ok = ~np.isnan(C[:, 0]); px, pz = np.polyfit(g[ok], C[ok, 0], 1), np.polyfit(g[ok], C[ok, 2], 1)
            y = B[i] + np.array([0, .46, .74, 1.]) * L[i]; z = np.polyval(pz, np.maximum(y, cut)); z[0] = np.polyval(pz, cut) + (cut - y[0]) * .25
            J['ABCD'[i]] = np.stack([np.polyval(px, y), y, z], 1); ys.append(y)
        tip = X[(X[:, 0] < X[:, 0].min() + .012)].mean(0); cmc = np.array([-.038, -.012, -.022] if m else [-.034, -.012, -.020])
        end = tip + un(tip - cmc) * .004; J['T'] = np.array([cmc, cmc + (end - cmc) * .46 + [0, 0, -.002], cmc + (end - cmc) * .74, end])
        # --- weights: hand, 12 finger joints, 3 thumb joints
        W = np.zeros((len(X), 16)); cx = np.stack([np.interp(X[:, 1], J[k][:, 1], J[k][:, 0]) for k in 'ABCD'], 1); w = np.exp(-((X[:, :1] - cx) / (.0085 if m else .0075)) ** 2 / 2) + 1e-12; w /= w.sum(1, keepdims=True)
        for i, f in enumerate(F): w[f] = np.eye(4)[i]
        for i in range(4):
            y = X[:, 1]; j = ys[i]; a = [ss((y - (j[0] - .012)) / .030), ss((y - (j[1] - .0085)) / .017), ss((y - (j[2] - .007)) / .014)]
            W[:, 1 + 3 * i] = w[:, i] * (a[0] - a[1]); W[:, 2 + 3 * i] = w[:, i] * (a[1] - a[2]); W[:, 3 + 3 * i] = w[:, i] * a[2]
        u = un(J['T'][3] - J['T'][0]); l = np.linalg.norm(J['T'][1:] - J['T'][0], axis=1); s = (X - J['T'][0]) @ u; side = ss((-(X[:, 0] + .024 + .030 * ss(X[:, 1] / .040))) / .026) * (own < 0) * (X[:, 1] > -.045)
        a = [ss((s + .004) / .040), ss((s - l[0] + .010) / .020), ss((s - l[1] + .008) / .016)]
        T = np.stack([a[0] - a[1], a[1] - a[2], a[2]], 1).clip(0) * side[:, None]; W *= (1 - T.sum(1))[:, None]; W[:, 13:] = T; W[:, 0] = np.clip(1 - W[:, 1:].sum(1), 0, 1)
        return dict(J=J, W=W, X=X, own=own)

    def turns(self, pose):
        """Matrix of each of the 15 joints in the axes of the (left) hand."""
        out = []; J = self.J
        for i, k in enumerate('ABCD'):
            a = pose['bend'][i]; P = J[k]; seg = np.diff(P, axis=0); rest = np.degrees(np.arctan2(-seg[:, 2], seg[:, 1])); lean = np.degrees(np.arctan2(-seg[0, 0], seg[0, 1])); M = np.c_[np.eye(3), np.zeros(3)]; done = 0; goal = np.cumsum(a)
            back = [0, 0, .002]
            for n in range(3):
                now = goal[n] - rest[n]; r = rx(-(now - done)); done = now
                if n == 0: r = r @ rz(pose['spread'][i] - lean)
                M = mul(M, about(r, P[n] + back)); out.append(M)
        P = J['T']; seg = np.diff(P, axis=0); M = np.c_[np.eye(3), np.zeros(3)]; prev = np.eye(3); n0 = np.array([.55, -.15, -.82])
        frame = lambda u, n: (lambda u, n: np.stack([u, n, np.cross(u, n)], 1))(un(u), un(n - (n @ un(u)) * un(u)))
        for d, sg in zip(pose['thumb'], seg):
            r = np.eye(3) if d is None else frame(np.array(d[0], float), np.array(d[1], float)) @ frame(sg, n0).T; M = mul(M, about(prev.T @ r, P[len(out) - 12])); prev = r; out.append(M)
        return np.array(out)

    def points(self, pose):
        """The skin of the left hand in this pose."""
        k = self.k['L']; M = np.concatenate([[np.c_[np.eye(3), np.zeros(3)]], self.turns(pose)]); return np.einsum('vj,jab,vb->va', k['W'], M[:, :, :3], k['X']) + k['W'] @ M[:, :, 3]


# --- the grips. use: the fingers on the hold, first: bend of their first joint, end: total bend of the last one, roll: how far the hand leans to the thumb side, which lifts the little finger.
BESIDE = [((-.58, .80, -.14), (.7, -.1, -.7)), ((-.40, .91, -.02), (.8, 0, -.6)), ((-.22, .97, .06), (.85, 0, -.5))]          # the thumb next to the hand, not on the hold
FREE = (-14, 104, 62)                                   # fingers that are not used: the first bone up, the rest bent down
TWIST = 24
SPACE = dict(male=.0195, female=.0178)
GRIPS = {
    'hangboard-hang-open-hand': dict(use=(0, 1, 2, 3), first=(8, 24, 18, 6), end=(80, 88, 86, 80), roll=13, x=.2095),
    'hangboard-hang-front-three': dict(use=(0, 1, 2), first=(6, 20, 10), end=(80, 88, 84), roll=2, x=.2095),
    'hangboard-hang-back-three': dict(use=(1, 2, 3), first=(24, 18, 6), end=(88, 86, 80), roll=15, x=.2095),
    'hangboard-hang-front-two': dict(use=(0, 1), first=(4, 14), end=(80, 86), roll=-9, x=.1425),
    'hangboard-hang-middle-two': dict(use=(1, 2), first=(14, 6), end=(86, 82), roll=9, x=.1425),
    'hangboard-hang-back-two': dict(use=(2, 3), first=(18, 6), end=(86, 80), roll=15, x=.1425),
}


def edge(H, g):
    """Bends the fingers so that all the pads lie on one level edge: the finger that reaches least stays straight, the others bend to its height.
    Returns the pose, and height, depth and middle of the pads in the axes of the leaning hand."""
    J, sp, use, k = H.J, SPACE[H.sex], g['use'], H.k['L']; lean = rz(g['roll']); mid = np.mean([J[f][0, 0] for f in 'ABCD']); spread = np.zeros(4)
    for i, f in enumerate('ABCD'): spread[i] = np.degrees(np.arctan2(-(mid + (i - 1.5) * sp - J[f][0, 0]), np.linalg.norm(J[f][2] - J[f][0]))) - g['roll'] * .6
    bend = [list(FREE) for _ in range(4)]
    def pad(n, a2):
        i, a1 = use[n], g['first'][n]; bend[i] = [a1, a2, max(g['end'][n] - a1 - a2, 5)]
        q = (H.points(dict(bend=bend, spread=spread, thumb=BESIDE)) @ lean.T)[(k['own'] == i) & (k['W'][:, 3 + 3 * i] > .8)]; return np.percentile(q[:, 1], 6), q[:, 2].min(), q[:, 0].mean()
    top = min(pad(n, 8)[0] for n in range(len(use))); at = []
    for n in range(len(use)):
        lo, hi = 8., 95.
        for _ in range(14): a2 = (lo + hi) / 2; lo, hi = (a2, hi) if pad(n, a2)[0] > top else (lo, a2)
        at.append(pad(n, lo))
    # Then the hand turns around the forearm until the fingers lie equally deep on the edge, at most by TWIST.
    P = H.points(dict(bend=bend, spread=spread, thumb=BESIDE)) @ lean.T; pads = [P[(k['own'] == i) & (k['W'][:, 3 + 3 * i] > .8)] for i in use]; turned = lambda a: [q @ Rn.from_euler('y', a, degrees=True).as_matrix().T for q in pads]
    yaw = min(np.arange(-6, TWIST + 1), key=lambda a: np.ptp([q[:, 2].min() for q in turned(a)]) + .0001 * abs(a)); T = turned(yaw); deep = np.array([-q[:, 2].min() for q in T])
    return dict(bend=bend, spread=spread, thumb=BESIDE), float(np.mean([a[0] for a in at])), float(deep.max()), float(np.mean([q[:, 0].mean() for q in T])), float(yaw), [round(1000 * float(d - deep.max() + .032)) for d in deep]


def slope(H, angle):
    """The whole hand flat on a slope, bent at the knuckles. Returns the pose, and the lowest line of the fingers on the slope: how far it lies from the axes of the hand."""
    pose = dict(bend=[[angle - 9, 6, 3], [angle - 10, 7, 3], [angle - 9, 6, 3], [angle - 7, 5, 2]], spread=[7, 2, -4, -9], thumb=[((-.66, .74, -.12), (.6, -.1, -.8)), ((-.52, .85, -.10), (.6, -.1, -.8)), ((-.38, .90, -.20), (.5, -.2, -.8))])
    P = H.points(pose); k = H.k['L']; n = np.array([0, np.sin(np.radians(angle)), np.cos(np.radians(angle))]); on = (k['own'] >= 0) & (k['W'][:, [2, 3, 5, 6, 8, 9, 11, 12]].sum(1) > .5)
    return pose, float(np.percentile((P @ n)[on], 3)), float(P[on, 0].mean()), P


PINCH = dict(wide=dict(tilt=34, face=-.012, bend=[[4, 34, -8], [2, 42, -14], [4, 36, -10], [8, 26, -4]]),         # the middle joints open, wider than 90 degrees
             narrow=dict(tilt=18, face=.040, bend=[[-8, 104, 8], [-2, 106, 4], [-4, 110, 2], [-6, 116, 0]]))         # and closed, narrower than 90 degrees


def pinch(H, wide, kind):
    """Fingers on one side of a block, thumb on the other side. The hand tips back so that the palm is under the block. Returns the pose, the tilt, and in the
    axes of the hand: the way up along the block, the way through it to the thumb, where the side of the fingers is and how high the thumb is."""
    g, J, k = PINCH[kind], H.J, H.k['L']; d = np.radians(g['tilt']); up, through = np.array([0, np.cos(d), -np.sin(d)]), np.array([0, -np.sin(d), -np.cos(d)]); pose = dict(bend=g['bend'], spread=[3, 1, -1, -4], thumb=BESIDE)
    pose['bend'] = bend = [list(b) for b in g['bend']]; tip = lambda i: np.percentile((H.points(pose) @ through)[(k['own'] == i) & (k['W'][:, 3 + 3 * i] > .9)], 97); face = g['face'] * (1 if H.sex == 'male' else .87)
    for i in range(4):          # each finger bends at the knuckle until it touches, the rest of it keeps its direction
        a1, a2 = bend[i][:2]; lo, hi = -30., 50.
        for _ in range(14):
            m = (lo + hi) / 2; bend[i][:2] = [m, a2 - (m - a1)]; lo, hi = (m, hi) if tip(i) < face else (lo, m)
    print(f'    {kind} bends', [[round(float(a)) for a in b] for b in bend])
    P = H.points(pose); pads = P[(k['own'] >= 0) & (k['own'] < 3) & (k['W'][:, [3, 6, 9]].sum(1) > .9)]; across = pads[:, 0].mean()
    l = np.linalg.norm(np.diff(J['T'], axis=0), axis=1); a = J['T'][0]; far = face + wide + .010; reach = l.sum() * .965
    for _ in range(5):
        # the tip as high as the thumb can reach, and at most as high as the fingers
        x = np.array([across - .014, 0, 0]); base = a - x * [1, 0, 0]; gap = far - a @ through; side = across - .014 - a[0]; high = min(a @ up + np.sqrt(max(reach ** 2 - gap ** 2 - side ** 2, 1e-6)), np.median(pads @ up)); goal = x + up * high + through * far
        last = un(up + through * -.10 + [.05, 0, 0]); wrist = goal - last * l[2]; v = wrist - a; m = min(np.linalg.norm(v), (l[0] + l[1]) * .999); v = un(v); c = (l[0] ** 2 + m * m - l[1] ** 2) / (2 * l[0] * m); out = through + [-.3, 0, 0]; out = un(out - (out @ v) * v); knee = a + v * l[0] * c + out * l[0] * np.sqrt(max(0, 1 - c * c))
        pose['thumb'] = [(un(knee - a), (.55, 0, 0) - .7 * through), (un(a + v * m - knee), -through), (last, -through)]; Q = H.points(pose); t = Q[k['W'][:, 15] > .9]; miss = face + wide - np.percentile(t @ through, 4); far += miss
    print(f'    {kind} pinch: thumb {1000 * miss:.1f} mm from the block, thumb {high:.3f} and fingers {np.median(pads @ up):.3f} high'); 
    inside = (Q @ through > face + .008) & (Q @ through < face + wide - .008) & (abs(Q[:, 0] - across) < .045) & (k['own'] < 0) & (k['W'][:, 14:].sum(1) < .3); palm = max(np.percentile((Q @ up)[inside], 97), np.percentile(t @ up, 5) - .004)
    print(f'    palm {palm:.3f}, thumb from {(t @ up).min():.3f} to {(t @ up).max():.3f}')
    return pose, g['tilt'], up, through, float(face), float(palm), float((Q @ up).max()), float(across)


def body(sex):
    """The new body, with the skin of the fingers shared between their joints."""
    R = merge(sex); H = Hand(R, sex); J = R['h']['joints']; names = J + [n + s for s in 'LR' for n in FINGER]; info = {}
    for s in 'LR':
        for q, v in enumerate(R['own'][H.e[s]]): info[v] = (s, H.k[s]['W'][q])
    return R, H, J, names, info


def shared(R, J, names, info):
    sp, bo, bi = [], [], []
    for v in range(len(R['spans'])):
        a = slice(R['start'][v], R['start'][v + 1]); b, m = R['bones'][a], R['bind'][a]
        if v in info and info[v][1][1:].sum() > 1e-3:
            s, w = info[v]; x = m[0, :3]; j = [J.index('grip' + s)] + [names.index(n + s) for n in FINGER]; k = np.argsort(-w)[:4]; k = k[w[k] > .006]; ww = w[k] / w[k].sum(); b = np.array([j[i] for i in k], 'u1'); m = np.array([[*(x * q), q] for q in ww], '<f4')
        sp.append(len(b)); bo.append(b); bi.append(m)
    R['spans'], R['bones'], R['bind'] = np.array(sp, 'u1'), np.concatenate(bo).astype('u1'), np.concatenate(bi).astype('<f4'); R['start'] = np.r_[0, np.cumsum(sp)]; R['own'] = np.repeat(np.arange(len(sp)), sp)


def old(sex):
    b = open(APP + f'clips/hangboard-hang-{sex}.bin', 'rb').read(); n = struct.unpack('<I', b[4:8])[0]; h = json.loads(b[8:n]); J = json.load(open(APP + f"rigs/{h['rig']}.json"))['joints']; sec = lambda k: b[n + h['layout'][k][0]:][:h['layout'][k][1]]
    return h, sec, {m: np.frombuffer(sec(m), '<f4').reshape(-1, len(J), 3, 4).astype(float)[:, :19] for m in h['paths']}


REST = dict(bend=[(14, 26, 16), (18, 28, 16), (20, 30, 18), (22, 30, 18)], spread=[3, 1, -1, -3], thumb=[((-.60, .74, -.30), (.6, -.1, -.75)), ((-.46, .85, -.26), (.7, 0, -.7)), ((-.34, .90, -.26), (.75, 0, -.65))])
def between(a, b, t):
    mixv = lambda p, q: tuple(np.array(p) * (1 - t) + np.array(q) * t)
    return dict(bend=[mixv(p, q) for p, q in zip(a['bend'], b['bend'])], spread=np.array(a['spread']) * (1 - t) + np.array(b['spread']) * t, thumb=[(mixv(p[0], q[0]), mixv(p[1], q[1])) for p, q in zip(a['thumb'], b['thumb'])])


def moved(M, sex, J, H, names, pose, x, turn, tilt=0., roll=0., drop=0., depth=0.):
    """The hang with the hands at +-x, turned by `turn` around the forearm, closing into `pose`. M: key poses of the old clip. drop: how far the hands go up, one number or one for each key pose; depth: and towards the climber."""
    drop = np.broadcast_to(drop, len(M))
    ix = J.index; _, CG = consts(sex, False); _, CP = consts(sex, True); n1 = 57; out = np.zeros((len(M), len(names), 3, 4)); out[:, :19] = M; fr = lambda a, n: np.stack([un(a), un(n), np.cross(un(a), un(n))], 1)
    for s, g in (('L', -1), ('R', 1)):
        S0, E0 = CG[s][:2]; Op, Rp = CP[s][3], CP[s][2]; axis = un(Op - E0); end = M[n1 - 1, ix('grip' + s)][:, 3]; last = None
        for i, m in enumerate(M):
            u = min(i / (n1 - 1), 1); reach = np.clip(u / .56, 0, 1); f = ss(reach); U, F, G = (m[ix(n + s)] for n in ('upper', 'fore0', 'grip')); S, E, W = ap(U, S0), ap(U, E0), G[:, 3].copy(); l1, l2 = np.linalg.norm(E - S), np.linalg.norm(W - E)
            new = W + np.array([g * x - end[0], drop[i], depth]) * f; v = new - S; d = min(np.linalg.norm(v), (l1 + l2) * .9995); a = un(v); pole = E - S; pole = un(pole - (pole @ a) * a); ca = (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d); E2 = S + a * l1 * ca + pole * l1 * np.sqrt(max(0, 1 - ca * ca)); W2 = S + a * d
            n0, n = np.cross(E - S, W - E), np.cross(E2 - S, W2 - E2); RU = fr(E2 - S, n) @ fr(E - S, n0).T @ U[:, :3]; RF = fr(W2 - E2, n) @ fr(W - E, n0).T @ F[:, :3]
            local = Rn.from_euler('y', g * turn * f, degrees=True).as_matrix() @ rx(tilt * f) @ rz(g * -1 * roll * f); Gk = G[:, :3] @ local
            q = Rn.from_matrix(RF.T @ Gk @ Rp.T).as_quat(); tw = 2 * np.arctan2(q[:3] @ axis, q[3])
            if last is None:
                q0 = Rn.from_matrix(m[ix('fore0' + s)][:, :3].T @ m[ix('fore2' + s)][:, :3]).as_rotvec() @ axis / .84; last = q0
            tw += 2 * np.pi * np.round((last - tw) / (2 * np.pi)); last = tw
            out[i, ix('upper' + s)] = np.c_[RU, S - RU @ S0]
            for c, w in enumerate((0, .42, .84)): r = RF @ Rn.from_rotvec(axis * tw * w).as_matrix(); out[i, ix(f'fore{c}{s}')] = np.c_[r, E2 - r @ E0]
            hnd = np.c_[Gk, W2]; out[i, ix('grip' + s)] = hnd; T = H.turns(between(REST, pose, ss((reach - .45) / .5)))
            if s == 'R': T = T * np.array([[1, -1, -1, -1], [-1, 1, 1, 1], [-1, 1, 1, 1]])
            for k, nme in enumerate(FINGER): out[i, names.index(nme + s)] = mul(hnd, T[k])
        el = np.degrees(np.arccos(un(S - E2) @ un(W2 - E2))); print(f'    {s} elbow {el:.0f} twist {np.degrees(tw):.0f} hand {W2.round(3).tolist()}', end='')
    print(); return out


LIP, FLOOR = -.0161, -.004            # height of the edge and back wall of the pockets of the board (see hang.py)
def write_clip(name, sex, h, sec, paths, change, sha):
    S = {'depth': sec('depth'), 'faces': sec('faces')}
    for k, v in paths.items(): S[k] = np.array(v).astype('<f4').tobytes()
    for k in h['layout']:
        if k[-1] in 'LR' and k[:-1] in paths: S[k] = sec(k)
    lay, pay = {}, b''
    for k, x in S.items(): lay[k] = [len(pay), len(x)]; pay += x + b'\0' * (-len(x) % 4)
    j = json.dumps({**h, 'rig': f'body-palm-fingers-{sex}', 'rigHash': sha, 'paths': {k: k for k in paths}, 'guides': {k: v for k, v in h['guides'].items() if k in paths}, **change, 'layout': lay}, separators=(',', ':')).encode(); st = (8 + len(j) + 15) // 16 * 16
    open(OUT + f'clips/{name}-{sex}.bin', 'wb').write(b'TTF1' + struct.pack('<I', st) + j + b' ' * (st - 8 - len(j)) + pay)


def close_up(h, y): c = dict(h['camera']); c['center'] = [0.0, round(y - .33, 3), 0.0]; c['height'], c['width'] = 1.22, .95; return c
TOP = dict(front=(.030, .020), back=(-.030, .080))            # the slope at the top of the board, over its outer pockets: (z, y)
WOOD = 0xC9A97C
def shift(parts, dy, dz):
    """The frame of the old clip, moved along with the board."""
    f = lambda y, z: (round(y + (dy if y > .1 else 0), 4), round(z + (dz if abs(z) < .06 else 0), 4)); return [[*p[:4], p[4], *f(*p[5:7]), p[7], *f(*p[8:10])] for p in parts]


def build(sex):
    R, H, J, names, info = body(sex); h, sec, old_paths = old(sex); keep = [k for k in old_paths if k != 'neck']; Yb0, Zb0 = h['pieces'][0][2:4]
    ref = old_paths['good'][56].copy(); smooth_wrist(R, ref, sex, -.070, .034); shared(R, J, names, info); b, lay = b'', {}
    for k in ('weld', 'uv', 'indices', 'spans', 'bones', 'bind'): x = R[k].astype(TYPES[k]).tobytes(); lay[k] = [len(b), len(x)]; b += x + b'\0' * (-len(x) % 4)
    open(OUT + f'rigs/body-palm-fingers-{sex}.bin', 'wb').write(b); json.dump(dict(R['h'], joints=names, layout=lay), open(OUT + f'rigs/body-palm-fingers-{sex}.json', 'w')); sha = hashlib.sha256(b).hexdigest()
    end = ref[J.index('gripR')][:, 3]
    run = lambda pose, x, turn=0, **more: {k: moved(old_paths[k], sex, J, H, names, pose, x, turn, **more) for k in keep}
    board = lambda Yb, Zb: [['hangboard', 0, round(float(Yb), 5), round(float(Zb), 5), 0, 1, 0, 0]]; cam = close_up(h, float(end[1]))
    for name, g in GRIPS.items():
        pose, up, deep, mid, yaw, on = edge(H, g); print(name, sex, 'bends', [[round(float(a)) for a in x] for x in pose['bend']], f'turned {yaw:.0f}, mm on the edge {on}')
        # Room for the knuckles in front of the board, as long as every finger keeps 8 mm on the edge.
        Q = H.points(pose) @ (Rn.from_euler('y', yaw, degrees=True).as_matrix() @ rz(g['roll'])).T; y, z = Q[:, 1] - up + LIP, Q[:, 2] + deep + FLOOR + .002; into = max((.030 - z[(y < LIP - .002) & (y > -.030)]).max(), (.005 - z[(y <= -.030) & (y > -.080)]).max(initial=0)); room = float(np.clip(into - .0025, 0, max(min(on) / 1000 - .008, 0))); print(f'    room for the knuckles {1000 * room:.0f} mm')
        Yb, Zb = end[1] + up - LIP, end[2] + deep + FLOOR + .002 + room
        write_clip(name, sex, h, sec, run(pose, g['x'] - mid, -yaw, roll=g['roll']), dict(pieces=board(Yb, Zb), parts=shift(h['parts'], Yb - Yb0, Zb - Zb0), camera=cam), sha)
    # --- sloper: board points are (Yb + y, Zb - z), the slope goes up and away
    (z0, y0), (z1, y1) = TOP['front'], TOP['back']; angle = np.degrees(np.arctan2(z0 - z1, y1 - y0)); pose, line, mid, P = slope(H, float(angle))
    # the front edge of the slope: as far along the fingers as the palm needs room under it
    a = np.radians(angle); z = -.02
    for _ in range(20): y = (line - z * np.cos(a)) / np.sin(a); z = np.percentile(P[(P[:, 1] < y - .002) & (P[:, 1] > y - .055), 2], 1) - .001
    start = np.array([y, z]); print('    front edge of the slope at', start)
    Yb, Zb = end[1] + start[0] - y0, end[2] - start[1] + z0; print('hangboard-hang-sloper', sex, f'slope {angle:.0f}')
    write_clip('hangboard-hang-sloper', sex, h, sec, run(pose, .2095 - mid), dict(pieces=board(Yb, Zb), parts=shift(h['parts'], Yb - Yb0, Zb - Zb0), camera=cam), sha)
    # --- pinches: blocks under a beam, the palms face each other
    for kind, wide in (('wide', .056 if sex == 'male' else .050), ('narrow', .028 if sex == 'male' else .025)):
        # Turned by 90 degrees: the palm (-z of the hand) looks to the middle. The block goes where the fingers and the thumb of the left hand are.
        pose, tilt, up, through, face, palm, tips, across = pinch(H, wide, kind); print(f'hangboard-hang-{kind}-pinch', sex); turn = -90; Gk = np.diag([-1., 1, -1]) @ Rn.from_euler('y', -turn, degrees=True).as_matrix() @ rx(tilt)
        at = Gk @ (np.array([across, 0, 0]) + through * (face + wide / 2) ); x = .21 + at[0]; z = end[2] + at[2]; low = end[1] + palm + .004; top = end[1] + tips + .035
        beam = [p for p in shift(h['parts'], top + .04 - Yb0, 0) if p[3] != 12831436]; blocks = [[1, wide, .10, WOOD, g * .21, low, z, g * .21, top, z] for g in (-1, 1)]
        y = top + .0225; arms = [[1, .045, .045, 13950174, g * .27, y, .46, g * .27, y, z - .03] for g in (-1, 1)] + [[1, .62, .10, 13950174, 0, top, z, 0, top + .045, z]]
        write_clip(f'hangboard-hang-{kind}-pinch', sex, h, sec, run(pose, x, turn, tilt=tilt), dict(pieces=[], parts=beam + arms + blocks, camera=cam), sha)


if __name__ == '__main__':
    for d in ('clips', 'rigs'): os.makedirs(OUT + d, exist_ok=True)
    np.set_printoptions(precision=3, suppress=True)
    for sex in ('male', 'female'): build(sex)
