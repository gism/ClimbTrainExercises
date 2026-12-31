"""Builds the eleven finger lifts from the floor (max lifts, no-hangs): a block or a portable board on a loading pin, first the left hand, then the right.

    TALKTOFIT=/path/to/talktofit-3d-exercises APP=app/data OUT=out python3 tools/max-lift/build.py [half-crimp ...]

The movement of the body comes from the tools of talktofit-3d-exercises (commit bb23e63), the hands with finger joints from tools/hangboard/grips.py.
Needs numpy and scipy, and numba to be fast. Copy `clips` and `equipment` from OUT into app/data. The bodies are the ones of grips.py.

The board, the blocks and the pin are drawn here from scratch: a rounded block with one wide pocket and a cord through its sides.
In the axes of a block x goes along it, y away from the wrist, z towards the fingers: the same as for the hangboard, only upside down."""
import json, os, struct, sys
from pathlib import Path
import numpy as np
OUT = Path(os.environ.get('OUT', 'out')).resolve(); os.environ['OUT'] = str(OUT); os.environ['APP'] = str(Path(os.environ['APP']).resolve())
# Both sets of tools have a module `rig`: first the hands, then the movement.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hangboard'))
import grips as G
from arm import consts
sys.path.pop(0); sys.modules.pop('rig'); sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build as B, lib, mistakes, shapes
from scipy.spatial.transform import Rotation as Rn

V = lambda *a: np.array(a, float); un, ss, ap = G.un, G.ss, G.ap
WHITE, WOOD, CORD, IRON, RED, STEEL = 0xE8E6DF, 0xC9A97C, 0x2F6F8F, 0x30353B, 0xA8413B, 0xBFC6C9
LIP, WALL, FRONT, FLOOR, ROOF = -.0161, .012, .030, -.004, .019          # the pocket: its edge, the thickness of the lip, its opening, its back, its other side
HALF, SIDE, BACK = .048, .012, .006                                       # half the pocket, and the walls around it


# --- equipment
def loops(mesh, rings, color):
    """A skin over closed outlines with the same number of points, with soft normals."""
    P = np.array(rings); n, k, _ = P.shape; tri = []
    for a in range(n - 1):
        i = np.arange(k); j = (i + 1) % k; tri += [np.stack([a * k + i, a * k + j, a * k + k + i], 1), np.stack([a * k + j, a * k + k + j, a * k + k + i], 1)]
    v = P.reshape(-1, 3); t = np.concatenate(tri); t = t if np.einsum('ij,ij->', v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])) > 0 else t[:, ::-1]; c = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); N = np.zeros_like(v)
    for q in range(3): np.add.at(N, t[:, q], c)
    mesh.add(v, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12), t, color)
def outline(hx, y0, y1, r, z, n=8):
    """Rounded rectangle"""
    a = np.concatenate([np.linspace(q, q + np.pi / 2, n) for q in np.arange(4) * np.pi / 2]); r = max(r, .0005); c = np.repeat([[hx - r, y1 - r], [-hx + r, y1 - r], [-hx + r, y0 + r], [hx - r, y0 + r]], n, 0)
    return np.c_[c[:, 0] + r * np.cos(a), c[:, 1] + r * np.sin(a), np.full(len(a), z)]
def board(m):
    """Rounded block with one pocket, open at the front (z+)."""
    hx, y0, y1, z0, z1, e = HALF + SIDE, LIP - WALL, ROOF + WALL, FLOOR - BACK, FRONT, .006; q = np.linspace(0, np.pi / 2, 6); R = []
    out = lambda d, z: outline(hx - d, y0 + d, y1 - d, .016 - d, z)
    R.append(outline(.0006, .001, .0022, .0005, z0)); R += [out(e - e * np.sin(a), z0 + e - e * np.cos(a)) for a in q]; R += [out(e - e * np.cos(a), z1 - e + e * np.sin(a)) for a in q]
    r = .0035; hole = lambda d, z: outline(HALF - d, LIP + d, ROOF - d, .008, z)          # the edge of the pocket is a little round
    R += [hole(-r + r * np.sin(a), z1 - r + r * np.cos(a)) for a in q]; R += [hole(0, FLOOR), outline(.0006, .001, .0022, .0005, FLOOR)]; loops(m, R, WHITE)
def prism(m, points, half, r, color):
    """Rounded bar along x. points: its cross-section (y, z), going round."""
    P = np.array(points, float); n = len(P); ring = []
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]; u, w = un(a - b), un(c - b); t = np.arccos(np.clip(u @ w, -1, 1)); s = min(r / np.tan(t / 2), .45 * np.linalg.norm(a - b), .45 * np.linalg.norm(c - b)); mid = b + un(u + w) * np.hypot(s, s * np.tan(t / 2)); p, q = b + u * s - mid, b + w * s - mid
        for f in np.linspace(0, 1, 7): v = p * (1 - f) + q * f; ring.append(mid + un(v) * np.linalg.norm(p))
    ring = np.array(ring); mid = ring.mean(0); at = lambda k, x: np.c_[np.full(len(ring), x), mid + (ring - mid) * k]; e = .005; q = np.linspace(0, np.pi / 2, 5); k = lambda d: 1 - d / .03
    R = [at(.02, -half)] + [at(k(e - e * np.sin(a)), -half + e - e * np.cos(a)) for a in q] + [at(k(e - e * np.cos(a)), half - e + e * np.sin(a)) for a in q] + [at(.02, half)]; loops(m, R, color)
SLOPE = [(-.026, .030), (.020, .030), (.080, -.030), (.094, -.030), (.094, -.048), (-.026, -.048)]
WIDE, NARROW, TALL = .054, .027, .100
def plates(m):
    for y, r, c in ((.0, .150, IRON), (.034, .150, IRON), (.068, .115, RED)): shapes.lathe(m, V(0, y, 0), V(0, 1, 0), [(0, .016), (0, r - .006), (.006, r), (.024, r), (.030, r - .006), (.030, r - .025), (.026, r - .030), (.026, .040), (.032, .036), (.032, .016)], c, 48)
def eye(m): shapes.torus(m, [0, .014, 0], [0, 0, 1], .012, .0032, STEEL, 28, 10)
MESHES = {'finger-board': board, 'sloper-block': lambda m: prism(m, SLOPE, .062, .010, WOOD), 'pinch-block-wide': lambda m: prism(m, [(0, WIDE / 2), (TALL, WIDE / 2), (TALL, -WIDE / 2), (0, -WIDE / 2)], .055, .006, WOOD),
          'pinch-block-narrow': lambda m: prism(m, [(0, NARROW / 2), (TALL, NARROW / 2), (TALL, -NARROW / 2), (0, -NARROW / 2)], .055, .005, WOOD), 'weight-plates': plates, 'pin-eye': eye}


# --- hands: pose, how the hand is turned (tilt, turn, roll), and where the block is from the hand
def crimp(H):
    """Half-crimp: the middle joints of three fingers at 90 degrees, the last bones flat on the edge, the little finger straighter."""
    J, k, roll = H.J, H.k['L'], 10; lean = G.rz(roll); mid = np.mean([J[f][0, 0] for f in 'ABCD']); spread = [np.degrees(np.arctan2(-(mid + (i - 1.5) * G.SPACE[H.sex] - J[f][0, 0]), np.linalg.norm(J[f][2] - J[f][0]))) - roll * .6 for i, f in enumerate('ABCD')]; second = (90, 90, 90, 48); bend = [[0, a, 0] for a in second]; pose = dict(bend=bend, spread=spread, thumb=G.BESIDE)
    def pad(i, a): bend[i][:] = [a, second[i], (92 if i < 3 else 84) - a - second[i]]; q = (H.points(pose) @ lean.T)[(k['own'] == i) & (k['W'][:, 3 + 3 * i] > .8)]; return np.percentile(q[:, 1], 6)
    top = min(pad(i, 2) for i in range(4))
    for i in range(4):
        lo, hi = 2., 62.
        for _ in range(14): a = (lo + hi) / 2; lo, hi = (a, hi) if pad(i, a) > top else (lo, a)
        pad(i, lo)
    P = H.points(pose) @ lean.T; pads = [P[(k['own'] == i) & (k['W'][:, 3 + 3 * i] > .8)] for i in range(4)]; turned = lambda a: [q @ Rn.from_euler('y', a, degrees=True).as_matrix().T for q in pads]; yaw = min(range(-6, 25), key=lambda a: np.ptp([q[:, 2].min() for q in turned(a)])); T = turned(yaw); deep = np.array([-q[:, 2].min() for q in T])
    return pose, top, deep.max(), np.mean([q[:, 0].mean() for q in T]), yaw, [round(1000 * float(d - deep.max() + .032)) for d in deep], roll


def full_crimp(H):
    """Like the half-crimp, with the end joints bent back and the thumb over the index finger. Returns the same as crimp."""
    pose, _, _, _, _, _, roll = crimp(H); k = H.k['L']; lean = G.rz(roll); bend = [[a + 14, b + 14, -26] for a, b, _ in pose['bend']]; bend[3] = [bend[2][0] + 10, bend[2][1] + 4, -24]; pose = dict(pose, bend=bend, thumb=[((-.45, .80, -.40), (.6, -.1, -.8)), ((-.05, .93, -.36), (.7, .1, -.7)), ((.35, .90, -.22), (.6, .2, -.75))])
    tip = lambda i: (H.points(pose) @ lean.T)[(k['own'] == i) & (k['W'][:, 3 + 3 * i] > .8)]; top = min(np.percentile(tip(i)[:, 1], 6) for i in range(4))
    for i in range(4):          # every finger as high as the shortest one
        lo, hi = bend[i][0] - 5, bend[i][0] + 40
        for _ in range(14): bend[i][0] = (lo + hi) / 2; lo, hi = (bend[i][0], hi) if np.percentile(tip(i)[:, 1], 6) > top else (lo, bend[i][0])
        bend[i][0] = lo
    turned = lambda a: [tip(i) @ Rn.from_euler('y', a, degrees=True).as_matrix().T for i in range(4)]; yaw = min(range(-6, 25), key=lambda a: np.ptp([q[:, 2].min() for q in turned(a)])); T = turned(yaw); deep = np.array([-q[:, 2].min() for q in T]); return pose, top, deep.max(), np.mean([q[:, 0].mean() for q in T]), yaw, [round(1000 * float(d - deep.max() + .032)) for d in deep], roll


def grip(H, name):
    """pose, turns, and the block: mesh, middle of the pads along it, its place from the hand (y, z) in the room, how far it goes up and down from there"""
    if name in ('wide-pinch', 'narrow-pinch'):
        kind = name[:-6]; w = WIDE if kind == 'wide' else NARROW; pose, tilt, up, through, face, palm, tips, across = G.pinch(H, w, kind); return pose, dict(tilt=tilt), 'pinch-block-' + kind, across, -(palm + .004), -(face + w / 2), 0, TALL
    if name == 'sloper':
        a = np.radians(45); pose, line, mid, P = G.slope(H, 45.); z = -.02
        for _ in range(20): y = (line - z * np.cos(a)) / np.sin(a); z = np.percentile(P[(P[:, 1] < y - .002) & (P[:, 1] > y - .055), 2], 1) - .001
        return pose, {}, 'sloper-block', mid, -y + SLOPE[1][0], z - SLOPE[1][1], .026, .094
    if name in ('half-crimp', 'full-crimp'): pose, up, deep, mid, yaw, on, roll = (crimp if name == 'half-crimp' else full_crimp)(H)
    else: g = G.GRIPS['hangboard-hang-' + name]; roll = g['roll']; pose, up, deep, mid, yaw, on = G.edge(H, g)
    Q = H.points(pose) @ (Rn.from_euler('y', yaw, degrees=True).as_matrix() @ G.rz(roll)).T; y, z = Q[:, 1] - up + LIP, Q[:, 2] + deep + FLOOR + .002; room = float(np.clip((FRONT - z[(y < LIP - .002) & (y > LIP - WALL)]).max(initial=0) - .0025, 0, max(min(on) / 1000 - .008, 0)))
    print(f'   {name}: bends', [[round(float(a)) for a in b] for b in pose['bend']], 'mm on the edge', on, f'room {1000 * room:.0f}')
    return pose, dict(turn=-yaw, roll=roll), 'finger-board', mid, -up + LIP, -(deep + FLOOR + .002 + room), -LIP + WALL, ROOF + WALL


AHEAD = dict(male=V(.080, 0, .04), female=V(.070, 0, .03))          # at the top the block is so far out and in front of where it stood: the arm needs room in front of the hip


# --- the body: 81 key poses. 0 left hand has lifted, 20 it is on the block, 40 standing, 60 right hand on the block, 80 it has lifted
STAND = dict(drop=.004, lean=0, u=(.27, -1, .08), el=(.3, 0, -1), eb=12, tw=90); LOW = dict(drop=.165, lean=50, nod=-10, u=(.34, -1, .16), el=(.3, 0, -1), eb=14, tw=95); UP = dict(STAND, lean=10, sh=(0, -.004, .045)); TIMES = [(0, 0), (.2, 1), (.4, 2), (.6, 3), (.8, 4), (1, 0)]
MUSCLES = 'fa g.6 lb.6 q.5 tp.4 h.4'; M = mistakes.M
def rounds(K, w):
    for k in (K[1], K[3]): k['bend'] = 42; k['lean'] = float(k['lean']) - 8; k['nod'] = 18
def leans(K, w):
    for k, s in ((K[0], 1), (K[4], -1)): k['side'] = -16 * s; k['pside'] = -5 * s
def same(K, w): pass
WRONG = [M('back', 'The lower back rounds', 'back', 'side', rounds), M('elbows', 'The arm bends to pull', 'elbows', 'front', same), M('torso', 'The body leans to the side', 'torso', 'front', leans)]


def body(sex, tmp):
    """The movement without the work of the hand, from the tools of talktofit."""
    if not lib.ALL or lib.ALL[-1]['id'] != 'max-lift-body': lib.ex('Max Lift Body', MUSCLES, [UP, LOW, STAND, LOW, UP, UP], 200 / 30, TIMES, dict(fw=.132, fo=24, kn=(.42, 0, 1)), rig='palm-flat', camera=(.8, .12, 1)); lib.ALL[-1]['set'] = 'max-lift'
    B.DATA = tmp; note = B.build((len(lib.ALL) - 1, sex)); print(note); b = (tmp / f'clips/max-lift-body-{sex}.bin').read_bytes(); n = struct.unpack('<I', b[4:8])[0]; h = json.loads(b[8:n]); sec = {k: b[n + o:n + o + l] for k, (o, l) in h['layout'].items()}
    J = B.body('palm-flat', sex)[0].rig.joints; return h, sec, {k: np.frombuffer(sec[k], '<f4').reshape(-1, len(J), 3, 4)[:81].astype(float) for k in h['paths']}, J


WRIST = .070                             # the place of the hand is in the palm, the wrist is so far behind it: there the hand bends
FLIP = np.diag([-1., -1, 1])             # the hand hangs down, the palm looks to the legs
def lift(name, sex, base, R, H, names, sha):
    h, sec, paths, J = base; ix = J.index; _, CG = consts(sex, False); _, CP = consts(sex, True); pose, turns, mesh, mid, dy, dz, above, below = grip(H, name); fr = lambda a, n: np.stack([un(a), un(n), np.cross(un(a), un(n))], 1)
    size = h_of(sex) / 1.82; good = paths['good']; rig = B.body('palm-flat', sex)[0].rig
    sides = {'R': (1, range(40, -1, -1)), 'L': (-1, range(40, 81))}
    wrist = {s: CP[s][3] - WRIST * un(CP[s][3] - CG[s][1]) for s in 'LR'}; behind = {s: CP[s][2].T @ (wrist[s] - CP[s][3]) for s in 'LR'}          # in the body at rest, and from the hand
    turned = {s: FLIP @ Rn.from_euler('y', g * turns.get('turn', 0), degrees=True).as_matrix() @ G.rx(turns.get('tilt', 0)) @ G.rz(-g * turns.get('roll', 0)) for s, (g, _) in sides.items()}
    long = {s: np.linalg.norm(CG[s][1] - CG[s][0]) + np.linalg.norm(wrist[s] - CG[s][1]) for s in 'LR'}
    skin = rig.pose(good[40]); z_leg = lambda y0, y1: skin[(skin[:, 1] > y0) & (skin[:, 1] < y1) & (abs(skin[:, 0]) < .10) & (skin[:, 2] > -.05), 2].max()
    def straight(m, s, W, share):          # the height of the hand with a straight arm
        p = ap(m[ix('upper' + s)], CG[s][0]) - turned[s] @ behind[s]; return p[1] - np.sqrt(max((long[s] * share) ** 2 - (W[0] - p[0]) ** 2 - (W[2] - p[2]) ** 2, 0))
    # the hand goes straight up in front of the legs, the block nearly touches them
    aside = .022 if sex == 'male' and name in ('front-two', 'wide-pinch') else 0          # these two hands sit closer to the middle
    y = straight(good[0], 'R', V(0, 0, .15), .997); back = {'finger-board': FLOOR - BACK, 'sloper-block': -.048, 'pinch-block-wide': -WIDE / 2, 'pinch-block-narrow': -NARROW / 2}[mesh]; zb = z_leg(y + dy - below, y + dy + above) + .010 - back; zh = zb - dz; at = {s: V(-g * mid, 0, zh) for s, (g, _) in sides.items()}; floor = straight(good[20], 'R', at['R'], .997)
    tracks = {}; result = {}
    for path, Ms in paths.items():
        out = np.zeros((81, len(names), 3, 4)); out[:, :19] = Ms; move = np.zeros((81, 3))
        for s, (g, seq) in sides.items():
            S0, E0 = CG[s][:2]; Op, Rp = CP[s][3], CP[s][2]; axis = un(Op - E0); last = None; goal = turned[s]
            seq = list(seq); rest = [i for i in range(81) if i not in seq]
            for i in seq + rest:
                m = Ms[i]; U, F, K = (m[ix(n + s)] for n in ('upper', 'fore0', 'grip')); S, E, W0 = ap(U, S0), ap(U, E0), K[:, 3]; C0 = K[:, :3] @ behind[s] + W0; l1, l2 = np.linalg.norm(E0 - S0), np.linalg.norm(wrist[s] - E0); step = abs(i - 40) / 20 if i in seq else 0.
                W = at[s] + (AHEAD[sex] * V(g, 0, 1) + V(g * aside, 0, 0) + V(0, 0, .06 if mesh.startswith('pinch') else 0)) * ss(step - 1); short = .997 if path != 'elbows' else .997 - .13 * ss(step - 1)
                own = straight(m, s, W, short); low = straight(Ms[20 if s == 'R' else 60], s, W, .997); W[1] = own + (floor - low) * (1 - ss(step - 1)) if step >= 1 else floor
                if step >= 1: move[i] = W - V(at[s][0], floor, at[s][2])
                f = ss(step / .72); slide = 1 - ss((step - .66) / .30)          # first in front of the block, then into it
                W = W + V(0, -.004, .075) * slide; new = W0 * (1 - f) + W * f + V(g * .05, 0, .13) * np.sin(np.pi * np.clip(step / .80, 0, 1)) ** 2 * (1 - .3 * f); R0 = Rn.from_matrix(np.stack([K[:, :3], goal])); Gk = K[:, :3] if f == 0 else G.Slerp([0, 1], R0)([f]).as_matrix()[0]
                off = Gk @ behind[s]; v = new + off - S; d = min(np.linalg.norm(v), (l1 + l2) * .9995); a = un(v); pole = E - S; pole = un(pole - (pole @ a) * a) * (1 - f) + V(g * .75, 0, -.65) * f; pole = un(pole - (pole @ a) * a); ca = (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d); E2 = S + a * l1 * ca + pole * l1 * np.sqrt(max(0, 1 - ca * ca)); W2 = S + a * d
                n0, n = np.cross(E - S, C0 - E), np.cross(E2 - S, W2 - E2); RU = fr(E2 - S, n) @ fr(E - S, n0).T @ U[:, :3]; RF = fr(W2 - E2, n) @ fr(C0 - E, n0).T @ F[:, :3]
                q = Rn.from_matrix(RF.T @ Gk @ Rp.T).as_quat(); tw = 2 * np.arctan2(q[:3] @ axis, q[3])
                if last is None or i == rest[0]: last = Rn.from_matrix(m[ix('fore0' + s)][:, :3].T @ m[ix('fore2' + s)][:, :3]).as_rotvec() @ axis / .84
                tw += 2 * np.pi * np.round((last - tw) / (2 * np.pi)); last = tw; out[i, ix('upper' + s)] = np.c_[RU, S - RU @ S0]
                for c, w in enumerate((0, .42, .84)): r = RF @ Rn.from_rotvec(axis * tw * w).as_matrix(); out[i, ix(f'fore{c}{s}')] = np.c_[r, E2 - r @ E0]
                hnd = np.c_[Gk, W2 - off]; out[i, ix('grip' + s)] = hnd; T = H.turns(G.between(G.REST, pose, ss((step - .30) / .40)))
                if s == 'R': T = T * np.array([[1, -1, -1, -1], [-1, 1, 1, 1], [-1, 1, 1, 1]])
                for k, nme in enumerate(G.FINGER): out[i, names.index(nme + s)] = G.mul(hnd, T[k])
                if path == 'good' and i in (0, 20, 80): print(f"      {s} {i}: elbow {np.degrees(np.arccos(un(S - E2) @ un(W2 - E2))):.0f} twist {np.degrees(tw):.0f} bend {np.degrees(np.arccos(np.clip(un(W2 - E2) @ un(-off), -1, 1))):.0f} hand {(W2 - off).round(3).tolist()} short {1000 * np.linalg.norm(W2 - off - new):.0f} mm")
        result[path] = out; tracks[path] = move
    By = floor + dy; bottom = By - below; flip = [0, 0, 1, 0] if mesh in ('finger-board', 'sloper-block') else [1, 0, 0, 0]          # the pinch blocks are the same both ways round
    ring = bottom - .070; rods = [[0, .022, .022, IRON, (0, .09, zb), (0, ring, zb)]]
    if mesh == 'finger-board':
        x = HALF + SIDE / 2; zc = zb + .010; rods += [[0, .005, .005, CORD, (-x, By + above + .002, zc), (x, By + above + .002, zc)]] + [[0, .005, .005, CORD, (g * x, bottom + .002, zc), (0, ring + .026, zb)] for g in (-1, 1)]
    else: rods += [[0, .006, .006, CORD, (0, bottom + .004, zb), (0, ring + .024, zb)]]
    arrays = {'depth': timeline(), 'faces': sec['faces']}; head = {**h, 'rig': f'body-palm-fingers-{sex}', 'rigHash': sha, 'parts': [r[:4] for r in rods], 'rigid': [mesh, 'weight-plates', 'pin-eye'], 'paths': {k: k for k in result}}
    for k, out in result.items():
        up = tracks[k]; e = np.array([[[*(np.array(r[4]) + u), *(np.array(r[5]) + u)] for r in rods] for u in up]); rows = np.array([[[*(V(0, By, zb) + u), *flip], [*(V(0, .002, zb) + u), 0, 0, 0, 1], [*(V(0, ring, zb) + u), 0, 0, 0, 1]] for u in up])
        arrays[k] = out.astype('<f4'); arrays[k + 'Parts'] = e.astype('<f4'); arrays[k + 'Rigid'] = rows.astype('<f4')
    for k in sec:
        if k[-1] in 'LR' and k[:-1] in ('back', 'elbows', 'torso', 'hips', 'shoulders', 'chest'): arrays[k] = sec[k]
    head['camera'] = dict(center=[0, .90 * size, .08], height=1.98 * size, width=1.25, **{'from': un(V(.62, .16, 1)).round(4).tolist()}); head.pop('stationary', None)
    look = lambda y, high, way, r: dict(center=[0, round(y * size, 3), .06], height=round(high * size, 3), width=round(high * .8, 3), radius=r, **{'from': un(V(*way)).round(4).tolist()})
    head['guides'] = dict(back=look(.82, 1.75, (1, .10, .12), .12), elbows=look(.98, 1.45, (.35, .12, 1), .09), torso=look(.95, 1.80, (.12, .10, 1), .14))
    lay, pay = {}, b''
    for k, x in arrays.items(): x = x if isinstance(x, bytes) else x.tobytes(); lay[k] = [len(pay), len(x)]; pay += x + b'\0' * (-len(x) % 4)
    j = json.dumps({**head, 'layout': lay}, separators=(',', ':')).encode(); st = (8 + len(j) + 15) // 16 * 16; (OUT / 'clips' / f'max-lift-{name}-{sex}.bin').write_bytes(b'TTF1' + struct.pack('<I', st) + j + b' ' * (st - 8 - len(j)) + pay)
    print(f'      lifts {1000 * tracks["good"][0][1]:.0f} mm, block {By:.2f} m high on the floor, {len(pay) // 1024} kB')


def h_of(sex): return 1.71 if sex == 'female' else 1.82
def timeline():
    """Where the movement is at 30 pictures a second, as a share of the key poses."""
    way = [(40, 0), (40, .4), (20, 1.7), (20, .35), (0, 1.3), (0, 2.0), (20, 1.4), (20, .25), (40, 1.4), (40, .3), (60, 1.7), (60, .35), (80, 1.3), (80, 2.0), (60, 1.4), (60, .25), (40, 1.4)]; T = np.cumsum([s for _, s in way]); t = np.arange(round(T[-1] * 30)) / 30; return (np.interp(t, T, [k for k, _ in way]) / 80).astype('<f4')


NAMES = ('half-crimp', 'full-crimp', 'open-hand', 'front-three', 'back-three', 'front-two', 'middle-two', 'back-two', 'sloper', 'wide-pinch', 'narrow-pinch')
def main():
    tmp = OUT / 'tmp'
    for d in ('clips', 'equipment', 'tmp/clips', 'tmp/equipment'): (OUT / d).mkdir(parents=True, exist_ok=True)
    for name, draw in MESHES.items(): shapes.make(draw).save(OUT / 'equipment', name)
    of = mistakes.of; mistakes.of = lambda e: WRONG if e['set'] == 'max-lift' else of(e)
    for sex in ('male', 'female'):
        base = body(sex, tmp); R, H, J, names, _ = G.body(sex); assert J == base[3], (J, base[3]); sha = clip_head(G.APP + f'clips/hangboard-hang-sloper-{sex}.bin')['rigHash']
        for name in sys.argv[1:] or NAMES: print(name, sex); lift(name, sex, base, R, H, names, sha)
def clip_head(f): b = Path(f).read_bytes(); return json.loads(b[8:struct.unpack('<I', b[4:8])[0]])


if __name__ == '__main__': main()
