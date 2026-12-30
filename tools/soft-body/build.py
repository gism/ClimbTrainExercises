"""Builds a softer, less muscular man and woman for the same skeleton, so that every clip works with them unchanged.

The shape comes from the MakeHuman base mesh and targets (CC0), https://github.com/makehumancommunity/mpfb2. It is posed like the
bodies of talktofit, and the surface of those bodies is then laid over it: the triangles, joints, skin weights and hands stay.

    TALKTOFIT=<talktofit clone> MPFB=<mpfb2 clone> RIGS=<app/data/rigs> OUT=<folder> python3 build.py
"""
import gzip, json, os, sys
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
from rig import Rig
from body import CENTRES

DATA = Path(os.environ['MPFB']) / 'src/mpfb/data'; RIGS = Path(os.environ['RIGS']); OUT = Path(os.environ['OUT'])
# Shares of the MakeHuman targets: (muscle, weight) from least to most. 1 = average.
SHAPE = dict(male=dict(muscle=.85, weight=.95), female=dict(muscle=.7, weight=.95))
unit = lambda v: v / np.linalg.norm(v)


def human(sex, muscle, weight):
    """Points, triangles, joints and bone weights of a young adult, in decimetres. An even mix of the three origins MakeHuman has."""
    v, faces, cubes, group = [], [], {}, ''
    for l in (DATA / '3dobjs/base.obj').read_text().splitlines():
        if l.startswith('v '): v.append([float(x) for x in l.split()[1:4]])
        elif l.startswith('g '): group = l.split()[1]
        elif l.startswith('f '):
            f = [int(x.split('/')[0]) - 1 for x in l.split()[1:]]
            if group == 'body': faces += [[f[0], f[i], f[i + 1]] for i in range(1, len(f) - 1)]
            elif group.startswith('joint-'): cubes.setdefault(group[6:], set()).update(f)
    v = np.array(v)
    def add(name, share):
        for l in gzip.open(DATA / f'targets/macrodetails/{name}.target.gz', 'rt'):
            if l.strip() and l[0] != '#': i, x, y, z = l.split(); v[int(i)] += share * np.array([float(x), float(y), float(z)])
    for origin in ('african', 'asian', 'caucasian'): add(f'{origin}-{sex}-young', 1 / 3)
    for m, a in (('min', 1 - muscle), ('average', muscle)):
        for w, b in (('min', 1 - weight), ('average', weight)):
            if a * b > 0: add(f'universal-{sex}-young-{m}muscle-{w}weight', a * b)
    joints = {k: v[list(i)].mean(0) for k, i in cubes.items()}
    W = json.loads((DATA / 'rigs/standard/weights.game_engine.json').read_text())['weights']
    names = list(W); w = np.zeros((len(v), len(names)))
    for j, n in enumerate(names):
        for i, x in W[n]: w[int(i), j] = x
    return v, np.array(faces), joints, names, w / np.maximum(w.sum(1), 1e-9)[:, None]


# The back and the seat reach as far as on the first bodies, or a lying body would float: height (share of the body) and how much further back.
BACK = dict(male=((.42, 1), (.50, 1.38), (.55, 1.36), (.60, 1.04), (.68, 1.06), (.75, 1.12), (.80, 1.1), (.85, 1)), female=((.42, 1), (.50, 1.14), (.55, 1.12), (.60, 1), (.85, 1)))


def posed(sex, rig):
    """The MakeHuman body with its joints where the rig has them."""
    v, tri, J, names, w = human(sex, **SHAPE[sex]); body = np.unique(tri); low, top = v[body, 1].min(), v[body, 1].max(); s = rig.h / (top - low)
    v = (v - [0, low, 0]) * s; J = {k: (p - [0, low, 0]) * s for k, p in J.items()}
    c = CENTRES[sex]; to = {}
    for sx, m, k in ((1, 'l', 'R'), (-1, 'r', 'L')):
        to[f'{m}-upper-leg'], to[f'{m}-knee'], to[f'{m}-ankle'] = [np.array(c[n]) * [sx, 1, 1] for n in ('hip', 'knee', 'ankle')]
        to[f'{m}-shoulder'], to[f'{m}-elbow'], to[f'{m}-hand'] = [rig.at[n + k] for n in ('shoulder', 'elbow', 'wrist')]
    mid = lambda D, n: (D['l-' + n] + D['r-' + n]) / 2
    # The trunk goes along with the hips below and the shoulders above.
    a0, a1, b0, b1 = mid(J, 'upper-leg'), mid(J, 'shoulder'), mid(to, 'upper-leg'), mid(to, 'shoulder'); wide = (to['l-shoulder'][0] / J['l-shoulder'][0], to['l-upper-leg'][0] / J['l-upper-leg'][0])
    def trunk(p):
        t = (p[:, 1] - a0[1]) / (a1[1] - a0[1]); q = p + b0 - a0 + np.clip(t, -.3, 1.2)[:, None] * ((b1 - a1) - (b0 - a0))
        k = np.clip(t, 0, 1); q[:, 0] = p[:, 0] * (1 + (wide[1] - 1) * (1 - k) * .5 + (wide[0] - 1) * k * .8); return q
    def limb(p, a, b, A, B):
        d, D = b - a, B - A; L, M = np.linalg.norm(d), np.linalg.norm(D); d, D = d / L, D / M
        x = np.cross(d, D); K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]]); R = np.eye(3) + K + K @ K / (1 + d @ D)
        q = p - a; t = q @ d; return A + (q - np.outer(t, d)) @ R.T + np.outer(t * M / L, D)
    out = np.zeros_like(v)
    for j, n in enumerate(names):
        if not w[:, j].any(): continue
        m = n[-1] if n[-2:] in ('_l', '_r') else ''; b = n[:-2] if m else n
        pair = dict(thigh=('upper-leg', 'knee'), calf=('knee', 'ankle'), upperarm=('shoulder', 'elbow'), lowerarm=('elbow', 'hand')).get(b)
        if pair: a, e = (f'{m}-{x}' for x in pair); q = limb(v, J[a], J[e], to[a], to[e])
        elif b in ('foot', 'ball'): q = v + to[f'{m}-ankle'] - J[f'{m}-ankle']
        elif m and b != 'clavicle': q = limb(v, J[f'{m}-elbow'], J[f'{m}-hand'], to[f'{m}-elbow'], to[f'{m}-hand'])
        else: q = trunk(v)
        out += w[:, [j]] * q
    part = np.zeros(len(v), int)         # 0 trunk, 1 and 2 arms, 3 and 4 legs
    for j, n in enumerate(names):
        for i, k in enumerate((('upperarm_r', 'lowerarm_r', 'hand_r'), ('upperarm_l', 'lowerarm_l', 'hand_l'), ('thigh_r', 'calf_r', 'foot_r', 'ball_r'), ('thigh_l', 'calf_l', 'foot_l', 'ball_l'))):
            if n in k: part[w[:, j] > .5] = i + 1
    z0 = -.02; m = (out[:, 2] < z0) & (part != 1) & (part != 2); out[m, 2] = z0 + (out[m, 2] - z0) * np.interp(out[m, 1] / rig.h, *np.array(BACK[sex]).T)
    part[(w[:, names.index('head')] > .5) & (part == 0)] = 9      # the head is not used
    return out, tri, part


def normals(v, t):
    n = np.zeros_like(v); f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    for i in range(3): np.add.at(n, t[:, i], f)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]


def cloud(v, t, part, n=9):
    """Points spread over the triangles, with their normals and body part."""
    N = normals(v, t); P, Q, K = [], [], []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            b = np.array([i, j, n - i - j]) / n; P.append(np.einsum('k,tkc->tc', b, v[t])); Q.append(np.einsum('k,tkc->tc', b, N[t])); K.append(np.median(part[t], axis=1))
    Q = np.concatenate(Q); return np.concatenate(P), Q / np.maximum(np.linalg.norm(Q, axis=1), 1e-9)[:, None], np.concatenate(K).astype(int)


def edges(t):
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); e = np.sort(e, 1); return np.unique(e[e[:, 0] != e[:, 1]], axis=0, return_counts=True)


def seams(rig, reach):
    """Pairs of points on both sides of an open seam of the skin."""
    e, c = edges(rig.tri); o = np.unique(e[c == 1]); near = {tuple(x) for x in e}; tree = cKDTree(rig.rest[o]); out = set()
    for a in o:
        for b in o[tree.query_ball_point(rig.rest[a], reach)]:
            if a < b and (a, b) not in near: out.add((a, b))
    return np.array(sorted(out)).reshape(-1, 2)


def even(V, e, m, rounds, share=.5):
    """Smooths the points m."""
    n = len(V); A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(rounds): V[m] = ((1 - share) * V + share * (A @ V))[m]
    return V


def faired(V, L, m, tight=0):
    """Replaces the points m by the smoothest surface that joins the skin around them. tight: how much it is pulled flat."""
    B = (L.T @ L + tight * L).tocsr(); i, o = np.nonzero(m)[0], np.nonzero(~m)[0]; V = V.copy(); V[i] = splu((B[i][:, i] + 1e-7 * sp.identity(len(i))).tocsc()).solve(-(B[i][:, o] @ V[o])); return V


def laid(rig, sex):
    """The points of the rig, laid over the MakeHuman body."""
    P, t = rig.rest, rig.tri; n = len(P); J = rig.joints.index; W = lambda *k: sum(rig.weight[:, J(x)] for x in k)
    v, mt, mpart = posed(sex, rig); C, CN, CK = cloud(v, mt, mpart)
    part = np.zeros(n, int)
    for i, k in enumerate((('upperL', 'fore0L', 'fore1L', 'fore2L', 'gripL'), ('upperR', 'fore0R', 'fore1R', 'fore2R', 'gripR'), ('thighL', 'shinL', 'footL'), ('thighR', 'shinR', 'footR'))): part[W(*k) > .5] = i + 1
    e = edges(t)[0]; pairs = seams(rig, .008); e = np.r_[e, np.repeat(pairs, 4, 0)]
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); L = sp.identity(n) - sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    smooth = lambda t: (t := np.clip(t, 0, 1)) * t * (3 - 2 * t); y = P[:, 1] / rig.h
    # What stays as it is: the hands, the feet, and the plain head without a face.
    hand = smooth((W('gripL', 'gripR') + .6 * W('fore2L', 'fore2R') - .3) / .6); low = .862 + .035 * smooth((-.01 - P[:, 2]) / .05)     # the edge runs under the jaw and up behind the ear
    head = smooth((y - low) / .022) * (W('head') > .3); foot = smooth((.062 - y) / .022); keep = np.maximum.reduce([hand, head, foot])
    trees = {k: (cKDTree(C[m]), np.nonzero(m)[0]) for k in range(5) if (m := (CK == k) | ((CK == 0) if k else (CK < 5))).any()}
    V = P.copy(); LL = (L.T @ L).tocsr()
    for step, (bend, pull) in enumerate(((30, .3), (15, .5), (8, 1), (4, 1), (2, 1), (1, 1), (.6, 1), (.4, 1))):
        N = normals(V, t); goal, conf = V.copy(), np.zeros(n)
        for k, (tree, ids) in trees.items():
            m = np.nonzero(part == k)[0]; d, i = tree.query(V[m], k=24); c = ids[i]; good = np.einsum('ac,abc->ab', N[m], CN[c]) - d / .05; b = good.argmax(1); c = c[np.arange(len(m)), b]
            goal[m] = C[c]; conf[m] = np.clip((N[m] * CN[c]).sum(1), .02, 1)
        w = pull * conf * (1 - keep) + 30 * keep; goal = goal * (1 - keep)[:, None] + P * keep[:, None]
        V = splu((bend * LL + sp.diags(w)).tocsc()).solve(w[:, None] * goal)
    V = V * (1 - hand)[:, None] + P * hand[:, None]
    # Triangles that turned over, and the tips of the chest, are evened out.
    for _ in range(12):
        N = normals(V, t); f = np.cross(V[t[:, 1]] - V[t[:, 0]], V[t[:, 2]] - V[t[:, 0]]); f /= np.maximum(np.linalg.norm(f, axis=1), 1e-12)[:, None]
        m = np.zeros(n, bool); m[t[np.einsum('tc,tkc->tk', f, N[t]).min(1) < .35]] = True; m &= keep < .05
        V = even(V, e, m, 4)
    for sx in (-1, 1):
        c = np.nonzero((part == 0) & (P[:, 0] * sx > .03) & (y > .68) & (y < .78))[0]; tip = V[c[V[c, 2].argmax()]]; V = faired(V, L, np.linalg.norm(V - tip, axis=1) < (.050 if sex == 'female' else .030), .04)
    V = faired(V, L, (part == 0) & (keep < .7) & (y > .838) & (y < .90) & (P[:, 2] > -.075))     # the throat, from the jaw to the neck
    for _ in range(3): V[pairs[:, 0]] = V[pairs[:, 1]] = (V[pairs[:, 0]] + V[pairs[:, 1]]) / 2
    V = V * (1 - foot)[:, None] + P * foot[:, None]
    return V


def eased(r, V):
    """Skin weights evened out along the skin: the old ones follow every muscle, which shows as folds on a smooth body."""
    n = len(V); e = edges(r.tri)[0]; pairs = seams(r, .015); hands = [i for i, k in enumerate(r.joints) if k.startswith('grip')]; rest = [i for i in range(len(r.joints)) if i not in hands]
    e = np.r_[e, pairs]; w = 1 / (np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1) + .003); A = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ A
    W = r.weight.copy(); total = W[:, rest].sum(1); free = W[:, hands].sum(1) < 1e-4
    far = np.min([np.linalg.norm(V - r.at['shoulder' + k], axis=1) for k in 'LR'], axis=0) / r.h
    for i in range(45):
        m = free & ((i < 12) | (far < .15 - .001 * i)); S = .4 * W[:, rest] + .6 * (A @ W[:, rest]); S *= (total / np.maximum(S.sum(1), 1e-9))[:, None]; W[np.ix_(m, rest)] = S[m]
    # A hand that is a separate piece: the end of the forearm goes along with it.
    g = W[:, hands].sum(1); cut = [(a, b) if g[a] < g[b] else (b, a) for a, b in pairs if abs(g[a] - g[b]) > .3]; move = {}
    for a, b in cut:
        if a not in move or np.linalg.norm(V[a] - V[b]) < np.linalg.norm(V[a] - V[move[a]]): move[a] = b
    if move:
        ring = np.array(list(move)); to = np.array(list(move.values())); d, i = cKDTree(V[ring]).query(V); m = (d < .035) & (g < .5); k = np.clip(1 - d[m] / .035, 0, 1)[:, None]; k = k * k * (3 - 2 * k)
        V = V.copy(); shift = V[to] - V[ring]; V[m] += k * shift[i[m]]; W[m] = (1 - k) * W[m] + k * W[to[i[m]]]; V[ring] = V[to]; W[ring] = W[to]
    return V, W


def write(name, sex, V, base):
    """The rig with the new skin. Hands are stored in their own axes."""
    r = Rig(name, RIGS); new, W = eased(r, r.rest + V - base); W[W < .01] = 0; W /= W.sum(1)[:, None]; spans, bones, bind = [], [], []
    axes = {i: (r.at['gripR' + n[-1]], r.at['grip' + n[-1]]) for i, n in enumerate(r.joints) if n.startswith('grip')}
    if any(n.startswith('gripFingers') for n in r.joints): raise SystemExit('finger joints')
    for v in range(len(new)):
        js = np.nonzero(W[v])[0]; js = js[np.argsort(-W[v, js])][:6]; w = W[v, js] / W[v, js].sum(); spans.append(len(js))
        for j, x in zip(js, w): p = (new[v] - axes[j][1]) @ axes[j][0] if j in axes else new[v]; bones.append(j); bind.append(np.r_[p * x, x])
    get = lambda k: r.raw[(o := r.header['layout'][k])[0]:o[0] + o[1]]; layout, out = {}, b''
    for k, x in dict(weld=get('weld'), uv=get('uv'), indices=get('indices'), spans=np.array(spans, np.uint8).tobytes(), bones=np.array(bones, np.uint8).tobytes(), bind=np.array(bind, '<f4').tobytes()).items():
        layout[k] = [len(out), len(x)]; out += x + b'\0' * (-len(x) % 4)
    (OUT / 'rigs').mkdir(parents=True, exist_ok=True); (OUT / f'rigs/soft-{name}.bin').write_bytes(out); (OUT / f'rigs/soft-{name}.json').write_text(json.dumps({**r.header, 'layout': layout}, separators=(',', ':')))


if __name__ == '__main__':
    for sex in ('male', 'female'):
        r = Rig(f'body-grip-{sex}', RIGS); V = laid(r, sex); print(sex, 'moved by', np.round(100 * np.percentile(np.linalg.norm(V - r.rest, axis=1), [50, 90, 99, 100]), 1), 'cm')
        for f in sorted(RIGS.glob(f'body-*-{sex}.bin')):
            q = Rig(f.stem, RIGS); far = np.linalg.norm(q.rest - r.rest, axis=1); print(' ', f.stem, len(q.rest), 'points that differ outside the hands:', int(((far > 1e-3) & (sum(q.weight[:, i] for i, n in enumerate(q.joints) if n.startswith('grip')) < .5)).sum()))
            write(f.stem, sex, V, r.rest)
