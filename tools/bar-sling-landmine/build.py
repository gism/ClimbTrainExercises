"""Builds inverted knees to elbows and the windshield wiper on the pull-up bar, the landmine rotation and the overhead squat with slings.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/bar-sling-landmine/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63), and the bar of tools/front-lever. Needs numpy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data."""
import importlib.util, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, flow, lib, mistakes
import sets.l_pulls as pulls
from body import V, X, unit
from flow import AIM, ONE, SIDED, slerp, spread
from gear import DARK, FRAME, RUBBER
import sets.p_straps as P
_ = importlib.util.spec_from_file_location('lever', Path(__file__).resolve().parents[1] / 'front-lever/build.py'); lever = importlib.util.module_from_spec(_); _.loader.exec_module(lever)

M, RATE = mistakes.M, 10; HIGH, HALF = lever.HIGH, lever.HALF
def way(poses, times, seconds):
    """Key poses along the way. poses: complete. times: [(share of the time, pose)]"""
    n = round(seconds * RATE); out = []
    for t in np.arange(n) / n:
        j = max(q for q, (s, _) in enumerate(times) if s <= t + 1e-9); (t0, a), (t1, b) = times[j], times[j + 1]; s = (t - t0) / (t1 - t0); s = s * s * (3 - 2 * s); a, b = poses[a], poses[b]; out.append({k: slerp(a[k], b[k], s) if k[:-1] in AIM else np.asarray(a[k], float) * (1 - s) + np.asarray(b[k], float) * s for k in a})
    return out
def full(base, key): return {**{n + s: v for n, v in SIDED.items() for s in 'LR'}, **ONE, **spread(base), **spread(key)}


# --- on the bar. x, rise: where the shoulders go from the place that keeps the body balanced under the bar, lev: how far the body has turned over
def hanging(sex, poses, times, seconds):
    base = dict(pulls.LEGSP, el=(1, -.35, -.35), ap=28, x=0., rise=0., lev=0.); K = way([full(base, p) for p in poses], times, seconds)
    for k in K: back, low = lever.balance(k, lever.ARM[sex]); k['pin'] = V(float(k['x']), HIGH - low + float(k['rise']), -back)
    return K
REST = dict(lean=-2., hf=4., kb=10., nod=0.)
def arch(K, w):
    for k in K: k['bend'] = float(k['bend']) - 20 * float(k['lev']); k['lean'] = float(k['lean']) + 13 * float(k['lev'])
def sink(K, w):
    for k in K: k['lean'] = float(k['lean']) + 34 * float(k['lev']); k['pin'] = V(*k['pin']) + V(0, .0, .10) * float(k['lev'])
def bend_knees(K, w):
    for k in K:
        for s in 'LR': k['kb' + s] = float(k['kb' + s]) + 58 * float(k['lev']); k['hf' + s] = float(k['hf' + s]) + 22 * float(k['lev'])
SINK = M('sink', 'Upper body drops', 'back', 'side', sink)
def bar(sex):
    up = dict(lean=-90., hf=98., kb=4., nod=10., lev=1.); side = dict(up, pturn=86., twist=-52., x=-.07, rise=.085, haL=0., haR=4., look=-8.)
    wiper = hanging(sex, [REST, up, side, lib.mirror(spread(side)) | dict(x=.07)], [(0, 0), (.03, 0), (.17, 1), (.20, 1), (.33, 2), (.38, 2), (.50, 1), (.52, 1), (.65, 3), (.70, 3), (.82, 1), (.84, 1), (.98, 0), (1, 0)], 9.5)
    # the left knee of the body goes to the right elbow
    knee = dict(lean=-97., bend=25., nod=20., hfR=135., kbR=122., haR=-27., hfL=92., kbL=104., haL=6., twist=19., pturn=-2., side=-14., rise=.03, lev=1.); tuck = dict(lean=-70., bend=14., nod=8., hf=92., kb=100., lev=.7)
    knees = hanging(sex, [REST, tuck, knee, lib.mirror(spread(knee))], [(0, 0), (.03, 0), (.15, 1), (.25, 2), (.33, 2), (.40, 1), (.49, 0), (.53, 0), (.65, 1), (.75, 3), (.83, 3), (.90, 1), (.99, 0), (1, 0)], 7.6)
    modes = dict(arm='on', hold=lever.hold, root='pin', at='shoulders', leg='fk'); return [
        ('Inverted Knees to Elbows', 'co hf.8 ob.8 la.7 fa.5', knees, 7.6, modes, 'grip', lever.frame, (1, .12, .50), [mistakes.half('Knee stays far from the elbow', 'knees', .55), SINK, M('straight', 'Knees stay straight', 'knees', 'side', straight)]),
        ('Hanging Windshield Wiper', 'ob co.9 la.8 hf.6 fa.5', wiper, 9.5, modes, 'grip', lever.frame, (.85, .12, 1), [SINK, M('short', 'Legs go only half of the way down', 'hips', 'front', short), M('knees', 'Knees bend', 'knees', 'home', bend_knees)])]
def straight(K, w):
    for k in K:
        for s in 'LR': k['kb' + s] = float(k['kb' + s]) * (1 - .80 * float(k['lev'])); k['hf' + s] = float(k['hf' + s]) * (1 - .22 * float(k['lev']))
def short(K, w):
    for k in K:
        for n in ('pturn', 'twist', 'look', 'x'): k[n] = .45 * float(k[n])
        k['pin'] = V(.45 * float(k['pin'][0]), *k['pin'][1:]) - V(0, .55 * float(k['rise']), 0)


# --- landmine: the bar turns about its lower end, the hands stay on the sleeve
PIVOT, LONG = V(0, .06, 1.70), 1.74          # its lower end, and from there to the hands
def on_bar(a, down):
    """a: from side to side, -1 to 1. The hands: at chest height in the middle, next to the hip at the sides."""
    x = .47 * np.sin(a * np.pi / 2); y = 1.40 - down * (1 - np.cos(a * np.pi / 2)); return V(x, y, PIVOT[2] - np.sqrt(LONG ** 2 - x * x - (y - .06) ** 2))
def landmine(sex):
    K = []; n = 48; down = .50
    for i in range(n):
        t = i / n * 2; back = t >= 1; t = t - 1 if back else t; a = np.clip((t - .04) / .90, 0, 1); a = 1 - 2 * a * a * (3 - 2 * a); a = -a if back else a; m = on_bar(a, down); d = unit(m - PIVOT); l, r = m - d * .050, m + d * .050; q = a * abs(a) ** .3
        K.append(full(dict(fw=.135, fo=12, kn=(.3, 0, 1), el=(.8, -.7, -.3)), dict(hL=l * V(-1, 1, 1), hR=r, thL=d * V(-1, 1, 1), thR=d, twist=30 * q, pturn=16 * q, drop=.018 + .040 * a * a, lean=8 + 5 * a * a, look=4 * q, nod=4 + 6 * a * a, fpL=24 * max(0, q), fpR=24 * max(0, -q), foL=12 - 20 * max(0, q), foR=12 - 20 * max(0, -q), part=a)))
    def gear(g):
        S = g.S; A = PIVOT * S; d = lambda i: unit(g.mid(i) - A); L = LONG * S + .12; g.rod(lambda i: A, lambda i: A + d(i) * (L - .43), .014); g.rod(lambda i: A + d(i) * (L - .43), lambda i: A + d(i) * L, .025); g.move(0, .36, .36, RUBBER, lambda i: A + d(i) * (L - .42), lambda i: A + d(i) * (L - .37)); g.box([0, .015, A[2]], [.5, .03, .5], DARK); g.tube([0, .02, A[2]], [0, .09, A[2]], .035, FRAME)
    def arms(K, w):
        for k in K: k['twist'] = .15 * float(k['twist']); k['pturn'] = .1 * float(k['pturn']); k['fpL'] = k['fpR'] = 0.; k['foL'] = k['foR'] = 12.
    def rounds(K, w):
        for k in K: a = abs(float(k['part'])); k['bend'] = 30 * a; k['lean'] = float(k['lean']) + 8 * a; k['nod'] = 16 * a
    def bent(K, w):
        for k in K: k['lean'] = float(k['lean']) + 4; k['hip'] = V(0, 0, .13); k['elL'] = k['elR'] = V(1, -.6, 0)
    return [('Landmine Rotation', 'ob co.9 fd.5 g.3', K, 4.8, dict(arm='ik', hand='w', soft=True, far=.99, root='high'), 'grip', gear, (-.55, .20, -1), [M('arms', 'Only the arms move', 'torso', 'home', arms), M('bent', 'Elbows bend', 'elbows', 'home', bent), M('round', 'Lower back rounds', 'back', 'side', rounds)])]


# --- slings: the straps keep their length, the hands stay over the head
AY, AZ, STRAP = 1.95, 1.62, 1.36
def squat(sex):
    b = build.body('grip', sex)[0]; S = b.h / 1.82; reach = (b.arm + np.linalg.norm(b.grip['R'])) / S * .985; n = 40; K = []; base = dict(fw=.115, fo=16, kn=(.38, 0, 1), th=(-1, 0, 0), el=(1, 0, -.3), nod=-4)
    for i in range(n):
        t = i / n; a = np.interp(t, [0, .06, .46, .54, .94, 1], [0, 0, 1, 1, 0, 0]); a = a * a * (3 - 2 * a); K.append(full(base, dict(drop=.004 + .238 * a, lean=2 + 20 * a, u=(.10, 1, .20), part=a)))
    def hands(k):
        f = flow.Flow(b, dict(base={}, keys=[{**k, **{m + s: v for s in 'LR' for m, v in (('u', V(.12, 1, .22)), ('el', V(1, 0, -.3)), ('eb', 5))}}], times=[0], flow=True, modes=dict(root='bal')), 1); _, w, _ = f.run(); c = (w[0]['shoulderL'] + w[0]['shoulderR']) / 2 / S; dx = .21 - w[0]['shoulderR'][0] / S; q = V(0, AY, AZ); r1, r2 = np.sqrt(reach ** 2 - dx * dx), STRAP
        v = (q - c) * V(0, 1, 1); d = np.linalg.norm(v); a = (r1 * r1 - r2 * r2 + d * d) / (2 * d); h = np.sqrt(max(0, r1 * r1 - a * a)); e = v / d; m = c * V(0, 1, 1) + e * a + V(0, e[2], -e[1]) * h; k['hL'] = k['hR'] = V(.21, m[1], m[2]); return k
    K = [hands(k) for k in K]; print('   hands over the shoulders', [k['hR'].round(2).tolist() for k in K[::10]])
    def gear(g):
        A = P.frame(g, AZ * g.S, AY + .04 / g.S, .80)
        for k in 'LR': c = g.d_handle(k, A); g.move(1, .024, .006, P.YEL, lambda i: A, c)
    def forward(K, w):
        for k in K: a = float(k['part']); k['hL'] = k['hR'] = k['hR'] + V(0, -.32, .10) * a; k['lean'] = float(k['lean']) + 14 * a
    return [('Sling Overhead Squat', 'q g.8 sd.6 ub.5 co.5', K, 4.4, dict(arm='ik', hand='w', root='bal'), 'overhead', gear, (1, .20, -.45), [M('arms', 'Arms drop forward', 'shoulders', 'side', forward), M('arch', 'Lower back arches', 'back', 'side', lambda K, w: [k.update(bend=float(k['bend']) - 6 - 16 * float(k['part']), lean=float(k['lean']) + 5 + 8 * float(k['part'])) for k in K]), M('knees', 'Knees fall in', 'knees', 'home', lambda K, w: [k.update(knL=V(-.45 * float(k['part']) + .38 * (1 - float(k['part'])), 0, 1), knR=V(-.45 * float(k['part']) + .38 * (1 - float(k['part'])), 0, 1)) for k in K])])]
WRONG = {}


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve(); only = os.environ.get('ONLY', '')
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; of = mistakes.of; mistakes.of = lambda e: WRONG[e['id']] if e['set'] == 'bar-sling-landmine' else of(e)
    for sex in ('male', 'female'):
        for group in (bar, landmine, squat):
            if only and only != group.__name__: continue
            for name, muscles, K, seconds, modes, rig, gear, camera, wrong in group(sex):
                lib.ex(name, muscles, K, seconds, None, {}, rig=rig, flow=True, camera=camera, gear=gear, **modes); lib.ALL[-1]['set'] = 'bar-sling-landmine'; WRONG[lib.ALL[-1]['id']] = wrong; print(build.build((len(lib.ALL) - 1, sex)), flush=True)


if __name__ == '__main__': main()
