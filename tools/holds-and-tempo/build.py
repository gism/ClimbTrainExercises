"""Builds the tempo pull-up, knees to elbows, the clap push-up, the hanging leg raise to L-sit, the hip flexor stretch, the deep squat hold and the density hang.

    TALKTOFIT=/path/to/talktofit-3d-exercises APP=app/data OUT=out python3 tools/holds-and-tempo/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63), the bar of tools/front-lever, and for the density hang the clip `repeaters` in APP and the hands of tools/hangboard/grips.py. Needs numpy and scipy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data."""
import importlib.util, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, flow, lib, mistakes
import sets.l_pulls as pulls, sets.g_push as push, sets.a_squat as squat, sets.q_mobility as mob
from body import V
from flow import ONE, SIDED, spread
def other(name, file): s = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
bar = other('bar', 'bar-sling-landmine/build.py'); lever = bar.lever
M, add, half = mistakes.M, mistakes.add, lambda text, region, f=.5, view='home': mistakes.half(text, region, f, view)
KICK = M('swing', 'Body swings', 'hips', 'side', add(1, 0, lean=-12, hf=14, kb=26)); SHRUG = mistakes.shrug(.045, 0., 'Shoulders creep up to the ears')
# --- palms that face each other: `around` turns a hand with its forearm, here the fingers point where the exercise says
FINGERS, plain = [None], flow.around
def together(k, bar_, body):
    q = plain(k, bar_, body); way = FINGERS[0]
    if way is None or abs(bar_[0]) > .9: return q          # hands flat on the floor stay as they are
    Q = q(flow.unit(V(*way) - np.asarray(bar_) * (V(*way) @ np.asarray(bar_)))); return lambda axis: Q
flow.around = together
def before(f):
    """Runs one of the library's functions that write an exercise down, and takes the exercise back out."""
    n = len(lib.ALL); f(); e = lib.ALL[n]; del lib.ALL[n:]; return e


def tempo(sex):
    e = before(lambda: pulls.pullup('Tempo Pull-Up', sec=12.0, times=[(0, 0), (.04, 0), (.40, 1), (.57, 1), (.95, 0), (1, 0)])); e['wrong'] = [half('Chin stays below the bar', 'elbows'), KICK, SHRUG]; return e
def knees(sex):
    top = dict(male=dict(lean=-90., bend=26., hf=129., kb=118., ha=18.), female=dict(lean=-93., bend=25., hf=131., kb=118., ha=16.))[sex]          # found with a solver: knees touch the elbows
    K = bar.hanging(sex, [bar.REST, dict(lean=-52., bend=12., nod=6., hf=88., kb=104., lev=.55), dict(top, nod=16., rise=.02, lev=1.)], [(0, 0), (.06, 0), (.27, 1), (.45, 2), (.60, 2), (.76, 1), (.95, 0), (1, 0)], 5.6)
    lib.ex('Knees to Elbows', 'co hf.9 la.7 fa.5', K, 5.6, None, {}, rig='grip', flow=True, camera=(1, .12, .55), gear=lever.frame, arm='on', hold=lever.hold, root='pin', at='shoulders', leg='fk'); e = lib.ALL.pop(); e['wrong'] = [half('Knees stay far from the elbows', 'knees', .6), bar.SINK, M('straight', 'Knees stay straight', 'knees', 'side', bar.straight)]; return e
def leg_raise(sex):
    base = {'pin': (0, pulls.H, 0), 'gw': .165, 'th': pulls.OV, 'el': (1, -.7, -.1), 'ha': 1.5, 'ap': 34}; keys = [dict(hf=-2, kb=6, bar=(.75, 0), lean=-1), dict(hf=83, kb=3, bend=5, bar=(.742, .05), lean=-7, sh=(0, -.006, 0))]
    lib.ex('Hanging Leg Raise to L-Sit', 'co hf.9 fa.4 q.4', keys, 8.0, [(0, 0), (.05, 0), (.24, 1), (.74, 1), (.93, 0), (1, 0)], base, arm='bar', barf='sh', root='pin', at='hands', leg='fk', rig='grip', gear=pulls.rack, camera=(1, .10, .8)); e = lib.ALL.pop(); e['wrong'] = [half('Legs stay too low', 'hips', .62, 'side'), M('knees', 'Knees bend', 'knees', 'side', add(1, 0, kb=48, hf=6)), SHRUG]; return e


# --- clap push-up: pull of the earth as it is, everything 1.35 times slower
SLOW, G, AIR = 1.35, 9.81, .46
def clap(sex):
    """The hands leave the floor, meet under the chest and come back. The rise is the one of a jump that lasts AIR seconds."""
    a, back, L = push.plank(0, arm=.50); low, _, _ = push.plank(0, 0, .20, share=.3); z = -back - L; reach = lambda up: push.plank(up, 0, .50)[0]; v = G * AIR / 2; span = L * np.pi / 180          # shoulders rise about this much for each degree
    T = [('down', 1.05), ('push', 2 * np.radians(a - low) * L / v), ('air', AIR), ('soak', .26), ('up', .55), ('wait', .22)]; total = sum(t for _, t in T); n = round(total * SLOW * 24); K = []; soak = a - np.degrees(v * .26 / 2 / L)
    for i in range(n):
        t = i / n * total; name = ''
        for name, d in T:
            if t < d: break
            t -= d
        u = t / d; e = u * u * (3 - 2 * u); fl = 1.; h = (-.155 if sex == 'male' else -.115, -.40, .10); q = 0.
        if name == 'down': s = a + (low - a) * e
        elif name == 'push': s = low + (a - low) * u * u
        elif name == 'air': s = a + np.degrees((v * t - G * t * t / 2) / L); q = float(flow.ease(min(1, u / .42)) * flow.ease(min(1, (1 - u) / .42))) if hasattr(flow, 'ease') else 1.; fl = 1 - q
        elif name == 'soak': s = a + (soak - a) * (2 * u - u * u)
        elif name == 'up': s = soak + (a - soak) * e
        else: s = a
        lift = np.radians(max(0, s - a)) * L; K.append({**{x + k: y for x, y in SIDED.items() for k in 'LR'}, **ONE, **spread(dict(lean=90 - s, ap=s - 24, hw=(.27, max(0, lift) * .8 * (1 if name == 'air' else 0), 0), fl=fl, h=h, th=(0, .65, .75), el=(.6, .3, -.8), kb=3, ha=2.5, nod=-10, pin=(0, 0, z), part=q))})
    def flat(K, w):
        for k in K: q = float(k['part']); k['flL'] = k['flR'] = 1.; k['hwL'] = k['hwR'] = V(.27, float(k['hwL'][1]), 0)
    lib.ex('Clap Push-Up', 'ch tr.9 fd.8 co.5', K, total * SLOW, None, {}, rig='palm-flat', flow=True, camera=(.75, .25, .8), gear=lambda g: g.mat(-1.65, .45, .9), root='pin', at='tips', leg='fk', arm='mix', palm=True, fast=200); e = lib.ALL.pop()
    e['wrong'] = [M('none', 'Hands do not meet', 'wrists', 'front', flat), M('sag', 'Hips sag', 'hips', 'side', add(1, 1, lean=-7, hf=-12)), M('pike', 'Hips are too high', 'hips', 'side', add(1, 1, lean=9, hf=16))]; e['fingers'] = (0, -.75, .65); return e


# --- holds
def hip_flexor(sex):
    hold = [(0, 0), (.05, 0), (.14, 1), (.18, 1), (.34, 2), (.84, 2), (.96, 0), (1, 0)]; keys = [dict(lean=6, bend=-6), dict(lean=-7, bend=9, hip=(0, .512, -.02)), dict(lean=-9, bend=9, hip=(0, .468, .150))]
    lib.ex('Hip Flexor Stretch', 'hf q.7 g.4', keys, 10.0, hold, {**mob.HK, **lib.HIPS}, root='fix', rig='palm', gear=mob.HKM, camera=mob.CAM); e = lib.ALL.pop(); e['wrong'] = [M('arch', 'Lower back arches, the pelvis is not tucked', 'back', 'side', lambda K, w: [k.update(lean=float(k['lean']) + 20 * x, bend=float(k['bend']) - 34 * x) for k, x in zip(K, w)]), M('lean', 'Chest leans forward', 'torso', 'side', add(1, 0, lean=26)), half('Hips stay too far back', 'hips', .3, 'side')]; return e
def deep_squat(sex):
    X = -.155 if sex == 'male' else -.115
    base = {**{k: v for k, v in squat.PRY.items() if k not in ('drop', 'lean')}, 'th': (0, .55, -.84)}; stand = dict(drop=.004, lean=2, h=(X, -.16, .30), el=(1, -.9, .1)); low = dict(drop=.345, lean=30, h=(X, -.05, .33), el=(1, -1.1, .3), nod=-14); push_ = dict(low, kn=(.72, 0, 1), lean=25)
    lib.ex('Deep Squat Hold', 'ad g.7 q.6 hf.4 ca.3', [stand, low, push_], 10.0, [(0, 0), (.04, 0), (.24, 1), (.30, 1), (.40, 2), (.52, 2), (.60, 1), (.70, 2), (.78, 2), (.96, 0), (1, 0)], base, rig='palm', arm='ik', af='c', camera=(.75, .22, 1)); e = lib.ALL.pop(); e['wrong'] = [mistakes.heels(20), M('knees', 'Knees fall in', 'knees', 'front', lambda K, w: [k.update(knL=V(float(k['knL'][0]) - .62 * x, 0, 1), knR=V(float(k['knR'][0]) - .62 * x, 0, 1)) for k, x in zip(K, w)]), M('round', 'Back rounds', 'back', 'side', add(1, 0, bend=30, nod=14))]; e['fingers'] = (0, .84, .55); return e


# --- the hang: the clip of the repeaters without weight, with the shoulders pulled down and the elbows a little bent
UP = .021
def density(sex):
    global L
    if 'L' not in globals(): old = sys.modules.pop('rig'); L = other('fingers', 'finger-curls/build.py'); sys.modules['rig'] = old          # both have a module called rig
    G = L.G; hands = L.Hands(sex); H, names, ix = hands.H, hands.names, hands.J.index; h, sec = L.read(f'{G.APP}clips/repeaters-{sex}.bin'); _, _, old = G.old(sex); pose, up, deep, mid, yaw, on, roll = L.L.crimp(H); S = L.L.h_of(sex) / 1.82; X = .225
    lift = next(i for i in range(57) if old['good'][i][ix('footL')][1, 3] - old['good'][0][ix('footL')][1, 3] > .002 or i > 41); w = L.ss((np.arange(63) - lift) / (56 - lift)); hand = [n.startswith('grip') for n in names[:19]]
    def path(M, rise, pose=pose, x=X - mid, turn=-yaw, roll=roll, down=0., near=0.):
        M = M.copy(); M[:, :, 1, 3] += (rise * w)[:, None]; return G.moved(M, sex, hands.J, H, names, pose, x, turn, roll=roll, drop=down - rise * w, depth=near)
    g = G.GRIPS['hangboard-hang-open-hand']; o, up2, deep2, mid2, yaw2, _ = G.edge(H, g); print('density hang', sex, 'the open hand is', round(1000 * (up2 - up)), 'mm longer')
    P = {'good': path(old['good'], UP * S), 'straight': path(old['good'], -.004), 'shoulders': path(old['shoulders'], 0.), 'grip': path(old['good'], UP * S - (up2 - up), o, X - mid2, -yaw2, g['roll'], up - up2, deep - deep2)}
    depth = L.cycle([(0, 0), (0, .3), (56, 2.6), (62, 1.9), (56, 1.9), (62, 1.9), (56, 1.9), (0, 2.2), (0, .3)]) / 62; arrays = dict(depth=depth, faces=sec['faces'])
    for k, m in P.items(): arrays[k] = m.astype('<f4'); arrays[k + 'Parts'] = sec['goodParts']; arrays[k + 'Rigid'] = sec['goodRigid']
    arrays.update(L.seeds(sex, 'elbows', 'shoulders', 'wrists')); top = float(np.frombuffer(sec['goodRigid'], '<f4').reshape(63, -1, 7)[0, 0, 1])
    h.update(paths={k: k for k in P}, guides=dict(straight=dict(h['guides']['elbows']), shoulders=h['guides']['shoulders'], grip=L.view((.225, top - .02, 0), .55, (.75, .20, -.65), 1., .055))); L.write('density-hang', sex, h, arrays)


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve(); only = os.environ.get('ONLY', '').split(); WRONG = {}
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; of = mistakes.of; mistakes.of = lambda e: WRONG[e['id']] if e['set'] == 'holds-and-tempo' else of(e)
    for sex in ('male', 'female'):
        for make in (tempo, knees, leg_raise, clap, hip_flexor, deep_squat):
            FINGERS[0] = None
            if only and make.__name__ not in only: continue
            e = make(sex); WRONG[e['id']] = e.pop('wrong'); FINGERS[0] = e.pop('fingers', None); e['set'] = 'holds-and-tempo'; lib.ALL.append(e); print(build.build((len(lib.ALL) - 1, sex)), flush=True)
        if not only or 'density' in only: FINGERS[0] = None; density(sex)


if __name__ == '__main__': main()
