"""Builds the one-arm hang on a bar, the mantle press, the heel hook bridge and the toe hook pull with a band.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/climbing-strength/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63), and the hands of tools/one-arm-lock-off. Needs numpy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data."""
import importlib.util, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, lib, mistakes
import sets.l_pulls as pulls, sets.d_hinge as hinge, sets.m_core as core
from body import V
from gear import WOOD, BAND, FRAME
def other(name, file): s = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
arm = other('one_arm', 'one-arm-lock-off/build.py')
M, add = mistakes.M, mistakes.add
SET = 'climbing-strength'
def new(*a, **k): lib.ex(*a, **k); return lib.ALL.pop()


# --- one-arm hang: both hands, over to one side, let go, hang with the shoulder pulled down. Then the other side
HALF, HIGH = .17, arm.HIGH
def one_arm_hang(sex):
    low = .600 if sex == 'male' else .592; el = (1, -.7, -.1); start = dict(pin=(0, HIGH - low, -.03), lean=-2, el=el); over = dict(pin=(HALF - .10, HIGH - low + .015, -.03), pside=3, side=3, lean=-3, el=el)
    alone = {**over, 'pin': (HALF - .118, HIGH - low - .012, -.02), 'pside': 6, 'side': 5, 'turn': -10, 'flL': 1, 'elL': (.3, 0, -1), 'elR': (.9, -.6, -.3)}
    keys = [start, over, alone] + [lib.mirror(k) for k in (over, alone)]; times = [(0, 0), (.02, 0), (.075, 1), (.135, 2), (.375, 2), (.43, 1), (.49, 0), (.52, 0), (.575, 3), (.635, 4), (.875, 4), (.93, 3), (.985, 0), (1, 0)]
    e = new('One-Arm Hang', 'fa la.7 ob.5 co.4 ub.4', keys, 14.0, times, pulls.LEGSP, arm='on', hold=arm.hold(HALF, -1), root='pin', at='shoulders', leg='fk', rig='grip', gear=pulls.rack, camera=(.5, .10, 1))
    lone = lambda k: max(float(k['flL']), float(k['flR'])) > .5
    def slack(K, w):
        for k in K:
            if lone(k): s = 'R' if float(k['flL']) > .5 else 'L'; k['pin'] = V(*k['pin']) + V(0, -.028, 0); k['sh' + s] = V(0, .055, 0)
    def spin(K, w):
        for k in K:
            if lone(k): k['turn'] = 5 * float(k['turn'])
    e['wrong'] = [M('slack', 'The shoulder is loose, up at the ear', 'shoulders', 'home', slack), M('spin', 'Body turns around the arm', 'torso', 'home', spin), M('swing', 'Body swings', 'hips', 'side', add(1, 0, lean=-10, hf=16, kb=24))]; return e


# --- mantle press: hands on a high box, the fingers turned in, up to straight arms
BOX = 1.16
def mantle(sex):
    def gear(g): g.box([0, BOX * g.S / 2, .19 * g.S], [1.1, BOX * g.S, .60 * g.S], WOOD, .015)
    base = dict(hw=(.235, BOX, .0), hy=48, fl=1, th=(-1, 0, 0), kb=4, ha=2, ap=0, nod=0); stand = dict(hip=(0, .962, -.330), lean=10, hf=0, ap=-3, el=(.55, .75, -1)); dip = dict(hip=(0, .932, -.425), lean=21, hf=26, kb=42, ap=-15, el=(.55, .75, -1)); top = dict(hip=(0, 1.283 if sex == 'male' else 1.250, -.275), lean=27, bend=-3, hf=16, kb=26, ap=30, el=(.9, .1, -.7), nod=-8); half = dict(hip=(0, 1.07, -.335), lean=30, hf=22, kb=62, ap=20, el=(.6, .7, -1), nod=-10)
    e = new('Mantle Press', 'tr ch.8 fd.8 co.4', [stand, dip, half, top], 6.6, [(0, 0), (.06, 0), (.14, 1), (.24, 2), (.36, 3), (.56, 3), (.80, 2), (.94, 0), (1, 0)], base, root='fix', leg='fk', arm='mix', palm=True, rig='palm-flat', gear=gear, camera=(-1, .28, -.75))
    def bent(K, w): [k.update(hip=V(*k['hip']) - V(0, .10 * x, .01 * x)) for k, x in zip(K, w)]
    e['wrong'] = [M('half', 'Arms do not get straight', 'elbows', 'home', bent), mistakes.shrug(.05, 0., 'Shoulders creep up to the ears'), M('away', 'Hips are far from the edge', 'hips', 'side', add(1, 0, lean=16, hf=22))]; return e


# --- heel hook bridge: one heel on a box with the toes turned out
def heel_hook(sex):
    H = .36; base = {**hinge.BRIDGE, 'fyR': H, 'fzR': .17, 'fpR': -26, 'foR': 48, 'fwR': .055, 'knR': (.75, 1, 0)}; up = hinge.up_
    e = new('Heel Hook Bridge', 'h g.8 ca.3 co.4', [up(2, hf=196, kb=112), up(25, hf=188, kb=112)], 4.6, (.06, .36, .62, .94), base, gear=lambda g: (g.mat(-1.45, -.05), hinge.feet_box(H, .23)(g)), **{**hinge.ONBACK, **hinge.SLB, 'camera': (1, .30, .45)})
    e['wrong'] = [mistakes.half('Hips stay low', 'hips', .45, 'side'), M('straight', 'Toes point up, not out', 'feet', 'home', lambda K, w: [k.update(foR=4, knR=V(.10, 1, 0)) for k in K]), M('drop', 'The free side of the hips drops', 'hips', 'front', add(1, 0, pside=-15, side=8))]; return e


# --- toe hook pull: on the back, a band around the toes of one foot, knee to the chest
def toe_hook(sex):
    def gear(g):
        g.mat(-1.5, .50); p = V(.10 * g.S, .30, 1.50 * g.S); g.box([.10 * g.S, .30, 1.55 * g.S], [.10, .60, .10], FRAME); g.box([.10 * g.S, .02, 1.55 * g.S], [.5, .04, .5], FRAME)
        g.stretch(p, lambda i: g.sole('R', i, -.082, .085), .028); g.move(1, .012, .10, BAND, lambda i: g.sole('R', i, -.088, .075) - V(.055, 0, 0), lambda i: g.sole('R', i, -.088, .075) + V(.055, 0, 0))
    base = {**core.SIDEARM, 'hip': (0, 0, -.45), 'ha': 5, 'hfL': 91, 'kbL': 3, 'apL': 20, 'nod': 6}
    e = new('Toe Hook Pull', 'hf ti.9 co.5 q.3', [dict(hfR=104, kbR=10, apR=22), dict(hfR=106, kbR=12, apR=-16), dict(hfR=186, kbR=96, apR=-18)], 5.0, [(0, 0), (.05, 0), (.16, 1), (.42, 2), (.58, 2), (.86, 1), (.96, 0), (1, 0)], {**base, 'lean': -90}, **{**core.FL, **core.LEGF, 'gear': gear, 'camera': (1, .28, .45)})
    e['wrong'] = [M('toes', 'Toes point away, the band can slip', 'feet', 'side', lambda K, w: [k.update(apR=24) for k in K]), mistakes.half('Knee stays far from the chest', 'knees', .5, 'side'), M('arch', 'Lower back arches', 'back', 'side', add(1, 1, bend=-14, lean=8))]; return e


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve(); only = os.environ.get('ONLY', '').split(); WRONG = {}
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; of = mistakes.of; mistakes.of = lambda e: WRONG[e['id']] if e['set'] == SET else of(e)
    for sex in ('male', 'female'):
        for make in (one_arm_hang, mantle, heel_hook, toe_hook):
            if only and make.__name__ not in only: continue
            e = make(sex); WRONG[e['id']] = e.pop('wrong'); e['set'] = SET; lib.ALL.append(e); print(build.build((len(lib.ALL) - 1, sex)), flush=True)


if __name__ == '__main__': main()
