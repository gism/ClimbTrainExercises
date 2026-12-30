"""Builds the explosive pull-ups: the explosive pull-up, the three claps and taps, and the three switches of grip and width.

    TALKTOFIT=/path/to/talktofit-3d-exercises RIGS=app/data/rigs OUT=out python3 tools/power/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63). Needs numpy, and numba to be fast. Run hands.py before.
Copy `clips` and `equipment` from OUT into app/data.

The body follows the physics of a jump: the pull speeds it up evenly, it flies while the hands are off the bar, and the arms brake it evenly after
the catch. Everything runs at 1 / SLOW of the real speed, so that the hands can be followed."""
import hashlib, json, os, struct, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, lib, mistakes
import sets.l_pulls as pulls
from body import V, unit

HIGH, SLOW, G, RATE = 2.30, 1.25, 9.81, 24        # height of the bar for a body of 1.82 m, key poses per second
OFF = -.02                                        # height of the shoulders from the bar where the hands let go and catch
REACH = dict(male=(.592, .193), female=(.572, .152))      # length of a nearly straight arm, and half of the distance between the shoulders
SEX = 'male'
ease = lambda t: (t := np.clip(t, 0, 1)) * t * (3 - 2 * t)
WIDE, SHOULDER, NARROW = .46, .28, .12            # half of the distance between the hands


def grip(half, thumb):
    """thumb: -1 overhand, 1 underhand. low: height of the shoulders from the bar in the hang."""
    arm, wide = REACH[SEX]; return dict(low=-np.sqrt(arm ** 2 - (half - wide) ** 2), half=half, thumb=thumb, el=V(1, -.7, -.1) if thumb < 0 else V(.35, -1, .35))


class Jump:
    """One pull with flight. a, b: grip before and after. way: places of the left hand (out, up, forward) in the air at shares of the flight, `body` from
    the shoulders and `bar` from the bar. back: how far the shoulders are behind the bar at the top."""
    def __init__(self, a, b, air, way, back=.29, rest=.25, wait=.0, thumb=None, el=None):
        self.a, self.b, self.way, self.back, self.rest, self.wait, self.thumb, self.el = a, b, way, back, rest, wait, thumb, el
        self.air = air; self.v = G * air / 2; self.up, self.down = (2 * (OFF - g['low']) / self.v for g in (a, b)); self.seconds = SLOW * (rest + self.up + self.down + air + wait)

    def height(self, t, late=False):
        """Height of the shoulders and the share of the flight at the real time t."""
        t = t - self.rest; low = self.b['low']
        if t <= 0: return self.a['low'], 0., 'hang'
        if t < self.up: return self.a['low'] + self.v / self.up * t * t / 2, 0., 'pull'
        t -= self.up; fly = lambda t: OFF + self.v * t - G * t * t / 2
        if t < self.air: return fly(t), t / self.air, 'air'
        if late:        # falling on until the arms are straight
            return max(fly(t), low + .004), 1., 'catch'
        t = min(t - self.air, self.down); return OFF - self.v * t + self.v / self.down * t * t / 2, 1., 'catch' if t < self.down else 'hang'

    def key(self, t, late=False):
        y, u, phase = self.height(t, late); f = ease((y + .58) / .30); g = self.b if phase == 'catch' or u >= 1 or (phase == 'hang' and t > self.rest + 1e-6) else self.a
        z = -.055 - (self.back - .055) * f; pin = V(0, HIGH + y, z); a, b = self.a, self.b
        k = dict(pin=pin, lean=-4 - 10 * f, nod=-10 * f, open=0., phase={'hang': 0., 'pull': 1., 'air': 2., 'catch': 3.}[phase], part=u)
        pos, th, el = V(g['half'], HIGH, 0), V(g['thumb'], 0, 0), g['el']
        if phase == 'air':
            pts = [(0, V(a['half'], HIGH, 0))] + [(s, (pin if ref == 'body' else V(0, HIGH, 0)) + V(*p)) for s, ref, p in self.way] + [(1, V(b['half'], HIGH, 0))]
            i = next(i for i in range(len(pts) - 1) if u <= pts[i + 1][0]); s = (u - pts[i][0]) / (pts[i + 1][0] - pts[i][0]); P = [pts[max(0, min(len(pts) - 1, i + d))][1] for d in (-1, 0, 1, 2)]
            pos = .5 * (2 * P[1] + (P[2] - P[0]) * s + (2 * P[0] - 5 * P[1] + 4 * P[2] - P[3]) * s ** 2 + (3 * P[1] - P[0] - 3 * P[2] + P[3]) * s ** 3)
            m = ease(u / .42) * ease((1 - u) / .42); q = ease(u)
            if self.thumb is not None: th = unit(th * (1 - m) + V(*self.thumb) * m)
            elif a['thumb'] != b['thumb']: w = np.pi * q; th = V(a['thumb'] * np.cos(w), 0, -np.sin(w))      # the hand turns with the palm to the face
            el = unit(a['el'] * (1 - q) + b['el'] * q) if self.el is None else unit(unit(a['el']) * (1 - m) + unit(V(*self.el)) * m); k['open'] = float(ease(u / .16) * ease((1 - u) / .16))
        for s, n in ((-1, 'L'), (1, 'R')): k['pos' + n] = pos * V(s, 1, 1); k['thu' + n] = th * V(s, 1, 1); k['el' + n] = el
        return k


class High:
    """The explosive pull-up: fast up, as high as possible with the hands on the bar, slowly down."""
    rest, top, down, v = .35, .20, 1.3, 2.3
    def __init__(self): self.low = grip(SHOULDER, -1)['low']; self.up = 2 * (OFF - .06 - self.low) / self.v; self.rise = (self.top - OFF + .06) * 2 / self.v; self.seconds = SLOW * (self.rest + self.up + self.rise + .06 + self.down)
    def key(self, t, late=False):
        t -= self.rest; LOW = self.low; acc = self.v / self.up; top = .55 * self.top - .18 if late else self.top
        if t <= 0: y, p = LOW, 0.
        elif t < self.up: y, p = LOW + acc * t * t / 2, 1.
        elif t < self.up + self.rise: s = (t - self.up) / self.rise; y0 = OFF - .06; y, p = y0 + (top - y0) * (2 * s - s * s), 1.
        else: s = (t - self.up - self.rise - .06) / self.down; y, p = top + (LOW - top) * ease(s), 3.
        f = ease((y + .58) / .30); h = ease((y + .05) / .25); el = unit(V(1, -.7, -.1) * (1 - h) + V(.55, .05, -1) * h); k = dict(pin=V(0, HIGH + y, -.055 - .215 * f - .035 * h), lean=-4 - 10 * f - 5 * h, nod=-10 * f, open=0., phase=p, part=0.)
        for s, n in ((-1, 'L'), (1, 'R')): k['pos' + n] = V(s * SHOULDER, HIGH, 0); k['thu' + n] = V(-s, 0, 0); k['el' + n] = el
        return k


def keys(jumps, late=False):
    total = sum(j.seconds for j in jumps); n = round(total * RATE); out = []
    for i in range(n):
        t = total * i / n
        for j in jumps:
            if t < j.seconds: break
            t -= j.seconds
        out.append(j.key(t / SLOW, late))
    return out


def hold(k, sw, p): return V(*p['pos' + k]) * p['S'], unit(V(*p['thu' + k]))


O, U = -1, 1
turn = lambda a, b: [(t, 'bar', (a['half'] + (b['half'] - a['half']) * ease(t), y, z)) for t, y, z in ((.22, .085, -.055), (.5, .135, -.075), (.78, .085, -.055))]
def switch(a, b, rest=.16): return Jump(a, b, .38, turn(a, b), rest=rest)
def tour(*grips): return [switch(a, b) for a, b in zip(grips, grips[1:] + grips[:1])]
def moves():
  over = grip(SHOULDER, O); return {
    'Explosive Pull-Up': ('la bi.8 ub.8 tp.7 fa.5 rd.4', [High()]),
    'Over-the-Bar Clapping Pull-Up': ('la bi.8 ub.8 tp.7 fa.6 fd.4', [Jump(over, over, .48, [(.22, 'bar', (.24, .115, .015)), (.44, 'bar', (.034, .185, .045)), (.56, 'bar', (.034, .185, .045)), (.80, 'bar', (.24, .105, .01))], rest=.35, thumb=(-.05, 1, -.35), el=(1, -.55, -.2))]),
    'Stomach-Tap Pull-Up': ('la bi.8 ub.8 tp.7 fa.6 sd.4', [Jump(over, over, .50, [(.20, 'bar', (.28, .05, -.10)), (.44, 'body', (.085, -.40, .205)), (.56, 'body', (.085, -.40, .205)), (.82, 'bar', (.29, .05, -.09))], back=.33, rest=.35, thumb=(-.25, 1, .1), el=(1, -.25, -.55))]),
    'Behind-the-Back Clapping Pull-Up': ('la bi.8 ub.8 tp.7 fa.6 rd.5', [Jump(over, over, .55, [(.17, 'bar', (.39, .02, -.10)), (.32, 'body', (.40, -.34, -.05)), (.46, 'body', (.036, -.50, -.215)), (.54, 'body', (.036, -.50, -.215)), (.70, 'body', (.40, -.30, -.03)), (.86, 'bar', (.37, .04, -.08))], back=.31, rest=.35, thumb=(-.1, -.15, 1), el=(1, .1, -.5))]),
    'Switch-Grip Pull-Up': ('la bi.9 fa.8 ub.7 tp.5', tour(grip(.38, O), grip(.38, U))),
    'Switch-Width Pull-Up': ('la ub.8 tp.7 bi.7 fa.5', tour(grip(WIDE, O), grip(SHOULDER, O), grip(NARROW, O), grip(SHOULDER + .0001, O))),
    'Switch-Grip and Width Pull-Up': ('la bi.9 fa.8 tp.6 ub.6', tour(grip(WIDE, O), grip(WIDE - .02, U), grip(SHOULDER, O), grip(NARROW, U), grip(NARROW, O), grip(SHOULDER, U))),
}

M = mistakes.M
def swing(K, w):
    n = len(K); q = 2 * np.pi * max(1, round(n / RATE / 2.4)) / n
    for i, k in enumerate(K): a = np.sin(q * i); k['lean'] = float(k['lean']) + 15 * a; k['pin'] = V(*k['pin']) + V(0, 0, -.03 * abs(a)); [k.update({'hf' + s: float(k['hf' + s]) + 14 * a}) for s in 'LR']
def kick(K, w):
    x = 0.; amount = []
    for k in K: x += ((1. if k['phase'] in (1., 2.) else 0.) - x) * .35; amount.append(x)
    for k, x in zip(K, amount): k['lean'] = float(k['lean']) - 6 * x; [k.update({'hf' + s: float(k['hf' + s]) + 52 * x, 'kb' + s: float(k['kb' + s]) + 34 * x}) for s in 'LR']
def late(jumps):
    def f(K, w):
        for k, a in zip(K, keys(jumps, True)): k.update(a)
    return f
def wrong(name):
    jumps = moves()[name][1]; first = M('low', 'The pull stops too low', 'elbows', 'home', late(jumps)) if name.startswith('Explosive') else M('straight', 'Catching the bar with straight arms', 'elbows', 'home', late(jumps))
    return [first, M('swing', 'Body swings', 'hips', 'side', swing), M('kick', 'Legs kick to help', 'hips', 'side', kick)]


def add(name):
    muscles, jumps = moves()[name]; K = keys(jumps)
    lib.ex(name, muscles, K, len(K) / RATE, None, dict(pulls.LEGSP, kb=24, hf=-2), flow=True, arm='on', hold=hold, root='pin', at='shoulders', leg='fk', rig='grip', gear=pulls.rack, camera=(.6, .10, 1), fast=200)
    lib.ALL[-1]['set'] = 'power'; return K


def opened(path, K, rigs):
    """Adds the two joints that open the hands to a finished clip."""
    raw = path.read_bytes(); start = struct.unpack('<I', raw[4:8])[0]; h = json.loads(raw[8:start]); parts = {k: raw[start + o:start + o + n] for k, (o, n) in h.pop('layout').items()}
    amount = {s: np.array([k.get('open' + s, k.get('open')) for k in [*K, K[0]]]) for s in 'LR'}; name = h['rig'].replace('body-grip-', 'body-grip-open-'); header = json.loads((rigs / f'{name}.json').read_text()); J = header['joints']; n = len(J) - 2
    for mode in set(h['paths'].values()):
        A = np.frombuffer(parts[mode], '<f4').reshape(-1, n, 3, 4); B = np.zeros((len(A), n + 2, 3, 4), '<f4'); B[:, :n] = A
        for i, s in enumerate('LR'): o = np.interp(np.linspace(0, 1, len(A)), np.linspace(0, 1, len(amount[s])), amount[s]); B[:, n + i, :, :3] = A[:, J.index('grip' + s), :, :3] * np.maximum(o, 1e-3)[:, None, None]
        parts[mode] = B.tobytes()
    h['rig'] = name; h['rigHash'] = hashlib.sha256((rigs / f'{name}.bin').read_bytes()).hexdigest(); layout, out = {}, b''
    for k, x in parts.items(): layout[k] = [len(out), len(x)]; out += x + b'\0' * (-len(x) % 4)
    text = json.dumps({**h, 'layout': layout}, separators=(',', ':')).encode(); start = -(-(8 + len(text)) // 16) * 16; path.write_bytes(b'TTF1' + struct.pack('<I', start) + text.ljust(start - 8) + out)


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve(); rigs = Path(os.environ['RIGS']); want = sys.argv[1:]
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out; build.FPS = 2 * RATE; of = mistakes.of; mistakes.of = lambda e: wrong(e['name']) if e['set'] == 'power' else of(e)
    for name in want or moves():
        for sex in ('male', 'female'): globals()['SEX'] = sex; K = add(name); print(build.build((len(lib.ALL) - 1, sex))); opened(out / f"clips/{lib.ALL[-1]['id']}-{sex}.bin", K, rigs)


if __name__ == '__main__': main()
