"""Bodies whose hands can open: the fist of body-grip-*, with the open hand of body-palm-* as an extra shape.

    python3 tools/power/hands.py <app/data/rigs>        writes body-grip-open-* and soft-body-grip-open-*

Two more joints, openL and openR, carry the way from the fist to the open hand for each point of the hand, with weight 0. Their matrix is
the turn of the hand times how far it is open, so the usual blend of the joints gives fist + open * (open hand - fist)."""
import json, sys
from pathlib import Path
import numpy as np

PARTS = dict(weld='<u2', uv='<u2', indices='<u2', spans='u1', bones='u1', bind='<f4')


def read(folder, name):
    h = json.loads((folder / f'{name}.json').read_text()); raw = (folder / f'{name}.bin').read_bytes()
    a = {k: np.frombuffer(raw[(o := h['layout'][k])[0]:o[0] + o[1]], t) for k, t in PARTS.items()}; a['bind'] = a['bind'].reshape(-1, 4); return h, a


def combine(folder, look, sex):
    h, fist = read(folder, f'{look}body-grip-{sex}'); _, open_ = read(folder, f'{look}body-palm-{sex}'); J = h['joints']; n = len(J); spans, bones, bind = [], [], []
    start = lambda a: np.r_[0, np.cumsum(a['spans'].astype(int))]; s0, s1 = start(fist), start(open_); far = 0
    for v in range(len(fist['spans'])):
        rows = [(int(fist['bones'][c]), fist['bind'][c]) for c in range(s0[v], s0[v + 1])]
        if len(rows) == 1 and J[rows[0][0]].startswith('grip'):        # all in the hand
            b, p = rows[0]; q = next((open_['bind'][c] for c in range(s1[v], s1[v + 1]) if open_['bones'][c] == b), None)
            if q is not None:
                d = q[:3] / q[3] - [0, 0, .015] - p[:3]; t = np.clip((p[1] + .052) / .035, 0, 1); d = d * t * t * (3 - 2 * t); far = max(far, np.linalg.norm(d))      # nothing changes at the wrist
                if np.linalg.norm(d) > 1e-4: rows.append((n + 'LR'.index(J[b][-1]), np.r_[d, 0]))
        spans.append(len(rows)); bones += [b for b, _ in rows]; bind += [x for _, x in rows]
    out, layout = b'', {}
    for k, x in {**{k: fist[k].tobytes() for k in ('weld', 'uv', 'indices')}, 'spans': np.array(spans, 'u1').tobytes(), 'bones': np.array(bones, 'u1').tobytes(), 'bind': np.array(bind, '<f4').tobytes()}.items():
        layout[k] = [len(out), len(x)]; out += x + b'\0' * (-len(x) % 4)
    name = f'{look}body-grip-open-{sex}'; (folder / f'{name}.bin').write_bytes(out); (folder / f'{name}.json').write_text(json.dumps({**h, 'layout': layout, 'joints': J + ['openL', 'openR']}, separators=(',', ':'))); print(name, 'furthest point', round(100 * far, 1), 'cm')


if __name__ == '__main__':
    for look in ('', 'soft-'):
        for sex in ('male', 'female'): combine(Path(sys.argv[1]), look, sex)
