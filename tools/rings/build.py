"""Builds the clip ring-pull-up: a neutral-grip pull-up on two gymnastics rings.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out [RING=/path/to/ring.glb] python3 tools/rings/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63). Needs numpy, and numba to be fast.
Without RING the ring is a wooden one with the usual size: 28 mm thick, 18 cm inside. With RING it is the
first ring of that 3D model (needs trimesh and fast-simplification), scaled to the same size.
Copy `clips` and `equipment` from OUT into app/data."""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, lib, shapes
import sets.l_pulls as pulls
from gear import FRAME

THICK, INSIDE = .014, .09                   # radius of the tube, and of the hole
MIDDLE = INSIDE + THICK                     # radius of the ring, up to the middle of the tube
WOOD, STRAP, BUCKLE = 0xD9B07C, 0x2F3B46, 0xBAC1C2
TOP = 2.98                                  # height of the beam the straps hang from


def model(path):
    """The ring of a 3D file: points, normals and triangles, flat in the y-z plane around the origin."""
    import trimesh
    parts = trimesh.load(path, force='mesh').split(only_watertight=False)
    m = max(parts, key=lambda p: np.sort(p.extents)[1])          # straps are long but thin, a ring is wide in two directions
    if len(m.faces) > 4000: m = m.simplify_quadric_decimation(face_count=4000)
    v = m.vertices - (m.vertices.min(0) + m.vertices.max(0)) / 2
    axis = np.linalg.svd(v - v.mean(0), full_matrices=False)[2][2]
    a, u, w = shapes.frame(axis); v = v @ np.stack([a, u, w], 1)
    v *= (MIDDLE + THICK) / np.linalg.norm(v[:, 1:], axis=1).max()
    m = trimesh.Trimesh(v, m.faces); return m.vertices, m.vertex_normals, m.faces


def ring(mesh, low):
    """A ring that hangs with the middle of its lowest part at `low`, seen as a circle from the side."""
    c = np.asarray(low, float) + [0, MIDDLE, 0]
    if os.environ.get('RING'): v, n, f = model(os.environ['RING']); mesh.add(v + c, n, f, WOOD)
    else: shapes.torus(mesh, c, [1, 0, 0], MIDDLE, THICK, WOOD, 56, 16)


def rings(g):
    """Two rings on straps, on a frame."""
    for s, k in pulls.SIDES_:
        p = np.array(g.grip(k, 0)); ring(g.mesh, p); top = p[1] + 2 * MIDDLE
        for t in (-1, 1):                   # the strap goes through the ring and back
            g.beam([p[0] + t * (THICK + .003), top - .008, p[2]], [p[0] + t * (THICK + .003), top + .012, p[2]], .003, .030, STRAP)
            g.beam([p[0] + t * (THICK + .003), top + .012, p[2]], [p[0] + t * .003, top + .085, p[2]], .003, .030, STRAP)
        g.beam([p[0], top + .08, p[2]], [p[0], TOP, p[2]], .005, .030, STRAP)
        g.box([p[0], top + .11, p[2]], [.016, .045, .038], BUCKLE, .004)
        g.box([s * .78, .025, p[2]], [.08, .05, 1.0]); g.beam([s * .78, 0, p[2]], [s * .78, TOP + .035, p[2]], .07)
    g.beam([-.78, TOP, p[2]], [.78, TOP, p[2]], .07)


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve()
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out
    how = {**pulls.NEUT, 'gear': rings}
    pulls.pullup('Ring Pull-Up', 'la bi.8 ub.8 fa.6 rd.3', **how); lib.ALL[-1]['set'] = 'l_pulls'
    for sex in ('male', 'female'): print(build.build((len(lib.ALL) - 1, sex)))


if __name__ == '__main__': main()
