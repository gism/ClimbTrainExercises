"""Builds the clips close-grip-pull-up and close-grip-chin-up: hands almost touching on the bar.

    TALKTOFIT=/path/to/talktofit-3d-exercises OUT=out python3 tools/close-grip/build.py

Uses the movement tools of talktofit-3d-exercises (commit bb23e63). Needs numpy, and numba to be fast.
Copy `clips` and `equipment` from OUT into app/data."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(os.environ['TALKTOFIT']) / 'motions'))
import build, lib
import sets.l_pulls as pulls

# gw: half of the distance between the hands, as a share of the body height. The female hand is smaller.
# top: where the bar is at the top, up and forward from the shoulders. Further forward than in the
# shoulder-width pull-up, because the hands are now in front of the face and not next to it.
PULL = dict(male=dict(gw=.0295, el=(1, -.7, -.1), top=dict(bar=(.045, .235), lean=-17)),
            female=dict(gw=.0235, el=(1, -.7, -.1), top=dict(bar=(.045, .235), lean=-17)))
# low: the male arms are thick, so he hangs a little behind the bar with the elbows further out. Otherwise
# the arms touch the head and the hands slide apart on the bar.
CHIN = dict(male=dict(gw=.036, el=(.8, -1, .4), low=dict(bar=(.75, .09), lean=-10), top=dict(bar=(.045, .25), lean=-15)),
            female=dict(gw=.035, el=(.12, -1, .7), top=dict(bar=(.045, .25), lean=-15)))
MOVES = (('Close-Grip Pull-Up', 'la fa.8 bi.8 ub.7 rd.3 tp.3', pulls.OV, PULL),
         ('Close-Grip Chin-Up', 'la.9 bi fa.6 ub.6 ch.2', pulls.UN, CHIN))


def hands(ex, sex):
    """The free space between the hands, and how far they slide along the bar. Both in cm."""
    b, _, _ = build.body(ex['rig'], sex); Ms, Ws, _ = build.solve(b, ex, ex['spec'], 51)
    right = b.rig.weight.argmax(1) == b.rig.joints.index('gripR')
    gap = [200 * b.rig.pose(M)[right][:, 0].min() for M in Ms]; at = [100 * w['gripR'][0] for w in Ws]
    return f'gap {min(gap):.1f}..{max(gap):.1f} slide {max(at) - min(at):.1f}'


def main():
    out = Path(os.environ.get('OUT', 'out')).resolve()
    for d in ('clips', 'equipment'): (out / d).mkdir(parents=True, exist_ok=True)
    build.DATA = out
    for name, muscles, palms, by_sex in MOVES:
        for sex, how in by_sex.items():
            pulls.pullup(name, muscles, th=palms, **how); lib.ALL[-1]['set'] = 'l_pulls'
            print(build.build((len(lib.ALL) - 1, sex)), hands(lib.ALL[-1], sex))
    print([(m[0], m[1], m[2]) for m in build.mistakes.of(lib.ALL[-1])], lib.ALL[-1]['muscles'])


if __name__ == '__main__': main()
