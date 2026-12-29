# Hangboard animation

These scripts build the `hangboard-hang` clip: two bodies with a half-crimp hand, the board and the movement.

You need Python 3 with `numpy`, `scipy` and `fast-simplification`, a full clone of [talktofit-3d-exercises](https://github.com/cihataykas/talktofit-3d-exercises) (commit `bb23e63`), and the hangboard as a binary STL in millimetres. The STL is not in this repository.

```sh
export TALKTOFIT=/path/to/talktofit-3d-exercises
export STL=/path/to/Hangboard.stl
export OUT=out
python board.py   # simplifies the board
python hang.py    # builds the bodies and the clips
```

Copy `clips`, `rigs` and `equipment` from `out` into `app/data`.

| Script | Does |
| --- | --- |
| `hand.py` | Bends the open hand into a half-crimp on the edge |
| `hang.py` | Positions, mistakes, movement, support frame and camera |
| `skinpy.py` | Moves the skin with the joints, joins shoulders and hands, smooths the wrist |
| `board.py` | Turns the STL into equipment for the player |
| `arm.py`, `clip.py`, `rig.py`, `paths.py` | Read the original files |

The pocket position in `hang.py` (`PX`, `LIP`, `FLOOR`) fits this board only.
