"""The logical Rubik's cube: which colour every sticker shows, and the moves.

Stickers are identified by their place in the cube's own frame: the cubelet position
p in {-1, 0, 1}^3 and the outward normal n (a signed axis) of the face they sit on
(p . n = 1). Faces, in the cube frame of `scene.py`'s model: U +z (white), D -z (yellow),
R +x (red), L -x (orange), B +y (blue), F -y (green), so the standard colour scheme reads
correctly (green front, white up, red right).

A state is an int array of 54 colours (face indices into FACES) in the fixed order of
STICKERS. Moves follow Singmaster notation: a face letter turns that face's layer a
quarter turn clockwise as seen looking at that face; "'" is counterclockwise, "2" a half
turn; x, y, z rotate the whole cube like R, U and F.
"""

from __future__ import annotations

import itertools
import random

import numpy as np

from .errors import RuntimeFault

FACES = ("U", "D", "R", "L", "B", "F")
NORMALS = {
    "U": (0, 0, 1),
    "D": (0, 0, -1),
    "R": (1, 0, 0),
    "L": (-1, 0, 0),
    "B": (0, 1, 0),
    "F": (0, -1, 0),
}
STICKERS = tuple(
    (p, NORMALS[face])
    for face in FACES
    for p in itertools.product((-1, 0, 1), repeat=3)
    if np.dot(p, NORMALS[face]) == 1
)
INDEX = {sticker: i for i, sticker in enumerate(STICKERS)}
SOLVED = np.array([FACES.index(_face) for _face in FACES for _ in range(9)], dtype=int)


def rotation(axis, quarter_turns):
    """Integer rotation matrix: `quarter_turns` x +90 deg about axis 0 (x), 1 (y), 2 (z)."""
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][quarter_turns % 4]
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m = np.eye(3, dtype=int)
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


# Each face's layer and its clockwise quarter turn (as seen looking at the face): a turn
# of -90 deg about the face's outward normal.
_LAYERS = {face: (int(np.flatnonzero(NORMALS[face])[0]), int(sum(NORMALS[face]))) for face in FACES}
_WHOLE = {"x": ("R", 2), "y": ("U", 2), "z": ("F", 2)}  # like R, U, F, every layer


def permutation(matrix, layer=None):
    """Sticker permutation of rotating the stickers with p[axis] == value (`layer`, or all
    stickers) by `matrix`: new_state[perm] = state."""
    perm = np.arange(len(STICKERS))
    for i, (p, n) in enumerate(STICKERS):
        if layer is None or p[layer[0]] == layer[1]:
            perm[i] = INDEX[(tuple(matrix @ p), tuple(matrix @ n))]
    return perm


def _quarter(name):
    """(rotation matrix, layer or None) of one clockwise quarter of a face or whole move."""
    face, whole = (_WHOLE[name][0], True) if name in _WHOLE else (name, False)
    axis, sign = _LAYERS[face]
    return rotation(axis, -sign), (None if whole else (axis, sign))


_PERMS = {}
for _name in (*FACES, *_WHOLE):
    _matrix, _layer = _quarter(_name)
    _PERMS[_name] = permutation(_matrix, _layer)


def parse(sequence):
    """'R U2 x' -> [('R', 1), ('U', 2), ('x', 1)] (quarter turns clockwise, 1..3)."""
    moves = []
    for token in sequence.split():
        name, suffix = token[0], token[1:]
        turns = {"": 1, "'": 3, "2": 2, "2'": 2}.get(suffix)
        if name not in _PERMS or turns is None:
            raise RuntimeFault("invalid_move", f"Unknown move {token!r}")
        moves.append((name, turns))
    return moves


def apply(state, sequence):
    """The state after `sequence` (a move string or parsed moves)."""
    state = np.array(state, dtype=int)
    for name, turns in parse(sequence) if isinstance(sequence, str) else sequence:
        for _ in range(turns):
            moved = np.empty_like(state)
            moved[_PERMS[name]] = state
            state = moved
    return state


def invert(sequence):
    """The sequence undoing `sequence`."""
    out = []
    for name, turns in reversed(parse(sequence)):
        out.append(name + {1: "'", 2: "2", 3: ""}[turns])
    return " ".join(out)


def is_solved(state):
    """Each face one colour (in any whole-cube orientation)."""
    state = np.asarray(state)
    return all(len(set(state[k * 9 : (k + 1) * 9])) == 1 for k in range(6))


def scramble(length, rng=None, faces=FACES):
    """A random sequence of `length` face turns, no face twice in a row."""
    rng = rng or random.Random()
    moves, last = [], None
    for _ in range(length):
        face = rng.choice([f for f in faces if f != last])
        moves.append(face + rng.choice(["", "'", "2"]))
        last = face
    return " ".join(moves)


def layer_turn(layer, quarter_turns):
    """The move of a physical layer turn in the cube frame: the top (+z) or bottom (-z)
    layer turned `quarter_turns` x +90 deg about the cube's +z axis."""
    face = {"top": "U", "bottom": "D"}[layer]
    clockwise = -quarter_turns if face == "U" else quarter_turns  # D's normal is -z
    return [(face, clockwise % 4)] if clockwise % 4 else []


def cube_rotations():
    """The 24 proper rotations mapping the cube onto itself (integer matrices)."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3), dtype=int)
            for row, (col, sign) in enumerate(zip(perm, signs, strict=True)):
                m[row, col] = sign
            if round(np.linalg.det(m)) == 1:
                out.append(m)
    return out


def relabel(state, matrix):
    """The state seen in a new cube frame: the new frame's axes are the old frame's
    rotated by `matrix` (new = old @ matrix), so a sticker at new place (p, n) is the one
    at old place (matrix p, matrix n)."""
    perm = permutation(np.asarray(matrix).T)
    out = np.empty_like(np.asarray(state))
    out[perm] = state
    return out
