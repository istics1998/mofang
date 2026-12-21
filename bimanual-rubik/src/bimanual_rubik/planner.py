"""Solving the logical cube and turning the solution into the hands' commands.

`solve` asks Kociemba's two-phase algorithm (the `kociemba` package, extra "rubik") for a
face-turn solution (~20 moves). `to_commands` turns face moves into the robot's commands
(`env.COMMANDS`): the hands only turn the top layer (U, U') and the bottom one
(D, D', the holder's wrist, which stays within +-90 deg) and reorient the cube with tips,
so each face move becomes the cheapest tips that bring its face up or down, then the turn.
`plan_commands` translates Kociemba's solutions of the cube seen from each of its 24
whole-cube orientations, and shorter ones, and keeps the cheapest (about a third fewer
commands than the one solution as is), optionally counting each command's measured risk of
failing after the one before (`risk_cost`). `search_commands` searches the commands directly
(short scrambles: the fewest commands, also where a solution's faces cannot be reached by
the tips the hands have).

A command's effect on the logical cube (`EFFECT`): the tip T turns the whole cube as its
grasp does, measured in the environment when the grasp is installed (teacher.json's tip
"effect", e.g. z' y' or x y: a turn about a body diagonal, so tips bring three faces up in
turn and the other three down; checked against the environment in the tests).
"""

from __future__ import annotations

import heapq
import itertools
import json
import math

import numpy as np

from .errors import RuntimeFault
from .logic import (
    FACES,
    NORMALS,
    STICKERS,
    apply,
    cube_rotations,
    is_solved,
    parse,
    permutation,
)
from .scene import ASSETS, HOLDER_RANGE


def _tip_effect():
    """The tip's whole-cube turn, as measured for the installed tip grasp (teacher.json's
    tip "effect"; install.py measures it in the environment)."""
    tip = json.loads((ASSETS / "teacher.json").read_text())["tip"]
    return tip.get("effect", "z' y'")


EFFECT = {"U": "U", "U'": "U'", "D": "D", "D'": "D'", "T": _tip_effect()}
COST = {"U": 1.0, "U'": 1.0, "D": 1.0, "D'": 1.0, "T": 3.0}  # a tip is a long move
HOLDER = {"D": 1, "D'": -1}  # the holder's wrist, in quarter turns (a tip unwinds it to 0)
HOLDER_LIMIT = int(HOLDER_RANGE["yaw"] // (math.pi / 2))  # its range, in whole quarter turns
SHORTER = 6  # `plan_commands`: Kociemba's shorter solutions tried per orientation, each
SHORTER_DEPTH = 12  # at most this long (proving none shorter takes 0.3 s at 12, 60 s at 14)
RISK_WEIGHT = 5.0  # `plan_commands`: the cost of a plan's -log chance of no failure


def _frame_turn(sequence):
    """The rotation (of `cube_rotations`) a whole-cube `sequence` turns the cube by: its
    sticker permutation is `permutation` of it."""
    labels = np.arange(len(STICKERS))
    turned = apply(labels, sequence)
    for matrix in cube_rotations():
        moved = np.empty_like(labels)
        moved[permutation(matrix)] = labels
        if np.array_equal(moved, turned):
            return matrix
    raise RuntimeFault("invalid_move", f"{sequence!r} is not a whole-cube rotation")


_TIP = {"T": _frame_turn(EFFECT["T"])}
# the holder unwinding its wrist from q quarter turns (+: about the cube's +z) turns the cube
# back with it: -q quarters about +z, as Singmaster's y (clockwise from above) q times
UNWIND = {1: "y", -1: "y'", 2: "y2", -2: "y2"}
_UNWIND = {q: _frame_turn(sequence) for q, sequence in UNWIND.items()}

# Kociemba's facelet order: faces U R F D L B, each read row by row as seen from outside
# with (up, right) directions below; a facelet's place is normal + up * (1 - row) +
# right * (column - 1).
_VIEW = {
    "U": ((0, 1, 0), (1, 0, 0)),
    "R": ((0, 0, 1), (0, 1, 0)),
    "F": ((0, 0, 1), (1, 0, 0)),
    "D": ((0, -1, 0), (1, 0, 0)),
    "L": ((0, 0, 1), (0, -1, 0)),
    "B": ((0, 0, 1), (-1, 0, 0)),
}


def _facelet_order():
    index = {sticker: i for i, sticker in enumerate(STICKERS)}
    order = []
    for face in "URFDLB":
        normal = np.array(NORMALS[face])
        up, right = (np.array(v) for v in _VIEW[face])
        for row, column in itertools.product(range(3), range(3)):
            place = normal + up * (1 - row) + right * (column - 1)
            order.append(index[(tuple(int(v) for v in place), NORMALS[face])])
    return np.array(order)


_FACELETS = _facelet_order()
_CENTRES = {face: _FACELETS[9 * k + 4] for k, face in enumerate("URFDLB")}


def facelets(state):
    """Kociemba's 54-letter description of `state`: each sticker named by the face whose
    centre has its colour (so any whole-cube orientation is fine)."""
    state = np.asarray(state)
    letter = {int(state[_CENTRES[face]]): face for face in "URFDLB"}
    return "".join(letter[int(c)] for c in state[_FACELETS])


def solve(state):
    """A face-turn solution of `state` (Kociemba's two-phase; "" when solved)."""
    if is_solved(state):
        return ""
    try:
        import kociemba
    except ImportError as error:
        raise RuntimeFault("missing_dependency", "Install the 'rubik' extra (kociemba)") from error
    try:
        return kociemba.solve(facelets(state))
    except ValueError as error:
        raise RuntimeFault(
            "unsolvable_cube", f"Kociemba cannot solve this state: {error}"
        ) from error


def command_moves(commands, holder=0):
    """The whole-cube and face moves the hands' `commands` make, the holder's wrist starting
    at `holder` quarter turns: a tip first unwinds the wrist, the cube in hand (UNWIND)."""
    moves = []
    for command in commands:
        if command in _TIP:
            moves += [UNWIND[holder]] if holder else []
            holder = 0
        else:
            holder += HOLDER.get(command, 0)
        moves.append(EFFECT[command])
    return " ".join(moves)


def apply_commands(state, commands, holder=0):
    """The logical cube after the hands' `commands` (the holder's wrist starting at
    `holder` quarter turns)."""
    return apply(state, command_moves(commands, holder))


def to_commands(moves, holder=0, cost=COST, tips=("T",), limit=HOLDER_LIMIT, frame=None):
    """The hands' commands making face moves `moves` (a string or parsed moves, in the cube
    frame when they start; `frame` maps its axes to the robot's, default the same): for
    each move, the cheapest tips (of `tips`) and turns, the holder's wrist starting at
    `holder` quarter turns and kept within +-`limit`. Raises RuntimeFault when a move
    cannot be made that way (its face never comes up or down, or only down with the wrist
    out of range)."""
    frame = np.eye(3, dtype=int) if frame is None else np.asarray(frame)
    commands = []
    for face, turns in parse(moves) if isinstance(moves, str) else moves:
        if face not in FACES:
            raise RuntimeFault("invalid_move", f"Only face moves can be translated, not {face}")
        best = _cheapest(frame, np.array(NORMALS[face]), turns, holder, cost, tips, limit)
        if best is None:
            raise RuntimeFault(
                "unreachable_move",
                f"{face} x{turns} cannot be made with the tips {tips} and the holder's wrist"
                f" at {holder} within +-{limit} quarter turns",
            )
        frame, holder, added = best
        commands += added
    return commands


def _cheapest(frame, normal, turns, holder, cost, tips, limit):
    """(frame, holder, commands) of the cheapest tips + turns making one face move: the face
    (`normal` in the starting frame; `frame` maps it to the robot's) turned `turns`
    clockwise quarters, seen from outside."""
    queue = [(0.0, 0, frame, holder, (), None)]
    seen, count = set(), itertools.count(1)
    while queue:
        spent, _, frame, wrist, path, done = heapq.heappop(queue)
        if done is not None:  # the cheapest way, turn included
            return frame, done, list(path)
        key = (frame.tobytes(), wrist)
        if key in seen:
            continue
        seen.add(key)
        side = int((frame @ normal)[2])  # +1: the face is up, -1: down
        if side:
            for extra, final, added in _turns(side, turns, wrist, cost, limit):
                entry = (spent + extra, next(count), frame, final, (*path, *added), final)
                heapq.heappush(queue, entry)
        for tip in tips:  # a tip unwinds the holder's wrist first, the cube in hand
            turned = _TIP[tip] @ (_UNWIND[wrist] @ frame if wrist else frame)
            entry = (spent + cost[tip], next(count), turned, 0, (*path, tip), None)
            heapq.heappush(queue, entry)
    return None


def _turns(side, turns, holder, cost, limit):
    """[(cost, holder after, commands)] turning the up (side +1) or down face `turns`
    clockwise quarters (as seen looking at it), in either direction."""
    out = []
    for quarters in (turns % 4, turns % 4 - 4):  # clockwise, or the other way round
        if side > 0:  # U: clockwise is U
            command = "U" if quarters > 0 else "U'"
            out.append((abs(quarters) * cost[command], holder, [command] * abs(quarters)))
        else:  # D: clockwise is D, and turns the holder's wrist +1 quarter
            command = "D" if quarters > 0 else "D'"
            final = holder + HOLDER[command] * abs(quarters)
            if abs(final) <= limit:
                out.append((abs(quarters) * cost[command], final, [command] * abs(quarters)))
    return out


# the 24 whole-cube orientations, as rotations from the robot's
ORIENTATIONS = tuple(
    " ".join(part for part in (a, b) if part)
    for a in ("", "y", "y2", "y'")
    for b in ("", "x", "x2", "x'", "z", "z'")
)


def solutions(state, shorter=0, depth_limit=SHORTER_DEPTH):
    """Kociemba's solution of `state`, then up to `shorter` ever shorter ones, each one face
    move shorter than the last, while that is at most `depth_limit` (a deeper search for
    none can take minutes)."""
    found = [solve(state)]
    import kociemba  # `solve` has checked it is installed

    for _ in range(shorter):
        depth = len(parse(found[-1])) - 1
        if not 0 <= depth <= depth_limit:
            break
        try:
            found.append(kociemba.solve(facelets(state), max_depth=depth))
        except ValueError:  # none that short
            break
    return found


def risk_cost(commands, risk, previous=None):
    """-log of the chance that `commands` all succeed, by `risk`: {(the previous command's
    move type, or None first; the command's): its failure probability} (move types U, D, T;
    a missing pair never fails), after the command `previous` (None: none)."""
    out, previous = 0.0, previous and previous[0]
    for command in commands:
        out -= math.log1p(-risk.get((previous, command[0]), 0.0))
        previous = command[0]
    return out


def plan_commands(
    state, holder=0, shorter=SHORTER, cost=COST, limit=HOLDER_LIMIT, risk=None, previous=None
):
    """The cheapest commands (by `cost`, plus `RISK_WEIGHT` * `risk_cost` with `risk`, after
    the command `previous`) solving `state` among `to_commands` translations of `solutions(seen, shorter)` for the
    cube seen from each of the 24 `ORIENTATIONS`, the holder's wrist starting at `holder`
    quarter turns. Raises RuntimeFault when none of them translates."""
    best, best_cost = None, math.inf
    for rotation in ORIENTATIONS:
        seen = apply(state, rotation) if rotation else np.asarray(state)
        frame = _frame_turn(rotation).T if rotation else None  # the seen frame's axes, ours
        for moves in solutions(seen, shorter):
            try:
                commands = to_commands(moves, holder, cost, limit=limit, frame=frame)
            except RuntimeFault:
                continue
            spent = sum(cost[c] for c in commands)
            if risk:
                spent += RISK_WEIGHT * risk_cost(commands, risk, previous)
            if spent < best_cost:
                best, best_cost = commands, spent
    if best is None:
        raise RuntimeFault(
            "unreachable_move", f"No solution translates with the holder's wrist at {holder}"
        )
    return best


def search_commands(
    state, max_cost=12.0, holder=0, cost=COST, commands=tuple(EFFECT), limit=HOLDER_LIMIT
):
    """The cheapest `commands` sequence solving `state` (any whole-cube orientation), up to
    `max_cost`; None when there is none."""
    state = np.asarray(state)
    queue, count = [(0.0, 0, state.tobytes(), holder, ())], itertools.count(1)
    seen = set()
    while queue:
        spent, _, key, wrist, path = heapq.heappop(queue)
        current = np.frombuffer(key, dtype=state.dtype)
        if is_solved(current):
            return list(path)
        if (key, wrist) in seen:
            continue
        seen.add((key, wrist))
        for command in commands:
            final = 0 if command in _TIP else wrist + HOLDER.get(command, 0)
            if abs(final) > limit or spent + cost[command] > max_cost:
                continue
            after = apply_commands(current, [command], wrist)
            heapq.heappush(
                queue,
                (spent + cost[command], next(count), after.tobytes(), final, (*path, command)),
            )
    return None
