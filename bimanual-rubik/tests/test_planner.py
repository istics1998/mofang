import random

import numpy as np
import pytest

from bimanual_rubik import planner
from bimanual_rubik.errors import RuntimeFault
from bimanual_rubik.logic import (
    SOLVED,
    STICKERS,
    apply,
    invert,
    is_solved,
    permutation,
    scramble,
)
from bimanual_rubik.planner import (
    _TIP,
    COST,
    EFFECT,
    HOLDER_LIMIT,
    ORIENTATIONS,
    RISK_WEIGHT,
    SHORTER_DEPTH,
    _frame_turn,
    apply_commands,
    facelets,
    plan_commands,
    risk_cost,
    search_commands,
    solutions,
    solve,
    to_commands,
)

kociemba = pytest.importorskip("kociemba")


def test_facelets_name_every_sticker_by_its_centre():
    assert facelets(SOLVED) == "".join(face * 9 for face in "URFDLB")
    assert kociemba.solve(facelets(apply(SOLVED, "R"))) == "R'"  # orientation and handedness
    assert kociemba.solve(facelets(apply(SOLVED, "F U'"))) == "U F'"
    # the centres name the faces, so any whole-cube orientation is solved the same
    rotated = apply(SOLVED, "R x y")  # R's layer now sits at F
    assert solve(rotated) == "F'" and is_solved(apply(rotated, "F'"))
    assert solve(apply(SOLVED, "x y")) == ""


@pytest.mark.parametrize("length", [1, 3, 8, 25])
def test_solutions_solve_random_scrambles(length):
    rng = random.Random(length)
    for _ in range(5):
        state = apply(SOLVED, scramble(length, rng) + " y x'")  # any orientation
        assert is_solved(apply(state, solve(state)))


def test_unsolvable_states_are_reported():
    state = apply(SOLVED, "R").copy()
    a = STICKERS.index(((0, -1, 1), (0, 0, 1)))  # the UF edge flipped: no cube state
    b = STICKERS.index(((0, -1, 1), (0, -1, 0)))
    state[a], state[b] = state[b], state[a]
    with pytest.raises(RuntimeFault, match="cannot solve"):
        solve(state)


def test_the_tips_frame_turn_matches_its_effect_on_the_stickers():
    state = apply(SOLVED, "R U F'")
    turned = np.empty_like(state)
    turned[permutation(_TIP["T"])] = state
    np.testing.assert_array_equal(turned, apply(state, EFFECT["T"]))


def test_the_first_demo_is_solved_whatever_the_tip():
    commands = to_commands("U' R'")  # R U undone: U', then R' (tips bring R up or down)
    assert commands[0] == "U'" and "T" in commands
    assert is_solved(apply_commands(apply(SOLVED, "R U"), commands))


@pytest.mark.parametrize("moves", ["U", "U'", "U2", "D", "D'", "R", "F", "B'", "L", "R U' L D'"])
def test_commands_make_the_face_moves(moves):
    commands = to_commands(moves)
    assert set(commands) <= {"U", "U'", "D", "D'", "T"}
    assert is_solved(apply_commands(apply(SOLVED, invert(moves)), commands))


def _tips_to(face):
    """How the cheapest plan reaches `face`: (tips, the turn's layer U or D)."""
    commands = to_commands(face)
    return commands.count("T"), commands[-1][0]


def test_tips_cycle_the_faces_three_at_a_time():
    # a tip turns the cube about a body diagonal: three faces come up in turn, three down
    reach = {face: _tips_to(face) for face in "URFDLB"}
    assert reach["U"] == (0, "U") and reach["D"] == (0, "D")
    ups = {face for face, (_, layer) in reach.items() if layer == "U"}
    assert len(ups) == 3 and all(reach[face][0] <= 2 for face in "URFDLB")
    assert {reach[face][0] for face in ups} == {0, 1, 2}  # one per tip count
    commands = to_commands("R F")  # the frame is tracked across moves
    assert is_solved(apply_commands(apply(SOLVED, "F' R'"), commands))


def test_the_holder_wrist_stays_within_its_range():
    assert HOLDER_LIMIT == 2  # +-3.6 rad: a half turn either way
    assert to_commands("D D'") == ["D", "D'"]
    assert to_commands("D2") in (["D", "D"], ["D'", "D'"])
    wrist = 0
    for command in to_commands("D2 L' B D2 R"):
        wrist = 0 if command == "T" else wrist + {"D": 1, "D'": -1}.get(command, 0)
        assert abs(wrist) <= 2
    # with a quarter of range, a down face's half turn cannot be made
    with pytest.raises(RuntimeFault, match="cannot be made"):
        to_commands("D2", limit=1)
    assert to_commands("D2", holder=-1, limit=1) == ["D", "D"]


def test_a_tip_unwinds_the_holders_wrist():
    commands = to_commands("D D T".replace(" T", ""), holder=0)
    assert commands == ["D", "D"]
    # at +2 another D is out of range; any tip first unwinds the wrist
    after_tip = to_commands("D", holder=2)
    assert after_tip[0] in ("D'", "T") and is_solved(
        apply_commands(apply(SOLVED, "D'"), after_tip, holder=2)
    )


def test_moves_without_a_way_are_reported():
    with pytest.raises(RuntimeFault, match="cannot be made"):
        to_commands("R", tips=())
    with pytest.raises(RuntimeFault, match="Only face moves"):
        to_commands("x")


def test_the_cheaper_direction_is_chosen():
    assert to_commands("U") == ["U"]
    assert to_commands("U", cost={"U": 9, "U'": 1, "D": 1, "D'": 1, "T": 3}) == ["U'"] * 3


def test_searching_the_commands_finds_the_cheapest_solution():
    assert search_commands(SOLVED) == []
    found = search_commands(apply(SOLVED, "R U"))
    assert is_solved(apply_commands(apply(SOLVED, "R U"), found))
    two_tips = next(face for face in "URFDLB" if _tips_to(face) == (2, "U"))
    assert search_commands(apply(SOLVED, two_tips), max_cost=6) is None  # it needs two tips
    assert search_commands(apply(SOLVED, two_tips)) == ["T", "T", "U'"]
    for moves in ("U D'", "R' U2", "L U"):
        found = search_commands(apply(SOLVED, moves))
        assert found is not None and is_solved(apply_commands(apply(SOLVED, moves), found))


def test_the_search_is_never_dearer_than_the_translated_solution():
    rng = random.Random(4)
    for _ in range(10):
        state = apply(SOLVED, scramble(2, rng))
        translated = to_commands(solve(state), limit=2)
        found = search_commands(state, max_cost=sum(COST[c] for c in translated), limit=2)
        assert found is not None and is_solved(apply_commands(state, found))
        assert sum(COST[c] for c in found) <= sum(COST[c] for c in translated)


def test_with_a_half_turn_of_wrist_range_every_solution_translates():
    rng = random.Random(0)
    for _ in range(20):
        state = apply(SOLVED, scramble(25, rng))
        commands = to_commands(solve(state), limit=2)
        assert is_solved(apply_commands(state, commands))


def _cost(commands):
    return sum(COST[c] for c in commands)


def _wrists(commands, holder=0):
    wrists = [holder]
    for command in commands:
        wrists.append(0 if command == "T" else wrists[-1] + {"D": 1, "D'": -1}.get(command, 0))
    return wrists


def test_the_24_orientations_are_distinct_whole_cube_turns():
    assert len(ORIENTATIONS) == 24 and ORIENTATIONS[0] == ""
    turns = {_frame_turn(rotation).tobytes() for rotation in ORIENTATIONS[1:]}
    assert len(turns | {np.eye(3, dtype=int).tobytes()}) == 24


@pytest.mark.parametrize("rotation", ["x", "y'", "x y", "z2", "y x'"])
def test_a_solution_of_the_cube_seen_turned_translates_from_its_frame(rotation):
    state = apply(SOLVED, "R U' F2 L D")
    seen = apply(state, rotation)
    commands = to_commands(solve(seen), frame=_frame_turn(rotation).T)
    assert is_solved(apply_commands(state, commands))
    assert to_commands("R", frame=np.eye(3, dtype=int)) == to_commands("R")  # the default


def test_shorter_solutions_are_each_one_move_shorter_or_fewer():
    rng = random.Random(8)
    for _ in range(5):
        state = apply(SOLVED, scramble(8, rng))
        found = solutions(state, shorter=6)
        assert found[0] == solve(state) and solutions(state) == found[:1]
        lengths = [len(f.split()) for f in found]
        assert all(b < a for a, b in zip(lengths, lengths[1:], strict=False))
        assert all(length <= SHORTER_DEPTH for length in lengths[1:])
        assert all(is_solved(apply(state, f)) for f in found)


def test_shorter_solutions_are_not_sought_past_the_depth_limit():
    state = apply(SOLVED, scramble(25, random.Random(3)))
    assert len(solve(state).split()) > SHORTER_DEPTH + 1  # a search for none would take minutes
    assert solutions(state, shorter=6) == [solve(state)]
    short = apply(SOLVED, "R U")
    assert solutions(short, shorter=6, depth_limit=0) == [solve(short)]
    assert solutions(SOLVED, shorter=6) == [""]


@pytest.mark.parametrize("length", [1, 3, 8, 25])
def test_planned_commands_solve_and_are_never_dearer_than_the_translated_solution(length):
    rng = random.Random(length)
    for holder in (0, 1, -2):
        state = apply(SOLVED, scramble(length, rng) + " y x'")  # any orientation
        planned = plan_commands(state, holder=holder)
        assert is_solved(apply_commands(state, planned, holder))
        assert max(map(abs, _wrists(planned, holder))) <= HOLDER_LIMIT
        assert _cost(planned) <= _cost(to_commands(solve(state), holder=holder))


def test_planning_saves_commands_on_short_scrambles():
    rng = random.Random(1)
    states = [apply(SOLVED, scramble(8, rng)) for _ in range(12)]
    planned = np.mean([len(plan_commands(state)) for state in states])
    as_is = np.mean([len(to_commands(solve(state))) for state in states])
    assert planned <= 0.8 * as_is  # about a third fewer on 64 such scrambles


def test_risk_cost_counts_each_command_after_the_one_before():
    risk = {(None, "T"): 0.5, ("T", "U"): 0.75, ("U", "D"): 0.1}
    assert risk_cost([], risk) == 0.0
    assert risk_cost(["U", "U'"], risk) == 0.0  # pairs not listed never fail
    expected = -np.log(0.5) - np.log(0.25) - np.log(0.9)
    assert risk_cost(["T", "U'", "D'"], risk) == pytest.approx(expected)
    assert risk_cost(["U", "T", "U"], risk) == pytest.approx(-np.log(0.25))  # only after a T
    # after a command already made: its pair with the first one counts
    assert risk_cost(["U'"], risk, previous="T") == pytest.approx(-np.log(0.25))
    assert risk_cost(["T"], risk, previous="U") == 0.0
    assert plan_commands(apply(SOLVED, "R"), risk=risk, previous="T") == plan_commands(
        apply(SOLVED, "R"), risk={**risk, (None, "T"): 0.0}, previous="T"
    )  # nothing comes first then


def test_planning_with_risk_avoids_risky_transitions_at_little_cost():
    risk = {("T", "U"): 0.24, ("T", "T"): 0.11, ("U", "D"): 0.11}
    rng = random.Random(2)
    states = [apply(SOLVED, scramble(8, rng)) for _ in range(8)]
    plain = [plan_commands(state) for state in states]
    risky = [plan_commands(state, risk=risk) for state in states]
    for state, a, b in zip(states, plain, risky, strict=True):
        assert is_solved(apply_commands(state, b))
        # the best by cost plus risk: never worse by that measure than the cheapest
        score = lambda c: _cost(c) + RISK_WEIGHT * risk_cost(c, risk)  # noqa: E731
        assert score(b) <= score(a) + 1e-9
    assert sum(risk_cost(c, risk) for c in risky) < sum(risk_cost(c, risk) for c in plain)
    assert np.mean([_cost(c) for c in risky]) <= 1.05 * np.mean([_cost(c) for c in plain])


def test_a_solved_cube_needs_no_commands_in_any_orientation():
    assert plan_commands(SOLVED) == [] and plan_commands(apply(SOLVED, "x y")) == []


def test_a_plan_without_any_translation_is_reported(monkeypatch):
    def unreachable(*args, **kwargs):
        raise RuntimeFault("unreachable_move", "no way")

    monkeypatch.setattr(planner, "to_commands", unreachable)
    with pytest.raises(RuntimeFault, match="No solution translates"):
        plan_commands(apply(SOLVED, "R"))
