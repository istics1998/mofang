import random

import numpy as np
import pytest

from bimanual_rubik.errors import RuntimeFault
from bimanual_rubik.logic import (
    FACES,
    SOLVED,
    STICKERS,
    apply,
    cube_rotations,
    invert,
    is_solved,
    layer_turn,
    parse,
    relabel,
    rotation,
    scramble,
)


def test_fifty_four_stickers_nine_per_face():
    assert len(STICKERS) == 54 and len(set(STICKERS)) == 54
    assert np.bincount(SOLVED).tolist() == [9] * 6
    assert is_solved(SOLVED)


def test_rotations_are_proper_and_quarter_turns_compose():
    for axis in range(3):
        r = rotation(axis, 1)
        assert round(np.linalg.det(r)) == 1
        np.testing.assert_array_equal(np.linalg.matrix_power(r, 4), np.eye(3, dtype=int))
    np.testing.assert_array_equal(rotation(2, 1) @ [1, 0, 0], [0, 1, 0])  # +90 deg about z


@pytest.mark.parametrize("face", FACES)
def test_a_face_turn_has_order_four_and_moves_twelve_side_stickers(face):
    turned = apply(SOLVED, face)
    assert not is_solved(turned)
    assert (turned != SOLVED).sum() == 12
    np.testing.assert_array_equal(apply(SOLVED, f"{face} {face}'"), SOLVED)
    np.testing.assert_array_equal(apply(SOLVED, f"{face}2 {face}2"), SOLVED)


def test_known_orders_and_identities():
    np.testing.assert_array_equal(apply(SOLVED, "R U R' U' " * 6), SOLVED)  # sexy move, order 6
    state = SOLVED
    for k in range(1, 106):
        state = apply(state, "R U")
        assert np.array_equal(state, SOLVED) == (k == 105)  # (R U) has order 105
    # turning a face after rotating it to the top: x U x' is F, y R y' is F
    np.testing.assert_array_equal(apply(SOLVED, "x U x'"), apply(SOLVED, "F"))
    np.testing.assert_array_equal(apply(SOLVED, "y' R y"), apply(SOLVED, "F"))
    np.testing.assert_array_equal(apply(SOLVED, "z R z'"), apply(SOLVED, "U"))


def test_clockwise_follows_the_standard_scheme():
    # U clockwise from above moves the front face's top row to the left face
    after = apply(SOLVED, "U")
    front_top = [i for i, (p, n) in enumerate(STICKERS) if n == (0, -1, 0) and p[2] == 1]
    assert set(after[front_top]) == {FACES.index("R")}


def test_whole_cube_rotations_keep_it_solved():
    for rotation_move in ("x", "y", "z", "x2 y'", "z' x"):
        assert is_solved(apply(SOLVED, rotation_move))


def test_scrambles_and_their_inverses():
    rng = random.Random(3)
    for length in (1, 3, 20):
        moves = scramble(length, rng)
        assert len(moves.split()) == length
        state = apply(SOLVED, moves)
        np.testing.assert_array_equal(apply(state, invert(moves)), SOLVED)
    assert invert("R U2 F'") == "F U2 R'"


def test_parse_rejects_unknown_moves():
    assert parse("R U2 x'") == [("R", 1), ("U", 2), ("x", 3)]
    with pytest.raises(RuntimeFault, match="Unknown move"):
        parse("Q")


def test_physical_layer_turns_map_to_moves():
    # +90 deg about the cube's +z is counterclockwise from above (U') and clockwise from
    # below (D)
    assert layer_turn("top", 1) == [("U", 3)] and layer_turn("top", -1) == [("U", 1)]
    assert layer_turn("bottom", 1) == [("D", 1)] and layer_turn("bottom", 2) == [("D", 2)]
    assert layer_turn("top", 4) == []


def test_twenty_four_cube_rotations():
    rotations = cube_rotations()
    assert len(rotations) == 24
    assert len({m.tobytes() for m in rotations}) == 24
    assert all(round(np.linalg.det(m)) == 1 for m in rotations)


def test_relabelling_matches_whole_cube_rotations():
    state = apply(SOLVED, "R U F' D2")
    # Rotating the whole cube like x (-90 deg about +x) and relabelling the frame by the
    # inverse rotation shows the same stickers in the same places.
    x = rotation(0, -1)
    np.testing.assert_array_equal(relabel(apply(state, "x"), x), state)
    for m in cube_rotations():
        np.testing.assert_array_equal(relabel(relabel(state, m), m.T), state)
