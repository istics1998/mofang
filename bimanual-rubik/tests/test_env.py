import math

import mujoco
import numpy as np
import pytest

from bimanual_rubik.env import (
    ACTIONS,
    COMMANDS,
    MOVES,
    REWARD,
    SCHEDULE,
    TURN,
    StartBank,
    TurnEnv,
    load_teacher,
    mark,
    phase_ramp,
    twist_end,
    upright,
)
from bimanual_rubik.errors import RuntimeFault
from bimanual_rubik.logic import SOLVED, apply, relabel
from bimanual_rubik.scene import FULL, yaw_of


@pytest.fixture
def env():
    environment = TurnEnv(StartBank.nominal(), load_teacher(), 4, threads=2, seed=0)
    yield environment
    environment.close()


def _measures(n, **values):
    keys = ("top", "bottom", "tip", "square_deg", "core_yaw_deg", "grasp_yaw_deg", "offset_mm",
            "wrong_contact",
            "hand_contact", "turner_on_cube", "holder_on_cube", "holder_on_middle")
    out = {k: np.zeros(n) for k in keys}
    out["holder_on_middle"][:] = out["holder_on_cube"][:] = 1
    for k, v in values.items():
        out[k] = np.asarray(v, dtype=float)
    return out


def test_phase_ramps_run_zero_to_one_within_their_phase():
    start, end = SCHEDULE["U"]["twist"]
    t = np.array([start - 0.1, start, (start + end) / 2, end, end + 1])
    ramp = phase_ramp(t, "U", "twist")
    assert ramp[0] == ramp[1] == 0 and ramp[3] == ramp[4] == 1 and 0 < ramp[2] < 1
    assert not phase_ramp(t, "U", "shift").any()  # U has no shift phase
    assert phase_ramp(SCHEDULE["T"]["tilt"][1], "T", "tilt") == 1


def test_marks_twist_ends_and_upright_frames():
    np.testing.assert_allclose(mark([0.1, TURN - 0.2, -TURN - 0.3]), [0, TURN, -TURN])
    assert twist_end("U", 1) == -twist_end("U", -1) > 0  # U: against the turn
    assert twist_end("D", 1) == twist_end("D", -1) < 0  # D: the regrip's push, either way
    np.testing.assert_array_equal(upright(np.eye(3)), np.eye(3, dtype=int))
    tipped = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # +90 deg about x
    turned = tipped @ upright(tipped)
    assert turned[2, 2] == pytest.approx(1)  # the new z is up
    assert abs(math.atan2(turned[1, 0], turned[0, 0])) < 1e-9  # and not yawed


def test_bank_layout_moves_and_commands_are_checked():
    bank = StartBank.nominal()
    with pytest.raises(RuntimeFault, match="another state layout"):
        TurnEnv(StartBank(bank.states, bank.holder_targets, "0" * 16), load_teacher(), 1, threads=1)
    with pytest.raises(RuntimeFault, match="Moves must be"):
        TurnEnv(bank, load_teacher(), 1, threads=1, moves=("X",))
    with pytest.raises(RuntimeFault, match="Commands must be"):
        TurnEnv(bank, load_teacher(), 1, threads=1, commands=("X",))


def test_reset_observation_and_action_checks(env):
    assert env.num_actions == len(ACTIONS) == 13 and env.num_servos == 41
    assert env.observation.shape == (4, env.observation_size)
    assert np.all(np.isfinite(env.observation)) and np.all(env.episode_steps == 0)
    with pytest.raises(RuntimeFault, match="Actions must be"):
        env.step(np.zeros((4, 8)))


def test_every_step_observes_the_new_state(env):
    before = env.observation.copy()
    observation, _, done, _ = env.step(env.teacher_actions())
    assert not done.any()
    assert observation is env.observation and not np.array_equal(observation, before)
    np.testing.assert_array_equal(observation, env._observe())


def test_same_seed_same_episode():
    def run(seed):
        environment = TurnEnv(StartBank.nominal(), load_teacher(), 2, threads=1, seed=seed)
        try:
            for _ in range(5):
                observation, reward, _, _ = environment.step(environment.teacher_actions())
            return observation, reward
        finally:
            environment.close()

    (a, ra), (b, rb), (c, _) = run(3), run(3), run(4)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ra, rb)
    assert not np.array_equal(a, c)  # the start noise differs


def test_controls_map_to_servo_targets_rate_limited(env):
    before = env.targets.copy()
    actions = np.zeros((4, env.num_actions))
    actions[:, ACTIONS.index("turn_grip")] = 1  # toward the turning grip
    actions[:, ACTIONS.index("tip_grip")] = -1
    actions[:, ACTIONS.index("holder_blend")] = -1  # the holder's grasp
    actions[:, ACTIONS.index("holder_open")] = -1
    actions[:, ACTIONS.index("lift")] = -1  # the lowest place
    actions[:, ACTIONS.index("holder_yaw")] = 5  # clipped to 1: one scale step
    actions[:, ACTIONS.index("tilt")] = -1
    targets = env._servo_targets(actions)
    step = targets - before
    assert np.all(np.abs(step) <= env.scale + 1e-12)
    toward = np.sign(env.turner_goal - before[:, env.turner])
    assert np.all(step[:, env.turner] * toward >= 0)  # the fingers close
    np.testing.assert_allclose(step[:, env.holder_yaw], env.scale[env.holder_yaw])
    assert np.all(step[:, env.lift] <= 0)
    np.testing.assert_allclose(step[:, env.tilt], -env.scale[env.tilt])
    np.testing.assert_allclose(
        targets[:, env.holder], np.clip(env.holder_goal, env.lower[:16], env.upper[:16])
    )


def test_the_teacher_unrolls_a_drifted_hand_during_turns(env):
    env.reset(np.arange(4), moves=["U'", "U", "D", "U'"])
    env.targets[:, env.tilt] = [0.3, -0.2, 0.1, 0.0]  # a policy's drift
    actions = env.teacher_actions()[:, ACTIONS.index("tilt")]
    assert actions[0] == -1 and actions[1] == 1 and actions[2] == -1 and actions[3] == 0
    for _ in range(10):
        env.step(env.teacher_actions())
    np.testing.assert_allclose(env.targets[:, env.tilt], 0, atol=1e-12)


@pytest.mark.parametrize("command, steps", [("U'", 80), ("T", 160)])
def test_teacher_actions_reproduce_the_teacher_targets(env, command, steps):
    env.reset(np.arange(4), moves=[command] * 4)
    for _ in range(steps):
        env.step(env.teacher_actions())
    wanted = env.teacher_targets()
    reached = env._servo_targets(env.teacher_actions())
    # within one rate-limited step of the teacher's targets
    assert np.all(np.abs(reached - wanted) <= np.abs(env.targets - wanted) + 1e-9)


def test_goals_move_one_layer_to_its_next_mark(env):
    env.reset([0, 1, 2], moves=["U'", "U", "D"])
    start = env.layer_start
    assert env.goal[0, 0] == pytest.approx(mark(start[0, 0]) + TURN)  # U': +90 deg about z
    assert env.goal[1, 0] == pytest.approx(mark(start[1, 0]) - TURN)  # U: -90 deg
    assert env.goal[0, 1] == start[0, 1]  # the bottom stays where it is
    assert env.goal[2, 1] == pytest.approx(mark(start[2, 1]) + TURN)  # D from the holder's 0
    # D from a holder turned a half turn cannot be made: D' is (its wrist's range is +-3.6)
    data = env.physics.datas[3]
    data.qpos[env.qpos_index[env.holder_yaw]] = 2 * TURN
    env.targets[3, env.holder_yaw] = 2 * TURN
    with pytest.raises(RuntimeFault, match="past its range"):
        env.reset([3], chained=[True], moves=["D"])
    env.reset([3], chained=[True], moves=["D'"])
    assert env.sign[3] == -1
    assert env.goal[3, 1] == pytest.approx(mark(env.layer_start[3, 1]) - TURN)


def test_random_commands_are_feasible_and_filtered():
    environment = TurnEnv(
        StartBank.nominal(), load_teacher(), 8, threads=2, seed=0, commands=("U'", "T")
    )
    try:
        for _ in range(3):
            environment.reset(np.arange(8))
            # U and T commands come from the filter; D has none there, so any feasible D
            assert all(c in ("U'", "T") or COMMANDS[c][0] == "D" for c in environment.command)
    finally:
        environment.close()


def test_a_tipped_cube_is_relabelled_upright(env):
    data = env.physics.datas[0]
    env.cube[0] = apply(SOLVED, "R U")
    s = env.scene
    rotation = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # tipped +90 deg about x
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.ravel())
    data.qpos[s.core_qpos + 3 : s.core_qpos + 7] = quat
    mujoco.mj_forward(env.model, data)
    before = env.cube[0].copy()
    env.reset([0], chained=[True], moves=["U'"])
    np.testing.assert_allclose(data.xmat[s.core].reshape(3, 3)[:, 2], [0, 0, 1], atol=1e-9)
    np.testing.assert_array_equal(env.cube[0], relabel(before, upright(rotation)))


def test_reward_progress_and_the_other_layer(env):
    env.reset(np.arange(4), moves=["U'"] * 4)
    env.goal[:] = [TURN, 0.0]
    env.layer_error[:] = TURN
    top = np.array([0.0, TURN / 2, TURN, TURN])
    bottom = np.array([0, 0, 0, math.radians(10)])
    terms = env._reward_terms(np.zeros((4, env.num_actions)), _measures(4, top=top, bottom=bottom))
    np.testing.assert_allclose(terms["progress"], REWARD["progress"] * np.array([0, 0.5, 1, 1]))
    np.testing.assert_allclose(terms["other_layer"], [0, 0, 0, -REWARD["other_layer"] * 10])


def test_success_needs_the_move_a_still_cube_and_both_hands_back(env):
    env.reset(np.arange(4), moves=["U'"] * 4)
    env.goal[:] = [TURN, 0.0]
    env.targets[:, env.lift] = env.lift_start
    env.targets[:, env.tilt] = 0
    good = _measures(4, top=np.full(4, TURN))
    assert env._succeeded(good).all()
    bad = _measures(
        4,
        top=[TURN - math.radians(6), TURN, TURN, TURN],
        grasp_yaw_deg=[0, 9, 0, 0],
        turner_on_cube=[0, 0, 1, 0],
        holder_on_middle=[1, 1, 1, 0],
    )
    assert env._succeeded(bad).tolist() == [False, False, False, False]
    # a tip: tipped 90 deg and square, the layers kept, the cube held, the hand unrolled
    env.reset(np.arange(4), moves=["T"] * 4)
    env.targets[:, env.lift] = env.lift_start
    env.targets[:, env.tilt] = 0
    layers = env.layer_start
    tipped = _measures(4, tip=np.full(4, TURN), top=layers[:, 0], bottom=layers[:, 1])
    assert env._succeeded(tipped).all()
    tipped["square_deg"][0] = 6
    tipped["tip"][1] = 0
    tipped["holder_on_cube"][2] = 0
    env.targets[3, env.tilt] = 0.5  # still rolled
    assert env._succeeded(tipped).tolist() == [False, False, False, False]


def test_a_tip_from_a_layer_off_square_succeeds_once_its_locks_square_it(env):
    s = env.scene
    for i, angle in enumerate([8, -8, 8, 0]):
        env.physics.datas[i].qpos[s.bottom_qpos] = math.radians(angle)
        mujoco.mj_forward(env.model, env.physics.datas[i])
    env.reset(np.arange(4), chained=[True] * 4, moves=["T"] * 4)
    np.testing.assert_allclose(env.layer_start[:3, 1], np.radians([8, -8, 8]), atol=1e-9)
    np.testing.assert_allclose(env.goal, 0.0, atol=1e-12)  # the marks, not the start angles
    env.targets[:, env.lift] = env.lift_start
    env.targets[:, env.tilt] = 0
    bottom = np.radians([0, 0, 8, 0])  # squared, squared, left off, squared
    tipped = _measures(4, tip=np.full(4, TURN), top=np.zeros(4), bottom=bottom)
    assert env._succeeded(tipped).tolist() == [True, True, False, True]


def test_episodes_end_at_their_move_length(env):
    env.reset(np.arange(4), moves=["U'", "U'", "D", "T"])
    lengths = {k: env.episode_length[k] for k in MOVES}
    assert lengths["U"] < lengths["D"] < lengths["T"]
    hold = np.zeros((4, env.num_actions))
    for k in ("turn_grip", "tip_grip", "holder_blend", "holder_open"):
        hold[:, ACTIONS.index(k)] = -1  # hands as they are
    hold[:, ACTIONS.index("lift")] = 1  # the turner high
    ends = [lengths["U"], lengths["U"], lengths["D"], lengths["T"]]
    for step in range(1, lengths["T"] + 1):
        _, _, done, info = env.step(hold)
        assert done.tolist() == [step == e for e in ends]
        if done.any():
            assert not info["success"][done].any()  # nothing moved
            assert np.isfinite(info["final_states"][done]).all()
            assert np.isnan(info["final_states"][~done]).all()


def test_chained_episodes_continue_with_the_next_move_type():
    environment = TurnEnv(StartBank.nominal(), load_teacher(), 2, threads=2, seed=0)
    try:
        environment.chain = True
        environment.reset([0, 1], moves=["U'", "U'"])
        for _ in range(environment.episode_length["U"]):
            _, _, done, info = environment.step(environment.teacher_actions())
        assert done.all() and info["success"].all()
        for i in range(2):  # continues: the next move type, the logical cube turned
            assert MOVES[environment.move[i]] == "D"
            np.testing.assert_array_equal(environment.cube[i], apply(SOLVED, "U'"))
    finally:
        environment.close()


@pytest.mark.parametrize("recover", [False, True])
def test_a_failed_episode_continues_where_it_ended_only_when_recovering(recover):
    environment = TurnEnv(StartBank.nominal(), load_teacher(), 2, threads=2, seed=0)
    try:
        environment.chain, environment.recover = True, recover
        environment.reset([0, 1], moves=["U'", "U'"])
        hold = np.zeros((2, environment.num_actions))
        for k in ("turn_grip", "tip_grip", "holder_blend", "holder_open"):
            hold[:, ACTIONS.index(k)] = -1  # hands as they are: the turn is never made
        for _ in range(environment.episode_length["U"]):
            _, _, done, info = environment.step(hold)
        assert done.all() and not info["success"].any()
        ended = info["final_states"]
        for i in range(2):
            now = np.empty(ended.shape[1])
            mujoco.mj_getState(environment.model, environment.physics.datas[i], now, FULL)
            # from where it ended (only the clock restarts), or from a fresh bank start
            assert np.allclose(now[1:], ended[i, 1:]) == recover
    finally:
        environment.close()


@pytest.mark.parametrize("recover", [False, True])
def test_a_whole_cube_turn_ends_a_move_early_unless_recovering(recover):
    environment = TurnEnv(StartBank.nominal(), load_teacher(), 1, threads=1, seed=0)
    try:
        environment.chain, environment.recover = True, recover
        environment.reset([0], moves=["D"])
        d, s = environment.physics.datas[0], environment.scene
        a = math.radians(30) / 2  # the whole cube turned 30 deg about the vertical
        w, x, y, z = d.qpos[s.core_qpos + 3 : s.core_qpos + 7]
        c, n = math.cos(a), math.sin(a)
        d.qpos[s.core_qpos + 3 : s.core_qpos + 7] = [
            c * w - n * z,
            c * x - n * y,
            c * y + n * x,
            c * z + n * w,
        ]
        mujoco.mj_forward(environment.model, d)
        _, _, done, info = environment.step(environment.teacher_actions())
        assert done[0] == info["failed"][0] == (not recover)
    finally:
        environment.close()


def test_a_cube_lost_early_starts_afresh_even_when_recovering():
    environment = TurnEnv(StartBank.nominal(), load_teacher(), 1, threads=1, seed=0)
    try:
        environment.chain, environment.recover = True, True
        environment.reset([0], moves=["D"])
        d, s = environment.physics.datas[0], environment.scene
        d.qpos[s.core_qpos] += 0.02  # knocked 20 mm off its place
        mujoco.mj_forward(environment.model, d)
        _, _, done, info = environment.step(environment.teacher_actions())
        assert done[0] and info["failed"][0]
        now = np.empty(info["final_states"].shape[1])
        mujoco.mj_getState(environment.model, d, now, FULL)
        assert not np.allclose(now[1:], info["final_states"][0, 1:])  # a bank start
    finally:
        environment.close()


@pytest.mark.parametrize("command", ["U'", "D", "T"])
def test_teacher_makes_each_move_from_the_nominal_grasp(command):
    environment = TurnEnv(StartBank.nominal(), load_teacher(), 8, threads=4, seed=0)
    try:
        environment.reset(np.arange(8), moves=[command] * 8)
        move = COMMANDS[command][0]
        for _ in range(environment.episode_length[move]):
            _, _, done, info = environment.step(environment.teacher_actions())
        assert done.all() and info["success"].mean() >= 0.85
        assert np.all(info["turn_error_deg"] < 5)
    finally:
        environment.close()


@pytest.mark.parametrize("command", ["D", "D'"])
def test_a_d_leaves_the_cube_home_in_the_holders_grasp(command):
    # the bottom-layer grip once spread its first finger and pushed the cube ~3 mm a D;
    # the drift piled up over a solve, and moves fail far more often off-centre
    environment = TurnEnv(StartBank.nominal(), load_teacher(), 4, threads=4, seed=0)
    try:
        environment.reset(np.arange(4), moves=[command] * 4)
        for _ in range(environment.episode_length["D"]):
            _, _, done, info = environment.step(environment.teacher_actions())
        assert done.all() and info["success"].all()
        assert np.all(info["measures"]["offset_mm"] < 2.0)
    finally:
        environment.close()


def test_a_tip_unwinds_half_a_turn_of_the_holders_wrist_without_losing_the_cube():
    # two D's leave the wrist half a turn round; the tip first unwinds it, the cube in hand
    # (at once, at the end of the rewind, it flung the cube: 85% of such tips failed)
    environment = TurnEnv(StartBank.nominal(), load_teacher(), 2, threads=2, seed=0)
    try:
        environment.chain = True
        environment.reset([0, 1], moves=["D", "D"])
        for k, command in enumerate(("D", "D", "T")):
            if k:  # each from where the last ended
                environment.reset([0, 1], chained=[True, True], moves=[command] * 2)
            if command == "T":
                wrist = [
                    d.qpos[environment.qpos_index[environment.holder_yaw]]
                    for d in environment.physics.datas
                ]
                np.testing.assert_allclose(np.abs(wrist), 2 * TURN, atol=0.2)
            for _ in range(environment.episode_length[COMMANDS[command][0]]):
                _, _, done, info = environment.step(environment.teacher_actions())
            assert done.all() and info["success"].all(), command
    finally:
        environment.close()


def test_after_a_tip_a_ds_thumb_keeps_off_the_middle_layer():
    # the bottom-layer grip's thumb, bent as searched, caught the middle layer after a tip
    # (in half of these) and the middle then held the bottom back: 1 D in 3 after a tip failed
    environment = TurnEnv(StartBank.nominal(), load_teacher(), 8, threads=4, seed=0)
    try:
        m, s = environment.model, environment.scene
        environment.chain = True
        environment.reset(np.arange(8), moves=["T"] * 8)
        for _ in range(environment.episode_length["T"]):
            environment.step(environment.teacher_actions())
        environment.reset(np.arange(8), chained=[True] * 8, moves=["D", "D'"] * 4)
        twist, force, touched = SCHEDULE["D"]["twist"], np.zeros(6), 0.0
        for k in range(environment.episode_length["D"]):
            for d in environment.physics.datas if twist[0] <= k * environment.dt < twist[1] else ():
                for c in range(d.ncon):
                    pair = d.contact[c].geom1, d.contact[c].geom2
                    for cube, other in (pair, pair[::-1]):
                        thumb = m.geom_bodyid[other] in s.holder and s.finger_of.get(m.geom_bodyid[other]) == "th"
                        if thumb and s.geom_group.get(cube) == "middle":
                            mujoco.mj_contactForce(m, d, c, force)
                            touched = max(touched, abs(force[0]))
            _, _, done, info = environment.step(environment.teacher_actions())
        assert done.all() and info["success"].all()
        assert touched < 0.05  # N
    finally:
        environment.close()


def test_a_tip_turns_the_logical_cube_like_the_solver_assumes():
    from bimanual_rubik.planner import apply_commands

    environment = TurnEnv(StartBank.nominal(), load_teacher(), 2, threads=2, seed=0)
    try:
        environment.chain = True
        environment.reset([0, 1], moves=["T", "T"])
        start = apply(SOLVED, "R U F'")
        environment.cube[:] = start
        for _ in range(environment.episode_length["T"]):
            _, _, done, info = environment.step(environment.teacher_actions())
        assert done.all() and info["success"].all()
        for i in range(2):  # the chained reset relabelled the tipped cube upright
            np.testing.assert_array_equal(environment.cube[i], apply_commands(start, ["T"]))
    finally:
        environment.close()


def test_the_cube_does_not_creep_in_the_holders_grasp(env):
    env.reset(np.arange(4), moves=["U'"] * 4)
    hold = np.zeros((4, env.num_actions))
    for k in ("turn_grip", "tip_grip", "holder_blend", "holder_open"):
        hold[:, ACTIONS.index(k)] = -1  # hands as they are, the turner away
    hold[:, ACTIONS.index("lift")] = 1
    start = env._measure()["offset_mm"].copy()
    for _ in range(200):  # 4 s: the soft contacts once let it slide ~1 mm/s
        env.step(hold)
    assert np.all(np.abs(env._measure()["offset_mm"] - start) < 1.0)


def test_the_cubes_turn_in_the_grasp_counts_whole_quarters_as_none(env):
    env.reset(np.arange(4), moves=["U'"] * 4)
    assert np.all(env._measure()["grasp_yaw_deg"] < 1e-6)
    data = env.physics.datas[0]
    data.qpos[env.qpos_index[env.holder_yaw]] += TURN  # the holder a quarter on: square again
    mujoco.mj_forward(env.model, data)
    measured = env._measure()
    assert measured["grasp_yaw_deg"][0] < 1e-6 and measured["core_yaw_deg"][0] < 1e-6


def test_a_tip_follows_the_cube_until_its_fingers_close(env):
    env.reset(np.arange(4), moves=["T"] * 4)
    s, data = env.scene, env.physics.datas[0]
    before = env.home_yaw[0], env.centre[0].copy()
    quat = data.qpos[s.core_qpos + 3 : s.core_qpos + 7].copy()
    turn = np.zeros(4)
    mujoco.mju_axisAngle2Quat(turn, [0, 0, 1], math.radians(2))
    mujoco.mju_mulQuat(data.qpos[s.core_qpos + 3 : s.core_qpos + 7], turn, quat)
    data.qpos[s.core_qpos] += 0.003  # turned 2 deg and shifted 3 mm before the grasp
    mujoco.mj_forward(env.model, data)
    env.step(env.teacher_actions())
    # the holder's grasp turns it partly back during the step: the tip follows where it is
    top_yaw = yaw_of(data.xquat[s.core]) + data.qpos[s.top_qpos]
    assert env.home_yaw[0] == pytest.approx(top_yaw - mark(top_yaw), abs=1e-9)
    assert env.home_yaw[0] - before[0] > math.radians(0.5)
    assert env.centre[0][0] == pytest.approx(data.xpos[s.core][0] - env.home[0], abs=1e-9)
    assert env.centre[0][0] - before[1][0] > 0.0015


def test_a_tip_lets_the_cube_settle_flat_in_the_holders_hand():
    """A tip's regrip clamps the cube while the turner still holds it, sometimes propped on
    an edge; tilted ~1 deg, the next tip mostly failed. The holder opens a little as the
    turner rises, so the cube settles flat on its palm (without: up to 0.6 deg here)."""

    def tilt_deg(d):
        rotation = d.xmat[environment.scene.core].reshape(3, 3)
        return min(math.degrees(math.acos(min(1.0, abs(rotation[2, k])))) for k in range(3))

    environment = TurnEnv(StartBank.nominal(), load_teacher(), 16, threads=8, seed=4)
    try:
        environment.chain = True
        for k, command in enumerate(["U", "T", "T"]):
            environment.reset(np.arange(16), chained=[k > 0] * 16, moves=[command] * 16)
            for _ in range(environment.episode_length[command]):
                _, _, done, info = environment.step(environment.teacher_actions())
            assert done.all() and info["success"].all()
            if command == "T":
                assert max(tilt_deg(d) for d in environment.physics.datas) < 0.2
    finally:
        environment.close()


def test_a_tips_holder_opens_to_let_the_cube_settle_only_near_home():
    """Before the turner grasps and after it lets go, the holder opens partly (the cube
    settles flat on its palm), closed again in between and at the end; never for a cube far
    off home (it would fall off the open hand)."""
    environment = TurnEnv(StartBank.nominal(), load_teacher(), 2, threads=2, seed=0, start_noise=False)
    try:
        environment.reset(np.arange(2), moves=["T"] * 2)
        far = environment.physics.datas[1]
        far.qpos[environment.scene.core_qpos] += 0.010  # 10 mm off home
        mujoco.mj_forward(environment.model, far)
        opened = {}
        for k in range(environment.episode_length["T"]):
            t = round(k * environment.dt, 2)
            opened[t] = environment._teacher()[4].copy()
            environment.step(environment.teacher_actions())
        assert opened[1.3][0] > 0.3 and opened[1.3][1] == 0.0  # shaping: near home only
        assert opened[2.1][0] < 0.05  # closed before the turner grasps
        assert opened[7.7][0] > 0.3  # the turner rising
        assert opened[max(opened)][0] < 0.05  # closed again at the end
    finally:
        environment.close()


def _turned_starts(degrees):
    """A TurnEnv whose environment i starts a reseat with the cube turned `degrees[i]` about
    z in the holder's grasp (the logical cube scrambled)."""
    environment = TurnEnv(StartBank.nominal(), load_teacher(), len(degrees), threads=2, seed=0,
                          start_noise=False, moves=MOVES)
    environment.chain = environment.recover = True
    environment.reset(np.arange(len(degrees)), moves=["R"] * len(degrees))
    s = environment.scene
    for i, deg in enumerate(degrees):
        d = environment.physics.datas[i]
        quat, turn = d.qpos[s.core_qpos + 3 : s.core_qpos + 7].copy(), np.zeros(4)
        mujoco.mju_axisAngle2Quat(turn, [0, 0, 1], math.radians(deg))
        mujoco.mju_mulQuat(d.qpos[s.core_qpos + 3 : s.core_qpos + 7], turn, quat)
        mujoco.mj_forward(environment.model, d)
        environment.cube[i] = apply(SOLVED, "R U")
    return environment


def test_readiness_measures_the_cubes_offset_and_its_yaw_off_the_nominal_grasp():
    environment = _turned_starts([0.0, 6.0, -100.0])
    try:
        (off0, yaw0), (_, yaw6), (_, yaw_far) = (environment.readiness(i) for i in range(3))
        assert off0 < 0.002 and abs(yaw0) < math.radians(1)
        assert math.degrees(yaw6 - yaw0) == pytest.approx(6.0, abs=0.1)
        assert math.degrees(yaw_far - yaw0) == pytest.approx(-10.0, abs=0.1)  # to the nearest quarter
    finally:
        environment.close()


def test_a_reseat_squares_the_cube_with_the_holder_and_keeps_it_home():
    """Commands leave the cube turned in the holder's grasp (tips add ~2 deg each), and from
    12 deg half of them failed: a reseat turns it square through its top layer (the holder
    eased), turns that layer back onto its mark and lets go, the cube where it was."""
    environment = _turned_starts([0.0, 6.0, -6.0])
    try:
        before = environment.cube.copy()
        for _ in range(environment.episode_length["R"]):
            _, _, done, info = environment.step(environment.teacher_actions())
        assert done.all() and info["success"].all()  # held, square, layers on their marks
        s = environment.scene
        for i, limit in enumerate([1.0, 2.5, 4.0]):  # (turned back, it comes square less)
            off, yaw = environment.readiness(i)
            d = environment.physics.datas[i]
            layers = [d.qpos[s.top_qpos], d.qpos[s.bottom_qpos]]
            assert abs(math.degrees(yaw)) < limit, i  # (from 0, 6, -6)
            assert off < 0.0025, i
            assert max(abs(math.degrees(a - mark(a))) for a in layers) < 2.5, i
        np.testing.assert_array_equal(environment.cube, before)  # it turns no face
    finally:
        environment.close()


def test_a_reseat_is_only_made_when_asked_for():
    environment = TurnEnv(StartBank.nominal(), load_teacher(), 8, threads=2, seed=0)
    try:
        assert "R" not in environment.moves
        for _ in range(3):
            environment.reset(np.arange(8))
            assert MOVES.index("R") not in environment.move
        with pytest.raises(RuntimeFault, match="makes only"):
            environment.reset([0], moves=["R"])
    finally:
        environment.close()


def test_a_policy_acting_alone_observes_what_the_teacher_would_see():
    """The observation must not depend on whether the teacher labelled the states (it once
    tracked the tip's cube only when asked for its actions: a policy acting alone saw the
    cube where the tip started)."""

    def run(consult):
        environment = TurnEnv(StartBank.nominal(), load_teacher(), 2, threads=1, seed=5)
        try:
            environment.reset(np.arange(2), moves=["T"] * 2)
            observations = []
            for action in actions:
                if consult:
                    environment.teacher_actions()
                observations.append(environment.step(np.repeat(action[None], 2, 0))[0].copy())
            return np.array(observations)
        finally:
            environment.close()

    rng = np.random.default_rng(0)
    steps = round(SCHEDULE["T"]["close"][1] / 0.02)
    actions = np.clip(rng.normal(0, 0.3, (steps, len(ACTIONS))), -1, 1)
    np.testing.assert_array_equal(run(consult=True), run(consult=False))


@pytest.mark.parametrize("move", ["T", "D", "U"])
def test_the_squaring_offset_is_measured_and_observed_without_the_teacher(move):
    """`square_from` (the offset the turner squares the cube by) is measured by `step` as the
    squaring phase starts and observed: the same whether or not the teacher was asked."""
    from bimanual_rubik.env import SQUARE_PHASE

    def run(actions=None):
        environment = TurnEnv(StartBank.nominal(), load_teacher(), 1, threads=1, seed=5)
        try:
            environment.reset([0], moves=[move])
            observations, taken, measured = [], [], []
            for k in range(steps):
                action = environment.teacher_actions() if actions is None else actions[k]
                taken.append(action)
                observations.append(environment.step(action)[0][0].copy())
                measured.append(environment.square_from[0].copy())
            return np.array(observations), np.array(taken), np.array(measured)
        finally:
            environment.close()

    start = SCHEDULE[move][SQUARE_PHASE[move]][0]
    steps = round(start / 0.02) + 5
    consulted, actions, measured = run()
    alone, _, measured_alone = run(actions)
    np.testing.assert_array_equal(consulted, alone)
    np.testing.assert_array_equal(measured, measured_alone)
    before, after = measured[round(start / 0.02) - 2], measured[-1]
    assert np.isnan(before).all() and not np.isnan(after).any()
    # observed: measured flag, the turner's yaw then (normalised), the offset
    assert consulted[-1, -3] == 1.0 and consulted[0, -3] == 0.0
    assert consulted[-1, -1] == pytest.approx(after[1])


@pytest.mark.parametrize("turn", ["D", "D'"])
def test_a_tip_after_a_bottom_turn_unwinds_the_holder_and_regrips_square(turn):
    from bimanual_rubik.planner import apply_commands

    environment = TurnEnv(StartBank.nominal(), load_teacher(), 1, threads=1, seed=0)
    try:
        environment.chain = True
        environment.reset([0], moves=[turn])
        start = apply(SOLVED, "R U F'")
        environment.cube[0] = start
        for command in (turn, "T"):
            if command == "T":
                environment.reset([0], chained=[True], moves=["T"])
            for _ in range(environment.episode_length[COMMANDS[command][0]]):
                _, _, done, info = environment.step(environment.teacher_actions())
            assert done[0] and info["success"][0]
        np.testing.assert_array_equal(environment.cube[0], apply_commands(start, [turn, "T"]))
        assert abs(environment.targets[0, environment.holder_yaw]) < 0.2  # unwound
        # the bottom turn's regrip left the wrist off square: the tip's regrip squares it
        environment.reset([0], chained=[True], moves=["U"])
        off = environment.start_grasp[0] - environment.home_grasp
        assert abs(math.degrees(off - mark(off))) < 2.0
    finally:
        environment.close()


@pytest.mark.parametrize("move", ["U", "U'"])
def test_a_top_turn_squares_the_middle_by_turning_the_top_back(move):
    """The twist drags the middle with the top (the held bottom layer ends off its goal
    relative to it): over the squaring phase the teacher turns the top back by
    `U_SQUARE_GAIN` times that offset (measured once), the middle following part way. (Its
    effect needs the larger drags of long chains: teacher chains, U fails 73 -> 15.)"""
    from bimanual_rubik.env import U_SQUARE_GAIN

    environment = TurnEnv(StartBank.nominal(), load_teacher(), 1, threads=1, seed=0)
    try:
        environment.reset([0], moves=[move])
        square = SCHEDULE["U"]["square"]
        for _ in range(round(square[0] / environment.dt)):
            environment.step(environment.teacher_actions())
        start, offset = environment.square_from[0]
        d, s = environment.physics.datas[0], environment.scene
        assert offset == pytest.approx(d.qpos[s.bottom_qpos] - environment.goal[0, 1])
        assert start == environment.targets[0, environment.yaw]
        for _ in range(round((square[1] - square[0]) / environment.dt)):
            t = environment.episode_steps[0] * environment.dt
            ramp = float(phase_ramp(t, "U", "square"))
            yaw = environment._teacher()[0][0, environment.yaw]
            assert yaw == pytest.approx(start + U_SQUARE_GAIN * ramp * offset)
            environment.step(environment.teacher_actions())
        assert ramp == 1.0
    finally:
        environment.close()


def test_the_clock_covers_every_scheduled_phase_once():
    from bimanual_rubik.env import PHASES

    assert len(set(PHASES)) == len(PHASES)
    assert {phase for move in MOVES for phase in SCHEDULE[move]} == set(PHASES)


@pytest.mark.parametrize("turn", ["D", "D'"])
@pytest.mark.parametrize("crooked_deg", [5.0, -5.0])
def test_a_bottom_turn_first_regrips_square_with_a_crooked_cube(turn, crooked_deg):
    """Earlier moves leave the cube a few deg off in the holder's grasp, and then the whole
    cube turns with the bottom layer: the holder first lets go, turns its wrist square with
    the cube and closes again."""
    nominal = StartBank.nominal()
    environment = TurnEnv(nominal, load_teacher(), 1, threads=1, seed=0, start_noise=False)
    try:
        m, s = environment.model, environment.scene
        state = nominal.states[0].copy()
        core = 1 + m.jnt_qposadr[m.body_jntadr[s.core]] + 3  # FULL state: time, then qpos
        w, x, y, z = state[core : core + 4]
        c, n = math.cos(math.radians(crooked_deg) / 2), math.sin(math.radians(crooked_deg) / 2)
        state[core : core + 4] = c * w - n * z, c * x - n * y, c * y + n * x, c * z + n * w
        environment.bank = StartBank(state[None], nominal.holder_targets, nominal.layout)
        environment.reset([0], moves=[turn])
        d = environment.physics.datas[0]

        def grasp_deg():
            off = yaw_of(d.xquat[s.core]) - d.qpos[environment.qpos_index[environment.holder_yaw]]
            off -= environment.home_grasp
            return math.degrees(off - mark(off))

        assert grasp_deg() == pytest.approx(crooked_deg, abs=1.0)
        aligned = round(SCHEDULE["D"]["shift"][0] / environment.dt)
        for _ in range(aligned):
            environment.step(environment.teacher_actions())
        assert abs(grasp_deg()) < 3.0  # from 5 (1.5 with the bottom hinge looser)
        assert environment.targets[0, environment.holder_yaw] != pytest.approx(0.0, abs=1e-3)
        for _ in range(environment.episode_length["D"] - aligned):
            _, _, done, info = environment.step(environment.teacher_actions())
        assert done[0] and info["success"][0]
    finally:
        environment.close()


def test_rows_name_every_per_environment_array():
    """`snapshot` saves `TurnEnv.ROWS`: an array added with a row per environment and not
    listed there would be silently left out of exact replays."""
    sizes = []
    for n in (2, 3):
        environment = TurnEnv(StartBank.nominal(), load_teacher(), n, threads=1, seed=0)
        sizes.append({k: len(v) for k, v in vars(environment).items()
                      if isinstance(v, np.ndarray) and v.ndim})
        environment.close()
    per_env = {k for k in sizes[0] if sizes[0][k] == 2 and sizes[1].get(k) == 3}
    assert per_env - {"observation"} == set(TurnEnv.ROWS)


def test_a_restored_snapshot_goes_on_exactly_as_the_saved_environment():
    first = TurnEnv(StartBank.nominal(), load_teacher(), 2, threads=2, seed=3, moves=MOVES)
    second = TurnEnv(StartBank.nominal(), load_teacher(), 2, threads=2, seed=9, moves=MOVES)
    try:
        first.reset([0, 1], moves=["D'", "T"])
        for _ in range(40):
            first.step(first.teacher_actions())
        second.restore([1, 0], [first.snapshot(0), first.snapshot(1)])
        np.testing.assert_array_equal(second.observation[[1, 0]], first.observation)
        for _ in range(60):
            a, _, done_a, _ = first.step(first.teacher_actions())
            b, _, done_b, _ = second.step(second.teacher_actions())
            np.testing.assert_array_equal(b[[1, 0]], a)
            np.testing.assert_array_equal(done_b[[1, 0]], done_a)
    finally:
        first.close()
        second.close()
