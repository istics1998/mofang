import json

import numpy as np
import pytest

from bimanual_rubik.env import StartBank, TurnEnv, load_teacher
from bimanual_rubik.errors import RuntimeFault

pytest.importorskip("rsl_rl")
from bimanual_rubik.training import collect, deterministic, load_actor, train  # noqa: E402


@pytest.fixture
def bank(tmp_path):
    nominal = StartBank.nominal()
    path = tmp_path / "bank.npz"
    np.savez(path, states=nominal.states, holder_targets=nominal.holder_targets,
             layout=nominal.layout)
    return path


def test_collect_labels_every_visited_state_with_the_teacher():
    env = TurnEnv(StartBank.nominal(), load_teacher(), 2, threads=1, seed=0)
    try:
        obs, labels, outcome = collect(env, 3)
        assert obs.shape == (6, env.observation_size) and labels.shape == (6, env.num_actions)
        assert np.all(np.abs(labels) <= 1)
        assert outcome == {"episodes": 0}  # no episode finished in 3 steps
    finally:
        env.close()


def test_train_writes_stages_checkpoints_and_labels(bank, tmp_path):
    out = tmp_path / "run"
    train(out, bank, num_envs=4, threads=2, demo_episodes=1, clone_epochs=1, dagger_rounds=1,
          dagger_epochs=1, eval_episodes=4)
    stages = [json.loads(line)["stage"] for line in (out / "progress.jsonl").read_text().splitlines()]
    assert stages == ["clone", "dagger1"]
    assert all((out / f"{stage}.pt").exists() for stage in stages)
    labels = np.load(out / "labels.npz")
    episode = TurnEnv(StartBank.nominal(), load_teacher(), 1, threads=1).max_steps
    assert len(labels["obs"]) == len(labels["labels"]) == 2 * 4 * episode  # demos + 1 round
    with pytest.raises(RuntimeFault, match="must be new"):
        train(out, bank, num_envs=4)
    env = TurnEnv(StartBank.nominal(), load_teacher(), 3, threads=1, seed=0)
    try:
        policy = deterministic(load_actor(out, "dagger1.pt", env))
        actions = policy(env.observation)
        assert actions.shape == (3, env.num_actions) and np.all(np.isfinite(actions))
        np.testing.assert_array_equal(actions, policy(env.observation))  # deterministic
    finally:
        env.close()


def test_train_restricted_to_commands_and_chained(bank, tmp_path):
    out = tmp_path / "run"
    train(out, bank, num_envs=2, threads=2, demo_episodes=1, clone_epochs=1, dagger_rounds=0,
          eval_episodes=2, commands=["U'", "T"], chain=True, recover=True)
    manifest = json.loads((out / "training.json").read_text())
    assert manifest["commands"] == ["U'", "T"] and manifest["chain"] is True
    assert manifest["recover"] is True
    clone = json.loads((out / "progress.jsonl").read_text().splitlines()[0])
    assert clone["stage"] == "clone"
    assert set(clone["eval"]["per_move_success"]) <= {"U", "T"}  # no D moves
    assert set(clone["teacher"]["per_move_success"]) <= {"U", "T"}


def test_a_policy_per_move_type_acts_where_its_move_is_made():
    from bimanual_rubik.training import by_move

    env = TurnEnv(StartBank.nominal(), load_teacher(), 3, threads=1, seed=0)
    try:
        env.reset([0, 1, 2], moves=["U'", "D", "T"])
        def constant(value):
            return lambda obs: np.full((len(obs), env.num_actions), value)

        actions = by_move(env, {"U": constant(1), "D": constant(2), "T": constant(3)})(
            env.observation
        )
        np.testing.assert_array_equal(actions[:, 0], [1, 2, 3])
    finally:
        env.close()


def test_the_teacher_can_stand_in_for_a_move_types_policy():
    from bimanual_rubik.training import TEACHER, by_move, load_policy

    env = TurnEnv(StartBank.nominal(), load_teacher(), 3, threads=1, seed=0)
    try:
        env.reset([0, 1, 2], moves=["U'", "D", "T"])
        constant = lambda obs: np.full((len(obs), env.num_actions), 0.5)  # noqa: E731
        actions = by_move(env, {"U": constant, "D": TEACHER, "T": TEACHER})(env.observation)
        np.testing.assert_array_equal(actions[0], 0.5)
        np.testing.assert_array_equal(actions[1:], env.teacher_actions()[1:])
        everywhere = load_policy("U=teacher+D=teacher+T=teacher", env)(env.observation)
        np.testing.assert_array_equal(everywhere, env.teacher_actions())
    finally:
        env.close()


def test_a_reseat_is_the_teachers_unless_a_policy_is_given():
    from bimanual_rubik.env import MOVES
    from bimanual_rubik.training import load_policy

    env = TurnEnv(StartBank.nominal(), load_teacher(), 2, threads=1, seed=0, moves=MOVES)
    try:
        env.reset([0, 1], moves=["R", "U'"])
        constant = "U=teacher+D=teacher+T=teacher"
        actions = load_policy(constant, env)(env.observation)
        np.testing.assert_array_equal(actions, env.teacher_actions())
        with pytest.raises(RuntimeFault, match="A policy per move type"):
            load_policy("U=teacher+D=teacher", env)
    finally:
        env.close()
