"""Train the two-hand Rubik's cube command policies on CPU by imitating the scripted
teacher (`env.TurnEnv.teacher_actions`):

  1. demonstrations: the teacher drives every environment with Gaussian action noise
     (DART), each visited state labelled with the teacher's clean action;
  2. cloning: the rsl_rl actor is fitted to the labels (`clone_actor`);
  3. DAgger rounds: the policy drives (with noise), the teacher labels the states it
     reaches, the actor is refitted on everything collected.
The deterministic policy is evaluated after every stage on fresh episodes. (rsl_rl's runner
holds the actor; its PPO algorithm is configured but not run.)

usage: python -m bimanual_rubik.training OUT_DIR BANK.npz [options]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .env import MOVES, StartBank, TurnEnv, load_teacher
from .errors import RuntimeFault

TRAIN_CFG = {
    "num_steps_per_env": 24,
    "save_interval": 50,
    "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
    "algorithm": {
        "class_name": "PPO",
        "learning_rate": 3e-4,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "clip_param": 0.2,
        "gamma": 0.99,
        "lam": 0.95,
        "value_loss_coef": 1.0,
        "entropy_coef": 0.0,
        "max_grad_norm": 1.0,
        "schedule": "adaptive",
        "desired_kl": 0.01,
    },
    "actor": {
        "class_name": "MLPModel",
        "hidden_dims": [512, 512, 256],
        "activation": "elu",
        "obs_normalization": True,
        "distribution_cfg": {
            "class_name": "GaussianDistribution",
            "init_std": 0.1,
            "std_range": [0.02, 0.3],
        },
    },
    "critic": {
        "class_name": "MLPModel",
        "hidden_dims": [512, 512, 256],
        "activation": "elu",
        "obs_normalization": True,
    },
    "logger": "tensorboard",
}


def _vec_env_class():
    import torch
    from rsl_rl.env import VecEnv
    from tensordict import TensorDict

    class RubikVecEnv(VecEnv):
        """rsl_rl view of a TurnEnv. Episode ends (success, failure, the time limit) are
        terminal: success is judged at the end, so the limit is part of the task."""

        def __init__(self, env, device="cpu"):
            self.env, self.device = env, device
            self.num_envs, self.num_actions = env.num_envs, env.num_actions
            self.max_episode_length = env.max_steps
            self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=device)
            self.cfg = {}

        def _obs(self, observation):
            tensor = torch.as_tensor(observation, device=self.device)
            return TensorDict({"policy": tensor}, batch_size=[self.num_envs], device=self.device)

        def get_observations(self):
            return self._obs(self.env.observation)

        def step(self, actions):
            observation, reward, done, info = self.env.step(actions.detach().cpu().numpy())
            self.episode_length_buf = torch.as_tensor(self.env.episode_steps, device=self.device)
            finished = max(int(done.sum()), 1)
            log = {
                "/episode/success_rate": float(info["success"].sum()) / finished,
                "/episode/failure_rate": float(info["failed"].sum()) / finished,
            }
            for name, value in info["terms"].items():
                log[f"/reward/{name}"] = float(np.mean(value))
            extras = {"time_outs": torch.zeros_like(torch.as_tensor(done)), "log": log}
            return (
                self._obs(observation),
                torch.as_tensor(reward, dtype=torch.float32, device=self.device),
                torch.as_tensor(done, device=self.device),
                extras,
            )

    return RubikVecEnv


def deterministic(actor):
    """Batch policy: observations (n, size) -> actions (n, 36), the actor's mean."""
    import torch
    from tensordict import TensorDict

    def policy(observation):
        with torch.no_grad():
            obs = torch.as_tensor(observation, dtype=torch.float32)
            return actor(TensorDict({"policy": obs}, batch_size=[len(obs)])).numpy()

    return policy


def clone_actor(
    actor,
    obs,
    actions,
    *,
    epochs,
    batch_size=1024,
    learning_rate=1e-3,
    seed=0,
    fit_normalizer=True,
    decay=False,
):
    """Behaviour cloning: fit the actor's deterministic output to demonstrated actions.

    The observation normaliser is first set from the demonstrations (unless
    `fit_normalizer` is False: a resumed actor keeps the normaliser its weights were
    trained with), then the MLP is trained on mean squared error; with `decay`, its learning
    rate falls to 0 over the epochs (cosine), so the weights kept are a settled fit rather
    than wherever the last noisy step left them. Returns the mean loss of each epoch."""
    import torch
    from tensordict import TensorDict

    generator = torch.Generator().manual_seed(seed)
    obs = torch.as_tensor(obs, dtype=torch.float32)
    actions = torch.as_tensor(actions, dtype=torch.float32)
    actor.train()
    if fit_normalizer:
        actor.update_normalization(TensorDict({"policy": obs}, batch_size=[len(obs)]))
    optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=learning_rate)
    steps = epochs * -(-len(obs) // batch_size)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps) if decay else None
    losses = []
    for _ in range(epochs):
        order = torch.randperm(len(obs), generator=generator)
        total = 0.0
        for begin in range(0, len(obs), batch_size):
            batch = order[begin : begin + batch_size]
            predicted = actor(TensorDict({"policy": obs[batch]}, batch_size=[len(batch)]))
            loss = torch.nn.functional.mse_loss(predicted, actions[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if schedule:
                schedule.step()
            total += loss.item() * len(batch)
        losses.append(total / len(obs))
    return losses


TEACHER = "teacher"  # a move type's policy that is the scripted teacher (`by_move`, `load_policy`)


def by_move(env, policies):
    """Batch policy using a policy per move type (`policies`: {"U": policy, "D": ..., "T":
    ...}, a policy or TEACHER): each environment's actions come from its current move's."""

    def policy(observation):
        actions = np.zeros((len(observation), env.num_actions))
        teacher = None
        for move, chosen in policies.items():
            rows = env.move == MOVES.index(move)
            if not rows.any():
                continue
            if isinstance(chosen, str) and chosen == TEACHER:
                teacher = env.teacher_actions() if teacher is None else teacher
                actions[rows] = teacher[rows]
            else:
                actions[rows] = chosen(observation[rows])
        return actions

    return policy


def load_policy(spec, env):
    """A deterministic batch policy from `spec`: "RUN_DIR/CHECKPOINT", or one per move type
    as "U=RUN_DIR/CHECKPOINT+D=...+T=..." (`by_move`; TEACHER for the scripted teacher's; a
    reseat, R, is the teacher's unless given)."""

    def one(path):
        if path == TEACHER:
            return TEACHER
        run, checkpoint = path.rsplit("/", 1)
        return deterministic(load_actor(run, checkpoint, env))

    if "=" not in spec:
        return one(spec)
    parts = {"R": TEACHER} | dict(part.split("=", 1) for part in spec.split("+"))
    if set(parts) != set(MOVES):
        raise RuntimeFault("invalid_policy", f"A policy per move type is needed: {MOVES}")
    return by_move(env, {move: one(path) for move, path in parts.items()})


def load_actor(run, checkpoint, env):
    """The actor of `run`/`checkpoint` (a `train` output), built for `env`'s sizes."""
    from rsl_rl.runners import OnPolicyRunner

    cfg = json.loads((Path(run) / "training.json").read_text())["train_cfg"]
    cfg["algorithm"] = TRAIN_CFG["algorithm"]  # (only the actor is loaded)
    runner = OnPolicyRunner(_vec_env_class()(env), cfg, log_dir=None)
    runner.load(str(Path(run) / checkpoint))
    actor = runner.alg.actor
    actor.eval()
    return actor


def collect(env, steps, policy=None, noise=0.0, rng=None):
    """Run `steps` control steps in every environment. The executed action is `policy`'s
    (the teacher's when None) plus Gaussian `noise`; every visited state is labelled with
    the teacher's action. Returns observations, labels and the finished episodes' outcomes."""
    rng = rng or np.random.default_rng(0)
    observations, labels, outcomes = [], [], []
    for _ in range(steps):
        label = env.teacher_actions()
        observation = env.observation
        action = label if policy is None else policy(observation)
        if noise:
            action = action + noise * rng.standard_normal(action.shape)
        observations.append(observation)
        labels.append(label.astype(np.float32))
        _, _, done, info = env.step(action)
        outcomes += _finished(info, done)
    return np.concatenate(observations), np.concatenate(labels), _summary(outcomes)


def evaluate(bank, teacher, policy, episodes, num_envs=64, threads=8, seed=12345, **env_kwargs):
    """Success of `policy` (deterministic) on `episodes` fresh episodes (rounded up to
    whole batches of `num_envs`)."""
    env = TurnEnv(bank, teacher, num_envs, threads=threads, seed=seed, **env_kwargs)
    try:
        outcomes = []
        while len(outcomes) < episodes:
            _, _, done, info = env.step(policy(env.observation))
            outcomes += _finished(info, done)
        return _summary(outcomes)
    finally:
        env.close()


def _finished(info, done):
    """(move, success, failed, moving layer's error in deg) of each finished episode."""
    return [
        (
            MOVES[info["move"][i]],
            bool(info["success"][i]),
            bool(info["failed"][i]),
            float(info["turn_error_deg"][i]),
        )
        for i in np.flatnonzero(done)
    ]


def _summary(outcomes):
    if not outcomes:
        return {"episodes": 0}
    moves, success, failed, error = zip(*outcomes, strict=True)
    moves, success = np.array(moves), np.array(success)
    return {
        "episodes": len(outcomes),
        "success_rate": float(success.mean()),
        "failure_rate": float(np.mean(failed)),
        "per_move_success": {m: float(success[moves == m].mean()) for m in sorted(set(moves))},
        "turn_error_deg_median": float(np.median(error)),
    }


def train(
    output,
    bank_path,
    *,
    num_envs=128,
    threads=10,
    seed=0,
    demo_episodes=4,
    demo_noise=0.1,
    clone_epochs=100,
    dagger_rounds=6,
    dagger_noise=0.05,
    dagger_epochs=30,
    eval_episodes=256,
    commands=None,
    chain=False,
    recover=False,
):
    """Imitation into a new `output` directory: checkpoints (rsl_rl), the
    collected labels, progress.jsonl (one line per stage with its evaluation). With
    `chain`, a successful episode's end state starts the next move (the demonstrations'
    and the policy's own), as in a solve; with `recover` too a failed one's, unless the
    cube was lost (`TurnEnv.recover`: a solve's runner re-plans from there)."""
    from rsl_rl.runners import OnPolicyRunner

    output = Path(output)
    if output.exists():
        raise RuntimeFault("output_exists", "Training output directory must be new")
    output.mkdir(parents=True)
    bank, teacher = StartBank.load(bank_path), load_teacher()
    env_kwargs = {}
    if commands:  # only these commands, and only their move types
        from .env import COMMANDS

        env_kwargs = {
            "commands": tuple(commands),
            "moves": tuple(dict.fromkeys(COMMANDS[c][0] for c in commands)),
        }
    env = TurnEnv(bank, teacher, num_envs, threads=threads, seed=seed, **env_kwargs)
    env.chain, env.recover = chain, recover
    cfg = json.loads(json.dumps(TRAIN_CFG)) | {"seed": seed}
    (output / "training.json").write_text(
        json.dumps(
            {
                "bank": str(bank_path),
                "commands": list(commands or []),
                "chain": chain,
                "recover": recover,
                "num_envs": num_envs,
                "seed": seed,
                "train_cfg": cfg,
                "imitation": {
                    "demo_episodes": demo_episodes,
                    "demo_noise": demo_noise,
                    "clone_epochs": clone_epochs,
                    "dagger_rounds": dagger_rounds,
                    "dagger_noise": dagger_noise,
                    "dagger_epochs": dagger_epochs,
                },
            },
            indent=1,
        )
    )
    runner = OnPolicyRunner(_vec_env_class()(env), cfg, log_dir=str(output / "logs"))
    actor, rng = runner.alg.actor, np.random.default_rng(seed)
    progress = output / "progress.jsonl"
    started = time.perf_counter()

    def record(stage, **fields):
        actor.eval()
        result = evaluate(
            bank, teacher, deterministic(actor), eval_episodes, threads=threads, **env_kwargs
        )
        line = {"stage": stage, "minutes": round((time.perf_counter() - started) / 60, 1)}
        line |= fields | {"eval": result}
        with progress.open("a") as f:
            f.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)
        runner.save(str(output / f"{stage}.pt"))
        return result

    try:
        obs, labels, teacher_run = collect(
            env, demo_episodes * env.max_steps, noise=demo_noise, rng=rng
        )
        losses = clone_actor(actor, obs, labels, epochs=clone_epochs, seed=seed, decay=True)
        record("clone", samples=len(obs), loss=losses[-1], teacher=teacher_run)
        for k in range(dagger_rounds):
            actor.eval()
            new_obs, new_labels, run = collect(
                env, env.max_steps, policy=deterministic(actor), noise=dagger_noise, rng=rng
            )
            obs, labels = np.concatenate([obs, new_obs]), np.concatenate([labels, new_labels])
            losses = clone_actor(
                actor,
                obs,
                labels,
                epochs=dagger_epochs,
                seed=seed + k + 1,
                fit_normalizer=False,
                decay=True,
            )
            record(f"dagger{k + 1}", samples=len(obs), loss=losses[-1], rollout=run)
        np.savez_compressed(output / "labels.npz", obs=obs, labels=labels)
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output")
    parser.add_argument("bank")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dagger-rounds", type=int, default=6)
    parser.add_argument("--eval-episodes", type=int, default=256)
    parser.add_argument("--commands", nargs="*", help="the moves trained (default: all)")
    parser.add_argument("--demo-noise", type=float, default=0.1, help="on the teacher's demos")
    parser.add_argument("--dagger-noise", type=float, default=0.05, help="on the policy's rollouts")
    parser.add_argument(
        "--chain", action="store_true", help="successful moves continue from where they ended"
    )
    parser.add_argument(
        "--recover", action="store_true", help="with --chain, failed moves too (cube not lost)"
    )
    args = parser.parse_args(argv)
    train(
        args.output,
        args.bank,
        num_envs=args.num_envs,
        threads=args.threads,
        seed=args.seed,
        dagger_rounds=args.dagger_rounds,
        eval_episodes=args.eval_episodes,
        commands=args.commands,
        demo_noise=args.demo_noise,
        dagger_noise=args.dagger_noise,
        chain=args.chain,
        recover=args.recover,
    )


if __name__ == "__main__":
    main()
