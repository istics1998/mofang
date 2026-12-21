"""Exact replays of logged commands (`runner.score`'s log): an environment restored to the
starts of chosen records, each goes on exactly as it did when logged (its physics and the
controller's memory restored; the policies are deterministic)."""

from __future__ import annotations

import numpy as np

from .env import MOVES, StartBank, TurnEnv, load_teacher


def replay_env(records, threads=8):
    """A TurnEnv whose environment j starts exactly as `records[j]`'s command did."""
    env = TurnEnv(
        StartBank.nominal(), load_teacher(), len(records), threads=threads, seed=0,
        start_noise=False, moves=MOVES,
    )
    env.chain = env.recover = True  # (a finished command's environment goes on from there)
    env.restore(np.arange(len(records)), [record["snapshot"] for record in records])
    return env


def run_records(log, run):
    """Run `run`'s records in the order made (commands that could not start left out)."""
    return [r for r in log["log"] if r["run"] == run and r["why"] != ["cannot start"]]
