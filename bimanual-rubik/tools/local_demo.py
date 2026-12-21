"""Run the bundled policies on CPU, with command progress and reproducibility metadata."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import pickle
import subprocess
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

from bimanual_rubik.cli import DEFAULT_POLICY, POLICIES
from bimanual_rubik.logic import SOLVED, apply, is_solved
from bimanual_rubik.runner import planned, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=20)
    parser.add_argument("--seed", type=int, default=62)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.length < 1:
        parser.error("--length must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    print(f"Output directory: {args.out.resolve()}", flush=True)

    class ProgressLog(list):
        def append(self, record):
            super().append(record)
            with (args.out / "commands.jsonl").open("a") as journal:
                journal.write(json.dumps({
                    "command": record["command"], "success": record["success"],
                    "steps": record["steps"], "why": record["why"],
                    "elapsed_seconds": round(time.monotonic() - started, 2),
                }) + "\n")
            print(
                f"[{time.monotonic() - started:7.1f}s] command {len(self):02d}: "
                f"{record['command']:2s} success={record['success']} "
                f"steps={record['steps']} end={record['end']} why={record['why']}",
                flush=True,
            )

    print(f"CPU inference: torch={torch.__version__}; CUDA disabled; one environment", flush=True)
    scrambles, solutions = planned(args.length, 1, args.seed)
    assert not is_solved(apply(SOLVED, scrambles[0]))
    print("Scramble:", scrambles[0], flush=True)
    print("Planned commands:", " ".join(solutions[0]), flush=True)
    records = ProgressLog()
    try:
        solved, failures, made, recovered = score(
            ".", scrambles, solutions, DEFAULT_POLICY, args.seed, 3, records, 5.0
        )
    except BaseException:
        (args.out / "partial.pkl").write_bytes(pickle.dumps({
            "checkpoint": DEFAULT_POLICY, "length": args.length, "seed": args.seed,
            "scrambles": scrambles, "planned": solutions, "log": list(records),
            "incomplete": True,
        }))
        raise
    log = {
        "checkpoint": DEFAULT_POLICY, "length": args.length, "seed": args.seed,
        "scrambles": scrambles, "recover": 3, "reseat_deg": 5.0,
        "solved": solved, "planned": [len(s) for s in solutions], "log": list(records),
    }
    (args.out / "solve.pkl").write_bytes(pickle.dumps(log))
    for record in records:
        assert np.isfinite(record["state"]).all(), "Non-finite simulation state"
    metadata = {
        "upstream": "https://github.com/Leo-Mrl/bimanual-rubik",
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "versions": {name: importlib.metadata.version(name) for name in
                     ("mujoco", "numpy", "torch", "rsl-rl-lib", "tensordict")},
        "weights_sha256": {str(p.relative_to(POLICIES)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(POLICIES.glob("*/model.pt"))},
        "device": "cpu", "environments": 1, "seed": args.seed,
        "scramble": scrambles[0], "initial_plan": solutions[0],
        "scramble_length": args.length, "solved": solved, "attempts": 1,
        "commands_made": int(made[0]), "recoveries": int(recovered[0]),
        "logged_commands_including_reseats": len(records),
        "failed_commands": [{"command": r["command"], "why": r["why"]}
                            for r in records if not r["success"]],
        "simulated_seconds": sum(r["steps"] for r in records) / 50,
        "wall_seconds": round(time.monotonic() - started, 2),
        "finite_recorded_states": True,
        "model_limit": "Simplified layer physics with separately tracked logical sticker state",
    }
    (args.out / "result.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)
    if solved != 1:
        raise SystemExit("The full solve failed; logs preserved. No training was run.")


if __name__ == "__main__":
    main()
