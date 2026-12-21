"""Solving scrambles with the hands: every run's planned commands (`planned`) made one
after another in one continuous simulation (`score`), each from where the last ended. A
failed command's episode goes on from where it ended and the rest is re-planned from the
logical cube as it then is (up to `recover` times; a cube lost early ends the run); a
command may first be preceded by a reseat (R) when the cube has turned in the holder's
grasp. Every command can be logged with its exact start, to be replayed or rendered."""

import collections
import math
import random

import mujoco
import numpy as np

from .env import (
    COMMANDS,
    HOLDER_TURN_LIMIT,
    MOVES,
    SUCCESS,
    TURN,
    StartBank,
    TurnEnv,
    load_teacher,
)
from .errors import RuntimeFault
from .logic import SOLVED, apply, is_solved
from .logic import scramble as scramble_moves
from .planner import (
    COST,
    HOLDER_LIMIT,
    RISK_WEIGHT,
    apply_commands,
    plan_commands,
    risk_cost,
    search_commands,
)
from .scene import FULL
from .training import deterministic, load_actor, load_policy


def why(info, i, command, goal, tilt):
    """The success checks run `i` failed at the end of `command`."""
    if info["failed"][i]:
        return ["failed early"]
    m, out = info["measures"], []
    if info["turn_error_deg"][i] >= SUCCESS["turn_deg"]:
        out.append("move short")
    layers = np.array([m["top"][i], m["bottom"][i]])
    if COMMANDS[command][0] != "T":
        moving = 0 if COMMANDS[command][0] == "U" else 1
        if np.degrees(abs(goal[1 - moving] - layers[1 - moving])) >= SUCCESS["turn_deg"]:
            out.append("other layer")
        if m["grasp_yaw_deg"][i] >= SUCCESS["core_yaw_deg"]:
            out.append("cube turned")
        if not m["holder_on_middle"][i]:
            out.append("middle not held")
    else:
        if np.degrees(np.abs(goal - layers).max()) >= SUCCESS["turn_deg"]:
            out.append("layer off")
        if m["square_deg"][i] >= SUCCESS["turn_deg"]:
            out.append("not square")
        if not m["holder_on_cube"][i]:
            out.append("cube not held")
    if m["offset_mm"][i] >= SUCCESS["offset_mm"]:
        out.append("offset")
    if m["turner_on_cube"][i]:
        out.append("hand on cube")
    if abs(tilt) >= 0.05:
        out.append("hand rolled")
    return out or ["lift"]


def score(run, scrambles, solutions, checkpoint, seed, recover=0, log=None, reseat_deg=None):
    """Runs i: scramble `scrambles[i]` solved by the commands `solutions[i]`, re-planned
    after up to `recover` failures; with `reseat_deg`, a command is preceded by a reseat (R,
    the teacher's) when the cube's yaw off the holder's nominal grasp exceeds it (the logical
    cube unchanged; logged as command "R", "not ready" when the env's checks fail; only a
    lost cube ends the run). Returns (solved,
    failures, commands made, recoveries).
    `log` (a list) gets one record per command made or failed, in order: its start
    (`start_record`), run, index, command, success, why, steps, and `end`: why the run
    ended there ("lost", "budget", "solved", "no plan") or None."""
    n = len(scrambles)
    solutions = [list(solution) for solution in solutions]
    env = TurnEnv(StartBank.nominal(), load_teacher(), n, threads=10, seed=seed, moves=MOVES)
    try:
        if checkpoint == "teacher":
            policy = lambda observation: env.teacher_actions()  # noqa: E731
        else:
            policy = (
                load_policy(checkpoint, env)
                if "=" in checkpoint
                else deterministic(load_actor(run, checkpoint, env))
            )
        env.reset(np.arange(n), moves=[solution[0] for solution in solutions])
        for i, scramble in enumerate(scrambles):
            env.cube[i] = apply(SOLVED, scramble)
        env.chain, env.recover = True, recover > 0
        length = np.array([len(solution) for solution in solutions])
        alive, made, solved = np.ones(n, bool), np.zeros(n, int), np.zeros(n, bool)
        left, recovered = np.full(n, recover), np.zeros(n, int)
        after = {}  # run -> why its last failure (the command after it is being made)
        next_ok = collections.defaultdict(collections.Counter)  # why -> next command's outcome
        failed, failures = collections.Counter(), collections.defaultdict(collections.Counter)
        starts = {}  # run -> its command's start (for `log`)
        reseating = np.zeros(n, bool)  # a reseat before the run's next command
        reseats = 0

        def record(i, command, reasons, steps, lost=False):
            if log is None:
                return
            end = None
            if not alive[i]:
                end = "lost" if lost else "budget" if left[i] <= 0 else "solved" if solved[i] else "no plan"
            log.append({**starts.pop(i), "run": int(i), "index": int(made[i]), "command": command,
                        "success": not reasons, "why": reasons, "steps": steps, "end": end})

        def start(i, command):
            """Start run `i`'s `command`. The holder's wrist past a D's range (a plan counts
            it in whole quarters; a D's regrip leaves it a little past): re-planned, not a
            failure of the hands (no recovery spent). Returns whether the run goes on."""
            try:
                env.reset([i], chained=[True], moves=[command])
                return True
            except RuntimeFault:
                move = f"{made[i] + 1}:{command}"
                failed[move] += 1
                failures[move].update(["cannot start"])
                starts[i] = start_record(env, i)
                alive[i] = replan(env, i, solutions, made, length, solved, solutions[i][made[i] - 1])
                record(i, command, ["cannot start"], 0)
                return alive[i]

        while (alive & (made < length)).any():
            if log is not None:
                for i in np.flatnonzero((env.episode_steps == 0) & alive & (made < length)):
                    starts.setdefault(i, start_record(env, i))
            goal, tilt = env.goal.copy(), env.targets[:, env.tilt].copy()
            _, _, done, info = env.step(policy(env.observation))
            for i in np.flatnonzero(done & alive & (made < length)):
                solution = solutions[i]
                command = solution[made[i]]
                if reseating[i]:  # then the command (a cube lost meanwhile ends the run)
                    reseating[i] = False
                    lost = bool(info["failed"][i])
                    alive[i] = not lost
                    steps = int(info["episode_steps"][i])
                    why_not = ["failed early"] if lost else [] if info["success"][i] else ["not ready"]
                    record(i, "R", why_not, steps, lost)
                    alive[i] = alive[i] and start(i, command)
                    continue
                if i in after:
                    next_ok[after.pop(i)][bool(info["success"][i])] += 1
                if not info["success"][i]:
                    move = f"{made[i] + 1}:{command}"
                    failed[move] += 1
                    reasons = why(info, i, command, goal[i], tilt[i])
                    failures[move].update(reasons)
                    lost = info["failed"][i]  # the cube lost early: the env starts afresh
                    alive[i] = not lost and left[i] > 0 and replan(
                        env, i, solutions, made, length, solved, command
                    )
                    if alive[i]:
                        after[i] = f"{COMMANDS[command][0]} {reasons[0]}"
                    record(i, command, reasons, int(info["episode_steps"][i]), lost)
                    left[i] -= 1
                    recovered[i] += alive[i]
                    continue
                record(i, command, [], int(info["episode_steps"][i]))
                made[i] += 1
                if made[i] < len(solution):
                    off, yaw = env.readiness(i)
                    if reseat_deg is not None and abs(math.degrees(yaw)) > reseat_deg:
                        env.reset([i], chained=[True], moves=["R"])
                        reseating[i] = True
                        reseats += 1
                        continue
                    start(i, solution[made[i]])
                else:  # done: judged now (the env goes on making moves until all are done)
                    env.reset([i], chained=[True], moves=["U'"])  # folds the last turn in
                    solved[i] = is_solved(env.cube[i])
        failures = {move: (failed[move], dict(failures[move])) for move in failed}
        if reseat_deg is not None:
            print(f"  reseats (|yaw| > {reseat_deg} deg): {reseats}")
        if next_ok:
            print("  after a recovery, the next command ok/made by the failure:", {
                k: f"{v[True]}/{v[True] + v[False]}" for k, v in sorted(next_ok.items())
            })
        return int(solved.sum()), failures, made, recovered
    finally:
        env.close()


def start_record(env, i):
    """Run `i`'s command start: its state (FULL) and holder targets (to add it to a start
    bank), its exact `TurnEnv.snapshot` (to replay it), the cube's distance from home across
    (mm) and the holder's wrist (quarter turns)."""
    d = env.physics.datas[i]
    state = np.empty(mujoco.mj_stateSize(env.model, FULL))
    mujoco.mj_getState(env.model, d, state, FULL)
    return {
        "state": state,
        "snapshot": env.snapshot(i),
        "holder_goal": env.holder_goal[i].copy(),
        "off_mm": float(1000 * np.linalg.norm(d.xpos[env.scene.core][:2] - env.home[:2])),
        "wrist": float(d.qpos[env.qpos_index[env.holder_yaw]] / TURN),
    }


def replan(env, i, solutions, made, length, solved, previous):
    """After run `i`'s failed command (its episode chained on where it ended): the rest of
    its solution re-planned from the logical cube as it is now (after the command
    `previous`, the last one made), the next command started.
    Returns whether the run goes on (False: no plan, or the plan cannot start; a cube
    already solved is marked in `solved`)."""
    holder, limit = wrist_plan(env, i)
    plan = cheapest_plan(env.cube[i], holder, limit, previous=previous)
    if plan is None and limit < HOLDER_LIMIT:
        # kept within its quarter, the wrist cannot reach a half turn of a face only ever
        # turned from below: a tip first unwinds it, then the rest has the wrist's full range
        tipped = apply_commands(env.cube[i], ["T"], holder)
        rest = cheapest_plan(tipped, 0, HOLDER_LIMIT, previous="T")
        plan = None if rest is None else ["T", *rest]
    if plan is None:
        return False
    if not plan:
        solved[i] = True
        return False
    solutions[i] = solutions[i][: made[i]] + plan
    length[i] = len(solutions[i])
    try:
        env.reset([i], chained=[True], moves=[plan[0]])
    except RuntimeFault:
        return False
    return True


def wrist_plan(env, i):
    """Run `i`'s holder wrist for planning: (its whole quarter turns, the wrist limit). A D
    turning it further out from past HOLDER_TURN_LIMIT cannot start, so then the plan keeps
    it within its quarter."""
    wrist = env.physics.datas[i].qpos[env.qpos_index[env.holder_yaw]]
    holder = int(round(wrist / TURN))
    return holder, HOLDER_LIMIT if abs(wrist) <= HOLDER_TURN_LIMIT else abs(holder)


# first-attempt failure rates by (previous move type, move type), after a success, plus 3x
# the rate of losing the cube (it ends the run; a failure costs one recovery), measured in
# 256 8-move solves with the bundled turn policy and an earlier tip policy, without reseats
# (U->D from earlier solves, rare now)
RISK = {
    ("T", "T"): 0.15,
    ("T", "U"): 0.13,
    ("U", "D"): 0.11,
    ("D", "U"): 0.10,
    ("D", "T"): 0.07,
    ("U", "T"): 0.04,
    ("U", "U"): 0.02,
    ("D", "D"): 0.01,
    ("T", "D"): 0.005,
}


def cheapest_plan(state, holder=0, limit=HOLDER_LIMIT, search_cap=16.0, previous=None):
    """The hands' commands solving `state` (the holder's wrist at `holder` quarter turns,
    kept within +-`limit`, after the command `previous`): Kociemba's solutions translated
    (`plan_commands`, ranked with `RISK`), or the command search's when it finds a cheaper
    one within `search_cap` (short scrambles) that is also better by cost plus risk."""
    score = lambda c: sum(COST[x] for x in c) + RISK_WEIGHT * risk_cost(c, RISK, previous)  # noqa: E731
    try:
        commands = plan_commands(state, holder=holder, limit=limit, risk=RISK, previous=previous)
        cost = sum(COST[c] for c in commands)
    except RuntimeFault:
        commands, cost = None, np.inf
    found = search_commands(
        state, max_cost=min(cost - 1e-9, search_cap), holder=holder, limit=limit
    )
    if found is not None and (commands is None or score(found) < score(commands)):
        return found
    return commands


def planned(length, n, seed):
    """n random `length`-move scrambles (none already solved) and their planned commands."""
    rng = random.Random(seed)
    scrambles, solutions = [], []
    while len(scrambles) < n:
        moves = scramble_moves(length, rng)
        state = apply(SOLVED, moves)
        if is_solved(state):
            continue
        commands = cheapest_plan(state)
        if commands:
            scrambles.append(moves)
            solutions.append(commands)
    return scrambles, solutions
