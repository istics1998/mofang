"""The environment of the hands' commands, and their scripted teacher.

Four moves:
  U: the turner turns the top layer 90 deg while the holder keeps the middle and bottom
     layers still (its thumb on the middle layer), then turns it back a little: the twist
     drags the middle off the bottom, and it follows;
  D: the holder turns the bottom layer 90 deg with its wrist while the turner presses on
     the top layer from above (the tighter top tension keeps the middle layer with it);
  T: a tip: the turner grasps the whole cube from above, the holder opens, the turner
     lifts it, rolls it 90 deg about a horizontal axis, sets it back down at home, the
     holder regrips and the turner lets go (the layers locked meanwhile);
  R: a reseat (scripted only): the turner holds the top layer, the holder eases, the
     turner turns the cube square with the holder's grasp, which tips leave a little off.
One episode is one move from a start in a bank (`StartBank`: the holder's grasp, varied,
and starts logged in solves) or from where the last move ended (`chain`). A policy makes
the moves with 13 coordinated controls (`ACTIONS`) at 50 Hz; it is told which move to make.

Every start is first made canonical (`reset`): layer hinges are brought near 0 by whole
quarter turns and the cube frame is relabelled so its z axis points up, the logical cube
(`cube`, `logic`) absorbing both; a cube's layers and outline are symmetric under
those changes, so the physics is unchanged.

The teacher (`teacher_actions`) is the searched scripted moves (assets/
teacher.json) with feedback: the twisting wrist's yaw follows the layer's planned angle
(not the wrist's), the turner's yaw axis is centred over the cube before a turn, and a
tipped cube is slid home on the holder's palm before the regrip. It labels any state, so it
serves DAgger.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .errors import RuntimeFault
from .logic import SOLVED, apply, cube_rotations, layer_turn, relabel
from .physics import INTEGRATION, BatchPhysics
from .scene import (
    ASSETS,
    FINGERS,
    FULL,
    HOLDER_RANGE,
    Scene,
    build,
    check_layout,
    detent_targets,
    yaw_of,
)

CONTROL_STEPS = 10  # physics steps per action: 50 Hz
TURN = math.pi / 2
# turn the top layer, turn the bottom layer, tip the cube, reseat it (R: the cube turned
# square with the holder's grasp by its top layer, the holder eased; no face turned)
MOVES = ("U", "D", "T", "R")
WHOLE_CUBE = ("T", "R")  # the moves that move the whole cube (not one layer)
# Commands in Singmaster notation, as the cube frame sees them (white up, green front): the
# move and the physical sign of its turn about the cube's +z axis (a tip has one direction)
COMMANDS = {
    "U": ("U", -1.0),
    "U'": ("U", 1.0),
    "D": ("D", 1.0),
    "D'": ("D", -1.0),
    "T": ("T", 1.0),
    "R": ("R", 0.0),
}
# rad: where a D turn may start (its direction's sign times the holder's wrist yaw) so it
# ends within the wrist's range, with room for the twist's overshoot
HOLDER_TURN_LIMIT = HOLDER_RANGE["yaw"] - TURN - 0.15
# Largest servo-target change per step (the rate limit): finger joints (rad), wrist lifts /
# offsets (m), yaws and the tilt (rad), the carriage (m). The holder's lift and yaw are
# fine-grained: noise there shakes the cube loose.
FINGER_SCALE, LIFT_SCALE, YAW_SCALE, OFFSET_SCALE = 0.05, 0.004, 0.08, 0.003
HOLDER_LIFT_SCALE, HOLDER_YAW_SCALE, TILT_SCALE, CARRIAGE_SCALE = 0.0005, 0.07, 0.05, 0.002
CARRIAGE_SPAN = 0.02  # m: the carriage's positions the policy commands (+-)
TIP_LIFT, TIP_ROLL = 0.04, math.pi / 2  # the tip lifts the cube this far and rolls it
# A reseat squares the cube with the holder's grasp (`readiness`), which tips leave it a
# little off (~2 deg each): from 12 deg half the next commands failed; reseated when over 5
# deg, 20-move solves went 2 -> 93 of 96. (Sliding it home the same way failed: pressed on
# the palm it did not move, the turner's fingers flexed and flung it as they let go.)
RESEAT_OPEN = 0.5  # of `holder_open`: the holder eased while the turner turns the cube
RESEAT_RAISE = 0.003  # m: the reseat's grip stops this much above a turn's (less pressed)
RESEAT_ALIGN_GAIN = 0.3  # per step, of the top layer's angle off its mark
CENTRE_GAIN = 0.2  # per step, of the cube's offset from home, while sliding it home
# A tip lets the cube settle flat on the holder's palm: the holder opens this far (of
# `holder_open`) while the turner shapes its fingers above the cube, closing again as it
# comes down, and again as the turner rises after the tip, closing as it unrolls. A cube
# propped on an edge by the holder's fingers (tilted 0.5-2 deg; the tip's own regrip
# clamps it while the turner still holds it) failed the next tip 60-100% of the time
# (replays: tilted after a tip 20% -> 7%; tips from logged starts failing 62 -> 36 of
# 256). Only while the cube is near home: a cube left far off fell off the open hand.
T_SETTLE, SETTLE_OFFSET = 0.6, 0.006  # m
REGRIP_TURN = 0.4  # of a D's regrip: from then the holder's wrist turns square with the cube
# Teacher schedules (s from the episode start): move -> phase -> (start, end). The turner
# first swings its open hand to its home yaw (rewind), square with the top layer.
# U, D: it shapes its grip above the cube (close), comes down (descend); U: it twists; D:
# the holder shifts to its bottom-layer grip, twists, regrips; the turner lifts straight
# up, then opens (release).
# T: shape (half closed) -> descend -> close -> the holder opens -> lift -> roll (tilt) ->
# lower -> slide the cube home on the holder's palm (center) -> the holder regrips -> the
# turner opens (release) -> rises -> unrolls (untilt).
SCHEDULE = {
    "U": {
        "rewind": (0.0, 0.6),
        "close": (0.6, 1.1),
        "descend": (1.1, 1.7),
        "twist": (1.7, 3.2),
        "square": (3.2, 3.5),  # the middle, dragged by the twist, back square with the bottom
        "lift": (3.5, 4.0),
        "release": (4.0, 4.4),
    },
    "D": {
        "rewind": (0.0, 0.6),
        "close": (0.6, 1.1),
        "descend": (1.1, 1.7),
        "align": (1.7, 2.2),  # the holder regrips square with the cube (the turner holds it)
        "shift": (2.2, 2.7),
        "twist": (2.7, 4.2),
        "regrip": (4.2, 4.7),
        "square": (4.7, 5.0),  # the top layer back to its mark, the middle held again
        "lift": (5.0, 5.5),
        "release": (5.5, 5.9),
    },
    "T": {  # a long rewind: after a turn the hand may swing ~2.5 rad
        "rewind": (0.0, 1.0),
        "shape": (1.0, 1.5),
        "descend": (1.5, 2.1),
        "close": (2.1, 2.6),
        "open_holder": (2.6, 3.1),
        "lift": (3.1, 3.7),
        "tilt": (3.9, 4.9),
        "lower": (5.2, 5.8),
        "center": (5.8, 6.4),
        "regrip": (6.4, 7.0),
        "release": (7.0, 7.4),
        "rise": (7.4, 7.9),
        "untilt": (7.9, 8.5),
    },
    "R": {  # the top layer held (a U's grip), the holder eased: the cube turned square
        "rewind": (0.0, 0.6),
        "close": (0.6, 1.1),
        "descend": (1.1, 1.7),
        "open_holder": (1.7, 2.1),
        "square": (2.1, 2.5),  # the turner turns it square with the holder
        "regrip": (2.5, 3.0),
        "align": (3.0, 3.5),  # the cube held again: the top layer turned back onto its mark
        "lift": (3.5, 4.0),  # (as a U's: up first, the grip sliding off; opened, it flung it)
        "release": (4.0, 4.4),
    },
}
# The clock's phase order (`_clock`): trained policies read it in this order, so a new phase
# goes at the end (deriving it from SCHEDULE once shifted it when U got its square phase)
PHASES = (
    "rewind", "close", "descend", "twist", "square", "lift", "release", "shift", "regrip",
    "shape", "open_holder", "tilt", "lower", "center", "rise", "untilt", "align",
)  # fmt: skip
EPISODE_S = {"U": 4.9, "D": 6.4, "T": 9.0, "R": 4.7}
# A U's squaring turns the top back by this many times the middle's drag (the bottom layer's
# offset): the middle follows only part of the way (teacher chains, U fails 73 -> 15 of
# ~400; 3x: 34, 6x: 30)
U_SQUARE_GAIN = 4.0
SQUARE_PHASE = {"T": "lift", "R": "square", "D": "square", "U": "square"}  # the phase the turner squares the cube in
RAMP = 0.9  # each phase's ramp ends at this fraction of the phase
# The policy's 13 coordinated controls (each in [-1, 1]): the turner's turning grip and
# tipping grip (open -> each searched grip), lift, yaw (a change), offsets, roll (a change)
# and carriage; the holder's blends (its grasp -> its bottom-layer grip, -> open), lift and
# yaw (changes). Precise imitation of separate servos failed: the cloned policy's small
# errors shook the cube loose.
ACTIONS = (
    "turn_grip",
    "tip_grip",
    "lift",
    "yaw",
    "dx",
    "dy",
    "tilt",
    "x",
    "y",
    "holder_blend",
    "holder_open",
    "holder_lift",
    "holder_yaw",
)


# Where the twist ends relative to the goal (rad): letting go of the top layer drags it back
# 2.5 deg against the turn; the holder's regrip turns the bottom layer ~5 deg (+z) in either
# direction, as its grasp holds that layer off its mark.
def twist_end(move, sign):
    return sign * math.radians(2.5) if move == "U" else math.radians(-4.8)


# Success at the episode's end; failure (terminal) at any step.
# offset: the cube's distance from its home (where the holder's searched grasp keeps it)
# (the cube may sit up to 15 mm off home and turn up to 8 deg in the holder's grasp over a
# move: it creeps ~3 mm per move in the holder's grasp (-y) and after a tip sits less
# exactly than in the searched grasp; moves still work there; the layers' alignment is
# what makes the cube look right, and that is held to 5 deg)
SUCCESS = {"turn_deg": 5.0, "core_yaw_deg": 8.0, "offset_mm": 15.0, "lift_m": -0.03}
FAILURE = {"core_yaw_deg": 15.0, "offset_mm": 15.0}
# Reward weights (per step unless noted)
REWARD = {
    "progress": 5.0,  # per quarter turn (of the layer, or the tip) left to go removed
    "other_layer": 0.02,  # per deg a layer that should stay turned from its start
    "core_yaw": 0.02,  # per deg the core is turned from its start (turns)
    "offset": 0.02,  # per mm the cube is off its home
    "wrong_contact": 0.1,  # turner on the middle/bottom layers, holder on the top layer
    "hand_contact": 0.2,  # the hands touching each other
    "action": 0.005,  # per squared action
    "action_change": 0.02,  # per squared change of action
    "success": 5.0,  # at the end
    "failure": 5.0,  # at a failure
}
# Start noise (uniform +-): turner wrist offsets (m), lift (m), yaw (rad), finger joints (rad)
START_NOISE = {"offset": 0.003, "lift": 0.005, "yaw": math.radians(3), "finger": 0.05}


def phase_ramp(t, move, phase):
    """Progress 0..1 of `move`'s `phase` smoothstep ramp at time `t` (array; 0 if the move
    has no such phase)."""
    t = np.asarray(t, dtype=float)
    if phase not in SCHEDULE[move]:
        return np.zeros_like(t)
    start, end = SCHEDULE[move][phase]
    f = np.clip((t - start) / (RAMP * (end - start)), 0, 1)
    return f * f * (3 - 2 * f)


def mark(angle):
    """The quarter-turn mark nearest to `angle`."""
    return np.round(np.asarray(angle) / TURN) * TURN


def upright(rotation):
    """The cube symmetry T making `rotation` @ T's z axis the most vertical, and of those the
    least yawed (the canonical frame after a tip)."""

    def score(t):
        r = rotation @ t
        return (round(r[2, 2], 6), -abs(math.atan2(r[1, 0], r[0, 0])))

    return max(cube_rotations(), key=score)


@dataclass(frozen=True)
class StartBank:
    states: np.ndarray  # (n, FULLPHYSICS) holder grasps, turner open and raised
    holder_targets: np.ndarray  # (n, 16)
    layout: str  # scene.layout of the scene the states were saved in

    @classmethod
    def load(cls, path):
        data = np.load(path)
        if not len(data["states"]):
            raise RuntimeFault("invalid_bank", f"{path} has no start")
        return cls(data["states"], data["holder_targets"], str(data["layout"]))

    @classmethod
    def nominal(cls):
        """The holder's searched grasp alone (assets/holder.json)."""
        holder = json.loads((ASSETS / "holder.json").read_text())
        return cls(
            np.array([holder["state"]]), np.array([holder["holder_targets"]]), holder["layout"]
        )


def load_teacher(path=None):
    return json.loads(Path(path or ASSETS / "teacher.json").read_text())


class TurnEnv:
    # each environment's state beyond its physics (a row of each array): the controller's
    # memory and the command's bookkeeping, saved by `snapshot` (the observation is derived)
    ROWS = (
        "centre", "command", "cube", "episode_steps", "goal", "holder_goal",
        "holder_yaw_start", "home_yaw", "layer_error", "layer_start", "lift_start", "move",
        "previous_action", "sign", "square_from", "start_grasp", "start_pose", "start_targets",
        "targets", "tip_grip", "tip_wrist", "tip_yaw", "yaw_start",
    )  # fmt: skip

    def __init__(
        self,
        bank,
        teacher,
        num_envs,
        threads=8,
        seed=0,
        start_noise=True,
        moves=("U", "D", "T"),  # (a reseat only when asked for)
        commands=tuple(COMMANDS),
    ):
        self.model = build().compile()
        m, s = self.model, Scene(self.model)
        self.scene, self.bank, self.num_envs = s, bank, num_envs
        check_layout(m, bank.layout, "The start bank")
        if not moves or any(move not in MOVES for move in moves):
            raise RuntimeFault("invalid_move", f"Moves must be among {MOVES}")
        self.moves = tuple(moves)
        if any(c not in COMMANDS for c in commands) or not any(
            COMMANDS[c][0] in self.moves for c in commands
        ):
            raise RuntimeFault("invalid_move", f"Commands must be among {tuple(COMMANDS)}")
        self.commands = tuple(commands)  # the ones chosen at random (any can be asked for)
        self.physics = BatchPhysics(m, num_envs, threads)
        self.rng = np.random.default_rng(seed)
        self.start_noise = start_noise
        self.dt = CONTROL_STEPS * m.opt.timestep
        self.episode_length = {k: round(v / self.dt) for k, v in EPISODE_S.items()}
        self.max_steps = max(self.episode_length[k] for k in self.moves)
        # Servos: holder fingers, turner fingers, turner wrist (z, yaw, dx, dy), holder wrist
        # (z, yaw), the turner's roll, its carriage (x, y)
        self.actuators = np.array(
            s.holder_act
            + s.turner_act
            + s.wrist_act
            + s.holder_wrist_act
            + [s.tilt_act]
            + s.carriage_act
        )
        self.num_servos, self.num_actions = len(self.actuators), len(ACTIONS)
        self.lift, self.yaw, self.dx, self.dy, self.holder_lift, self.holder_yaw = range(32, 38)
        self.tilt, self.x, self.y = 38, 39, 40
        self.holder, self.turner = np.arange(16), np.arange(16, 32)
        self.lower, self.upper = s.ctrlrange[self.actuators].T
        self.middle, self.span = (self.upper + self.lower) / 2, (self.upper - self.lower) / 2
        self.scale = np.full(self.num_servos, FINGER_SCALE)
        wrists = [self.lift, self.yaw, self.dx, self.dy, self.holder_lift, self.holder_yaw]
        wrists += [self.tilt, self.x, self.y]
        self.scale[wrists] = (
            LIFT_SCALE,
            YAW_SCALE,
            OFFSET_SCALE,
            OFFSET_SCALE,
            HOLDER_LIFT_SCALE,
            HOLDER_YAW_SCALE,
            TILT_SCALE,
            CARRIAGE_SCALE,
            CARRIAGE_SCALE,
        )
        joints = m.actuator_trnid[self.actuators, 0]
        self.qpos_index, self.qvel_index = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.wrist_goal = np.array([teacher["wrist"][k] for k in ("z", "dx", "dy")])
        self.turner_goal = np.array(teacher["turner_targets"])
        tip = teacher["tip"]
        self.tip_wrist = np.array([tip["wrist"][k] for k in ("z", "dx", "dy")])
        self.tip_grip, self.tip_yaw = np.array(tip["turner_targets"]), tip["yaw"]
        # (its first finger's spread is the grasp's: the searched one, 0.45 rad wider, pushed
        # the cube ~3 mm off home a D; its thumb's middle joint 0.2 rad straighter: bent as
        # searched it caught the middle layer after a tip, and 1 D in 3 after a tip failed)
        self.dturn_grip = np.array(teacher["holder_dturn_targets"])
        self.open_pose = np.clip(0, self.lower[self.turner], self.upper[self.turner])
        self.holder_open = np.clip(0, self.lower[self.holder], self.upper[self.holder])
        # The turner's lift, offsets and carriage as positions over the spans the moves need
        # (their full ranges would turn a small error into a jump of several mm)
        both = np.stack([self.wrist_goal, self.tip_wrist])
        self.place = {
            self.lift: (both[:, 0].min() - 0.015, 0.015),
            self.dx: (both[:, 1].min() - 0.01, both[:, 1].max() + 0.01),
            self.dy: (both[:, 2].min() - 0.01, both[:, 2].max() + 0.01),
            self.x: (-CARRIAGE_SPAN, CARRIAGE_SPAN),
            self.y: (-CARRIAGE_SPAN, CARRIAGE_SPAN),
        }
        capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
        self.tips = np.array(
            [  # fingertip capsules: holder ff mf rf th, turner ff mf rf th
                next(
                    g
                    for g in range(m.ngeom)
                    if m.geom_bodyid[g] == m.body(f"{hand}_{f}_tip").id
                    and m.geom_type[g] == capsule
                )
                for hand in ("holder", "turner")
                for f in FINGERS
            ]
        )
        self.scratch = mujoco.MjData(m)
        holder = json.loads((ASSETS / "holder.json").read_text())
        self.home = s.core_position(np.array(holder["state"]))
        # The grips were searched at absolute wrist yaws (turn 0, tip `tip_yaw`) on the
        # holder's grasp, whose cube sits slightly turned: their yaws square with the top
        # layer are offsets from that cube's
        state = np.array(holder["state"])
        searched = yaw_of(s.core_quaternion(state)) + s.q(state, s.top_qpos)
        self.grip_yaw = {"turn": -(searched - mark(searched))}
        self.grip_yaw["tip"] = self.tip_yaw - (searched - mark(searched))
        holder_yaw = int(self.model.joint("holder_wrist_yaw").qposadr[0])
        self.home_grasp = (
            yaw_of(s.core_quaternion(state)) - state[1 + holder_yaw]
        )  # its yaw in hand
        n = num_envs
        # the tip's grasp, per environment (a search can try a different one in each)
        self.tip_wrist = np.tile(self.tip_wrist, (n, 1))
        self.tip_grip = np.tile(self.tip_grip, (n, 1))
        self.tip_yaw = np.full(n, self.grip_yaw.pop("tip"))
        self.targets = np.zeros((n, self.num_servos))
        self.start_targets = np.zeros((n, self.num_servos))  # where the teacher returns
        self.previous_action = np.zeros((n, self.num_actions))
        self.holder_goal = np.zeros((n, 16))  # the holder's grasp targets
        self.lift_start, self.yaw_start = np.zeros(n), np.zeros(n)
        self.home_yaw = np.zeros(n)  # the turner's yaw square with the top layer's faces
        self.centre = np.zeros((n, 2))  # carriage offset putting its yaw axis over the cube
        # the (turner yaw, offset) a D squares the top layer by, or a tip the cube in hand by
        self.square_from = np.full((n, 2), np.nan)
        self.holder_yaw_start = np.zeros(n)
        self.start_pose = np.zeros((n, 4))  # core x, y, z, yaw
        self.start_grasp = np.zeros(n)  # the core's yaw relative to the holder's wrist
        self.move = np.zeros(n, dtype=int)  # index into MOVES
        self.command = np.full(n, "U", dtype=object)  # the COMMANDS entry being made
        self.cube = np.repeat(SOLVED[None], n, 0)  # logical cube (`logic`) per environment
        self.sign = np.ones(n)  # direction of the turn (+1: +90 deg about the cube's z)
        self.goal = np.zeros((n, 2))  # top, bottom layer goals (the moving one's next mark)
        self.layer_start = np.zeros((n, 2))  # top, bottom layer angles at the start
        self.layer_error = np.zeros(n)
        self.episode_steps = np.zeros(n, dtype=int)
        self.chain = False  # finished episodes continue from where they ended (demos)
        # with `chain`, failed ones too unless the cube was lost early (a solve's runner
        # re-plans); and a whole-cube turn does not end a move early (it may turn back; the
        # hands finish and let go first)
        self.recover = False
        self.reset(np.arange(n))
        self.observation_size = self.observation.shape[1]

    # -- episode control --------------------------------------------------------------
    def reset(self, indices, chained=None, moves=None):
        """Start new episodes in `indices`: from a random bank start with start noise, or,
        where `chained` (bool per index) is set, from the environment's current state
        exactly (the holder keeps its targets). `moves` (COMMANDS per index) defaults to a
        random command of a random move type, or of the type after the last one for chained
        starts; D or D' only where the holder's wrist can make it.

        Each start is first made canonical: every layer hinge is brought to within 45 deg
        of 0 by whole quarter turns, and the cube frame relabelled so its z axis points up
        (after a tip), which the logical cube (`cube`) absorbs."""
        m, s, d = self.model, self.scene, self.scratch
        indices = np.asarray(indices, dtype=int)
        if not len(indices):
            return
        chained = np.zeros(len(indices), bool) if chained is None else np.asarray(chained)
        picks = self.rng.integers(len(self.bank.states), size=len(indices))
        states = []
        for row, (env, pick, keep) in enumerate(zip(indices, picks, chained, strict=True)):
            mujoco.mj_resetData(m, d)
            if keep:
                current = np.empty(mujoco.mj_stateSize(m, INTEGRATION))
                mujoco.mj_getState(m, self.physics.datas[env], current, INTEGRATION)
                mujoco.mj_setState(m, d, current, INTEGRATION)
                holder = self.holder_goal[env].copy()
            else:
                mujoco.mj_setState(m, d, self.bank.states[pick], FULL)
                holder = self.bank.holder_targets[pick]
            self.cube[env] = self._canonical(d, self.cube[env] if keep else SOLVED)
            if moves is not None:
                command = moves[row]
            elif keep and MOVES[self.move[env]] in self.moves:
                last = self.moves.index(MOVES[self.move[env]])
                command = self._pick((self.moves[(last + 1) % len(self.moves)],), d)
            else:
                command = self._pick(self.moves, d)
            move, sign = self._check(command, d)
            d.eq_active[s.layer_locks] = move == "T"  # the cube is rigid while tipped
            noise = self.start_noise * (not keep) * self.rng.uniform(-1, 1, 20)
            q = d.qpos
            if not keep:
                q[self.qpos_index[self.dx]] = self.wrist_goal[1] + START_NOISE["offset"] * noise[0]
                q[self.qpos_index[self.dy]] = self.wrist_goal[2] + START_NOISE["offset"] * noise[1]
            q[self.qpos_index[self.lift]] += START_NOISE["lift"] * noise[2]
            q[self.qpos_index[self.yaw]] += START_NOISE["yaw"] * noise[3]
            fingers = self.qpos_index[self.turner]
            q[fingers] = np.clip(
                q[fingers] + START_NOISE["finger"] * noise[4:],
                self.lower[self.turner],
                self.upper[self.turner],
            )
            d.time = 0.0
            mujoco.mj_forward(m, d)
            targets = q[self.qpos_index].copy()
            targets[self.holder] = holder
            if keep:  # continue the servo targets where they were (no jump)
                targets[16:] = self.targets[env, 16:]
            d.ctrl[self.actuators] = targets
            self.targets[env] = targets
            self.start_targets[env] = targets
            self.holder_goal[env] = holder
            self.lift_start[env] = targets[self.lift]
            self.yaw_start[env] = targets[self.yaw]
            self.holder_yaw_start[env] = targets[self.holder_yaw]
            self.start_pose[env] = (*d.xpos[s.core], yaw_of(d.xquat[s.core]))
            self.start_grasp[env] = (
                self.start_pose[env, 3] - d.qpos[self.qpos_index[self.holder_yaw]]
            )
            self._track_cube(env)
            self.square_from[env] = np.nan
            self.move[env], self.command[env] = MOVES.index(move), command
            layers = np.array([q[s.top_qpos], q[s.bottom_qpos]])
            self.sign[env] = sign
            self.layer_start[env] = layers
            # the layers stay where they are (a tip's locks square them to their marks, a
            # reseat turns the top one back onto its mark)...
            self.goal[env] = mark(layers) if move in WHOLE_CUBE else layers
            if move in ("U", "D"):  # ...but the one turned
                moving = self.move[env]  # 0: U moves the top layer, 1: D the bottom
                self.goal[env, moving] = mark(layers[moving]) + sign * TURN
            self.layer_error[env] = self._progress_error(env, d)
            state = np.empty(mujoco.mj_stateSize(m, INTEGRATION))
            mujoco.mj_getState(m, d, state, INTEGRATION)
            states.append(state)
        self.physics.set_state(indices, states)
        self.previous_action[indices] = 0
        self.episode_steps[indices] = 0
        self.observation = self._observe()

    def _canonical(self, d, cube):
        """Make `d`'s cube canonical (layer hinges near 0, its z axis up) and return the
        logical cube for it."""
        s, m = self.scene, self.model
        for layer, qpos in (("top", s.top_qpos), ("bottom", s.bottom_qpos)):
            quarters = int(np.round(d.qpos[qpos] / TURN))
            d.qpos[qpos] -= quarters * TURN
            cube = apply(cube, layer_turn(layer, quarters))
        mujoco.mj_kinematics(m, d)
        rotation = d.xmat[s.core].reshape(3, 3)
        t = upright(rotation)
        if not np.array_equal(t, np.eye(3, dtype=int)):
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (rotation @ t).ravel())
            d.qpos[s.core_qpos + 3 : s.core_qpos + 7] = quat
            angular = slice(s.core_qvel + 3, s.core_qvel + 6)  # in the core's own frame
            d.qvel[angular] = t.T @ d.qvel[angular]
            for qpos, qvel in ((s.top_qpos, s.top_qvel), (s.bottom_qpos, s.bottom_qvel)):
                d.qpos[qpos] = d.qvel[qvel] = 0.0  # locked and aligned while tipped
            cube = relabel(cube, t)
        return cube

    def step(self, actions):
        """Apply `actions` (num_envs, num_actions) in [-1, 1] (`ACTIONS`, `_servo_targets`).
        Returns observation, reward, done, info (`success`, `failed`, `turn_error_deg`,
        `terms`, `measures`, `episode_steps`, `move`, `command`, `final_states`: each
        finished episode's last FULLPHYSICS state, NaN elsewhere). Finished environments
        are reset (their returned observation is the new episode's; with `chain`,
        successful ones continue from where they ended, and with `recover` failed ones
        too unless the cube was lost early)."""
        actions = np.clip(np.asarray(actions, dtype=float), -1, 1)
        if actions.shape != (self.num_envs, self.num_actions):
            raise RuntimeFault(
                "invalid_action", f"Actions must be ({self.num_envs}, {self.num_actions})"
            )
        self.targets = self._servo_targets(actions)
        ctrl = np.zeros((self.num_envs, self.model.nu))
        ctrl[:, self.actuators] = self.targets
        layers = np.array(
            [
                [d.qpos[self.scene.top_qpos], d.qpos[self.scene.bottom_qpos]]
                for d in self.physics.datas
            ]
        )
        ctrl[:, self.scene.detent_act] = np.stack(detent_targets(layers[:, 0], layers[:, 1]), 1)
        self.physics.step(ctrl, CONTROL_STEPS)
        self.episode_steps += 1
        # the cube may still turn and shift (the holder unwinding, settling): until the
        # fingers close, a tip's (or reseat's) grasp follows it. Tracked here, not by the
        # teacher, so the policy observes it when acting alone.
        t = self.episode_steps * self.dt
        for i in np.flatnonzero(self._whole_cube()):
            if t[i] < SCHEDULE[MOVES[self.move[i]]]["close"][0]:
                self._track_cube(i)
        # likewise the offset the turner squares by, measured as a tip lifts or a D squares
        for i in np.flatnonzero(np.isnan(self.square_from[:, 0])):
            move = MOVES[self.move[i]]
            if move in SQUARE_PHASE and t[i] >= SCHEDULE[move][SQUARE_PHASE[move]][0]:
                self._measure_square(i)
        measures = self._measure()
        terms = self._reward_terms(actions, measures)
        tipping = self.move == MOVES.index("T")
        turned = ~tipping & (measures["core_yaw_deg"] > FAILURE["core_yaw_deg"]) & (not self.recover)
        failed = turned | (
            measures["offset_mm"] > FAILURE["offset_mm"] + 50 * tipping  # the tip lifts it
        )
        lengths = np.array([self.episode_length[MOVES[k]] for k in self.move])
        ended = self.episode_steps >= lengths
        success = ended & ~failed & self._succeeded(measures)
        terms["success"] = REWARD["success"] * success
        terms["failure"] = -REWARD["failure"] * failed
        reward = sum(terms.values())
        done = failed | ended
        self.previous_action = actions
        final_states = np.full((self.num_envs, mujoco.mj_stateSize(self.model, FULL)), np.nan)
        for i in np.flatnonzero(done):
            mujoco.mj_getState(self.model, self.physics.datas[i], final_states[i], FULL)
        error, _ = self._layer_errors(measures)
        info = {
            "command": self.command.copy(),
            "success": success,
            "failed": failed,
            "turn_error_deg": np.degrees(error),  # the move's distance to its goal
            "terms": terms,
            "measures": measures,
            "episode_steps": self.episode_steps.copy(),
            "move": self.move.copy(),
            "final_states": final_states,
        }
        finished = np.flatnonzero(done)
        kept = success[finished] | (self.recover & ~failed[finished])
        self.reset(finished, chained=self.chain & kept)
        self.observation = self._observe()
        return self.observation, reward, done, info

    # -- measurements -----------------------------------------------------------------
    def _measure(self):
        s, datas = self.scene, self.physics.datas
        keys = (
            "top",
            "bottom",
            "tip",
            "square_deg",
            "core_yaw_deg",
            "grasp_yaw_deg",
            "offset_mm",
            "wrong_contact",
            "hand_contact",
            "turner_on_cube",
            "holder_on_cube",
            "holder_on_middle",
        )
        out = {k: np.zeros(self.num_envs) for k in keys}
        for i, d in enumerate(datas):
            out["top"][i], out["bottom"][i] = d.qpos[s.top_qpos], d.qpos[s.bottom_qpos]
            rotation = d.xmat[s.core].reshape(3, 3)
            out["tip"][i] = math.acos(max(-1.0, min(1.0, rotation[2, 2])))  # the cube's z tilt
            out["square_deg"][i] = min(
                math.degrees(math.acos(min(1.0, abs(rotation[2, k])))) for k in range(3)
            )
            turned = _wrap(yaw_of(d.xquat[s.core]) - self.start_pose[i, 3])
            out["core_yaw_deg"][i] = abs(math.degrees(turned))  # in the world
            # in the holder's grasp, to the nearest quarter (a D's regrip squares the holder
            # with the cube again; the hands find the cube by its measured yaw)
            in_grasp = yaw_of(d.xquat[s.core]) - d.qpos[self.qpos_index[self.holder_yaw]]
            off = in_grasp - self.start_grasp[i]
            out["grasp_yaw_deg"][i] = abs(math.degrees(off - TURN * round(off / TURN)))
            out["offset_mm"][i] = 1000 * np.linalg.norm(d.xpos[s.core] - self.home)
            wrong = hands = turner = holder = middle = 0
            for g1, g2 in d.contact.geom[: d.ncon]:
                a, b = sorted((s.group(g1), s.group(g2)))
                hands |= (a, b) == ("holder", "turner")
                wrong |= (a, b) in (("middle", "turner"), ("bottom", "turner"), ("holder", "top"))
                turner |= b == "turner" and a in ("top", "middle", "bottom")
                holder |= a == "holder" and b in ("top", "middle", "bottom")
                holder |= b == "holder" and a in ("bottom",)
                middle |= (a, b) == ("holder", "middle")
            out["wrong_contact"][i], out["hand_contact"][i] = wrong, hands
            out["turner_on_cube"][i], out["holder_on_cube"][i] = turner, holder
            out["holder_on_middle"][i] = middle
        grasping = self._whole_cube()
        out["wrong_contact"][grasping] = 0  # a tip or reseat grasps the whole cube
        return out

    def _pick(self, moves, data):
        """A random command that the hands can make from `data`'s state: one of `commands`
        of the `moves` types if any is feasible, else any feasible one of those types."""
        feasible = [c for c, (m, _) in COMMANDS.items() if m in moves and self._feasible(c, data)]
        options = [c for c in feasible if c in self.commands] or feasible
        return options[self.rng.integers(len(options))]

    def _feasible(self, command, data):
        move, sign = COMMANDS[command]
        holder_yaw = data.qpos[self.qpos_index[self.holder_yaw]]
        return move != "D" or sign * holder_yaw <= HOLDER_TURN_LIMIT

    def _check(self, command, data):
        if command not in COMMANDS:
            raise RuntimeFault("invalid_move", f"Commands must be among {tuple(COMMANDS)}")
        move, sign = COMMANDS[command]
        if move not in self.moves:
            raise RuntimeFault("invalid_move", f"This environment makes only {self.moves}")
        if not self._feasible(command, data):
            raise RuntimeFault(
                "invalid_move", f"{command} would take the holder's wrist past its range"
            )
        return move, sign

    def _progress_error(self, env, d):
        """The move's distance to its goal (rad) in `d`: the moving layer's, the tip's, or a
        reseat's tilt."""
        s = self.scene
        tilt = math.acos(max(-1.0, min(1.0, d.xmat[s.core].reshape(3, 3)[2, 2])))
        if MOVES[self.move[env]] == "T":
            return abs(TURN - tilt)
        if MOVES[self.move[env]] == "R":
            return tilt
        layer = (s.top_qpos, s.bottom_qpos)[self.move[env]]
        return abs(self.goal[env, self.move[env]] - d.qpos[layer])

    def _layer_errors(self, measures):
        """(the move's error to its goal, the largest turn of a layer that should stay) in
        rad. A tip's error is its roll left to go, a reseat's the cube's tilt; both their
        layers should stay."""
        layers = np.stack([measures["top"], measures["bottom"]], 1)
        errors = np.abs(self.goal - layers)
        rows = np.arange(self.num_envs)
        turning = np.minimum(self.move, 1)
        error = errors[rows, turning]
        other = errors[rows, 1 - turning]
        tipping = self.move == MOVES.index("T")
        error[tipping] = np.abs(TURN - measures["tip"][tipping])
        reseating = self.move == MOVES.index("R")
        error[reseating] = measures["tip"][reseating]
        grasping = tipping | reseating
        other[grasping] = errors[grasping].max(1)
        return error, other

    def _reward_terms(self, actions, measures):
        error, other = self._layer_errors(measures)
        progress = (self.layer_error - error) / TURN
        self.layer_error = error
        turning = ~self._whole_cube()
        return {
            "progress": REWARD["progress"] * progress,
            "other_layer": -REWARD["other_layer"] * np.degrees(other),
            "core_yaw": -REWARD["core_yaw"] * measures["core_yaw_deg"] * turning,
            "offset": -REWARD["offset"] * measures["offset_mm"],
            "wrong_contact": -REWARD["wrong_contact"] * measures["wrong_contact"],
            "hand_contact": -REWARD["hand_contact"] * measures["hand_contact"],
            "action": -REWARD["action"] * (actions**2).sum(1),
            "action_change": -REWARD["action_change"]
            * ((actions - self.previous_action) ** 2).sum(1),
        }

    def _succeeded(self, measures):
        error, other = self._layer_errors(measures)
        lifted = self.targets[:, self.lift] - self.lift_start > SUCCESS["lift_m"]
        grasping = self._whole_cube()
        held = np.where(grasping, measures["holder_on_cube"], measures["holder_on_middle"])
        still = grasping | (measures["grasp_yaw_deg"] < SUCCESS["core_yaw_deg"])
        square = ~grasping | (measures["square_deg"] < SUCCESS["turn_deg"])
        unrolled = np.abs(self.targets[:, self.tilt]) < 0.05
        return (
            (np.degrees(error) < SUCCESS["turn_deg"])
            & (np.degrees(other) < SUCCESS["turn_deg"])
            & still
            & square
            & (measures["offset_mm"] < SUCCESS["offset_mm"])
            & (measures["turner_on_cube"] == 0)
            & (held == 1)
            & lifted
            & unrolled
        )

    def _observe(self):
        """Per environment: servo joint positions (normalised to their ranges), velocities,
        targets; the core's position from home (cm), orientation (two rotation-matrix
        columns), velocities; each layer's angle to its goal (sin, cos, fraction of a turn)
        and speed; the move (one-hot) and its direction; the eight fingertips in the cube's
        frame (dm); a clock (`_clock`); the targets at the episode's start, the turner's home
        yaw and the carriage's centring offset (the teacher returns or goes there: without
        them its labels would depend on what the policy cannot see); for the same reason the
        cube's yaw since the episode's start (a D's holder follows it) and `square_from`
        (whether measured, the turner's yaw then, the offset)."""
        s, datas = self.scene, self.physics.datas
        span, middle = self.span, self.middle
        hinges = ((s.top_qpos, s.top_qvel), (s.bottom_qpos, s.bottom_qvel))
        rows = []
        for i, d in enumerate(datas):
            core = d.xpos[s.core]
            rotation = d.xmat[s.core].reshape(3, 3)
            layers = []
            for k, (qpos, qvel) in enumerate(hinges):
                error = self.goal[i, k] - d.qpos[qpos]
                layers += [math.sin(error), math.cos(error), error / TURN, 0.1 * d.qvel[qvel]]
            tips = (d.geom_xpos[self.tips] - core) @ rotation
            move = MOVES[self.move[i]]
            turned = math.remainder(yaw_of(d.xquat[s.core]) - self.start_pose[i, 3], 2 * math.pi)
            measured = not np.isnan(self.square_from[i, 0])
            square_yaw, square_offset = self.square_from[i] if measured else (middle[self.yaw], 0)
            rows.append(
                np.concatenate(
                    [
                        (d.qpos[self.qpos_index] - middle) / span,
                        0.1 * d.qvel[self.qvel_index],
                        (self.targets[i] - middle) / span,
                        100 * (core - self.home),
                        rotation[:, :2].T.ravel(),
                        d.qvel[s.core_qvel : s.core_qvel + 3],
                        0.1 * d.qvel[s.core_qvel + 3 : s.core_qvel + 6],
                        layers,
                        [move == "U", move == "D", move == "T", self.sign[i]],
                        10 * tips.ravel(),
                        self._clock(move, self.episode_steps[i] * self.dt),
                        (self.start_targets[i] - middle) / span,
                        [self.home_yaw[i]],
                        self.centre[i] / CARRIAGE_SPAN,
                        [turned, measured],
                        [(square_yaw - middle[self.yaw]) / span[self.yaw], square_offset],
                    ]
                )
            )
        return np.array(rows, dtype=np.float32)

    @staticmethod
    def _clock(move, t):
        """Time features: seconds since the episode started (/ 5) and each phase's progress
        0..1 in `move`'s schedule (0 for phases the move does not have), so the policy can
        tell where in the move it is."""
        return [t / 5] + [float(phase_ramp(t, move, phase)) for phase in PHASES]

    # -- controls and teacher ---------------------------------------------------------
    def _track_cube(self, i):
        """Measure environment `i`'s cube: the turner's home yaw (square with the top
        layer's faces) and the carriage's offset putting its yaw axis (a tip's pinch) over
        the cube's centre."""
        d, s = self.physics.datas[i], self.scene
        top_yaw = yaw_of(d.xquat[s.core]) + d.qpos[s.top_qpos]  # the top layer's, in the world
        self.home_yaw[i] = top_yaw - mark(top_yaw)
        self.centre[i] = np.clip(d.xpos[s.core][:2] - self.home[:2], -CARRIAGE_SPAN, CARRIAGE_SPAN)

    def _whole_cube(self):
        """Per environment: whether its move moves the whole cube (`WHOLE_CUBE`)."""
        return np.isin(self.move, [MOVES.index(m) for m in WHOLE_CUBE])

    def readiness(self, i):
        """Environment `i`'s cube as the next command finds it: its distance from home
        across (m) and its yaw off the holder's nominal grasp (rad, to the nearest quarter)."""
        d, s = self.physics.datas[i], self.scene
        off = yaw_of(d.xquat[s.core]) - d.qpos[self.qpos_index[self.holder_yaw]] - self.home_grasp
        return float(np.linalg.norm(d.xpos[s.core][:2] - self.home[:2])), float(off - mark(off))

    def _square_wrist(self, i, near):
        """The holder wrist's yaw square with environment `i`'s cube (the grasp's yaw on a
        quarter mark), of those the nearest to `near`."""
        d = self.physics.datas[i]
        wrist = yaw_of(d.xquat[self.scene.core]) - self.home_grasp
        return wrist + TURN * round((near - wrist) / TURN)

    def _measure_square(self, i):
        """Measure, once, environment `i`'s `square_from`: the turner's yaw now and the
        offset it turns back over the phase (a tip's cube in the holder's grasp off its
        quarter mark, a D's top layer off its goal, a U's bottom layer off its goal)."""
        d, s = self.physics.datas[i], self.scene
        if MOVES[self.move[i]] in WHOLE_CUBE:
            off = yaw_of(d.xquat[s.core]) - d.qpos[self.qpos_index[self.holder_yaw]]
            off -= self.home_grasp
            offset = off - mark(off)
        elif MOVES[self.move[i]] == "D":
            offset = d.qpos[s.top_qpos] - self.goal[i, 0]
        else:
            offset = d.qpos[s.bottom_qpos] - self.goal[i, 1]
        self.square_from[i] = self.targets[i, self.yaw], offset

    def _servo_targets(self, actions):
        """The servo targets `actions` lead to: the grips and blends interpolate the hands'
        finger targets between their poses, the lift, offsets and carriage are positions
        over the spans the moves need (`place`), the yaws, the roll and the holder's lift
        move by up to their `scale`. Every target moves by at most its `scale` per step (the
        rate limit keeps motion smooth)."""
        a = np.clip(np.asarray(actions, dtype=float), -1, 1)
        wanted = self.targets.copy()
        turn_grip, tip_grip = (a[:, 0:1] + 1) / 2, (a[:, 1:2] + 1) / 2
        wanted[:, self.turner] = (
            self.open_pose
            + turn_grip * (self.turner_goal - self.open_pose)
            + tip_grip * (self.tip_grip - self.open_pose)
        )
        blend, opened = (a[:, 9:10] + 1) / 2, (a[:, 10:11] + 1) / 2
        wanted[:, self.holder] = (
            self.holder_goal
            + blend * (self.dturn_grip - self.holder_goal)
            + opened * (self.holder_open - self.holder_goal)
        )
        for k, servo in self._placed():
            low, high = self.place[servo]
            wanted[:, servo] = (low + high) / 2 + a[:, k] * (high - low) / 2
        for k, servo in self._stepped():
            wanted[:, servo] = self.targets[:, servo] + a[:, k] * self.scale[servo]
        step = np.clip(wanted - self.targets, -self.scale, self.scale)
        return np.clip(self.targets + step, self.lower, self.upper)

    def _placed(self):
        return ((2, self.lift), (4, self.dx), (5, self.dy), (7, self.x), (8, self.y))

    def _stepped(self):
        return ((3, self.yaw), (6, self.tilt), (11, self.holder_lift), (12, self.holder_yaw))

    def teacher_targets(self):
        """The teacher's servo targets for every environment's current state."""
        return self._teacher()[0]

    def _teacher(self):
        """The teacher's servo targets and its grips and blends (0..1): (targets, turn grip,
        tip grip, holder blend, holder open)."""
        datas, s = self.physics.datas, self.scene
        t = self.episode_steps * self.dt
        goal = self.targets.copy()  # unscheduled targets hold
        weights = np.zeros((4, self.num_envs))
        for i in range(self.num_envs):
            move, ti, g = MOVES[self.move[i]], t[i], goal[i]
            ramp = {phase: float(phase_ramp(ti, move, phase)) for phase in PHASES}
            tipping = move == "T"
            home_yaw = self.home_yaw[i] + (self.tip_yaw[i] if tipping else self.grip_yaw["turn"])
            if ti < SCHEDULE[move]["rewind"][1]:  # the turner swings to its home yaw
                g[self.yaw] = self.yaw_start[i] + ramp["rewind"] * (home_yaw - self.yaw_start[i])
            elif tipping and ti < SCHEDULE[move]["close"][0]:
                g[self.yaw] = home_yaw
            if tipping and ti < SCHEDULE[move]["close"][0]:
                # the holder's wrist unwinds whole quarter turns, the cube in hand (its fingers
                # would be in the tip's way), over the rewind (at its end at once, half a turn
                # flung the cube: 85% of tips from there failed)
                start = self.holder_yaw_start[i]
                unwound = start - TURN * round(start / TURN)
                g[self.holder_yaw] = start + ramp["rewind"] * (unwound - start)
            wrist = self.tip_wrist[i] if tipping else self.wrist_goal
            if move == "R":
                wrist = wrist + [RESEAT_RAISE, 0.0, 0.0]
            start = self.lift_start[i]
            lowered = start + ramp["descend"] * (wrist[0] - start)
            if tipping:  # down, lift the cube, lower it, rise
                lift = (ramp["lift"] - ramp["lower"]) * TIP_LIFT
                g[self.lift] = lowered + lift + ramp["rise"] * (start - wrist[0])
                g[self.tilt] = (ramp["tilt"] - ramp["untilt"]) * TIP_ROLL
                if ti >= SCHEDULE[move]["lift"][0]:
                    # the turner turns the cube in hand square with the holder's wrist as it
                    # lifts it (by the offset `step` measured once): a turn's regrip leaves it
                    # a few deg off, which adds up over moves until a turn slips in the grasp
                    start_yaw, offset = self.square_from[i]
                    g[self.yaw] = start_yaw - ramp["lift"] * offset
            else:  # down, lift up; the hand unrolled (a drifted roll is brought back)
                g[self.lift] = lowered + ramp["lift"] * (start - lowered)
                g[self.tilt] = 0.0
            g[self.dx], g[self.dy] = wrist[1], wrist[2]
            # the carriage: over the cube's centre for a turn; for a tip it slides the cube
            # home on the holder's palm, then goes back to its centre
            centre = self.centre[i]
            if tipping and ti >= SCHEDULE[move]["center"][0]:
                if ti < SCHEDULE[move]["regrip"][1]:  # slide the cube home (proportional)
                    centre = self.targets[i, [self.x, self.y]] + CENTRE_GAIN * (
                        self.home[:2] - datas[i].xpos[s.core][:2]
                    )
                elif ti < SCHEDULE[move]["rise"][0]:  # hold while letting go
                    centre = self.targets[i, [self.x, self.y]]
                else:  # back to the centre (the rate limit makes it smooth)
                    centre = np.zeros(2)
            g[self.x], g[self.y] = centre
            if tipping:
                weights[1, i] = (0.5 * ramp["shape"] + 0.5 * ramp["close"]) * (1 - ramp["release"])
                off = np.linalg.norm(datas[i].xpos[s.core][:2] - self.home[:2])
                settle = T_SETTLE * (off < SETTLE_OFFSET)  # the cube settles flat on the palm
                weights[3, i] = ramp["open_holder"] * (1 - ramp["regrip"]) + settle * (
                    ramp["shape"] * (1 - ramp["descend"]) + ramp["rise"] * (1 - ramp["untilt"])
                )
            elif move == "R":  # the top layer held, the holder eased: the cube turned square
                weights[0, i] = ramp["close"] * (1 - ramp["release"])
                weights[3, i] = RESEAT_OPEN * ramp["open_holder"] * (1 - ramp["regrip"])
                if ti >= SCHEDULE[move]["square"][0]:  # by the offset `step` measured once
                    start_yaw, offset = self.square_from[i]
                    g[self.yaw] = start_yaw - ramp["square"] * offset
                align = SCHEDULE[move]["align"]
                if align[0] <= ti < align[1]:  # (squaring the cube twisted the top layer)
                    top = datas[i].qpos[s.top_qpos]
                    g[self.yaw] = self.targets[i, self.yaw] - RESEAT_ALIGN_GAIN * (top - mark(top))
            else:
                weights[0, i] = ramp["close"] * (1 - ramp["release"])
                # a D's align and regrip: the holder lets go (of the cube, then of the bottom
                # layer), turns its wrist while open, then closes (closing it turned would
                # turn the whole cube). The align squares it with the cube, which earlier
                # moves leave a few deg off in the grasp (then the whole cube turns with the
                # bottom layer: replayed slips 41 of 42 as they were, 15 with the cube
                # squared); the regrip follows the cube's turn since the start (its twist
                # ended past the mark)
                a, r = ramp["align"], ramp["regrip"]
                weights[2, i] = ramp["shift"] * (1 - min(2 * r, 1))
                if move == "D":
                    weights[3, i] = max(min(2 * a, 2 * (1 - a)), min(2 * r, 2 * (1 - r)))
                    if REGRIP_TURN <= a <= 1 - REGRIP_TURN:  # while open
                        g[self.holder_yaw] = self._square_wrist(i, self.holder_yaw_start[i])
                    if REGRIP_TURN <= r <= 1 - REGRIP_TURN:  # (`twist_end` is tuned to this)
                        turned = yaw_of(datas[i].xquat[s.core]) - self.start_pose[i, 3]
                        g[self.holder_yaw] = self.holder_yaw_start[i] + self.sign[i] * TURN + turned
                if move == "D" and ti >= SCHEDULE[move]["square"][0]:
                    # the middle held again: the right hand turns the top layer (nudged as it
                    # came down) back to its mark, by the offset `step` measured once
                    start, offset = self.square_from[i]
                    g[self.yaw] = start - ramp["square"] * offset
                if move == "U" and ti >= SCHEDULE[move]["square"][0]:
                    # the twist dragged the middle with the top: turning the top back drags
                    # it back square with the bottom (the offset `step` measured once)
                    start, offset = self.square_from[i]
                    g[self.yaw] = start + U_SQUARE_GAIN * ramp["square"] * offset
            g[self.turner] = (
                self.open_pose
                + weights[0, i] * (self.turner_goal - self.open_pose)
                + weights[1, i] * (self.tip_grip[i] - self.open_pose)
            )
            grasp = self.holder_goal[i]
            g[self.holder] = (
                grasp
                + weights[2, i] * (self.dturn_grip - grasp)
                + weights[3, i] * (self.holder_open - grasp)
            )
            twist = SCHEDULE[move].get("twist")
            if twist and twist[0] <= ti < twist[1]:
                g[self.yaw if move == "U" else self.holder_yaw] = self._twist_yaw(
                    i, datas[i], ramp["twist"]
                )
        return np.clip(goal, self.lower, self.upper), *weights

    def _twist_yaw(self, i, d, ramp):
        """The twisting wrist's yaw that puts the moving layer on its planned angle (from
        its mark to the goal, corrected by `twist_end`), given the layer's current offset
        from the wrist; never backwards unless the layer is past that end."""
        s = self.scene
        moving = self.move[i]
        layer = (s.top_qpos, s.bottom_qpos)[moving]
        wrist = (self.yaw, self.holder_yaw)[moving]
        angle, goal, sign = d.qpos[layer], self.goal[i, moving], self.sign[i]
        end = goal + twist_end(MOVES[moving], sign)
        slip = angle - d.qpos[self.qpos_index[wrist]]
        start = goal - sign * TURN
        planned = start + (end - start) * ramp
        wanted = planned - slip
        if sign * (angle - end) > 0:
            return wanted
        return sign * max(sign * wanted, sign * self.targets[i, wrist])

    def teacher_actions(self):
        """The teacher's plan as this environment's actions (`ACTIONS`)."""
        goal, turn_grip, tip_grip, blend, opened = self._teacher()
        actions = np.zeros((self.num_envs, self.num_actions))
        actions[:, 0], actions[:, 1] = 2 * turn_grip - 1, 2 * tip_grip - 1
        actions[:, 9], actions[:, 10] = 2 * blend - 1, 2 * opened - 1
        for k, servo in self._placed():
            low, high = self.place[servo]
            actions[:, k] = (goal[:, servo] - (low + high) / 2) / ((high - low) / 2)
        for k, servo in self._stepped():
            actions[:, k] = (goal[:, servo] - self.targets[:, servo]) / self.scale[servo]
        return np.clip(actions, -1, 1)

    def snapshot(self, i):
        """Environment `i`'s exact state: its physics (INTEGRATION, the servo commands
        included) and its `ROWS`, restorable by `restore`."""
        return {
            "integration": self.physics.get_state([i])[0],
            "rows": {name: np.copy(getattr(self, name)[i]) for name in self.ROWS},
        }

    def restore(self, indices, snapshots):
        """Restore environments `indices` exactly from `snapshot`s: stepped on, each goes on
        as the one saved would have (rows a snapshot lacks keep their values)."""
        self.physics.set_state(indices, [snapshot["integration"] for snapshot in snapshots])
        for i, snapshot in zip(indices, snapshots, strict=True):
            for name, row in snapshot["rows"].items():
                getattr(self, name)[i] = row
        self.observation = self._observe()

    def close(self):
        self.physics.close()


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi
