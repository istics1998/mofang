"""Two Allegro hands and a Rubik's cube (one hand holds it, the other works on it from
above), and model access shared by the environment, the renderer and the web export.

The holder (left hand) is palm up on a wrist (lift, yaw about the cube's axis); the cube
rests in it. The turner (right hand) hangs palm down from a wrist (lift, yaw about the
cube's axis, two offset slides). All position-servoed: the turner can lower onto the cube
and twist its top layer, the holder can twist the bottom layer.

The cube (`_layered_cube`): the vendored model's 26 cubelets; the top layer (cubelets
named with "pZ") and the bottom layer ("nZ") are bodies on the `cube_top_turn` and
`cube_bottom_turn` hinges, the middle layer's cubelets are geoms of the core, which carries
the free joint. A layer's turn is its hinge angle.

Usage: python -m bimanual_rubik.scene OUT.xml   (a self-contained scene; meshes by
absolute path)
"""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout

from .errors import RuntimeFault
from .logic import FACES, SOLVED, STICKERS

FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS
FINGERS = ("ff", "mf", "rf", "th")

ASSETS = Path(__file__).resolve().parent / "assets"
TIMESTEP = 0.002
TABLE_Z = 0.15  # looks only: nothing reaches it
HOLDER_POS = np.array([0.0, 0.0, 0.3])  # left palm frame origin (palm surface ~11 mm above)
CUBE_SCALE = 1.3  # the vendored cube is 57 mm; Allegro hands are ~1.3x human size
CUBE_HALF = 0.0285 * CUBE_SCALE
CUBE_MASS = 0.1  # kg (the vendored cubelets sum to 68 g)
CUBE_XY = np.array([-0.0180, 0.0144])  # where the holder grasp (holder.json) keeps it
CUBE_POS = np.array([*CUBE_XY, 0.3 + 0.011 + CUBE_HALF + 0.002])  # resting on the palm
WRIST_POS = np.array([*CUBE_XY, 0.54])  # turner carriage: the yaw axis through the cube
TURNER_OFFSET = np.array([-0.03, 0.0, 0.0])  # right palm frame relative to the mount
# +- around the origins (z reaches down far enough for the palm to rest on the cube)
# x, y move the whole wrist (and its yaw axis) horizontally: to put the cube down where it
# belongs after a tip, and to centre a twist on the cube
WRIST_RANGE = {"x": 0.05, "y": 0.05, "z": 0.18, "yaw": 2.6, "tilt": 1.8, "dx": 0.1, "dy": 0.1}
WRIST_KP = {"x": 400.0, "y": 400.0, "z": 400.0, "yaw": 20.0, "tilt": 20.0, "dx": 400.0, "dy": 400.0}
WRIST_DAMPING = {"x": 40.0, "y": 40.0, "z": 40.0, "yaw": 2.0, "tilt": 2.0, "dx": 40.0, "dy": 40.0}
WRIST_ARMATURE = {"x": 0.5, "y": 0.5, "z": 0.5, "yaw": 0.01, "tilt": 0.01, "dx": 0.5, "dy": 0.5}
# The tilt hinge rolls the hand about the wrist's x (the grasp's thumb-to-fingers axis, so
# the gripped faces stay upright and no digit ends under the cube), about an axis through
# TILT_PIVOT (the wrist frame, from the carriage): where the searched lifting grasp holds the
# cube's centre, so a tilt turns the cube in place.
TILT_AXIS = [1, 0, 0]
TILT_PIVOT = [0.0, 0.0112, -0.1503]
# holder wrist: +- around its origin (yaw: past a half turn, so the bottom face can be
# turned twice the same way: D2, and the faces that only ever come down after tips)
HOLDER_RANGE = {"z": 0.03, "yaw": 3.6}
# Stiffer lift than the turner's: it carries the cube (sag 0.25 mm under its weight)
HOLDER_KP = {"z": 4000.0, "yaw": 20.0}
HOLDER_DAMPING = {"z": 200.0, "yaw": 2.0}
# Layer tension: each hinge's friction (N m), like a speedcube's per-face screw. The top
# is tighter, so the middle layer stays with the top while the bottom is turned (the top
# hand cannot reach the middle layer to hold it); turning the top, the holder's thumb
# holds the middle. (The vendored cubelets' joints sum to 0.018 per layer.) The bottom is
# as tight as a D' allows: looser (0.008 friction, 0.012 detent), a U after a tip more
# often turned the middle with the top over the bottom hinge (26 of 128 replayed T -> U
# starts failed, 19 now); from a 0.04 detent the turner's grip on the top slips in a D'.
LAYER_FRICTION = {"top": 0.03, "bottom": 0.012}
CUBE_DAMPING = 0.001  # each layer hinge (N m s)
# MuJoCo's friction loss is a soft constraint, softer the lighter the joint: with the
# defaults a layer (35 g) crept at ~0.02 rad/s under a load below its friction, so the
# middle layer crept along with the turning bottom layer. A firmer impedance and a little
# armature (about the layer's own inertia) hold it.
LAYER_FRICTION_SOLIMP = [0.99, 0.999, 0.001, 0.5, 2]
LAYER_ARMATURE = 2e-5  # kg m2
# N m / rad, N m: stronger than each layer's friction (LAYER_FRICTION), so a layer let go
# within a few degrees of a mark snaps onto it, as a real cube's does
DETENT_KP = {"top": 1.5, "bottom": 1.0}
DETENT_TORQUE = {"top": 0.06, "bottom": 0.03}
STICKER_HALF = 0.0082  # m, of the vendored cubelet's 0.0095 half-size
STICKER_RGBA = {
    "U": [0.92, 0.92, 0.9, 1],  # white
    "D": [0.98, 0.84, 0.05, 1],  # yellow
    "R": [0.78, 0.07, 0.07, 1],  # red
    "L": [1.0, 0.42, 0.0, 1],  # orange
    "B": [0.05, 0.25, 0.75, 1],  # blue
    "F": [0.0, 0.58, 0.22, 1],  # green
}


def _absolute_assets(spec, directory):
    """Point every mesh and texture file at an absolute path, so the child spec's
    meshdir/texturedir survive being attached to another spec."""
    for mesh in spec.meshes:
        if mesh.file:
            mesh.file = str(directory / mesh.file)
    for texture in spec.textures:
        if texture.file:
            texture.file = str(directory / texture.file)
    spec.meshdir = spec.texturedir = ""


def _hand(side):
    spec = mujoco.MjSpec.from_file(str(ASSETS / "allegro" / f"{side}_hand.xml"))
    _absolute_assets(spec, ASSETS / "allegro" / "assets")
    return spec


def _layered_cube():
    """The vendored cube's 26 cubelets (meshes) as a three-part mechanism along the cube's
    z axis: the top layer (cubelets named with "pZ") and the bottom layer ("nZ") are rigid
    bodies on hinges about that axis, the middle layer is rigid with the core, which
    carries the free joint. (The vendored model's ball-jointed cubelets, held in place only
    by their contacts, jam and drive the rest of the cube when a hand grips a layer.)
    The cubelets are plain plastic; 54 sticker plates (visual: no mass, no collision),
    one per `logic.STICKERS` place, show any cube state (`paint`)."""
    cube = mujoco.MjSpec.from_file(str(ASSETS / "cube" / "cube_3x3x3.xml"))
    _absolute_assets(cube, ASSETS / "cube" / "assets")
    cube.option.timestep, cube.memory = TIMESTEP, -1  # the scene's settings (no attach conflict)
    for actuator in list(cube.actuators):
        cube.delete(actuator)
    for mesh in cube.meshes:
        mesh.scale = np.asarray(mesh.scale) * CUBE_SCALE
    core = cube.body("core")
    pieces = []
    for body in list(core.bodies):
        geom = body.geoms[0]
        pieces.append((body.name, geom.material, np.asarray(geom.pos) * CUBE_SCALE))
        cube.delete(body)
    for geom in core.geoms:  # the core's own sphere (no collision)
        geom.size = np.asarray(geom.size) * CUBE_SCALE
    core.add_freejoint(name="free")
    layers = {}
    for layer in ("top", "bottom"):
        layers[layer] = core.add_body(name=layer)
        layers[layer].add_joint(
            name=f"{layer}_turn",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0, 0, 1],
            frictionloss=LAYER_FRICTION[layer],
            damping=CUBE_DAMPING,
        )
        layers[layer].joints[0].solimp_friction = LAYER_FRICTION_SOLIMP
        layers[layer].joints[0].armature = LAYER_ARMATURE
    for material in list(cube.materials):  # the vendored stickers are textures
        cube.delete(material)
    for texture in list(cube.textures):
        cube.delete(texture)
    cube.add_material(name="plastic", rgba=[0.05, 0.05, 0.06, 1], specular=0.4, shininess=0.6)
    for name, _, pos in pieces:
        parent = layers["top"] if "pZ" in name else layers["bottom"] if "nZ" in name else core
        parent.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="cubelet",
            material="plastic",
            pos=pos,
            euler=[0, 0, 90],
            mass=CUBE_MASS / len(pieces),
        )
    pitch, half = 0.019 * CUBE_SCALE, 0.0095 * CUBE_SCALE
    for index, (p, n) in enumerate(STICKERS):
        parent = layers["top"] if p[2] == 1 else layers["bottom"] if p[2] == -1 else core
        parent.add_geom(
            default=cube.default,  # not the cubelets' class (a mesh to fit, a fixed turn)
            name=f"sticker_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[STICKER_HALF * CUBE_SCALE, STICKER_HALF * CUBE_SCALE, 0.0003],
            pos=np.array(p) * pitch + np.array(n) * (half + 0.0002),
            quat=_facing(n),
            rgba=STICKER_RGBA[FACES[SOLVED[index]]],
            contype=0,
            conaffinity=0,
            mass=0,
            group=1,
        )
    return cube


def _facing(normal):
    """Quaternion turning +z onto `normal` (a signed axis)."""
    q = np.zeros(4)
    mujoco.mju_quatZ2Vec(q, np.asarray(normal, dtype=float))
    return q


def paint(model, state):
    """Colour the sticker plates of `model` (rubik's scene) with logical `state`."""
    for index, colour in enumerate(state):
        model.geom(f"cube_sticker_{index}").rgba = STICKER_RGBA[FACES[colour]]


def _dress(spec):
    """Looks only (no effect on the dynamics): backdrop, table, lights, hand materials."""
    spec.visual.quality.shadowsize = 4096
    spec.visual.headlight.ambient = [0.15, 0.15, 0.17]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.27]
    spec.visual.headlight.specular = [0.05, 0.05, 0.05]
    spec.add_texture(
        name="backdrop",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.42, 0.45, 0.5],
        rgb2=[0.05, 0.05, 0.07],
        width=512,
        height=3072,
    )
    spec.add_texture(
        name="table",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=[0.16, 0.17, 0.19],
        width=64,
        height=64,
    )
    spec.add_material(name="table", textures=["", "table"], reflectance=0.15, specular=0.2)
    spec.add_material(name="forearm", rgba=[0.13, 0.13, 0.15, 1], specular=0.3, shininess=0.4)
    world = spec.worldbody
    world.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[1, 1, 0.05],
        pos=[0, 0, TABLE_Z],
        material="table",
    )
    key = world.add_light(
        name="key",
        pos=[0.4, -0.5, 0.9],
        dir=[-0.45, 0.55, -0.7],
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
        castshadow=True,
        cutoff=35,
    )
    key.diffuse, key.specular = [0.75, 0.73, 0.7], [0.3, 0.3, 0.3]
    fill = world.add_light(
        name="fill",
        pos=[-0.5, 0.4, 0.8],
        dir=[0.5, -0.4, -0.6],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=False,
    )
    fill.diffuse, fill.specular = [0.3, 0.32, 0.36], [0, 0, 0]
    rim = world.add_light(
        name="rim",
        pos=[-0.3, -0.6, 0.6],
        dir=[0.3, 0.6, -0.3],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=False,
    )
    rim.diffuse, rim.specular = [0.25, 0.25, 0.28], [0.2, 0.2, 0.2]


def build():
    spec = mujoco.MjSpec()
    spec.option.timestep = TIMESTEP
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    # without it the soft contacts creep: the holder's grasp let the cube slide ~1 mm/s
    # (firmer contact impedance stops it too, but the grasps were found with these)
    spec.option.noslip_iterations = 3
    spec.compiler.autolimits = True
    spec.compiler.degree = False  # joint ranges below are in radians
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    spec.stat.center, spec.stat.extent = CUBE_POS, 0.35

    world = spec.worldbody
    _dress(spec)

    # Holder wrist: a lift slide and a yaw hinge about the cube's axis.
    base = world.add_body(name="holder_base", pos=[*CUBE_XY, HOLDER_POS[2]])
    base.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005], contype=0, conaffinity=0, mass=0.5, group=4
    )
    # The holder's forearm, from its wrist downward (visual: no collision, no mass).
    elbow = HOLDER_POS - base.pos + [-0.095, 0, -0.01]
    base.add_geom(
        name="holder_forearm",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.03, 0, 0],
        fromto=[*elbow, *(elbow + [-0.16, 0, -0.12])],
        material="forearm",
        contype=0,
        conaffinity=0,
        mass=0,
        group=1,
    )
    holder_joints = {
        axis: base.add_joint(
            name=f"holder_wrist_{axis}",
            type=kind,
            axis=[0, 0, 1],
            range=[-HOLDER_RANGE[axis], HOLDER_RANGE[axis]],
            damping=HOLDER_DAMPING[axis],
            armature=WRIST_ARMATURE[axis],
        )
        for axis, kind in (("z", mujoco.mjtJoint.mjJNT_SLIDE), ("yaw", mujoco.mjtJoint.mjJNT_HINGE))
    }
    holder_frame = base.add_frame(pos=HOLDER_POS - base.pos)
    spec.attach(_hand("left"), prefix="holder_", frame=holder_frame)

    # Turner wrist: a lift slide and a yaw hinge whose axis passes through the cube's
    # centre, then two slides (in the twisting frame) that shift the hand off that axis.
    carriage = world.add_body(name="turner_carriage", pos=WRIST_POS)
    carriage.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005], contype=0, conaffinity=0, mass=0.5, group=4
    )
    wrist = carriage.add_body(name="turner_wrist")
    wrist.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.02, 0.04],
        pos=[0, 0, 0.08],
        rgba=[0.15, 0.15, 0.17, 1],
        contype=0,
        conaffinity=0,
        mass=0.2,
    )
    tilter = wrist.add_body(name="turner_tilter")
    tilter.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005], contype=0, conaffinity=0, mass=0.1, group=4
    )
    mount = tilter.add_body(name="turner_mount")
    mount.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005], contype=0, conaffinity=0, mass=0.1, group=4
    )
    slide, hinge = mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE
    joints = {}
    for axis, body, kind, vector, anchor in (
        ("x", carriage, slide, [1, 0, 0], [0, 0, 0]),
        ("y", carriage, slide, [0, 1, 0], [0, 0, 0]),
        ("z", carriage, slide, [0, 0, 1], [0, 0, 0]),
        ("yaw", wrist, hinge, [0, 0, 1], [0, 0, 0]),
        ("tilt", tilter, hinge, TILT_AXIS, TILT_PIVOT),
        ("dx", mount, slide, [1, 0, 0], [0, 0, 0]),
        ("dy", mount, slide, [0, 1, 0], [0, 0, 0]),
    ):
        joints[axis] = body.add_joint(
            name=f"wrist_{axis}",
            type=kind,
            axis=vector,
            pos=anchor,
            range=[-WRIST_RANGE[axis], WRIST_RANGE[axis]],
            damping=WRIST_DAMPING[axis],
            armature=WRIST_ARMATURE[axis],
        )
    # Palm down: rotate the hand 180 deg about x (fingers still point +x).
    turner_frame = mount.add_frame(pos=TURNER_OFFSET, quat=[0, 1, 0, 0])
    spec.attach(_hand("right"), prefix="turner_", frame=turner_frame)
    for name, kp, joint in [(f"wrist_{a}", WRIST_KP[a], j) for a, j in joints.items()] + [
        (f"holder_wrist_{a}", HOLDER_KP[a], j) for a, j in holder_joints.items()
    ]:
        actuator = spec.add_actuator(
            name=name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT
        )
        actuator.set_to_position(kp=kp, kv=0.0)
        actuator.ctrlrange = joint.range

    cube_frame = world.add_frame(pos=CUBE_POS)
    spec.attach(_layered_cube(), prefix="cube_", frame=cube_frame)
    # Locks: an equality constraint per layer hinge (inactive by default; set per simulation
    # in MjData.eq_active) holding it at 0, so the cube is rigid while it is tipped.
    for layer in ("top", "bottom"):
        lock = spec.add_equality(name=f"cube_{layer}_lock", type=mujoco.mjtEq.mjEQ_JOINT)
        lock.name1, lock.active = f"cube_{layer}_turn", False
    # Detents: each layer is pulled toward a quarter-turn mark by a torque-limited spring,
    # as a real cube's layers snap into line. The mark is the actuator's target,
    # set every control step to the one nearest the layer's angle (`detent_targets`).
    for layer in ("top", "bottom"):
        detent = spec.add_actuator(
            name=f"cube_{layer}_detent",
            target=f"cube_{layer}_turn",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        detent.set_to_position(kp=DETENT_KP[layer], kv=0.0)
        detent.forcerange = [-DETENT_TORQUE[layer], DETENT_TORQUE[layer]]
        detent.forcelimited = True
        detent.ctrlrange, detent.ctrllimited = [-100, 100], True
    for body in spec.bodies:  # hands and wrist carry their own weight, as their controllers would
        if body.name.startswith(("holder_", "turner_")):
            body.gravcomp = 1
    return spec


def smoothstep(n, fraction=1.0):
    """(n,) ramp 0 -> 1 reaching 1 at `fraction` of the way (smoothstep)."""
    f = np.minimum(1, (np.arange(n) + 1) / (fraction * n))
    return f * f * (3 - 2 * f)


def yaw_of(quaternion):
    w, x, y, z = quaternion
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def tilt_deg(quaternion):
    w, x, y, z = quaternion
    return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))


def layout(model):
    """Fingerprint of the state layout (joint order and types); every saved state carries
    it, since a scene written to XML and reloaded orders its joints differently."""
    text = ";".join(f"{model.joint(j).name}:{model.jnt_type[j]}" for j in range(model.njnt))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def check_layout(model, saved, source):
    if saved != layout(model):
        raise RuntimeFault("invalid_state", f"{source} was saved with another state layout")


class Scene:
    def __init__(self, model):
        m = self.model = model
        self.dt = m.opt.timestep
        names = [m.body(b).name for b in range(m.nbody)]
        self.holder = {b for b, n in enumerate(names) if n.startswith("holder_")}
        self.turner = {b for b, n in enumerate(names) if n.startswith("turner_")}
        self.core = m.body("cube_core").id
        self.cube = {self.core, m.body("cube_top").id, m.body("cube_bottom").id}
        cubelets = [  # the cubelet meshes (not the stickers or the core's sphere)
            g
            for g in range(m.ngeom)
            if m.geom_bodyid[g] in self.cube and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        ]
        self.geom_group = {}  # cube geom -> "top" / "middle" / "bottom"
        for g in cubelets:
            name = m.geom(g).name
            self.geom_group[g] = "top" if "pZ" in name else "bottom" if "nZ" in name else "middle"
        free = m.joint("cube_free")
        self.core_qpos, self.core_qvel = int(free.qposadr[0]), int(free.dofadr[0])
        top, bottom = m.joint("cube_top_turn"), m.joint("cube_bottom_turn")
        self.top_qpos, self.top_qvel = int(top.qposadr[0]), int(top.dofadr[0])
        self.bottom_qpos, self.bottom_qvel = int(bottom.qposadr[0]), int(bottom.dofadr[0])
        self.actuator = {m.actuator(i).name: i for i in range(m.nu)}
        self.holder_act = [
            i
            for n, i in self.actuator.items()
            if n.startswith("holder_") and not n.startswith("holder_wrist_")
        ]
        self.holder_wrist_act = [self.actuator[f"holder_wrist_{a}"] for a in ("z", "yaw")]
        self.detent_act = [self.actuator[f"cube_{layer}_detent"] for layer in ("top", "bottom")]
        self.layer_locks = [m.equality(f"cube_{layer}_lock").id for layer in ("top", "bottom")]
        self.turner_act = [i for n, i in self.actuator.items() if n.startswith("turner_")]
        self.wrist_act = [self.actuator[f"wrist_{a}"] for a in ("z", "yaw", "dx", "dy")]
        self.tilt_act = self.actuator["wrist_tilt"]
        self.carriage_act = [self.actuator[f"wrist_{a}"] for a in ("x", "y")]
        self.ctrlrange = m.actuator_ctrlrange.copy()
        self.geom_body = m.geom_bodyid
        self.scratch = mujoco.MjData(m)
        self.finger_of = {
            b: f
            for hand in ("holder", "turner")
            for b in getattr(self, hand)
            for f in FINGERS
            if names[b].startswith(f"{hand}_{f}_")
        }

    # State layout (mjSTATE_FULLPHYSICS): [time, qpos, qvel, act, warmstart, ...]
    def q(self, states, index):
        return states[..., 1 + index]

    def core_position(self, states):
        return states[..., 1 + self.core_qpos : 4 + self.core_qpos]

    def core_quaternion(self, states):
        return states[..., 4 + self.core_qpos : 8 + self.core_qpos]

    def initial_state(self, data):
        state = np.empty(mujoco.mj_stateSize(self.model, FULL))
        mujoco.mj_getState(self.model, data, state, FULL)
        return state

    def _forward(self, state):
        m, d = self.model, self.scratch
        mujoco.mj_setState(m, d, state, FULL)
        mujoco.mj_forward(m, d)
        return d

    def contacts(self, state):
        """Classified contacts at `state`: {(group_a, group_b): (count, deepest_mm)} with
        groups holder / turner / top / middle / bottom / world (internal cube contacts
        between cubelets are skipped)."""
        d = self._forward(state)
        out = {}
        if not d.ncon:
            return out
        geoms = d.contact.geom[: d.ncon]
        dist = d.contact.dist[: d.ncon]
        for (g1, g2), depth in zip(geoms, dist, strict=True):
            a, b = self.group(g1), self.group(g2)
            key = tuple(sorted((a, b)))
            count, deepest = out.get(key, (0, 0.0))
            out[key] = (count + 1, max(deepest, -1000 * float(depth)))
        return out

    def finger_touches(self, state, hand):
        """{finger: set of cube layers it touches} for `hand` ("holder" or "turner")."""
        d = self._forward(state)
        out = {}
        for g1, g2 in d.contact.geom[: d.ncon]:
            for a, b in ((g1, g2), (g2, g1)):
                body = self.geom_body[a]
                if body in getattr(self, hand) and body in self.finger_of and b in self.geom_group:
                    out.setdefault(self.finger_of[body], set()).add(self.geom_group[b])
        return out

    def group(self, geom):
        if geom in self.geom_group:
            return self.geom_group[geom]
        body = self.geom_body[geom]
        if body in self.holder:
            return "holder"
        if body in self.turner:
            return "turner"
        return "world"


class Batch:
    """Batched simulation with mujoco.rollout, advanced in fixed chunks so long runs keep
    only the state after each chunk."""

    def __init__(self, model, threads):
        self.model = model
        self.datas = [mujoco.MjData(model) for _ in range(threads)]

    def run(self, states, ctrl, chunk):
        """States (n, nstate), controls (n, steps, nu) -> state after every `chunk` steps
        (n, ceil(steps / chunk), nstate)."""
        out = []
        for k in range(0, ctrl.shape[1], chunk):
            result, _ = rollout.rollout(self.model, self.datas, states, ctrl[:, k : k + chunk])
            states = result[:, -1]
            out.append(states)
        return np.stack(out, 1)


def main():
    out = Path(sys.argv[1])
    spec = build()
    model = spec.compile()
    out.write_text(spec.to_xml())
    print(f"{out}: nq {model.nq} nv {model.nv} nu {model.nu} nbody {model.nbody}")


if __name__ == "__main__":
    main()


def detent_targets(top, bottom):
    """The detents' targets: the quarter-turn marks nearest to the layers' angles."""
    quarter = math.pi / 2
    return np.round(np.asarray(top) / quarter) * quarter, np.round(
        np.asarray(bottom) / quarter
    ) * quarter
