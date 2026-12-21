"""Export for the web gallery (web/): the scene's visible geometry once (`export_model`), and
logged solves as joint-position frames (`export_solve`), which the browser turns into body
poses by forward kinematics (`forward_kinematics` here is the reference the viewer's
JavaScript mirrors) and renders with three.js; the stickers are painted per command from
the logical cube.

Files: model.json (bodies, joints, visible geoms, materials) and meshes.bin (float32
vertices then uint32 faces of each mesh, in the order listed); a solve's NAME.json
(commands with their first frame and sticker colours; per-joint-position ranges) and
NAME.bin (uint16 frames, nq values each, scaled into those ranges)."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from .logic import FACES, is_solved
from .replay import replay_env, run_records
from .scene import STICKER_RGBA, build
from .training import load_policy

VISIBLE_GROUPS = (0, 1, 2)  # the groups MuJoCo's viewer shows by default
FREE, SLIDE, HINGE = int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_SLIDE), int(
    mujoco.mjtJoint.mjJNT_HINGE
)


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _rotate(q, v):
    out = np.zeros(3)
    mujoco.mju_rotVecQuat(out, np.asarray(v, dtype=float), np.asarray(q, dtype=float))
    return out


def _axis_angle(axis, angle):
    return np.array([np.cos(angle / 2), *(np.sin(angle / 2) * np.asarray(axis))])


def forward_kinematics(m, qpos):
    """Body world positions (nbody, 3) and quaternions (nbody, 4) for joint positions `qpos`,
    from the model tree alone (hinge, slide and free joints): what MuJoCo's kinematics give,
    written plainly for the viewer to mirror."""
    xpos, xquat = np.zeros((m.nbody, 3)), np.zeros((m.nbody, 4))
    xquat[0] = [1, 0, 0, 0]
    for b in range(1, m.nbody):
        parent = m.body_parentid[b]
        pos = xpos[parent] + _rotate(xquat[parent], m.body_pos[b])
        quat = _quat_mul(xquat[parent], m.body_quat[b])
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            adr, kind = m.jnt_qposadr[j], m.jnt_type[j]
            if kind == FREE:
                pos, quat = qpos[adr : adr + 3].copy(), qpos[adr + 3 : adr + 7].copy()
            elif kind == SLIDE:
                pos = pos + _rotate(quat, m.jnt_axis[j]) * (qpos[adr] - m.qpos0[adr])
            elif kind == HINGE:
                anchor = pos + _rotate(quat, m.jnt_pos[j])
                quat = _quat_mul(quat, _axis_angle(m.jnt_axis[j], qpos[adr] - m.qpos0[adr]))
                pos = anchor - _rotate(quat, m.jnt_pos[j])
            else:
                raise ValueError(f"joint type {kind} is not exported")
        xpos[b], xquat[b] = pos, quat / np.linalg.norm(quat)
    return xpos, xquat


def export_model(out):
    """Write `out`/model.json and `out`/meshes.bin."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m = build().compile()
    geoms = [g for g in range(m.ngeom) if m.geom_group[g] in VISIBLE_GROUPS]
    meshes = sorted({int(m.geom_dataid[g]) for g in geoms
                     if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH})
    blobs, mesh_index = [], []
    for k in meshes:
        verts = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        faces = m.mesh_face[m.mesh_faceadr[k] : m.mesh_faceadr[k] + m.mesh_facenum[k]]
        mesh_index.append({"vertices": int(len(verts)), "faces": int(len(faces))})
        blobs += [verts.astype(np.float32).tobytes(), faces.astype(np.uint32).tobytes()]
    (out / "meshes.bin").write_bytes(b"".join(blobs))

    def rgba(g):
        mat = m.geom_matid[g]
        colour = (m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]).copy()
        textures = m.mat_texid[mat][m.mat_texid[mat] >= 0] if mat >= 0 else []
        if len(textures):  # a textured material: tinted by its texture's mean colour
            t = textures[0]
            size = m.tex_width[t] * m.tex_height[t] * m.tex_nchannel[t]
            pixels = m.tex_data[m.tex_adr[t] : m.tex_adr[t] + size].reshape(-1, m.tex_nchannel[t])
            colour[:3] *= pixels[:, :3].mean(0) / 255
        return [round(float(c), 3) for c in colour]

    model = {
        "nq": int(m.nq),
        "qpos0": m.qpos0.round(6).tolist(),
        "bodies": [{"parent": int(m.body_parentid[b]), "pos": m.body_pos[b].round(6).tolist(),
                    "quat": m.body_quat[b].round(6).tolist(),
                    "joints": [{"type": int(m.jnt_type[j]), "adr": int(m.jnt_qposadr[j]),
                                "axis": m.jnt_axis[j].round(6).tolist(),
                                "pos": m.jnt_pos[j].round(6).tolist()}
                               for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])]}
                   for b in range(m.nbody)],
        "meshes": mesh_index,
        "geoms": [{"body": int(m.geom_bodyid[g]), "type": int(m.geom_type[g]),
                   "size": m.geom_size[g].round(6).tolist(), "pos": m.geom_pos[g].round(6).tolist(),
                   "quat": m.geom_quat[g].round(6).tolist(), "rgba": rgba(g),
                   "mesh": meshes.index(int(m.geom_dataid[g]))
                   if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else None,
                   "sticker": int(m.geom(g).name.split("_")[-1])
                   if m.geom(g).name.startswith("cube_sticker_") else None}
                  for g in geoms],
        "sticker_rgba": {face: list(STICKER_RGBA[face]) for face in FACES},
    }
    (out / "model.json").write_text(json.dumps(model, separators=(",", ":")))
    return model


def export_solve(log, run, out, every=2):
    """Write `out`.json and `out`.bin: run `run` of `log` (`runner.score`'s), each command
    replayed exactly from its logged start, its joint positions every `every` control steps.
    Returns whether the cube ends solved."""
    records = run_records(log, run)
    env = replay_env(records[:1], threads=1)
    policy = load_policy(log["checkpoint"], env)
    d, frames, commands = env.physics.datas[0], [], []
    for record in records:
        env.restore([0], [record["snapshot"]])
        commands.append({"command": record["command"], "frame": len(frames),
                         "stickers": "".join(FACES[c] for c in env.cube[0])})
        frames.append(d.qpos.copy())
        step = 0
        while True:
            _, _, done, _ = env.step(policy(env.observation))
            if done[0]:
                break
            step += 1
            if step % every == 0:
                frames.append(d.qpos.copy())
    env.reset([0], chained=[True], moves=["U'"])  # folds the last turn into the cube
    solved = bool(is_solved(env.cube[0]))
    commands.append({"command": None, "frame": len(frames),
                     "stickers": "".join(FACES[c] for c in env.cube[0])})
    frames.append(d.qpos.copy())
    env.close()
    frames = np.array(frames)
    low, high = frames.min(0), frames.max(0)
    span = np.where(high > low, high - low, 1.0)
    quantized = np.round((frames - low) / span * 65535).astype(np.uint16)
    Path(f"{out}.bin").write_bytes(quantized.tobytes())
    header = {"scramble": log["scrambles"][run] if "scrambles" in log else None,
              "length": log["length"], "solved": solved, "frames": len(frames),
              "dt": 0.02 * every, "low": low.tolist(), "span": span.tolist(),
              "commands": commands}
    Path(f"{out}.json").write_text(json.dumps(header, separators=(",", ":")))
    return solved
