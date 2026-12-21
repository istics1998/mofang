// Forward kinematics of the exported model (model.json): body world positions and
// quaternions (w, x, y, z) from joint positions; mirrors export.forward_kinematics.
const FREE = 0, SLIDE = 2, HINGE = 3;

function mulQuat(a, b) {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  ];
}

function rotate(q, v) {
  // v + 2 w (u x v) + 2 u x (u x v), u the vector part of the unit quaternion q
  const [w, x, y, z] = q;
  const cx = y * v[2] - z * v[1], cy = z * v[0] - x * v[2], cz = x * v[1] - y * v[0];
  const dx = y * cz - z * cy, dy = z * cx - x * cz, dz = x * cy - y * cx;
  return [v[0] + 2 * (w * cx + dx), v[1] + 2 * (w * cy + dy), v[2] + 2 * (w * cz + dz)];
}

function axisAngle(axis, angle) {
  const s = Math.sin(angle / 2);
  return [Math.cos(angle / 2), s * axis[0], s * axis[1], s * axis[2]];
}

export function forwardKinematics(model, qpos) {
  const n = model.bodies.length;
  const xpos = new Array(n), xquat = new Array(n);
  xpos[0] = [0, 0, 0];
  xquat[0] = [1, 0, 0, 0];
  for (let b = 1; b < n; b++) {
    const body = model.bodies[b];
    const p = rotate(xquat[body.parent], body.pos);
    let pos = [xpos[body.parent][0] + p[0], xpos[body.parent][1] + p[1], xpos[body.parent][2] + p[2]];
    let quat = mulQuat(xquat[body.parent], body.quat);
    for (const joint of body.joints) {
      const a = joint.adr;
      if (joint.type === FREE) {
        pos = [qpos[a], qpos[a + 1], qpos[a + 2]];
        quat = [qpos[a + 3], qpos[a + 4], qpos[a + 5], qpos[a + 6]];
      } else if (joint.type === SLIDE) {
        const d = rotate(quat, joint.axis), t = qpos[a] - model.qpos0[a];
        pos = [pos[0] + d[0] * t, pos[1] + d[1] * t, pos[2] + d[2] * t];
      } else if (joint.type === HINGE) {
        const r = rotate(quat, joint.pos);
        const anchor = [pos[0] + r[0], pos[1] + r[1], pos[2] + r[2]];
        quat = mulQuat(quat, axisAngle(joint.axis, qpos[a] - model.qpos0[a]));
        const r2 = rotate(quat, joint.pos);
        pos = [anchor[0] - r2[0], anchor[1] - r2[1], anchor[2] - r2[2]];
      } else {
        throw new Error(`joint type ${joint.type} is not exported`);
      }
    }
    const norm = Math.hypot(...quat);
    xpos[b] = pos;
    xquat[b] = quat.map((c) => c / norm);
  }
  return { xpos, xquat };
}
