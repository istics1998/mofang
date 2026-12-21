import json
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import pytest

from bimanual_rubik.export import export_model, forward_kinematics
from bimanual_rubik.scene import build

WEB = Path(__file__).resolve().parents[1] / "web"


def _random_qpos(m, seed):
    rng = np.random.default_rng(seed)
    qpos = m.qpos0 + rng.normal(0, 0.3, m.nq)
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            a = m.jnt_qposadr[j]
            qpos[a + 3 : a + 7] /= np.linalg.norm(qpos[a + 3 : a + 7])
    return qpos


def test_forward_kinematics_matches_mujoco():
    m = build().compile()
    d = mujoco.MjData(m)
    for seed in range(3):
        d.qpos[:] = _random_qpos(m, seed)
        mujoco.mj_kinematics(m, d)
        xpos, xquat = forward_kinematics(m, d.qpos)
        np.testing.assert_allclose(xpos, d.xpos, atol=1e-12)
        same = np.minimum(np.abs(xquat - d.xquat).max(1), np.abs(xquat + d.xquat).max(1))
        assert same.max() < 1e-12


def test_the_model_export_lists_the_visible_geometry(tmp_path):
    model = export_model(tmp_path)
    m = build().compile()
    assert model["nq"] == m.nq and len(model["bodies"]) == m.nbody
    assert sorted(g["sticker"] for g in model["geoms"] if g["sticker"] is not None) == list(range(54))
    sizes = sum(4 * 3 * k["vertices"] + 4 * 3 * k["faces"] for k in model["meshes"])
    assert (tmp_path / "meshes.bin").stat().st_size == sizes


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_viewers_kinematics_match_the_exported_reference(tmp_path):
    export_model(tmp_path)
    m = build().compile()
    cases = []
    for seed in range(3):
        qpos = _random_qpos(m, seed)
        xpos, xquat = forward_kinematics(m, qpos)
        cases.append({"qpos": qpos.tolist(), "xpos": xpos.tolist(), "xquat": xquat.tolist()})
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    script = f"""
import {{ forwardKinematics }} from {json.dumps((WEB / "fk.js").as_uri())};
import {{ readFileSync }} from "fs";
const model = JSON.parse(readFileSync({json.dumps(str(tmp_path / "model.json"))}));
const cases = JSON.parse(readFileSync({json.dumps(str(tmp_path / "cases.json"))}));
let worst = 0;
for (const c of cases) {{
  const {{ xpos, xquat }} = forwardKinematics(model, c.qpos);
  xpos.forEach((p, b) => p.forEach((v, k) => (worst = Math.max(worst, Math.abs(v - c.xpos[b][k])))));
  xquat.forEach((q, b) => {{
    const d1 = Math.max(...q.map((v, k) => Math.abs(v - c.xquat[b][k])));
    const d2 = Math.max(...q.map((v, k) => Math.abs(v + c.xquat[b][k])));
    worst = Math.max(worst, Math.min(d1, d2));
  }});
}}
console.log(worst);
"""
    result = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True,
                            text=True, check=True)
    # (model.json rounds the tree to 1e-6)
    assert float(result.stdout) < 1e-5
