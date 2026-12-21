import math

import mujoco
import numpy as np
import pytest

from bimanual_rubik.errors import RuntimeFault
from bimanual_rubik.scene import (
    FULL,
    Scene,
    build,
    check_layout,
    detent_targets,
    layout,
    smoothstep,
    yaw_of,
)


@pytest.fixture(scope="module")
def model():
    return build().compile()


def test_scene_has_two_hands_a_wrist_and_a_layered_cube(model):
    scene = Scene(model)
    assert len(scene.holder_act) == len(scene.turner_act) == 16
    assert [model.actuator(i).name for i in scene.wrist_act] == [
        "wrist_z", "wrist_yaw", "wrist_dx", "wrist_dy"]
    assert [model.actuator(i).name for i in scene.holder_wrist_act] == [
        "holder_wrist_z", "holder_wrist_yaw"]
    assert [model.actuator(i).name for i in scene.detent_act] == [
        "cube_top_detent", "cube_bottom_detent"]
    groups = list(scene.geom_group.values())
    assert (groups.count("top"), groups.count("middle"), groups.count("bottom")) == (9, 8, 9)
    assert model.joint("wrist_yaw").range[1] == pytest.approx(2.6)  # radians, not degrees
    assert model.actuator(scene.tilt_act).name == "wrist_tilt"
    assert [model.actuator(i).name for i in scene.carriage_act] == ["wrist_x", "wrist_y"]
    assert len(scene.layer_locks) == 2 and not model.eq_active0.any()  # locks start off


@pytest.mark.parametrize("layer, centre", [("top", "pZ"), ("bottom", "nZ")])
def test_each_hinge_turns_its_layer_only(model, layer, centre):
    scene, data = Scene(model), mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    before = data.geom_xmat.copy()
    data.qpos[getattr(scene, f"{layer}_qpos")] = math.pi / 2
    mujoco.mj_forward(model, data)
    turned = {g for g in scene.geom_group if not np.allclose(data.geom_xmat[g], before[g])}
    assert turned == {g for g, group in scene.geom_group.items() if group == layer}


def test_detents_target_the_nearest_quarter_turn():
    top, bottom = detent_targets([0.2, 1.4, -0.9], [3.0, 0.0, -1.6])
    np.testing.assert_allclose(top, [0, math.pi / 2, -math.pi / 2])
    np.testing.assert_allclose(bottom, [math.pi, 0, -math.pi / 2])


def _two_joints(order):
    spec = mujoco.MjSpec()
    for name in order:
        body = spec.worldbody.add_body(name=f"body_{name}")
        body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE)
        body.add_geom(size=[0.01, 0, 0])
    return spec.compile()


def test_layout_detects_a_different_joint_order(model):
    assert layout(build().compile()) == layout(model)
    assert layout(_two_joints("ab")) != layout(_two_joints("ba"))
    check_layout(model, layout(model), "A state")
    with pytest.raises(RuntimeFault, match="another state layout"):
        check_layout(_two_joints("ba"), layout(_two_joints("ab")), "A state")


def test_contacts_classify_hand_and_layer_groups(model):
    scene, data = Scene(model), mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    state = np.empty(mujoco.mj_stateSize(model, FULL))
    mujoco.mj_getState(model, data, state, FULL)
    contacts = scene.contacts(state)
    assert all(a <= b for a, b in contacts)  # keys are sorted pairs
    assert not any("turner" in key for key in contacts)  # the turner starts raised


def test_smoothstep_and_yaw():
    ramp = smoothstep(10, 0.5)
    assert ramp[-1] == 1 and ramp[4] == 1 and np.all(np.diff(ramp) >= 0)
    assert yaw_of([math.cos(0.3), 0, 0, math.sin(0.3)]) == pytest.approx(0.6)


def test_layer_locks_hold_a_layer_at_its_mark(model):
    scene, data = Scene(model), mujoco.MjData(model)
    data.qpos[scene.top_qpos] = 0.3
    data.eq_active[scene.layer_locks[0]] = 1
    for _ in range(200):
        mujoco.mj_step(model, data)
    assert abs(data.qpos[scene.top_qpos]) < 0.01


@pytest.mark.parametrize("layer", ["top", "bottom"])
def test_detents_snap_a_released_layer_onto_its_mark(layer):
    local = build().compile()
    local.opt.gravity[:] = 0  # the cube floats: only the layer moves
    scene, data = Scene(local), mujoco.MjData(local)
    q = scene.top_qpos if layer == "top" else scene.bottom_qpos
    data.qpos[q] = math.radians(4)  # a few degrees off, as a hand may leave it
    for _ in range(300):
        data.ctrl[scene.detent_act] = detent_targets(data.qpos[scene.top_qpos], data.qpos[scene.bottom_qpos])
        mujoco.mj_step(local, data)
    # the detent beats the layer's friction: it ends within what friction holds against it
    assert abs(math.degrees(data.qpos[q])) < 1.5


def test_stickers_show_a_logical_state(model):
    from bimanual_rubik.logic import FACES, SOLVED, apply
    from bimanual_rubik.scene import STICKER_RGBA, paint

    local = build().compile()
    state = apply(SOLVED, "R U")
    paint(local, state)
    for index in (0, 20, 53):
        np.testing.assert_allclose(
            local.geom(f"cube_sticker_{index}").rgba, STICKER_RGBA[FACES[state[index]]]
        )
    sticker = local.geom("cube_sticker_0")
    assert local.geom_contype[sticker.id] == 0 and local.geom_conaffinity[sticker.id] == 0
