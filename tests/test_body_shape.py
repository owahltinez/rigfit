"""Body shape: default MyoFullBody, skin surface, fitted grips, and shoulder/neck kinematics."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from rigfit.body_shape import (
    GIRDLE_RETRACTION_DEG,
    BodyShape,
    myofullbody_spec,
    standing_data,
)
from rigfit.grip_fit import SKIN_GAP_M
from rigfit.musculoskeletal import BAR_RADIUS_M, MyoBody
from rigfit.skin import capsule_clearance


@pytest.fixture(scope="module")
def default_body() -> MyoBody:
    return MyoBody()


def test_default_body_is_the_published_model(default_body: MyoBody) -> None:
    base = default_body._base_model
    assert np.allclose(default_body.model.body_mass, base.body_mass)
    assert np.allclose(default_body.model.body_pos, base.body_pos)
    # Seating the arms and spine moves muscle paths: length ranges follow them, keeping the published normalized fiber lengths
    published = myofullbody_spec(default_body.xml_path, as_published=True).compile()
    d0, d1 = standing_data(published), mujoco.MjData(default_body.model)
    d1.qpos[:] = d0.qpos
    mujoco.mj_forward(default_body.model, d1)
    ratio = d1.actuator_length / d0.actuator_length
    assert np.allclose(default_body.model.actuator_lengthrange, published.actuator_lengthrange * ratio[:, None], rtol=1e-6)


def test_skin_stands_on_the_floor_and_landmarks_lie_on_it(default_body: MyoBody) -> None:
    myo = default_body
    v = myo.skin.vertices(myo.data)
    assert abs(float(v[:, 2].min())) < 1e-9
    # Ray landmarks sit on the skin; band landmarks sit on the support plane across the band (e.g. buttocks)
    for name, tol in (("knee_front_l", 0.02), ("shin_low_r", 0.002), ("elbow_back_l", 0.002),
                      ("pelvis_back", 0.03), ("upper_back", 0.03), ("bar_shelf", 0.03), ("chest_sternum", 0.03)):
        p = myo.landmark_world(name)
        assert capsule_clearance(v, myo.skin.faces, p, p, 0.0)[0] < tol, f"{name} is off the skin"


def test_fitted_grip_wraps_the_handle_without_penetration(default_body: MyoBody) -> None:
    myo = default_body
    d = mujoco.MjData(myo.model)
    d.qpos[:] = myo.qpos_stand
    for side in ("l", "r"):
        myo.set_finger_grip(d.qpos, side, "bar")
    mujoco.mj_forward(myo.model, d)
    v = myo.skin.vertices(d)
    for side in ("l", "r"):
        c, rot = myo.grip_world(side, d)
        a, b = c - 0.06 * rot[:, 0], c + 0.06 * rot[:, 0]
        hand = {myo.body_id(n) for n in myo.subtree_bodies(f"lunate_{side}")}
        assert capsule_clearance(v, myo.skin.faces[myo.skin.face_mask(hand)], a, b, BAR_RADIUS_M)[0] >= SKIN_GAP_M - 1e-4
        for n in (2, 3, 4, 5):
            for seg in ("proxph", "midph", "distph"):
                fm = myo.skin.face_mask({myo.body_id(f"{n}{seg}_{side}")})
                gap = capsule_clearance(v, myo.skin.faces[fm], a, b, BAR_RADIUS_M)[0]
                assert gap < 0.006, f"{side} {n}{seg} does not wrap the handle ({gap * 1000:.1f} mm off)"


def test_body_asset_round_trips(tmp_path) -> None:
    shape = BodyShape.load("default")
    shape.save(tmp_path / "copy.npz")
    copy = BodyShape.load(tmp_path / "copy.npz")
    assert copy.name == "default" and copy.meta["grips"] == shape.meta["grips"]
    assert np.allclose(copy.local, shape.local, atol=1e-6)
    assert np.array_equal(copy.index, shape.index) and np.array_equal(copy.faces, shape.faces)



@pytest.mark.parametrize("elv_deg", [0.0, 85.0, 170.0])
def test_girdle_protraction_carries_the_shoulder_not_the_arm(default_body: MyoBody, elv_deg: float) -> None:
    myo = default_body.freeing(("girdle_protraction",))
    assert myo.n_body_dofs == default_body.n_body_dofs + 2
    qa = {n: myo.model.jnt_qposadr[j] for n, j in myo.joint_ids.items()}
    d = mujoco.MjData(myo.model)

    def humerus(pro_deg: float) -> tuple[np.ndarray, np.ndarray]:
        q = myo.qpos_stand.copy()
        q[qa["shoulder_elv_r"]], q[qa["girdle_protraction_r"]] = np.deg2rad(elv_deg), np.deg2rad(pro_deg)
        myo.apply_couplings(q)
        d.qpos[:] = q
        mujoco.mj_kinematics(myo.model, d)
        bid = myo.body_id("humerus_r")
        return d.xpos[bid].copy(), d.xmat[bid].reshape(3, 3).copy()

    p0, r0 = humerus(0.0)
    p1, r1 = humerus(20.0)
    # The phantom undoes the offset as it undoes the rhythm: the humerus keeps its thorax-relative angles
    assert np.allclose(r1, r0, atol=1e-9)
    # Protraction brings the shoulder forward (-y) by centimetres
    assert p0[1] - p1[1] > 0.025


@pytest.mark.parametrize("elv_deg", [0.0, 15.0])
def test_girdle_elevation_carries_the_shoulder_not_the_arm(default_body: MyoBody, elv_deg: float) -> None:
    myo = default_body.freeing(("girdle_elevation",))
    assert myo.n_body_dofs == default_body.n_body_dofs + 2
    qa = {n: myo.model.jnt_qposadr[j] for n, j in myo.joint_ids.items()}
    d = mujoco.MjData(myo.model)

    def humerus(shrug_deg: float) -> tuple[np.ndarray, np.ndarray]:
        q = myo.qpos_stand.copy()
        q[qa["shoulder_elv_r"]], q[qa["girdle_elevation_r"]] = np.deg2rad(elv_deg), np.deg2rad(shrug_deg)
        myo.apply_couplings(q)
        d.qpos[:] = q
        mujoco.mj_kinematics(myo.model, d)
        bid = myo.body_id("humerus_r")
        return d.xpos[bid].copy(), d.xmat[bid].reshape(3, 3).copy()

    p0, r0 = humerus(0.0)
    p1, r1 = humerus(22.0)
    assert np.allclose(r1, r0, atol=1e-9)
    # Elevation lifts the shoulder (+z in MuJoCo) by centimetres
    assert p1[2] - p0[2] > 0.04


def test_girdle_retraction_takes_the_arms_back_with_the_shoulder_blades(default_body: MyoBody) -> None:
    myo = default_body.freeing(("girdle_retraction",))
    assert myo.n_body_dofs == default_body.n_body_dofs
    for s, inward in (("l", -1.0), ("r", 1.0)):
        bid = myo.body_id(f"humerus_{s}")
        shift = myo.data.xpos[bid] - default_body.data.xpos[bid]
        # The shoulders come back (+y) and in by centimetres, toward a back-racked bar
        assert shift[1] > 0.04 and inward * shift[0] > 0.01
        # The arm turns with the scapula, by the retraction
        turn = myo.data.xmat[bid].reshape(3, 3).T @ default_body.data.xmat[bid].reshape(3, 3)
        assert abs(np.degrees(np.arccos((np.trace(turn) - 1.0) / 2.0)) + GIRDLE_RETRACTION_DEG) < 1.0


def test_back_shelf_sits_where_elbows_down_fists_reach(default_body: MyoBody) -> None:
    myo = default_body
    d = myo.data
    t1 = d.xpos[myo.body_id("torso")][2] + 0.382 * myo.shape.scales.get("torso", np.ones(3))[2]
    t2 = t1 - 0.03 * myo.shape.scales.get("torso", np.ones(3))[2]
    gh, elbow = (d.xpos[myo.body_id(b)] for b in ("humerus_r", "ulna_r"))
    reach = np.linalg.norm(myo.grip_world("r")[0] - elbow) - np.linalg.norm(elbow - gh)
    z = myo.landmark_world("bar_shelf")[2]
    # On the upper traps between T2 and T1, no higher over the shoulder than the folded forearm and hand outreach the upper arm
    assert t2 - 1e-6 <= z <= t1 + 1e-6
    assert z <= max(gh[2] + reach, t2) + 1e-6


def test_neck_extension_lifts_the_chin_off_a_still_thorax(default_body: MyoBody) -> None:
    myo = default_body.freeing(("neck_flexion",))
    assert myo.n_body_dofs == default_body.n_body_dofs + 1
    adr = myo.model.jnt_qposadr[myo.joint_ids["neck_flexion"]]
    d = mujoco.MjData(myo.model)

    def chin_and_thorax(deg: float) -> tuple[np.ndarray, np.ndarray]:
        q = myo.qpos_stand.copy()
        q[adr] = np.deg2rad(deg)
        d.qpos[:] = q
        mujoco.mj_kinematics(myo.model, d)
        return myo.landmark_world("chin", d), d.xpos[myo.body_id("torso")].copy()

    (c0, t0), (c1, t1) = chin_and_thorax(0.0), chin_and_thorax(-20.0)
    assert np.array_equal(t0, t1)
    # Extension (negative) tips the face up: 20 deg lifts the chin by centimetres
    assert c1[2] - c0[2] > 0.03


def test_rack_finger_pads_turn_with_the_knuckles(default_body: MyoBody) -> None:
    g = default_body.hand_grips["r"]
    myo = default_body.freeing(("mcp_hyperextension",))
    (p_open, n_open), (p_rack, n_rack) = myo.finger_pad("r", "open"), myo.finger_pad("r", "rack")
    # Bent back 40 deg at the knuckles, the pads turn 40 deg with the fingers
    assert abs(np.degrees(np.arccos(np.clip(n_open @ n_rack, -1.0, 1.0))) - 40.0) < 5.0
    # On the palmar skin, out past the fist's centre
    for p in (p_open, p_rack):
        assert (p - g.local_pos) @ -g.local_rot[:, 2] > 0.04
