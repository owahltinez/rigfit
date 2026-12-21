"""Forward-dynamics MuJoCo physics, equilibrium, skin/machine/equipment clearance, and catalog tests."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rigfit.biomechanics import audit_skin_collisions_render
from rigfit.body_shape import DEFAULT_BODY
from rigfit.cache import read_cached_solve, solve_cache_key, write_cached_solve
from rigfit.catalog import SHIPPED, all_recipes
from rigfit.engine import _fit_adjustable_pads, simulate_recipe
from rigfit.equipment import (
    lever_arc_point,
    press_handle_line,
    prop_obbs,
    slingshot_parts,
    wrist_roller_parts,
)
from rigfit.musculoskeletal import MyoBody, mj_to_render_pos
from rigfit.recipes import (
    ExerciseRecipe,
    expand_joint_map,
    expand_joint_ranges,
)
from rigfit.solved_checks import check_solved
from rigfit.stances import STANCES

ROOT = Path(__file__).resolve().parent.parent
SOLVED_DIR = ROOT / "solved"

# Representative cross-archetype live forward-dynamics suite covering every stance, implement, and regression
LIVE_ARCHETYPE_IDS = [
    "benchpress_barbell",
    "benchpressclosegrip_barbell",
    "benchpress_dumbbell",
    "squat_barbell",
    "squat_smith",
    "gobletsquat_dumbbell",
    "glutebridge_dumbbell",
    "overheadpress_barbell",
    "deadlift_barbell",
    "bentoverrow_barbell",
    "standingcalfraise_barbell",
    "standingcalfraise_dumbbell_unilateral",
    "pullup_bodyweight",
    "chestdip_bodyweight",
    "crunch_bodyweight",
    "backextension_bodyweight",
    "plank_bodyweight",
    "latpulldown_cable",
    "latpulldown_leveragemachine",
    "tricepspushdown_cable",
    "legextension_leveragemachine",
    "lyinglegcurl_leveragemachine",
    "hipabductor_leveragemachine",
    "chestsupportedrow_dumbbell",
    "tbarrow_leveragemachine",
    "legpress_leveragemachine",
]


@pytest.fixture(scope="module")
def recipe_map() -> dict[str, ExerciseRecipe]:
    return {r.id: r for r in all_recipes()}


class _LazySolved(dict[str, dict]):
    def __init__(self, myo: MyoBody, recipes: dict[str, ExerciseRecipe]) -> None:
        super().__init__()
        self._myo, self._recipes = myo, recipes

    def __missing__(self, key: str) -> dict:
        recipe = self._recipes[key]
        ckey = solve_cache_key(recipe, DEFAULT_BODY)
        if (cached := read_cached_solve(ckey)) is not None:
            res = json.loads(cached.decode("utf-8"))
        else:
            res = simulate_recipe(recipe, self._myo)
            write_cached_solve(ckey, (json.dumps(res, indent=None) + "\n").encode("utf-8"))
        self[key] = res
        return res


@pytest.fixture(scope="module")
def live_solved(myo_body: MyoBody, recipe_map: dict[str, ExerciseRecipe]) -> dict[str, dict]:
    return _LazySolved(myo_body, recipe_map)


def _assert_passes(res: dict) -> None:
    assert (failure := check_solved(res)) is None, failure


def test_catalog_recipe_completeness_and_all_solved_files(recipe_map: dict[str, ExerciseRecipe]) -> None:
    assert len(recipe_map) >= 100
    assert set(SHIPPED) <= recipe_map.keys()
    assert set(LIVE_ARCHETYPE_IDS) <= recipe_map.keys()
    assert _INVARIANT_IDS <= set(LIVE_ARCHETYPE_IDS)
    solved_files = sorted(SOLVED_DIR.glob("*.json")) if SOLVED_DIR.exists() else []
    for p in solved_files:
        assert p.stem in recipe_map, f"stale solved file {p.name} not in catalog"
        _assert_passes(json.loads(p.read_text("utf-8")))


def test_authored_poses_keep_their_form_rules(recipe_map: dict[str, ExerciseRecipe]) -> None:
    bad = []
    for rid, r in recipe_map.items():
        form = expand_joint_ranges(r.form)
        for pname, pose in (("start", r.start_pose), ("end", r.end_pose)):
            for jn, deg in expand_joint_map(pose.joints).items():
                if jn in form and not form[jn][0] <= deg <= form[jn][1]:
                    bad.append(f"{rid}/{pname} {jn}={deg:g} outside {form[jn]}")
    assert not bad, "\n".join(bad)


def test_hand_rules_bind_only_loaded_hands(recipe_map: dict[str, ExerciseRecipe]) -> None:
    for rid, r in recipe_map.items():
        form = expand_joint_ranges(r.form)
        if r.implement.sides in ("left", "right"):
            free = "r" if r.implement.sides == "left" else "l"
            assert not {f"flexion_{free}", f"deviation_{free}"} & form.keys(), f"{rid} constrains the free hand"
        if r.implement.kind == "dumbbell":
            loaded = {"left": ("l",), "right": ("r",), "both": ("l", "r")}.get(r.implement.sides, ())
            assert all(form.get(f"deviation_{s}") == (-1, 11) for s in loaded), f"{rid} dumbbell not held square"


def test_adjustable_pad_never_stays_inside_a_leg(myo_body: MyoBody) -> None:
    d = mujoco.MjData(myo_body.model)
    d.qpos[:] = myo_body.qpos_stand
    mujoco.mj_kinematics(myo_body.model, d)
    v = mj_to_render_pos(myo_body.skin.vertices(d, myo_body.skin.vertex_mask({myo_body.body_id("femur_l")})))
    x, y = np.median(v[:, 0]), np.median(v[:, 1])
    z = v[(np.abs(v[:, 0] - x) < 0.03) & (np.abs(v[:, 1] - y) < 0.03), 2]
    # A roller sunk through the whole thigh, as a deep seat or a wide body can leave it
    pad = {"type": "machine_pad", "id": "roller", "center": [x, y, 0.5 * (z.min() + z.max())], "halfSize": [0.03, 0.03, 0.045], "adjustAxis": [0.0, 0.0, 1.0]}
    _fit_adjustable_pads(myo_body, [pad], myo_body.qpos_stand)
    assert pad["center"][2] - 0.045 >= z.max(), "pad left inside the thigh"


def test_adjustable_pad_clears_skin_ending_inside_it(myo_body: MyoBody) -> None:
    d = mujoco.MjData(myo_body.model)
    d.qpos[:] = myo_body.qpos_stand
    mujoco.mj_kinematics(myo_body.model, d)
    v = mj_to_render_pos(myo_body.skin.vertices(d, myo_body.skin.vertex_mask({myo_body.body_id("3distph_l")})))
    x, y = np.median(v[:, 0]), np.median(v[:, 1])
    z = v[(np.abs(v[:, 0] - x) < 0.004) & (np.abs(v[:, 1] - y) < 0.004), 2]
    # A fingertip, like a belly's curve under a chest pad's edge, lies wholly within the pad's depth
    pad = {"type": "machine_pad", "id": "pad", "center": [x, y, 0.5 * (z.min() + z.max())], "halfSize": [0.004, 0.004, 0.035], "adjustAxis": [0.0, 0.0, 1.0]}
    strut = {"type": "machine_pad", "id": "strut", "center": [x, y + 0.1, 0.0], "halfSize": [0.01, 0.01, 0.1], "adjustWith": "pad"}
    z0 = pad["center"][2]
    _fit_adjustable_pads(myo_body, [pad, strut], myo_body.qpos_stand)
    assert pad["center"][2] - 0.035 >= z.max(), "pad left inside the fingertip"
    assert strut["center"][2] == pytest.approx(pad["center"][2] - z0), "strut left behind its pad"


def test_adjustable_seat_rises_to_the_hips_on_a_telescoping_post(myo_body: MyoBody) -> None:
    d = mujoco.MjData(myo_body.model)
    d.qpos[:] = myo_body.qpos_stand
    mujoco.mj_kinematics(myo_body.model, d)
    v = mj_to_render_pos(myo_body.skin.vertices(d, myo_body.skin.vertex_mask({myo_body.body_id("pelvis")})))
    x, z = np.median(v[:, 0]), np.median(v[:, 2])
    low = float(v[(np.abs(v[:, 0] - x) < 0.02) & (np.abs(v[:, 2] - z) < 0.02), 1].min())
    # A seat set low under standing hips rises to meet them; its post keeps its foot on the floor
    seat = {"type": "machine_pad", "id": "seat", "center": [x, 0.30, z], "halfSize": [0.02, 0.035, 0.02], "adjustAxis": [0.0, -1.0, 0.0]}
    post = {"type": "machine_pad", "id": "post", "center": [x, 0.1325, z], "halfSize": [0.01, 0.1325, 0.01], "structural": True, "adjustWith": "seat"}
    _fit_adjustable_pads(myo_body, [seat, post], myo_body.qpos_stand)
    assert seat["center"][1] + 0.035 == pytest.approx(low, abs=0.005), "seat not under the hips"
    assert post["center"][1] - post["halfSize"][1] == pytest.approx(0.0, abs=1e-9), "post left the floor"
    assert post["center"][1] + post["halfSize"][1] == pytest.approx(seat["center"][1] - 0.035, abs=1e-9), "post not under the seat"


@pytest.mark.parametrize("lift_mm", [0.0, 20.0])
def test_audit_measures_how_far_a_shoulder_pad_floats_over_the_shoulder(myo_body: MyoBody, lift_mm: float) -> None:
    d = mujoco.MjData(myo_body.model)
    d.qpos[:] = myo_body.qpos_stand
    mujoco.mj_kinematics(myo_body.model, d)
    shoulder = {myo_body.body_id(b) for b in ("torso", "clavicle_l", "scapula_l", "humerus_l")}
    v = mj_to_render_pos(myo_body.skin.vertices(d, myo_body.skin.vertex_mask(shoulder)))
    hs = np.array([0.04, 0.03, 0.06])
    c = v[np.argmax(np.where(np.abs(v[:, 0] - 0.15) < 0.02, v[:, 1], -np.inf))]
    top = v[np.all(np.abs(v[:, [0, 2]] - c[[0, 2]]) <= hs[[0, 2]], axis=1), 1].max()
    pad = {"center": [c[0], top + lift_mm / 1000.0 + hs[1], c[2]], "halfSize": hs.tolist(), "eulerDeg": [0.0, 0.0, 0.0]}
    props = {"machine": {"type": "gym_machine", "spec": {}, "parts": {"shoulderPadL": pad}}}
    gaps = audit_skin_collisions_render(myo_body, d, props)["supportGapAudits"]
    assert [(g["padId"], g["region"]) for g in gaps] == [("machine_shoulderPadL", "shoulders")]
    assert gaps[0]["gapMm"] == pytest.approx(lift_mm, abs=0.5)


def _solved_calf_machine(live_solved: dict[str, dict]) -> dict:
    res = copy.deepcopy(live_solved["standingcalfraise_leveragemachine"])
    assert check_solved(res) is None
    return res


def test_gate_fails_a_shoulder_pad_floating_over_the_shoulders(live_solved: dict[str, dict]) -> None:
    res = _solved_calf_machine(live_solved)
    gaps = res["trajectory"][2]["biomechanics"]["collisionAudit"]["supportGapAudits"]
    assert {g["region"] for g in gaps} == {"shoulders"}
    gaps[0]["gapMm"] = 20.0
    assert "floats 20mm" in (check_solved(res) or "")


def test_gate_fails_a_fist_off_the_machine_handle_it_grips(live_solved: dict[str, dict]) -> None:
    res = _solved_calf_machine(live_solved)
    fr = res["trajectory"][2]
    parts = fr["solvedProps"]["machine"]["parts"]
    assert {"handleL", "handleR"} <= parts.keys()
    a, b = np.asarray(parts["handleL"]["a"]), np.asarray(parts["handleL"]["b"])
    across = np.cross(b - a, [0.3, 0.5, 0.8])
    fr["grips"]["left"] = (0.5 * (a + b) + 0.02 * across / np.linalg.norm(across)).tolist()
    assert (check_solved(res) or "").endswith("traj[2] left fist 20mm off its handle")


def test_gate_fails_a_pressed_dumbbell_turned_toward_a_hammer_grip(live_solved: dict[str, dict]) -> None:
    res = copy.deepcopy(live_solved["benchpress_dumbbell"])
    _assert_passes(res)
    db = res["trajectory"][0]["solvedProps"]["db_l"]
    # The handle turned a right angle about the vertical forearm: a hammer grip, head to feet across the upper arm
    db["quaternion"] = (Rotation.from_euler("y", 90.0, degrees=True) * Rotation.from_quat(db["quaternion"])).as_quat().tolist()
    assert "traj[0] db_l handle" in (check_solved(res) or "")


def test_gate_checks_rolling_barbell_floor_and_grip(live_solved: dict[str, dict]) -> None:
    res = copy.deepcopy(live_solved["chestfly_barbell"])
    _assert_passes(res)
    res["trajectory"][2]["solvedProps"]["bar_l"]["position"][1] += 0.02
    assert "plates +20.0mm off the floor" in (check_solved(res) or "")
    res2 = copy.deepcopy(live_solved["chestfly_barbell"])
    res2["trajectory"][2]["grips"]["left"][0] += 0.02
    assert "left fist 20mm off bar_l axis" in (check_solved(res2) or "")


@pytest.mark.parametrize(
    ("line", "elbow", "expect"),
    [
        # Out to the side and toward the feet, near the chest plane: along the upper arm as the chest sees it
        ("upper_arm", (0.2, -0.2, -0.1), (1.0, -1.0, 0.0)),
        # Raised to the ceiling, tilted only toward the head: across the shoulders, as at lockout
        ("upper_arm", (0.02, 0.1, 0.28), (1.0, 0.0, 0.0)),
        # A bar-like press lies across the shoulders wherever the arm is
        ("across", (0.2, -0.2, -0.1), (1.0, 0.0, 0.0)),
    ],
)
def test_press_handle_line(line: str, elbow: tuple[float, float, float], expect: tuple[float, float, float]) -> None:
    # Shoulders across x, hips toward -y: the chest plane is x-y, facing z
    joints = {"humerus_l": (0.2, 0.0, 0.0), "humerus_r": (-0.2, 0.0, 0.0), "femur_l": (0.1, -0.5, 0.0), "femur_r": (-0.1, -0.5, 0.0)}
    joints["ulna_l"] = tuple(np.add(joints["humerus_l"], elbow))
    got, normal = press_handle_line(line, lambda b: np.asarray(joints[b]), "l")
    assert np.allclose(got, np.asarray(expect) / np.linalg.norm(expect))
    assert np.allclose(np.abs(normal), [0.0, 0.0, 1.0])


def test_lever_arc_point_rides_the_circle_about_the_axis() -> None:
    piv = np.array([0.2, 1.5, 0.4])
    for axis in (np.array([1.0, 0.0, 0.0]), np.array([0.96, 0.03, 0.27])):
        u = axis / np.linalg.norm(axis)
        # The start handle and that handle swung 40 deg about the axis
        h0 = piv + 0.05 * u + np.cross(u, [0.0, 0.0, 1.0]) * 0.7
        h1 = piv + Rotation.from_rotvec(np.deg2rad(40.0) * u).apply(h0 - piv)
        assert np.allclose(lever_arc_point(h0, h1, 0.0, piv, axis), h0) and np.allclose(lever_arc_point(h0, h1, 1.0, piv, axis), h1)
        mid = lever_arc_point(h0, h1, 0.5, piv, axis)
        assert np.allclose(mid, piv + Rotation.from_rotvec(np.deg2rad(20.0) * u).apply(h0 - piv))


def test_slingshot_parts_wrap_arms_and_clear_torso(myo_body: MyoBody) -> None:
    d = mujoco.MjData(myo_body.model)
    d.qpos[:] = myo_body.qpos_stand
    mujoco.mj_kinematics(myo_body.model, d)
    parts = slingshot_parts(myo_body, d)
    assert {"cuffL", "cuffR", "strap"} <= parts.keys()
    assert 0.04 < parts["cuffL"]["radius"] < 0.09
    assert len(parts["strap"]) == 11
    chest_z = float(mj_to_render_pos(myo_body.landmark_world("chest_sternum", d))[2])
    assert parts["strap"][5][2] > chest_z


def test_wrist_roller_parts_wind_cord_between_hands(myo_body: MyoBody) -> None:
    d = mujoco.MjData(myo_body.model)
    d.qpos[:] = myo_body.qpos_stand
    mujoco.mj_kinematics(myo_body.model, d)
    p0 = wrist_roller_parts(myo_body, d, 0.0)
    p1 = wrist_roller_parts(myo_body, d, 1.0)
    assert {"barA", "barB", "spoolA", "spoolB", "cordTop", "cordBot"} <= p0.keys()
    assert p1["cordBot"][1] > p0["cordBot"][1] + 0.40


def test_solve_does_not_depend_on_hash_seed() -> None:
    # String hashes change with PYTHONHASHSEED: set or dict order leaking into the IK or sim makes a chaotic rep land elsewhere
    code = (
        "import json, sys; from rigfit.catalog import SHIPPED, all_recipes; from rigfit.engine import simulate_recipe; from rigfit.musculoskeletal import MyoBody; "
        "print(json.dumps(simulate_recipe(next(r for r in all_recipes() if r.id == sys.argv[1]), MyoBody())))"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", code, "benchpressclosegrip_barbell"], env={**os.environ, "PYTHONHASHSEED": seed}, stdout=subprocess.PIPE)
        for seed in ("1", "2")
    ]
    outs = [p.communicate(timeout=300)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs)
    assert outs[0] == outs[1], "solved output depends on PYTHONHASHSEED"


_INVARIANT_IDS = frozenset(
    {
        "benchpress_barbell",
        "benchpressclosegrip_barbell",
        "squat_barbell",
        "squat_smith",
        "gobletsquat_dumbbell",
        "overheadpress_barbell",
        "deadlift_barbell",
        "standingcalfraise_barbell",
        "standingcalfraise_dumbbell_unilateral",
        "pullup_bodyweight",
        "crunch_bodyweight",
        "backextension_bodyweight",
        "latpulldown_cable",
        "tricepspushdown_cable",
        "legextension_leveragemachine",
    }
)


def _check_archetype_invariants(ex_id: str, res: dict, myo: MyoBody, recipe: ExerciseRecipe) -> None:
    """Exercise-specific biomechanics invariants checked alongside each live catalog solve."""
    traj = res["trajectory"]
    metrics = res["simulationMetrics"]

    def g_act(idx: int, grp: str) -> float:
        return traj[idx]["biomechanics"]["groupStats"][grp]["peakActivation"]

    # An overhead bar rests on upward-tilted palms over the wrists, never hanging in front of vertical or downward-facing palms
    imp = recipe.implement
    if imp.kind in ("barbell", "smith") and imp.bar_mount == "hands":
        end = traj[-1]
        if abs(end["torsoPitchDeg"]) < 35.0 and end["solvedProps"]["bar"]["position"][1] > end["landmarks"]["chin"][1] + 0.30:
            for side, key in (("l", "left"), ("r", "right")):
                cap = end["skin"][f"capitate_{side}"]
                palm_r = Rotation.from_quat(cap["quat"]).as_matrix() @ mj_to_render_pos(myo.hand_grips[side].local_rot[:, 1])
                elev_deg = float(np.rad2deg(np.arcsin(np.clip(palm_r[1], -1.0, 1.0))))
                dz_mm = (end["grips"][key][2] - cap["pos"][2]) * 1000.0
                assert elev_deg >= 25.0, f"{ex_id}/end {key} palm only {elev_deg:+.1f} deg above horizontal"
                assert dz_mm <= 15.0, f"{ex_id}/end {key} bar sits {dz_mm:+.1f} mm ahead of wrist"

    if ex_id in ("benchpress_barbell", "benchpressclosegrip_barbell"):
        assert metrics["maxBarChestContactForceN"] >= 20.0
        assert traj[0]["jointAnglesDeg"]["elbow_l"] >= 85.0
        assert traj[-1]["jointAnglesDeg"]["elbow_l"] <= 20.0
        if ex_id == "benchpress_barbell":
            assert g_act(0, "pecs") >= 0.4
    elif ex_id in ("squat_barbell", "squat_smith"):
        assert metrics["minBarBehindHeadMm"] >= 50.0
        for tf in traj:
            assert tf["landmarks"]["chin"][2] - tf["solvedProps"]["bar"]["position"][2] >= 0.08
        assert traj[-1]["jointAnglesDeg"]["knee_l"] >= 90.0
        assert g_act(-1, "quads") >= 0.7
    elif ex_id == "gobletsquat_dumbbell":
        assert traj[-1]["jointAnglesDeg"]["knee_l"] >= 90.0
        assert g_act(-1, "quads") >= 0.7
    elif ex_id == "overheadpress_barbell":
        assert abs(metrics["lockoutBarVsMidfootZMm"]) <= 55.0
        assert abs(metrics["lockoutComVsMidfootZMm"]) <= 40.0
        assert traj[-1]["jointAnglesDeg"]["elbow_l"] <= 20.0
    elif ex_id == "deadlift_barbell":
        assert metrics["barVerticalLiftMm"] >= 450.0
        assert traj[0]["jointAnglesDeg"]["elbow_l"] <= 10.0
        assert traj[-1]["torsoPitchDeg"] <= 10.0
    elif ex_id in ("standingcalfraise_barbell", "standingcalfraise_dumbbell_unilateral"):
        rom = traj[0]["jointAnglesDeg"]["ankle_l"] - traj[-1]["jointAnglesDeg"]["ankle_l"]
        assert rom >= 18.0, f"{ex_id} ankle ROM only {rom:.1f} deg"
        assert traj[-1]["biomechanics"]["jointTorquesNm"]["ankle_angle_l"] <= -40.0
        assert traj[-1]["biomechanics"]["groupStats"]["calves"]["activeForceN"] >= 1000.0
    elif ex_id == "pullup_bodyweight":
        assert 5.0 <= traj[0]["jointAnglesDeg"]["elbow_l"] <= 20.0
        assert metrics["topChinHeightM"] > 2.28
    elif ex_id == "crunch_bodyweight":
        assert traj[-1]["jointAnglesDeg"]["lumbar_flex_ext"] <= -15.0
        assert g_act(-1, "abs") >= 0.35
    elif ex_id == "backextension_bodyweight":
        bext_rom = traj[0]["jointAnglesDeg"]["hip_l"] - traj[-1]["jointAnglesDeg"]["hip_l"]
        assert bext_rom >= 30.0, f"backextension hip ROM only {bext_rom:.1f} deg"
    elif ex_id == "latpulldown_cable":
        assert traj[-1]["jointAnglesDeg"]["elbow_l"] >= 90.0
    elif ex_id == "tricepspushdown_cable":
        assert traj[0]["jointAnglesDeg"]["elbow_l"] >= 100.0
        assert traj[-1]["jointAnglesDeg"]["elbow_l"] <= 30.0
    elif ex_id == "legextension_leveragemachine":
        assert traj[-1]["jointAnglesDeg"]["knee_l"] <= 35.0
        assert g_act(-1, "quads") >= 0.7


def test_band_elastic_tension_and_parts(live_solved: dict[str, dict]) -> None:
    bench = live_solved["benchpress_band"]
    b_st, b_en = bench["trajectory"][0], bench["trajectory"][-1]
    assert b_en["biomechanics"]["expectedWeightN"] > b_st["biomechanics"]["expectedWeightN"] + 20.0
    b_parts = b_en["solvedProps"]["band"]["parts"]
    assert len(b_parts["strands"]) == 1 and len(b_parts["handles"]) == 2

    push = live_solved["pushup_band"]
    p_st, p_en = push["trajectory"][0], push["trajectory"][-1]
    assert p_st["biomechanics"]["expectedWeightN"] > p_en["biomechanics"]["expectedWeightN"] + 15.0
    p_parts = p_st["solvedProps"]["band"]["parts"]
    assert len(p_parts["strands"]) == 1 and len(p_parts["handles"]) == 0

    spt = live_solved["shoulderpassthrough_band"]
    s_parts = spt["trajectory"][-1]["solvedProps"]["band"]["parts"]
    assert len(s_parts["strands"]) == 1 and len(s_parts["handles"]) == 0

    pu = live_solved["pullup_band"]
    pu_st, pu_en = pu["trajectory"][0], pu["trajectory"][-1]
    assert pu_en["biomechanics"]["expectedWeightN"] > pu_st["biomechanics"]["expectedWeightN"] + 40.0
    pu_parts = pu_st["solvedProps"]["band"]["parts"]
    assert len(pu_parts["strands"]) == 1 and len(pu_parts["handles"]) == 0

    gb = live_solved["glutebridge_band"]
    gb_parts = gb["trajectory"][-1]["solvedProps"]["band"]["parts"]
    assert len(gb_parts["strands"]) == 1 and gb_parts["strands"][0][0] == gb_parts["strands"][0][-1] and len(gb_parts["handles"]) == 0

    gk = live_solved["glutekickback_band"]
    gk_parts = gk["trajectory"][-1]["solvedProps"]["band"]["parts"]
    assert len(gk_parts["strands"]) == 1 and gk_parts["strands"][0][0] == gk_parts["strands"][0][-1] and len(gk_parts["handles"]) == 0

    ht = live_solved["hipthrust_band"]
    assert ht["trajectory"][-1]["biomechanics"]["expectedWeightN"] > ht["trajectory"][0]["biomechanics"]["expectedWeightN"] + 30.0
    ht_parts = ht["trajectory"][-1]["solvedProps"]["band"]["parts"]
    assert len(ht_parts["strands"]) == 1 and len(ht_parts["handles"]) == 0

    ha = live_solved["hipabductor_band"]
    ha_parts = ha["trajectory"][-1]["solvedProps"]["band"]["parts"]
    assert len(ha_parts["strands"]) == 1 and len(ha_parts.get("cuffs", [])) == 1 and len(ha_parts["handles"]) == 0

    pp = live_solved["pallofpress_band"]
    pp_parts = pp["trajectory"][-1]["solvedProps"]["band"]["parts"]
    assert len(pp_parts["strands"]) == 1 and len(pp_parts["handles"]) == 1

    ss = live_solved["splitsquat_band"]
    ss_parts = ss["trajectory"][-1]["solvedProps"]["band"]["parts"]
    assert len(ss_parts["strands"]) == 1 and len(ss_parts["strands"][0]) == 4 and len(ss_parts["handles"]) == 2

    vu = live_solved["vup_band"]
    vu_parts = vu["trajectory"][-1]["solvedProps"]["band"]["parts"]
    assert len(vu_parts["strands"]) == 2 and len(vu_parts.get("cuffs", [])) == 2 and len(vu_parts["handles"]) == 0


def test_back_rack_twist_rotates_bar_yaw(live_solved: dict[str, dict]) -> None:
    res = live_solved["cabletwist_barbell"]
    _assert_passes(res)
    bar_x = Rotation.from_quat(res["trajectory"][-1]["solvedProps"]["bar"]["quaternion"]).apply([1.0, 0.0, 0.0])
    yaw_deg = float(np.degrees(np.arctan2(-bar_x[2], bar_x[0])))
    assert yaw_deg >= 25.0, f"back-racked barbell only yawed {yaw_deg:.1f} deg"


def test_seated_footplates_face_up_toward_the_soles() -> None:
    for stance_name in ("seated_cable_row", "seated_goodmorning_bench", "seated_rowing"):
        st = STANCES[stance_name]
        plates = [o for o in prop_obbs(list(st.static_props), include_frame=True) if "footplate" in o.name]
        assert plates, f"{stance_name} missing footplate"
        sole_sites = [s for s in st.support_sites if s.site.startswith(("heel_sole_", "ball_sole_"))]
        for obb in plates:
            thin_axis = int(np.argmin(obb.half_size))
            face_n = obb.rot[:, thin_axis]
            if face_n[2] > 0.0:
                face_n = -face_n
            assert face_n[1] > 0.0, f"{stance_name}/{obb.name} overhangs downward (normal={face_n.round(3)})"
            for site in sole_sites:
                site_n = np.asarray(site.normal, dtype=np.float64)
                site_n /= np.linalg.norm(site_n)
                assert float(face_n @ site_n) >= 0.99, f"{stance_name}/{obb.name} normal {face_n.round(3)} disagrees with {site.site} {site_n.round(3)}"


@pytest.mark.parametrize("ex_id", [r.id for r in all_recipes()])
def test_catalog_recipe_solves_cleanly(
    live_solved: dict[str, dict], myo_body: MyoBody, recipe_map: dict[str, ExerciseRecipe], ex_id: str
) -> None:
    res = live_solved[ex_id]
    _assert_passes(res)
    _check_archetype_invariants(ex_id, res, myo_body, recipe_map[ex_id])
