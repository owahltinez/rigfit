"""Unified forward-dynamics MuJoCo simulation engine executing any ExerciseRecipe."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from rigfit.biomechanics import (
    HIP_SKIN_BODIES,
    analyze_musculoskeletal_frame,
    braced_form_bounds,
    form_audit,
    form_bounds,
)
from rigfit.equipment import (
    AB_WHEEL_RADIUS,
    BAR_PLATE_RADIUS,
    BAR_SHAFT_HALF_LEN,
    BAR_SHAFT_RADIUS,
    DB_GOBLET_HEAD_RADIUS,
    EZ_BAR_CAMBER_CENTER_Y,
    KB_BELL_RADIUS,
    KB_HANDLE_Y,
    LAT_BAR_BEND_DEG,
    LEG_LEVER_GRIP_X,
    LEG_LEVER_PLATE_X,
    MED_BALL_RADIUS,
    PLATE_RADIUS,
    ROLL_BAR_PLATE_RADIUS,
    SSB_CAMBER_DROP,
    SSB_CAMBER_FWD,
    SSB_HANDLE_OFFSET,
    TRAP_BAR_HANDLE_Y,
    compute_band_parts,
    compute_battle_rope_parts,
    compute_jump_rope_parts,
    compute_machine_parts,
    ez_bar_grip_pose,
    goblet_db_pose,
    hip_db_centre,
    kettlebell_goblet_pose,
    kettlebell_hand_pose,
    leg_lever_bar_pose_render,
    lever_arc_point,
    lever_frame,
    med_ball_centre,
    plate_pose_render,
    prop_obbs,
    prop_signed_distance,
    ring_swing_frame,
    slingshot_parts,
    wrist_roller_parts,
)
from rigfit.musculoskeletal import (
    ARM_JOINT_PREFIXES,
    GRAVITY_M_S2,
    MyoBody,
    mj_to_render_mat,
    mj_to_render_pos,
    render_to_mj_mat,
    render_to_mj_pos,
    unit,
)
from rigfit.recipes import (
    ExerciseRecipe,
    active_sides,
    expand_joint_map,
    expand_joint_names,
    freed_dofs,
)
from rigfit.sim_world import SimWorld, build_sim_world
from rigfit.solver import (
    bench_touch_point,
    finger_styles,
    hip_seat_height,
    resolve_prop_transforms,
    solve_frame,
)
from rigfit.stances import STANCES, StanceProfile, SupportSite
from rigfit.wbc import (
    CONTROL_STEPS,
    ControlTarget,
    WholeBodyController,
    initialize_sim_pose,
    min_jerk,
    min_jerk_rate,
)

# The set-up's first contact impulses are not the lifter's motion: the form brace eases in over them, and binds fully after
FORM_SETTLE_S = 0.1
BRACE_HALF_LEN_M = 0.07  # a free fist's grab bar reaches this far either side of its grip centre
HANDLE_LINE_W = 40.0  # how firmly pressed dumbbells' handles are kept on their line mid-rep
SWING_MIN_M = 0.05  # a support site whose end target is this far from its start one swings there
SWING_SPAN = (0.2, 0.85)  # share of the rep over which a support swings
SPLIT_JUMP_SPAN = (0.53, 0.617)  # brief flight window for a simultaneous bilateral-to-split jerk jump
CATCH_SWITCH_U = 0.88  # rep progress where a clean switches from hand pull to front-shelf rack catch
UNRACK_SWITCH_U = 0.04  # rep progress where a back-rack press-under releases the upper-back shelf mount
SWING_CLEARANCE_M = 0.08  # how far above the higher of its two rests a swinging foot passes
SWING_LIFT = 0.3  # share of a swing spent lifting before the foot moves across, and setting it down after
SWING_W = 160.0  # a swinging foot is led as firmly as the step-up balances: led any softer, it trails its path and catches the box edge
SET_DOWN_M = 0.03  # how far into its surface a landed foot is pressed: set down, it rests there however far the leg reaches
SWING_HIP_DEG, SWING_KNEE_DEG, SWING_ANKLE_DEG = 45.0, 80.0, 15.0  # how far a swinging leg folds, and its toes lift to clear the edge, at mid-swing
SLIDE_SITE_PREFIXES = ("heel_sole", "ball_sole", "heel_lat", "ball_lat", "toe_tip", "instep", "pelvis_bottom")  # soles, foot edges and seats: contacts that stay put, never roll


@dataclass
class SimSnapshot:
    time_s: float
    progress: float
    qpos_human: np.ndarray
    bar_pos_r: np.ndarray | None
    bar_quat_r: list[float] | None
    com_r: np.ndarray
    com_vel_norm: float
    ncon: int
    chest_contact_fn: float
    ext_loads: list[dict[str, Any]]
    rolling_bar_poses_r: dict[str, tuple[np.ndarray, list[float]]] | None = None


def planted_slide_sites(stance: StanceProfile) -> dict[str, np.ndarray]:
    """Supports set down for the whole rep that must not slide, and their surface normals: soles and seats planted through it, palms on the floor."""
    end = stance.active_support_sites(True)
    out = {st.site: unit(np.asarray(st.normal, dtype=np.float64)) for st in stance.support_sites if st in end and st.site.startswith(SLIDE_SITE_PREFIXES)}
    return out | {f"palm_{s}": unit(np.asarray(stance.hand_support_normal, dtype=np.float64)) for s in stance.hand_floor_sides}


def _build_props_list(recipe: ExerciseRecipe, stance: StanceProfile, k: float = 1.0) -> list[dict[str, Any]]:
    """Build unified props list shared by warm-start IK, SimWorld, and Three.js renderer; k scales the racks to the body."""
    props: list[dict[str, Any]] = [dict(p) for p in stance.static_props]
    imp = recipe.implement

    if imp.kind in ("barbell", "smith") and imp.bar_mount == "floor_roll":
        for s in active_sides(imp.sides):
            hpos = getattr(recipe.start_pose, f"hand_pos_{s}_r") or ((0.18 if s == "l" else -0.18), ROLL_BAR_PLATE_RADIUS, 0.40)
            props.append(
                {
                    "type": "rolling_barbell",
                    "id": f"bar_{s}",
                    "side": s,
                    "position": [float(hpos[0]), ROLL_BAR_PLATE_RADIUS, float(hpos[2])],
                    "plateCountPerSide": imp.plate_count,
                    "massKg": 0.5 * imp.mass_kg,
                }
            )
    elif imp.kind in ("barbell", "smith"):
        bpos = list(recipe.start_pose.bar_pos_r or (0.0, 0.90, 0.05))
        if imp.kind == "smith":
            sm_prop: dict[str, Any] = {"type": "smith_frame", "id": "smith_frame", "position": [0.0, 0.0, bpos[2]], "width": k * 1.32, "height": k * 2.15}
            if imp.bar_mount == "feet":
                sm_prop["rotationYDeg"] = 180.0
            props.append(sm_prop)
        elif stance.name == "supine_bench" and recipe.motion.mode == "bench_touch":
            props.append({"type": "rack", "id": "rack", "position": [0.0, 0.0, -0.44], "width": 1.06, "height": 1.18, "jCupHeight": 0.94})
        props.append(
            {
                "type": "barbell",
                "id": "bar",
                "position": bpos,
                "plateCountPerSide": imp.plate_count,
                "massKg": imp.mass_kg,
                "smith": imp.kind == "smith",
                "ssb": imp.bar_mount == "ssb_yoke",
                "legLever": imp.bar_mount == "leg_lever",
            }
        )
        if imp.slingshot:
            props.append({"type": "slingshot", "id": "slingshot"})
    elif imp.kind == "trap_bar":
        bpos = list(recipe.start_pose.bar_pos_r or (0.0, BAR_PLATE_RADIUS, 0.0))
        props.append(
            {
                "type": "trap_bar",
                "id": "bar",
                "position": bpos,
                "plateCountPerSide": imp.plate_count,
                "massKg": imp.mass_kg,
            }
        )
    elif imp.kind == "ez_bar":
        bpos = list(recipe.start_pose.bar_pos_r or (0.0, 0.90, 0.05))
        props.append(
            {
                "type": "ez_bar",
                "id": "bar",
                "position": bpos,
                "plateCountPerSide": imp.plate_count,
                "massKg": imp.mass_kg,
                "grip": imp.grip,
            }
        )
    elif imp.kind == "dumbbell":
        if imp.sides == "goblet":
            att = "hip_db" if stance.name.startswith("floor_bridge") else "goblet"
            spec_db: dict[str, Any] = {"type": "dumbbell", "id": "db_goblet", "attachTo": att, "massKg": imp.mass_kg, "headRadius": DB_GOBLET_HEAD_RADIUS}
            if imp.handle_line in ("arm_axis", "arm_out"):
                spec_db["armAxis"] = imp.handle_line
            props.append(spec_db)
        else:
            for s in active_sides(imp.sides):
                props.append({"type": "dumbbell", "id": f"db_{s}", "attachTo": f"hand_{s}", "massKg": imp.mass_kg})
    elif imp.kind == "kettlebell":
        if imp.sides == "two_hand":
            bpos = list(recipe.start_pose.bar_pos_r or (0.0, KB_BELL_RADIUS, 0.02))
            props.append({"type": "kettlebell", "id": "bar", "position": bpos, "attachTo": "two_hand", "massKg": imp.mass_kg})
        elif imp.sides == "goblet":
            props.append({"type": "kettlebell", "id": "kb_goblet", "attachTo": "goblet", "massKg": imp.mass_kg})
        else:
            att = "rack" if imp.bar_mount == "front_shelf" else "hand"
            for s in active_sides(imp.sides):
                props.append({"type": "kettlebell", "id": f"kb_{s}", "attachTo": f"{att}_{s}", "massKg": imp.mass_kg})
    elif imp.kind == "medicine_ball":
        props.append({"type": "medicine_ball", "id": "med_ball", "attachTo": "hands_ball", "massKg": imp.mass_kg, "radius": MED_BALL_RADIUS})
    elif imp.kind == "band":
        anc = list(imp.cable_anchor_r or (0.18, 0.008, 0.0))
        props.append(
            {
                "type": "band",
                "id": "band",
                "bandMode": imp.band_mode,
                "anchor": anc,
                "sides": imp.sides,
                "massKg": imp.mass_kg,
            }
        )
    elif imp.kind == "plate":
        props.append({"type": "plate", "id": "plate", "massKg": imp.mass_kg, "headRadius": PLATE_RADIUS})
    elif imp.kind == "battle_ropes":
        anc = list(imp.cable_anchor_r or (0.0, 0.08, 1.65))
        props.append({"type": "battle_ropes", "id": "battle_ropes", "anchor": anc, "massKg": imp.mass_kg})
    elif imp.kind == "jump_rope":
        props.append({"type": "jump_rope", "id": "jump_rope", "massKg": imp.mass_kg})
    elif imp.kind == "cable":
        anc = list(imp.cable_anchor_r or (0.0, 2.15, 0.65))
        props.append(
            {
                "type": "cable_tower",
                "id": "cable",
                "anchor": anc,
                "dualPulley": imp.dual_pulley,
                "attachment": imp.attachment,
                "gripBendDeg": LAT_BAR_BEND_DEG if imp.attachment == "lat_bar" else 0.0,
                "sides": imp.sides,
                "massKg": imp.mass_kg,
            }
        )
    elif imp.kind == "machine":
        props.append(
            {
                "type": "gym_machine",
                "id": "machine",
                "machineKind": imp.machine_kind,
                "loadTarget": imp.load_target,
                "massKg": imp.mass_kg,
            }
        )
    if imp.wrist_roller:
        props.append({"type": "wrist_roller", "id": "wrist_roller", "massKg": imp.mass_kg})
    if imp.ab_wheel:
        props.append({"type": "ab_wheel", "id": "bar", "massKg": 0.8, "radius": AB_WHEEL_RADIUS})
    return props


def _shift_linked_props(props_list: list[dict[str, Any]], parent_id: str, shift: np.ndarray) -> None:
    """Shift struts attached to an adjusted pad; floor-standing posts telescope with their base planted."""
    for p in props_list:
        if p.get("adjustWith") != parent_id:
            continue
        pc, phs = np.asarray(p["center"], dtype=np.float64), np.asarray(p["halfSize"], dtype=np.float64)
        s = shift.copy()
        if abs(pc[1] - phs[1]) < 1e-6:
            pc[1] += 0.5 * s[1]
            phs[1] += 0.5 * s[1]
            s[1] = 0.0
        p["center"], p["halfSize"] = (pc + s).tolist(), phs.tolist()


def _fit_adjustable_pads(myo: MyoBody, props_list: list[dict[str, Any]], qpos: np.ndarray) -> None:
    """Slide adjustable pads (e.g. a pulldown's thigh roller) along their axis to rest on the skin."""
    d = mujoco.MjData(myo.model)
    d.qpos[:] = qpos
    mujoco.mj_kinematics(myo.model, d)
    v = mj_to_render_pos(myo.skin.vertices(d))
    arms = {myo.body_id(b) for b in myo.subtree_bodies("humerus_l", "humerus_r")}
    for prop in props_list:
        if prop.get("type") != "machine_pad" or "adjustAxis" not in prop:
            continue
        c_old = np.asarray(prop["center"], dtype=np.float64)
        hs = np.asarray(prop["halfSize"], dtype=np.float64)
        if targets := prop.get("adjustBodies"):
            # Angled arm-support pad: seat along the arm slope clear of the chest and flush under the target skin
            rot = Rotation.from_euler("xyz", np.deg2rad(prop.get("eulerDeg", [0.0, 0.0, 0.0]))).as_matrix()
            u_y, u_z = rot[:, 1], rot[:, 2]
            axis = -u_y
            va = v[np.isin(myo.skin.owner, [myo.body_id(b) for b in targets])]
            uln_mid = 0.5 * (
                mj_to_render_pos(d.xpos[myo.body_id("ulna_l")])
                + mj_to_render_pos(d.xpos[myo.body_id("ulna_r")])
            )
            c = np.array([0.0, float(uln_mid[1]), float(uln_mid[2])]) - 0.05 * u_z
            vt = v[myo.skin.owner == myo.body_id("torso")]
            for _ in range(20):
                loc = (va - c) @ rot
                sel = (np.abs(loc[:, 0]) <= hs[0]) & (np.abs(loc[:, 2]) <= hs[2])
                pts = va[sel] if np.any(sel) else va
                c = c + (float(np.max((pts - c) @ axis)) + 0.002 + hs[1]) * axis
                c[0] = 0.0
                pad_obb = prop_obbs([{**prop, "center": c.tolist()}])[0]
                if float(np.min(prop_signed_distance(vt, pad_obb))) >= 0.001:
                    break
                c = c + 0.006 * u_z
            c[0] = 0.0
            prop["center"] = c.tolist()
            _shift_linked_props(props_list, prop["id"], c - c_old)
            continue
        axis = unit(np.asarray(prop["adjustAxis"], dtype=np.float64))
        c = c_old
        half = float(np.abs(axis) @ hs)
        # Skin under the pad's footprint (the two axes across the adjust direction)
        across = [i for i in range(3) if abs(axis[i]) < 0.5]
        sel = np.all(np.abs(v[:, across] - c[across]) <= hs[across], axis=1)
        t, own = (v[sel] - c) @ axis, myo.skin.owner[sel]
        # Segments reaching it from its near side or ending inside it hold it; skin beyond it (a belly over the thighs) or an arm passing it does not
        spans = {int(b): (float(t[own == b].min()), float(t[own == b].max())) for b in np.unique(own)}
        reach = max((hi for b, (lo, hi) in spans.items() if hi < half or (lo < -half and b not in arms)), default=None)
        if reach is not None:
            shift = (reach + 0.002 + half) * axis
            prop["center"] = (c + shift).tolist()
            t -= reach + 0.002 + half
            _shift_linked_props(props_list, prop["id"], shift)
        if stuck := {int(b) for b in own[np.abs(t) < half]} - arms:
            raise ValueError(f"adjustable pad {prop['id']} left inside the skin of {sorted(myo.model.body(b).name for b in stuck)}")


def _leg_front_z(world: SimWorld, hulls: list[tuple[int, np.ndarray]], bar_y_r: float, half_w: float = BAR_SHAFT_HALF_LEN) -> float | None:
    """Front-most leg hull (renderer z) in the bar's height band across the bar's span, or None if none there: the bar collides with the hulls, not the skin."""
    d = world.data
    v = mj_to_render_pos(np.vstack([lv @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, lv in hulls]))
    band = v[(np.abs(v[:, 1] - bar_y_r) < BAR_SHAFT_RADIUS + 0.005) & (np.abs(v[:, 0]) < half_w)]
    return float(band[:, 2].max()) if len(band) else None


def _capture_snapshot(world: SimWorld, time_s: float, progress: float, ext_loads: list[dict[str, Any]]) -> SimSnapshot:
    nq_h = world.myo.model.nq
    com_mj, vel_mj, _ = world.combined_com_mj()
    chest_fn = 0.0
    if world.has_barbell and world.bar_shaft_geom_id >= 0 and world.thorax_geom_ids:
        chest_fn, _ = world.contact_force_between(world.bar_shaft_geom_id, world.thorax_geom_ids)
    # mj_step leaves the body poses one step behind qpos: read the bar at the instant of the exported body
    d_now = mujoco.MjData(world.model)
    d_now.qpos[:] = world.data.qpos
    mujoco.mj_kinematics(world.model, d_now)
    return SimSnapshot(
        time_s=round(time_s, 4),
        progress=round(progress, 3),
        qpos_human=world.data.qpos[:nq_h].copy(),
        bar_pos_r=world.bar_pos_render(d_now).copy() if world.has_barbell else None,
        bar_quat_r=world.bar_quat_render(d_now) if world.has_barbell else None,
        com_r=mj_to_render_pos(com_mj),
        com_vel_norm=float(np.linalg.norm(vel_mj)),
        ncon=int(world.data.ncon),
        chest_contact_fn=float(chest_fn),
        ext_loads=[dict(x) for x in ext_loads],
        rolling_bar_poses_r=world.rolling_bar_poses_render(d_now) if world.has_rolling_bars else None,
    )


def _export_snapshot_frame(
    myo: MyoBody,
    recipe: ExerciseRecipe,
    stance: StanceProfile,
    props_list: list[dict[str, Any]],
    sites: tuple[SupportSite, ...],
    snap: SimSnapshot,
    held_grips: dict[str, np.ndarray],
    full_biomechanics: bool = True,
) -> dict[str, Any]:
    """Convert a real mj_step SimSnapshot into studio bones, 416 muscles, and solved dynamic props."""
    # The sim's own pose: re-imposing the joint couplings would shift a loaded hand off the bar it holds
    q = snap.qpos_human.copy()
    data = mujoco.MjData(myo.model)
    data.qpos[:] = q
    mujoco.mj_forward(myo.model, data)

    solved_props = resolve_prop_transforms(props_list)
    imp = recipe.implement
    g_l_r = mj_to_render_pos(myo.grip_world("l", data)[0])
    g_r_r = mj_to_render_pos(myo.grip_world("r", data)[0])

    for prop in solved_props.values():
        ptype = prop["type"]
        if ptype in ("barbell", "trap_bar", "ez_bar", "ab_wheel") or (ptype == "kettlebell" and prop["spec"].get("attachTo") == "two_hand"):
            if snap.bar_pos_r is not None and snap.bar_quat_r is not None:
                prop["position"] = [round(float(x), 5) for x in snap.bar_pos_r]
                prop["quaternion"] = list(snap.bar_quat_r)
        elif ptype == "rolling_barbell" and snap.rolling_bar_poses_r is not None:
            s = str(prop["spec"]["side"])
            if s in snap.rolling_bar_poses_r:
                rpos, rquat = snap.rolling_bar_poses_r[s]
                prop["position"] = [round(float(x), 5) for x in rpos]
                prop["quaternion"] = list(rquat)
        elif ptype == "kettlebell":
            att = str(prop["spec"].get("attachTo", ""))
            if att == "goblet":
                pos_mj, rot_r = kettlebell_goblet_pose(myo, data)
            else:
                pos_mj, rot_r = kettlebell_hand_pose(myo, data, att[-1], rack=att.startswith("rack_"))
            prop["position"] = [round(float(x), 5) for x in mj_to_render_pos(pos_mj)]
            prop["quaternion"] = [round(float(x), 5) for x in Rotation.from_matrix(rot_r).as_quat()]
        elif ptype == "dumbbell":
            att = prop["spec"].get("attachTo")
            if att in ("hand_l", "hand_r"):
                side = "l" if att == "hand_l" else "r"
                gpos_mj, grot_mj = myo.grip_world(side, data)
                gpos_r = mj_to_render_pos(gpos_mj)
                # Lock handle and hex-head orientation rigidly to the hand's fitted grip frame
                z_ax = unit(mj_to_render_pos(grot_mj[:, 0]))
                x_ax = unit(mj_to_render_pos(grot_mj[:, 1]))
                y_ax = unit(np.cross(z_ax, x_ax))
                x_ax = unit(np.cross(y_ax, z_ax))
                q_db = Rotation.from_matrix(np.column_stack([x_ax, y_ax, z_ax])).as_quat()
                prop["position"] = [round(float(x), 5) for x in gpos_r]
                prop["quaternion"] = [round(float(x), 5) for x in q_db]
            elif att == "hip_db":
                # Horizontal dumbbell resting across the supine hips, on the skin
                db_pos = mj_to_render_pos(hip_db_centre(myo, data))
                # Align dumbbell local Z along world +X (horizontal across hips)
                q_horiz = Rotation.from_euler("XYZ", [0.0, 90.0, 0.0], degrees=True).as_quat()
                prop["position"] = [round(float(x), 5) for x in db_pos]
                prop["quaternion"] = [round(float(x), 5) for x in q_horiz]
            elif att == "goblet":
                arm_ax = imp.handle_line if imp.handle_line in ("arm_axis", "arm_out") else False
                c_mj, ax_mj = goblet_db_pose(myo, data, arm_axis=arm_ax)
                mid_r = mj_to_render_pos(c_mj)
                if arm_ax:
                    z_r = unit(mj_to_render_pos(ax_mj))
                    x_r = unit(mj_to_render_pos(myo.grip_world("l", data)[0] - myo.grip_world("r", data)[0]))
                    y_r = unit(np.cross(z_r, x_r))
                    q_db = Rotation.from_matrix(np.column_stack([unit(np.cross(y_r, z_r)), y_r, z_r])).as_quat()
                else:
                    q_db = Rotation.from_euler("XYZ", [90.0, 0.0, 0.0], degrees=True).as_quat()
                prop["position"] = [round(float(x), 5) for x in mid_r]
                prop["quaternion"] = [round(float(x), 5) for x in q_db]
        elif ptype == "medicine_ball":
            mid_r = mj_to_render_pos(med_ball_centre(myo, data))
            q_ball = Rotation.from_matrix(mj_to_render_mat(data.xmat[myo.hand_grips["l"].body_id].reshape(3, 3))).as_quat()
            prop["position"] = [round(float(x), 5) for x in mid_r]
            prop["quaternion"] = [round(float(x), 5) for x in q_ball]
        elif ptype == "band":
            prop["parts"] = compute_band_parts(imp, myo, data, props_list)
        elif ptype == "plate":
            c_r, rot_r = plate_pose_render(myo, data)
            prop["position"] = [round(float(x), 5) for x in c_r]
            prop["quaternion"] = [round(float(x), 5) for x in Rotation.from_matrix(rot_r).as_quat()]
        elif ptype == "battle_ropes":
            anc = np.asarray(prop["spec"].get("anchor", [0.0, 0.08, 1.65]), dtype=np.float64)
            pts_br: dict[str, list[float]] = {}
            for s, g_r in (("l", g_l_r), ("r", g_r_r)):
                _, wrot = myo.grip_world(s, data)
                ax_r = unit(mj_to_render_pos(wrot[:, 0]))
                ax_r = ax_r if ax_r[1] >= 0.0 else -ax_r
                sk = "left" if s == "l" else "right"
                pts_br[sk] = [round(float(x), 4) for x in g_r]
                pts_br[f"{sk}Top"] = [round(float(x), 4) for x in (g_r + 0.075 * ax_r)]
                pts_br[f"{sk}Bot"] = [round(float(x), 4) for x in (g_r - 0.075 * ax_r)]
            prop["attachPoints"] = pts_br
            prop["parts"] = compute_battle_rope_parts(g_l_r, g_r_r, anc)
        elif ptype == "jump_rope":
            pts_jr: dict[str, list[float]] = {}
            tips: dict[str, np.ndarray] = {}
            for s, g_r in (("l", g_l_r), ("r", g_r_r)):
                _, wrot = myo.grip_world(s, data)
                ax_r = unit(mj_to_render_pos(wrot[:, 0]))
                if (s == "l" and ax_r[0] < 0.0) or (s == "r" and ax_r[0] > 0.0):
                    ax_r = -ax_r
                sk = "left" if s == "l" else "right"
                pts_jr[sk] = [round(float(x), 4) for x in g_r]
                pts_jr[f"{sk}In"] = [round(float(x), 4) for x in (g_r - 0.055 * ax_r)]
                tips[s] = g_r + 0.068 * ax_r
                pts_jr[f"{sk}Out"] = [round(float(x), 4) for x in tips[s]]
            prop["attachPoints"] = pts_jr
            prop["parts"] = compute_jump_rope_parts(tips["l"], tips["r"], snap.progress)
        elif ptype == "cable_tower":
            if imp.attachment == "ankle_cuff":
                prop["attachPoints"] = {
                    ("left" if s == "l" else "right"): [round(float(x), 4) for x in mj_to_render_pos(myo.landmark_world(f"ankle_back_{s}", data))]
                    for s in active_sides(imp.sides)
                }
            else:
                pts: dict[str, list[float]] = {}
                for s in active_sides(imp.sides):
                    pts["left" if s == "l" else "right"] = [round(float(x), 4) for x in (g_l_r if s == "l" else g_r_r)]
                if imp.attachment == "handle" and (imp.dual_pulley or imp.sides in ("left", "right")):
                    # Export oriented D-handles along each fist's grip axis with stirrup ring pulled toward its pulley
                    anc_base = np.asarray(imp.cable_anchor_r or (0.0, 2.15, 0.65), dtype=np.float64)
                    handles = []
                    for s in active_sides(imp.sides):
                        wpos, wrot = myo.grip_world(s, data)
                        g_r = mj_to_render_pos(wpos)
                        ax_r = mj_to_render_mat(wrot)[:, 0]
                        ax_r = ax_r / max(float(np.linalg.norm(ax_r)), 1e-9)
                        anc_s = np.array([anc_base[0] if s == "l" else -anc_base[0], anc_base[1], anc_base[2]]) if imp.dual_pulley else anc_base
                        d_pul = anc_s - g_r
                        ring_r = g_r + 0.08 * d_pul / max(float(np.linalg.norm(d_pul)), 1e-9)
                        handles.append({
                            "side": "left" if s == "l" else "right",
                            "pos": [round(float(x), 4) for x in g_r],
                            "axis": [round(float(x), 4) for x in ax_r],
                            "ring": [round(float(x), 4) for x in ring_r],
                        })
                    prop["parts"] = {"handles": handles}
                if imp.sides in ("left", "right"):
                    free = "r" if imp.sides == "left" else "l"
                    if free not in stance.hand_floor_sides:
                        # The free fist holds a grab bar when standing beside the tower; far from it (e.g. kickback), it rests on the thigh
                        pos, rot = myo.grip_world(free, data)
                        pos_r = mj_to_render_pos(pos)
                        anc_r = imp.cable_anchor_r or (0.0, 2.15, 0.65)
                        if (
                            abs(float(pos_r[2]) - float(anc_r[2])) < 0.28
                            and abs(float(pos_r[0]) - float(anc_r[0])) < 0.45
                            and (float(anc_r[0]) == 0.0 or float(pos_r[0]) * float(anc_r[0]) > 0.0)
                        ):
                            for k, sgn in (("braceA", -1.0), ("braceB", 1.0)):
                                pts[k] = [round(float(x), 4) for x in mj_to_render_pos(pos + sgn * BRACE_HALF_LEN_M * rot[:, 0])]
                prop["attachPoints"] = pts
        elif ptype == "gym_machine":
            apts = {
                "handL": [round(float(x), 4) for x in g_l_r],
                "handR": [round(float(x), 4) for x in g_r_r],
                "footL": [round(float(x), 4) for x in mj_to_render_pos(myo.landmark_world("ball_sole_l", data))],
                "footR": [round(float(x), 4) for x in mj_to_render_pos(myo.landmark_world("ball_sole_r", data))],
                "shinL": [round(float(x), 4) for x in mj_to_render_pos(myo.landmark_world("shin_low_l", data))],
                "shinR": [round(float(x), 4) for x in mj_to_render_pos(myo.landmark_world("shin_low_r", data))],
                "ankleL": [round(float(x), 4) for x in mj_to_render_pos(myo.landmark_world("ankle_back_l", data))],
                "ankleR": [round(float(x), 4) for x in mj_to_render_pos(myo.landmark_world("ankle_back_r", data))],
                "thighL": [round(float(x), 4) for x in mj_to_render_pos(myo.landmark_world("thigh_dist_l", data))],
                "thighR": [round(float(x), 4) for x in mj_to_render_pos(myo.landmark_world("thigh_dist_r", data))],
                "kneeL": [round(float(x), 4) for x in mj_to_render_pos(myo.landmark_world("knee_front_l", data))],
                "kneeR": [round(float(x), 4) for x in mj_to_render_pos(myo.landmark_world("knee_front_r", data))],
                "shoulder": [round(float(x), 4) for x in mj_to_render_pos(myo.landmark_world("bar_shelf", data))],
                "hipFront": [round(float(x), 4) for x in mj_to_render_pos(myo.landmark_world("pelvis_front", data))],
            }
            prop["attachPoints"] = apts
            parts = compute_machine_parts(imp.machine_kind, myo, data, apts, held_grips, imp.lever_pivot_r, imp.lever_axis_r, imp.sides)
            if parts:
                prop["parts"] = parts
        elif ptype == "slingshot":
            prop["parts"] = slingshot_parts(myo, data)
        elif ptype == "wrist_roller":
            prop["parts"] = wrist_roller_parts(myo, data, snap.progress)
        elif ptype == "rings" and prop["spec"].get("swing"):
            prop["attachPoints"] = {"left": [round(float(x), 4) for x in g_l_r], "right": [round(float(x), 4) for x in g_r_r]}

    # Support contacts derived directly from StanceProfile (filtered by real surface distance inside biomechanics)
    contact_specs: list[dict[str, Any]] = [
        {"kind": "landmark", "landmark": s.site, "normal": list(s.normal), "bilateral": s.bilateral}
        for s in sites
    ]
    if stance.suspended_grip:
        for s in ("l", "r"):
            contact_specs.append({"kind": "grip", "side": s, "normal": [0.0, 1.0, 0.0], "bilateral": True})
    elif stance.hand_floor_sides:
        db_sides = active_sides(imp.sides) if imp.kind == "dumbbell" else ()
        sides = ("l", "r") if (imp.kind == "dumbbell" and imp.sides == "both") else stance.hand_floor_sides
        for s in sides:
            cs: dict[str, Any] = {"kind": "grip", "side": s, "normal": list(stance.hand_support_normal), "bilateral": False}
            if s in db_sides:
                cs["propId"] = f"db_{s}"
            contact_specs.append(cs)
    elif imp.bar_mount == "floor_roll":
        for s in active_sides(imp.sides):
            contact_specs.append({"kind": "grip", "side": s, "normal": [0.0, 1.0, 0.0], "bilateral": False, "propId": f"bar_{s}"})
    elif imp.ab_wheel:
        for s in ("l", "r"):
            contact_specs.append({"kind": "grip", "side": s, "normal": [0.0, 1.0, 0.0], "bilateral": False})
    for s in stance.hand_anchors:
        contact_specs.append({"kind": "grip", "side": s, "normal": [0.0, 1.0, 0.0], "bilateral": True})

    # External loads: real gravity masses + live 3D cable/machine force vectors
    external_loads: list[dict[str, Any]] = list(snap.ext_loads)
    mount_sw = UNRACK_SWITCH_U if imp.end_bar_mount == "hands" else CATCH_SWITCH_U
    mount = imp.mount_at(snap.progress >= mount_sw)
    if imp.kind in ("barbell", "smith", "trap_bar", "ez_bar") and imp.bar_mount != "floor_roll" and imp.mass_kg > 0.0:
        if mount == "back_shelf":
            external_loads.append({"body_id": myo.landmarks["bar_shelf"].body_id, "pos_mj": myo.landmark_world("bar_shelf", data), "massKg": 0.85 * imp.mass_kg, "side": None})
            for s in ("l", "r"):
                external_loads.append({"body_id": myo.hand_grips[s].body_id, "pos_mj": myo.grip_world(s, data)[0], "massKg": 0.075 * imp.mass_kg, "side": s})
        elif mount == "ssb_yoke":
            camber_mj = render_to_mj_pos(np.array([0.0, -SSB_CAMBER_DROP, SSB_CAMBER_FWD]))
            external_loads.append({"body_id": myo.landmarks["bar_shelf"].body_id, "pos_mj": myo.landmark_world("bar_shelf", data) + camber_mj, "massKg": imp.mass_kg, "side": None})
        elif mount == "front_shelf":
            for bid, pt in myo.front_rack_points(render_to_mj_pos(np.asarray(solved_props["bar"]["position"])), data):
                external_loads.append({"body_id": bid, "pos_mj": pt, "massKg": 0.375 * imp.mass_kg, "side": None})
            for s in ("l", "r"):
                external_loads.append({"body_id": myo.hand_grips[s].body_id, "pos_mj": myo.grip_world(s, data)[0], "massKg": 0.125 * imp.mass_kg, "side": s})
        elif mount == "hip_crease":
            external_loads.append({"body_id": myo.landmarks["pelvis_front"].body_id, "pos_mj": myo.landmark_world("pelvis_front", data), "massKg": imp.mass_kg, "side": None})
        elif mount == "zercher":
            for s in ("l", "r"):
                external_loads.append({"body_id": myo.landmarks[f"elbow_crook_{s}"].body_id, "pos_mj": myo.landmark_world(f"elbow_crook_{s}", data), "massKg": 0.5 * imp.mass_kg, "side": None})
        elif mount == "feet":
            for s in ("l", "r"):
                mid = 0.5 * (myo.landmark_world(f"heel_sole_{s}", data) + myo.landmark_world(f"ball_sole_{s}", data))
                external_loads.append({"body_id": myo.landmarks[f"heel_sole_{s}"].body_id, "pos_mj": mid, "massKg": 0.5 * imp.mass_kg, "side": None})
        elif mount == "leg_lever":
            external_loads.append({"body_id": myo.landmarks["ankle_back_r"].body_id, "pos_mj": myo.landmark_world("ankle_back_r", data), "massKg": 0.7 * imp.mass_kg, "side": None})
            external_loads.append({"body_id": myo.hand_grips["r"].body_id, "pos_mj": myo.grip_world("r", data)[0], "massKg": 0.3 * imp.mass_kg, "side": "r"})
        else:
            for s in ("l", "r"):
                hand = myo.grip_world(s, data)[0]
                external_loads.append({"body_id": myo.hand_grips[s].body_id, "pos_mj": hand, "massKg": 0.5 * imp.mass_kg, "side": s})
                if imp.kind == "smith":
                    # Smith rails resist horizontal bar shear with zero vertical force
                    contact_specs.append({"kind": "smith_rail", "side": s, "normal": [0.0, 1.0, 0.0], "bilateral": True})
    elif imp.kind == "dumbbell" and imp.mass_kg > 0.0 and "hip_db" in {p.get("attachTo") for p in props_list}:
        # The dumbbell rests on the hips; the hands only steady it
        external_loads.append({"body_id": myo.bid_pelvis, "pos_mj": hip_db_centre(myo, data), "massKg": imp.mass_kg, "side": None})
    elif imp.kind == "dumbbell" and imp.mass_kg > 0.0:
        sides = active_sides(imp.sides)
        share = 0.5 * imp.mass_kg if imp.sides == "goblet" else imp.mass_kg
        for s in sides:
            external_loads.append({"body_id": myo.hand_grips[s].body_id, "pos_mj": myo.grip_world(s, data)[0], "massKg": share, "side": s})
    elif imp.kind == "kettlebell" and imp.mass_kg > 0.0:
        sides = active_sides(imp.sides)
        share = 0.5 * imp.mass_kg if imp.sides in ("goblet", "two_hand") else imp.mass_kg
        for s in sides:
            at_pt = myo.palm_point(s) if imp.sides == "goblet" else None
            external_loads.append({"body_id": myo.hand_grips[s].body_id, "pos_mj": myo.grip_world(s, data, at_pt)[0], "massKg": share, "side": s})
    elif imp.kind == "medicine_ball" and imp.mass_kg > 0.0:
        for s in ("l", "r"):
            external_loads.append({"body_id": myo.hand_grips[s].body_id, "pos_mj": myo.grip_world(s, data, myo.palm_point(s))[0], "massKg": 0.5 * imp.mass_kg, "side": s})
    elif imp.ab_wheel:
        for s in ("l", "r"):
            external_loads.append({"body_id": myo.hand_grips[s].body_id, "pos_mj": myo.grip_world(s, data)[0], "massKg": 0.4, "side": s})
    elif imp.kind in ("plate", "battle_ropes", "jump_rope") and imp.mass_kg > 0.0:
        for s in ("l", "r"):
            external_loads.append({"body_id": myo.hand_grips[s].body_id, "pos_mj": myo.grip_world(s, data)[0], "massKg": 0.5 * imp.mass_kg, "side": s})

    bio = analyze_musculoskeletal_frame(
        myo,
        q,
        contact_specs,
        external_loads,
        solved_props,
        primary_support=stance.primary_support,
    )
    activations = bio.pop("activations")
    bio["formAudit"] = form_audit(myo, q, recipe)

    def jdeg(name: str) -> float:
        return round(float(np.rad2deg(q[myo.body_hinge_qadrs[myo.body_hinge_idx[name]]])), 2)

    joint_angles_deg = {
        "lumbar_flex_ext": jdeg("flex_extension"),
        "elv_angle_l": jdeg("elv_angle_l"),
        "elv_angle_r": jdeg("elv_angle_r"),
        "shoulder_elv_l": jdeg("shoulder_elv_l"),
        "shoulder_elv_r": jdeg("shoulder_elv_r"),
        "elbow_l": jdeg("elbow_flex_l"),
        "elbow_r": jdeg("elbow_flex_r"),
        "pro_sup_l": jdeg("pro_sup_l"),
        "pro_sup_r": jdeg("pro_sup_r"),
        "hip_l": jdeg("hip_flexion_l"),
        "hip_r": jdeg("hip_flexion_r"),
        "knee_l": jdeg("knee_angle_l"),
        "knee_r": jdeg("knee_angle_r"),
        "ankle_l": jdeg("ankle_angle_l"),
        "ankle_r": jdeg("ankle_angle_r"),
    }

    # The thorax's lean from standing upright, not the head's: a freed neck carries the head apart from it
    tid = myo.body_id("torso")
    up = data.xmat[tid].reshape(3, 3) @ myo.data.xmat[tid].reshape(3, 3).T[:, 2]
    torso_pitch = round(float(np.degrees(np.arccos(np.clip(up[2], -1.0, 1.0)))), 2)

    landmarks_render = {
        lname: [round(float(x), 5) for x in mj_to_render_pos(myo.landmark_world(lname, data))]
        for lname in myo.landmarks
    }

    out: dict[str, Any] = {
        "timeSec": snap.time_s,
        "progress": snap.progress,
        "bones": myo.extract_bone_transforms_render(data),
        "skin": myo.extract_skin_transforms_render(data),
        "muscles": myo.extract_wrapped_muscles_render(data, activations),
        "landmarks": landmarks_render,
        "grips": {"left": [round(float(x), 5) for x in g_l_r], "right": [round(float(x), 5) for x in g_r_r]},
        "jointAnglesDeg": joint_angles_deg,
        "torsoPitchDeg": torso_pitch,
        "solvedProps": solved_props,
        "simState": {
            "comRenderM": [round(float(x), 4) for x in snap.com_r],
            "comVelNormMs": round(snap.com_vel_norm, 4),
            "activeContacts": snap.ncon,
            "barChestContactForceN": round(snap.chest_contact_fn, 1),
        },
    }
    if full_biomechanics:
        out["biomechanics"] = bio
    else:
        out["biomechanics"] = {
            "staticEquilibriumFeasible": bio["staticEquilibriumFeasible"],
            "equilibriumResidualN": bio["equilibriumResidualN"],
            "expectedWeightN": bio["expectedWeightN"],
            "totalSupportForceYN": bio["totalSupportForceYN"],
            "muscleResidualTorqueNormNm": bio["muscleResidualTorqueNormNm"],
            "topActivatedGroups": bio["topActivatedGroups"][:4],
            "collisionAudit": bio["collisionAudit"],
            "formAudit": bio["formAudit"],
        }
    return out


def simulate_recipe(recipe: ExerciseRecipe, myo: MyoBody, draft: bool = False) -> dict[str, Any]:
    """Run real continuous MuJoCo forward dynamics (mj_step + WBC-QP) for ANY ExerciseRecipe."""
    stance = STANCES[recipe.stance]
    # Fingers bent back under a load need their MCP hyperextension; elsewhere MyoFullBody's 0 stop holds them
    # A back rack squeezes the shoulder blades back into the shelf the bar sits on
    myo = myo.freeing(
        freed_dofs(recipe.form)
        + (("mcp_hyperextension",) if "rack" in (*finger_styles(recipe, stance, False), *finger_styles(recipe, stance, True)) else ())
        + (("girdle_retraction",) if recipe.implement.bar_mount in ("back_shelf", "ssb_yoke") else ())
    )
    imp = recipe.implement
    motion = recipe.motion
    idx = myo.body_hinge_idx
    props_list = _build_props_list(recipe, stance, myo.size_ratio)

    # Warm-start initial & end poses via reduced-coordinate IK
    # Adjustable pads (and the struts they slide on) are set to the body once seated, so it takes its pose without them first;
    # a seat, adjusted from below, bears it meanwhile and then comes up or down to meet it
    later = {p["id"] for p in props_list if "adjustAxis" in p and (p["adjustAxis"][1] > -0.5 or "adjustBodies" in p)}
    fixed_props = [p for p in props_list if p["id"] not in later and p.get("adjustWith") not in later]
    ik_iters = 140 if (len(stance.hand_floor_sides) == 2 and stance.com_sites) else 100
    res_st = solve_frame(myo, recipe, stance, recipe.start_pose, fixed_props, is_end=False, max_iters=ik_iters)
    if any("adjustAxis" in p for p in props_list):
        _fit_adjustable_pads(myo, props_list, res_st.qpos)
        # From the seated pose: a fresh guess sunk into a raised seat is pushed out the wrong way, up a backrest
        res_st = solve_frame(myo, recipe, stance, recipe.start_pose, props_list, is_end=False, max_iters=ik_iters, q_init=res_st.qpos)

    # Reuse one scratch MjData across pre-sim kinematics queries
    d_scratch = mujoco.MjData(myo.model)
    d_scratch.qpos[:] = res_st.qpos
    mujoco.mj_forward(myo.model, d_scratch)

    # Snap world anchors to solved start pose, clamping vertical drift above declarative seat/pad surface
    site_by_name = {s.site: s for s in stance.support_sites}
    world_anchor_targets: list[tuple[str, np.ndarray]] = []
    lift = 0.0
    if "pelvis_bottom" in stance.world_anchors and "pelvis_bottom" in site_by_name:
        # Opening the hips presses the thighs into the seat: lift the body as far as the planned end angles need
        q_en = res_st.qpos.copy()
        st_deg = expand_joint_map(recipe.start_pose.joints)
        for jn, deg in expand_joint_map(recipe.end_pose.joints).items():
            if jn.startswith(("hip_flexion", "knee_angle")) and jn in myo.joint_ids:
                adr = myo.model.jnt_qposadr[myo.joint_ids[jn]]
                # Only the planned change moves the legs: the solved start may sit off its authored angles
                q_en[adr] = q_en[adr] + np.deg2rad(deg - st_deg[jn]) if jn in st_deg else np.deg2rad(deg)
        myo.apply_couplings(q_en)
        h_st, h_en = (hip_seat_height(myo, q, props_list, site_by_name["pelvis_bottom"]) for q in (res_st.qpos, q_en))
        lift = max(0.0, h_st - h_en) if np.isfinite(h_st) and np.isfinite(h_en) else 0.0
        # The seat caps the lifted hip skin (the bone landmark's height over it varies by body); the body moves as one
        if np.isfinite(h_st) and h_st + lift > 0.015:
            lift = 0.005 - h_st
    anchor_shift_mm: dict[str, float] = {}
    for lname in stance.world_anchors:
        world_anchor_targets.append((lname, mj_to_render_pos(myo.landmark_world(lname, d_scratch)) + np.array([0.0, lift, 0.0])))
        anchor_shift_mm[lname] = round(abs(lift) * 1000.0, 1)

    # The anchors pin the body where it starts, so the end pose is solved under the same pins (unless a support places them)
    if imp.kind == "smith":
        # The Smith track runs where the start pose rests the bar: the end pose must leave it there
        bp_init_r = np.asarray(res_st.solved_props["bar"]["position"], dtype=np.float64)
        for p in props_list:
            if p["type"] == "smith_frame":
                p["position"][2] = float(bp_init_r[2])
            elif p["type"] == "barbell":
                p["position"] = [0.0, float(bp_init_r[1]), float(bp_init_r[2])]

    end_sites = {s.site for s in stance.active_support_sites(True)}
    held = [(lname, p) for lname, p in world_anchor_targets if lname not in end_sites]
    # A support planted through the rep stays where the start pose put it: the sim holds it there
    planted = [st for st in stance.support_sites if st in stance.active_support_sites(True)]
    held += [(st.site, mj_to_render_pos(myo.landmark_world(st.site, d_scratch))) for st in planted if st.site not in dict(held)]
    # A planted foot keeps its orientation too: one site on it (a toe pad) leaves it free to turn about that point
    planted_feet = sorted({myo.model.body(myo.landmarks[st.site].body_id).name for st in planted} & set(stance.support_bodies))
    held_rot = {b: d_scratch.xmat[myo.body_id(b)].reshape(3, 3).copy() for b in planted_feet if b.startswith(("calcn_", "toes_"))}
    end_pose = recipe.end_pose
    # A hand the start pose planted on the floor, a floor dumbbell, or a machine handle stays there, turned as it was
    for s in (s for s in (*stance.hand_floor_sides, *stance.hand_anchors) if getattr(recipe.start_pose, f"hand_pos_{s}_r") is not None):
        held_rot[myo.hand_grips[s].body_name] = d_scratch.xmat[myo.hand_grips[s].body_id].reshape(3, 3).copy()
        at_pt = None if (s in stance.hand_anchors or (imp.kind == "dumbbell" and s in active_sides(imp.sides))) else myo.palm_point(s)
        end_pose = replace(end_pose, **{f"hand_pos_{s}_r": tuple(float(x) for x in mj_to_render_pos(myo.grip_world(s, d_scratch, at_pt)[0]))})
    if imp.lever_pivot_r is not None or ring_swing_frame(props_list, "l") is not None:
        # A rigid lever or swinging ring carries each handle around the circle it starts on
        on_arc: dict[str, tuple[float, float, float]] = {}
        for s, h in (("l", end_pose.hand_pos_l_r), ("r", end_pose.hand_pos_r_r)):
            if h is not None:
                piv, u = lever_frame(imp.lever_pivot_r, imp.lever_axis_r, s) if imp.lever_pivot_r is not None else ring_swing_frame(props_list, s)
                d0, d1 = mj_to_render_pos(myo.grip_world(s, d_scratch)[0]) - piv, np.asarray(h) - piv
                p = piv + (d0 @ u) * u + np.linalg.norm(d0 - (d0 @ u) * u) * unit(d1 - (d1 @ u) * u)
                on_arc[s] = tuple(float(x) for x in p)
        end_pose = replace(end_pose, hand_pos_l_r=on_arc.get("l", end_pose.hand_pos_l_r), hand_pos_r_r=on_arc.get("r", end_pose.hand_pos_r_r))
    res_en = solve_frame(myo, recipe, stance, end_pose, props_list, is_end=True, max_iters=ik_iters, held=held, held_rot=held_rot)
    mid_is_end = imp.bar_mount != "hands" and imp.end_bar_mount == "hands"
    res_mid = (
        solve_frame(myo, recipe, stance, recipe.mid_pose, props_list, is_end=mid_is_end, max_iters=ik_iters, held=held, held_rot=held_rot)
        if recipe.mid_pose is not None
        else None
    )

    def _bar_grip_pairs(res_frame: Any, mount: str) -> tuple[dict[str, list[tuple[np.ndarray, np.ndarray]]], list[float] | None]:
        d_init = mujoco.MjData(myo.model)
        d_init.qpos[:] = res_frame.qpos
        mujoco.mj_kinematics(myo.model, d_init)
        is_leg_lever = mount == "leg_lever"
        bar0 = np.asarray(res_frame.solved_props["bar"]["position"], dtype=np.float64)
        quat_r = res_frame.solved_props["bar"]["quaternion"] if (imp.kind == "ez_bar" or is_leg_lever or mount in ("back_shelf", "ssb_yoke")) else None
        r_bar0 = Rotation.from_quat(quat_r).as_matrix() if quat_r is not None else np.eye(3)
        pairs: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for s in (active_sides(imp.sides) if is_leg_lever else ("l", "r")):
            hg = myo.hand_grips[s]
            r_h, p_h = d_init.xmat[hg.body_id].reshape(3, 3), d_init.xpos[hg.body_id]
            if imp.kind == "ez_bar":
                off = ez_bar_grip_pose(imp.grip_offset, s)[0]
            elif is_leg_lever:
                off = np.array([LEG_LEVER_GRIP_X, 0.0, 0.0])
            elif mount == "ssb_yoke":
                hx, hy, hz = SSB_HANDLE_OFFSET
                off = np.array([hx if s == "l" else -hx, hy, hz])
            else:
                y_off = TRAP_BAR_HANDLE_Y if imp.kind == "trap_bar" else (KB_HANDLE_Y if imp.kind == "kettlebell" else 0.0)
                off = np.array([imp.grip_offset if s == "l" else -imp.grip_offset, y_off, 0.0])
            centre = bar0 + r_bar0 @ off if mount == "front_shelf" else mj_to_render_pos(p_h + r_h @ hg.local_pos)
            pts = (
                [hg.local_pos]
                if is_leg_lever
                else (
                    [hg.local_pos + 0.03 * hg.local_rot[:, 0], hg.local_pos - 0.03 * hg.local_rot[:, 0]]
                    if (imp.kind == "kettlebell" or imp.ab_wheel or (mount == "hands" and end_mount != imp.bar_mount))
                    else [hg.local_pos + 0.03 * hg.local_rot[:, 0], hg.local_pos - 0.03 * hg.local_rot[:, 0], hg.local_pos + 0.03 * hg.local_rot[:, 1]]
                )
            )
            pairs[s] = [(pt, off + r_bar0.T @ (mj_to_render_pos(p_h + r_h @ pt) - centre)) for pt in pts]
        return pairs, quat_r

    axis_sign = {s: 1.0 if float(myo.grip_world(s, d_scratch)[1][0, 0]) >= 0.0 else -1.0 for s in ("l", "r")}
    grip_pairs = None
    catch_grip_pairs = None
    mount_local = None
    mount_site = {"back_shelf": ("bar_shelf_site", "bar_shelf"), "ssb_yoke": ("bar_shelf_site", "bar_shelf"), "hip_crease": ("hip_crease_site", "pelvis_front")}
    end_mount = imp.mount_at(True)
    mount_frame = res_en if (end_mount != imp.bar_mount and end_mount in (*mount_site, "front_shelf")) else res_st
    active_mount = end_mount if (end_mount != imp.bar_mount and end_mount in (*mount_site, "front_shelf")) else imp.bar_mount
    if imp.kind in ("barbell", "smith") and (active_mount in mount_site or active_mount in ("front_shelf", "zercher", "feet", "leg_lever")):
        d_m = mujoco.MjData(myo.model)
        d_m.qpos[:] = mount_frame.qpos
        mujoco.mj_kinematics(myo.model, d_m)
        bar0_mj = render_to_mj_pos(np.asarray(mount_frame.solved_props["bar"]["position"], dtype=np.float64))
        if active_mount == "leg_lever":
            bar0_r = np.asarray(mount_frame.solved_props["bar"]["position"], dtype=np.float64)
            r_bar_r = Rotation.from_quat(mount_frame.solved_props["bar"]["quaternion"]).as_matrix()
            r_bar_mj = render_to_mj_mat(r_bar_r)
            bid = myo.body_id("calcn_r")
            r_b, p_b = d_m.xmat[bid].reshape(3, 3), d_m.xpos[bid]
            # Rest the shaft on the outer foot (calcn_r) right before the distal plate
            calcn_v_r = mj_to_render_pos(myo.skin.vertices(d_m)[myo.skin.owner == bid])
            foot_x = float(np.clip(np.median((calcn_v_r - bar0_r) @ r_bar_r[:, 0]), 0.38, LEG_LEVER_PLATE_X - 0.06))
            rest_loc = render_to_mj_pos(np.array([foot_x, 0.0, 0.0]))
            mount_local = {"leg_lever_site": ("calcn_r", r_b.T @ ((bar0_mj + r_bar_mj @ rest_loc) - p_b), rest_loc)}
        else:
            if active_mount == "front_shelf":
                pts = [(f"front_shelf_site_{s}", bid, pt) for s, (bid, pt) in zip(("l", "r"), myo.front_rack_points(bar0_mj, d_m))]
            elif active_mount == "zercher":
                pts = [(f"zercher_site_{s}", myo.landmarks[f"elbow_crook_{s}"].body_id, bar0_mj + render_to_mj_pos(np.array([sgn * imp.grip_offset, 0.0, 0.0]))) for s, sgn in (("l", 1.0), ("r", -1.0))]
            elif active_mount == "feet":
                pts = [(f"foot_bar_site_{s}", myo.landmarks[f"heel_sole_{s}"].body_id, bar0_mj + render_to_mj_pos(np.array([sgn * 0.14, 0.0, 0.0]))) for s, sgn in (("l", 1.0), ("r", -1.0))]
            else:
                site, lname = mount_site[active_mount]
                pts = [(site, myo.landmarks[lname].body_id, bar0_mj)]
            mount_local = {}
            for site, bid, pt in pts:
                r_b, p_b = d_m.xmat[bid].reshape(3, 3), d_m.xpos[bid]
                mount_local[site] = (myo.model.body(bid).name, r_b.T @ (pt - p_b), pt - bar0_mj)
    bar_init_quat_r: list[float] | None = None
    if "bar" in res_st.solved_props and (
        imp.bar_mount == "hands" or imp.ab_wheel or (imp.kind in ("barbell", "smith", "trap_bar", "ez_bar", "kettlebell") and imp.bar_mount not in ("zercher", "feet"))
    ):
        # Hold the bar as the start pose grips it: a free bar would roll into the unwrapped thumb, a hand would roll on a Smith bar
        grip_pairs, bar_init_quat_r = _bar_grip_pairs(res_en if motion.mode == "bench_touch" else res_st, imp.bar_mount)
        if end_mount != imp.bar_mount and end_mount == "front_shelf":
            catch_grip_pairs, _ = _bar_grip_pairs(res_en, end_mount)
    elif imp.kind == "barbell" and imp.bar_mount == "floor_roll":
        grip_pairs = {}
        for s in active_sides(imp.sides):
            hg = myo.hand_grips[s]
            r_h, p_h = d_scratch.xmat[hg.body_id].reshape(3, 3), d_scratch.xpos[hg.body_id]
            centre = mj_to_render_pos(p_h + r_h @ hg.local_pos)
            pts = [hg.local_pos + 0.03 * hg.local_rot[:, 0], hg.local_pos - 0.03 * hg.local_rot[:, 0]]
            grip_pairs[s] = [(pt, mj_to_render_pos(p_h + r_h @ pt) - centre) for pt in pts]
    hull_qpos = [res_st.qpos, res_en.qpos]  # bench_touch: the start pose is the chest touch the hulls must match
    is_bench_touch = motion.mode == "bench_touch"
    world = build_sim_world(
        myo, recipe, stance, props_list, world_anchor_targets, hull_qpos, axis_sign, grip_pairs, mount_local, res_en.qpos if is_bench_touch else None, catch_grip_pairs
    )
    ctrl = WholeBodyController(world)
    q_catch_fingers = res_en.qpos.copy() if catch_grip_pairs is not None else None

    q_st_h = res_st.qpos[myo.body_hinge_qadrs].copy()
    q_en_h = res_en.qpos[myo.body_hinge_qadrs].copy()
    q_mid_h = res_mid.qpos[myo.body_hinge_qadrs].copy() if res_mid is not None else None
    if motion.mode == "calf_raise":
        en_j = expand_joint_map(recipe.end_pose.joints)
        for jn in ("ankle_angle_l", "ankle_angle_r"):
            if jn in en_j and jn in idx:
                q_en_h[idx[jn]] = np.deg2rad(en_j[jn])

    initialize_sim_pose(
        world,
        res_en.qpos if is_bench_touch else res_st.qpos,
        finger_styles=finger_styles(recipe, stance),
        drop_to_floor=stance.drop_to_floor,
        floor_bodies=stance.floor_bodies,
        floor_target_z=stance.floor_target_z,
        bar_quat_r=bar_init_quat_r,
    )
    world.hold_levers()
    world.plant_palms()

    r_pel_st = mj_to_render_mat(world.data.xmat[ctrl.bid_pelvis].reshape(3, 3) @ ctrl.r_pelvis_stand.T)
    d_scratch.qpos[:] = res_en.qpos
    mujoco.mj_forward(myo.model, d_scratch)
    r_pel_en = mj_to_render_mat(d_scratch.xmat[ctrl.bid_pelvis].reshape(3, 3) @ ctrl.r_pelvis_stand.T)
    r_pel_mid: np.ndarray | None = None
    if res_mid is not None:
        d_scratch.qpos[:] = res_mid.qpos
        mujoco.mj_forward(myo.model, d_scratch)
        r_pel_mid = mj_to_render_mat(d_scratch.xmat[ctrl.bid_pelvis].reshape(3, 3) @ ctrl.r_pelvis_stand.T)
        d_scratch.qpos[:] = res_en.qpos
        mujoco.mj_forward(myo.model, d_scratch)
    h_en_l, r_en_l = myo.grip_world("l", d_scratch)
    h_en_l = mj_to_render_pos(h_en_l)
    p_en_r = mj_to_render_pos(r_en_l[:, 1])
    h_en_r = mj_to_render_pos(myo.grip_world("r", d_scratch)[0])
    if is_bench_touch:
        r_pel_st, r_pel_en = r_pel_en, r_pel_st

    d_scratch.qpos[:] = world.data.qpos[: myo.model.nq]
    mujoco.mj_forward(myo.model, d_scratch)
    h_st_l, r_st_l = myo.grip_world("l", d_scratch)
    h_st_l = mj_to_render_pos(h_st_l)
    p_st_r = mj_to_render_pos(r_st_l[:, 1])
    h_st_r = mj_to_render_pos(myo.grip_world("r", d_scratch)[0])
    # A bar turning over onto upward palms overhead, a pitched EZ bar, or a wrist curl needs lighter shaft-spin damping
    wrist_roll = any(k.startswith("flexion") for r in recipe.reach.values() for k in r) or imp.end_bar_mount == "front_shelf"
    bar_roll_w = (
        0.0
        if world.is_kettlebell or imp.bar_mount == "leg_lever" or imp.ab_wheel or (world.has_barbell and not world.is_smith and not world.is_ez_bar and wrist_roll)
        else (
            3.0
            if world.is_ez_bar
            else (6.0 if (world.has_barbell and not world.is_smith and p_st_r[2] < -0.5 and p_en_r[1] > 0.3 and p_en_r[2] > 0.3) else None)
        )
    )
    chin_st = float(mj_to_render_pos(myo.landmark_world("chin", d_scratch))[1])

    com_xy_mj: np.ndarray | None = None
    if stance.suspended_grip and not stance.support_sites:
        com_xy_mj = np.array([0.0, 0.0], dtype=np.float64)
    elif stance.com_sites and motion.com_w > 0.0:
        # The start pose's IK balanced the CoM over its supports under the loads it starts with; hold it there as their pull changes
        com_xy_mj = world.combined_com_mj()[0][:2].copy()

    bar_st_r = world.bar_pos_render().copy() if world.has_barbell else np.zeros(3)
    bar_mid_r = (
        np.asarray(res_mid.solved_props["bar"]["position"], dtype=np.float64)
        if world.has_barbell and res_mid is not None and "bar" in res_mid.solved_props
        else None
    )
    bar_en_r = (
        np.asarray(res_en.solved_props["bar"]["position"], dtype=np.float64)
        if world.has_barbell and "bar" in res_en.solved_props
        else bar_st_r.copy()
    )
    bar_top_r = bar_st_r.copy()
    bar_bot_r = bar_st_r.copy()
    if is_bench_touch and world.has_barbell:
        sh0 = mj_to_render_pos(d_scratch.xpos[myo.body_id("humerus_l")])
        # A free bar locks out over the shoulders; a Smith bar locks out on its track, where the lockout pose holds it
        bar_top_r = bar_st_r.copy() if world.is_smith else np.array([0.0, bar_st_r[1] + 0.025 * myo.size_ratio, sh0[2] + 0.005])
        # The descent aims the bar's centre at the chest skin of the touch pose (the hulls' shape), so the chest, not the plan, stops it
        d_touch = mujoco.MjData(myo.model)
        d_touch.qpos[:] = res_st.qpos
        mujoco.mj_kinematics(myo.model, d_touch)
        y_chest, z_touch = bench_touch_point(myo, d_touch, motion.touch_footward_m)
        dip_y = float((Rotation.from_quat(bar_init_quat_r).as_matrix() @ np.array([0.0, EZ_BAR_CAMBER_CENTER_Y, 0.0]))[1]) if (world.is_ez_bar and bar_init_quat_r is not None) else 0.0
        bar_bot_r = np.array([0.0, y_chest - dip_y, z_touch])

    is_elliptical = imp.machine_kind == "elliptical"
    is_bike = imp.machine_kind == "stationary_bike"
    has_pedals = is_elliptical or is_bike
    is_rower = imp.machine_kind in ("rowing_erg", "rowing_cable")
    is_moving_machine = has_pedals or is_rower
    w_q = np.full(len(idx), 7.5, dtype=np.float64)
    w_q[idx["flex_extension"]] = 14.0
    w_q[idx["lat_bending"]] = 10.0
    w_q[idx["axial_rotation"]] = 10.0
    if com_xy_mj is not None and not has_pedals:
        for sfx in ("l", "r"):
            w_q[idx[f"ankle_angle_{sfx}"]] = 1.6
    if is_bench_touch and not world.is_smith:
        # On a free bar the arms follow the bar while wrist deviation stays braced; recipe stiff_joints can still override
        for sfx in ("l", "r"):
            for jn in (*ARM_JOINT_PREFIXES, "flexion"):
                w_q[idx[f"{jn}_{sfx}"]] = 1.6
    for jn in expand_joint_names(motion.stiff_joints):
        if jn in idx:
            w_q[idx[jn]] = 34.0
    for jn in expand_joint_names(motion.soft_joints):
        if jn in idx:
            w_q[idx[jn]] = 2.0
    if is_bench_touch and world.is_smith:
        # A Smith bar's rails dictate the arm path and keep the wrists set
        for sfx in ("l", "r"):
            for jn in ARM_JOINT_PREFIXES:
                w_q[idx[f"{jn}_{sfx}"]] = 1.6

    f_idx, f_lo, f_hi = form_bounds(myo, recipe)
    _, b_lo, b_hi = braced_form_bounds(myo, recipe)
    form_brace = (f_idx, np.deg2rad(b_lo), np.deg2rad(b_hi)) if len(f_idx) else None

    z_pel_st = float(world.data.xpos[myo.bid_pelvis][2])
    k = myo.size_ratio
    # The pelvis rises or sinks as far as the end pose has it: a set drop of its own would fight the joints the end pose solved
    z_pel_en = z_pel_st + float(res_en.qpos[2] - res_st.qpos[2])
    z_pel_mid = z_pel_st + float(res_mid.qpos[2] - res_st.qpos[2]) if res_mid is not None else None
    dt = 0.002

    if is_bench_touch:
        n_steps = 1250
        sample_steps = {700: 0.0, 815: 0.25, 905: 0.50, 1000: 0.75, 1245: 1.0}
    else:
        t_settle = max(stance.t_settle, 0.42 if (world.has_barbell and imp.bar_mount in ("back_shelf", "ssb_yoke")) else 0.0)
        t_move = max(0.84, motion.duration_s - 0.68)
        t_hold = max(stance.t_hold, 0.95 if end_mount == "front_shelf" else 0.0)
        t_total = t_settle + t_move + t_hold
        n_steps = round(t_total / dt) + 1
        sample_steps = {
            round((t_settle - 0.01) / dt): 0.0,
            round((t_settle + 0.28 * t_move) / dt): 0.25,
            round((t_settle + 0.52 * t_move) / dt): 0.50,
            round((t_settle + 0.76 * t_move) / dt): 0.75,
            n_steps - 2: 1.0,
        }

    leg_bids = {myo.body_id(b) for b in ("femur_l", "femur_r", "tibia_l", "tibia_r")}
    m_w = world.model
    leg_hulls = [
        (g, m_w.mesh_vert[m_w.mesh_vertadr[m_w.geom_dataid[g]] : m_w.mesh_vertadr[m_w.geom_dataid[g]] + m_w.mesh_vertnum[m_w.geom_dataid[g]]])
        for g in range(m_w.ngeom)
        if m_w.geom_bodyid[g] in leg_bids and m_w.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m_w.geom(g).name.startswith("skin_")
    ]
    # A support that moves to a new place (a trailing foot stepping up) swings there clear of what it steps over
    d_end = mujoco.MjData(myo.model)
    d_end.qpos[:] = res_en.qpos
    mujoco.mj_kinematics(myo.model, d_end)
    end_targets = {st.site: np.asarray(st.target) for st in stance.active_support_sites(True)}
    moved = [] if is_moving_machine else [st.site for st in stance.support_sites if st.site in end_targets and np.linalg.norm(end_targets[st.site] - np.asarray(st.target)) > SWING_MIN_M]
    swing_bodies = {myo.model.body(myo.landmarks[n].body_id).name for n in moved}
    swing_bodies |= {b.replace("calcn", "toes") for b in swing_bodies} | {b.replace("toes", "calcn") for b in swing_bodies}
    # The whole moving foot swings, heel to toe tip: it keeps its own track, lifts its toes off rather than pivoting on them, and lands flat
    swing_sides = sorted({b[-1] for b in swing_bodies})
    two_step_split = len(swing_sides) == 2
    swings = [
        (n, mj_to_render_pos(myo.landmark_world(n, d_scratch)), mj_to_render_pos(myo.landmark_world(n, d_end)))
        for side in swing_sides
        for n in (f"heel_sole_{side}", f"ball_sole_{side}", f"toe_tip_{side}")
    ]
    ped_sites = {
        s: [(n, mj_to_render_pos(myo.landmark_world(n, d_scratch)), mj_to_render_pos(myo.landmark_world(n, d_end))) for n in (f"heel_sole_{s}", f"ball_sole_{s}", f"toe_tip_{s}")]
        for s in ("l", "r")
    } if has_pedals else {}
    seat_sites = (
        mj_to_render_pos(myo.landmark_world("pelvis_bottom", d_scratch)),
        mj_to_render_pos(myo.landmark_world("pelvis_bottom", d_end)),
    ) if is_rower else None

    def pedal_offset(p0: np.ndarray, p1: np.ndarray, s_p: float, ds_p: float, side: str) -> tuple[np.ndarray, np.ndarray]:
        if not is_bike:
            arc_h = 0.015 if side == "l" else -0.015
            return (
                np.array([0.0, s_p * (p1[1] - p0[1]) + arc_h * np.sin(np.pi * s_p), s_p * (p1[2] - p0[2])]),
                ds_p * np.array([0.0, (p1[1] - p0[1]) + arc_h * np.pi * np.cos(np.pi * s_p), p1[2] - p0[2]]),
            )
        ry, rz = 0.5 * (p0[1] - p1[1]), 0.5 * (p0[2] - p1[2])
        a, da = np.pi * s_p, np.pi * ds_p
        ca, sa = np.cos(a), np.sin(a)
        return (
            np.array([0.0, (ry * ca - rz * sa) - ry, (ry * sa + rz * ca) - rz]),
            da * np.array([0.0, -ry * sa - rz * ca, ry * ca - rz * sa]),
        )
    # The weight moves over the foot that stays before the other lifts off, then onto both feet, to where the end pose balances it
    mujoco.mj_comPos(myo.model, d_end)
    chin_en_suspended = float(mj_to_render_pos(myo.landmark_world("chin", d_end))[1])
    chin_mid_suspended: float | None = None
    com_lead_mj = d_end.subtree_com[1, :2] - d_scratch.subtree_com[1, :2]
    com_mid_mj: np.ndarray | None = None
    if res_mid is not None:
        d_mid = mujoco.MjData(myo.model)
        d_mid.qpos[:] = res_mid.qpos
        mujoco.mj_kinematics(myo.model, d_mid)
        if stance.suspended_grip:
            chin_mid_suspended = float(mj_to_render_pos(myo.landmark_world("chin", d_mid))[1])
        else:
            mujoco.mj_comPos(myo.model, d_mid)
            com_mid_mj = d_mid.subtree_com[1, :2].copy()
    com_lift_mj = np.zeros(2)
    m_h = float(world.model.body_subtreemass[1])
    com_en_comb_mj = (
        (m_h * d_end.subtree_com[1, :2] + world.bar_mass_kg * render_to_mj_pos(bar_en_r)[:2]) / (m_h + world.bar_mass_kg)
        if world.has_barbell and world.bar_mass_kg > 0.0
        else d_end.subtree_com[1, :2]
    )
    if com_mid_mj is not None and world.has_barbell and world.bar_mass_kg > 0.0 and bar_mid_r is not None:
        com_mid_mj = (m_h * com_mid_mj + world.bar_mass_kg * render_to_mj_pos(bar_mid_r)[:2]) / (m_h + world.bar_mass_kg)
    if com_xy_mj is not None and world.has_barbell and recipe.start_pose.bar_pos_r is not None and recipe.start_pose.bar_pos_r[1] <= BAR_PLATE_RADIUS:
        # The plates carry a bar on the floor, so no balance holds the start's CoM with it: the pull brings it to where the end pose balances it
        com_lift_mj = com_en_comb_mj - com_xy_mj
    leg_front: float | None = None
    snaps: dict[int, SimSnapshot] = {}
    max_chest_fn = 0.0
    form_qadrs = myo.body_hinge_qadrs[f_idx]
    max_form_excess, max_form_joint = 0.0, None
    min_behind_head_mm = 1e9
    active_hand_sides = active_sides(imp.sides)
    shift0: np.ndarray | None = None
    slide_sites = planted_slide_sites(stance)
    palm_sites = {s: n for s, n in slide_sites.items() if s.startswith("palm_")}
    # The bones whose skin bears each planted site: a seat bears the hips' skin wherever it meets it, buttocks or thighs
    skin_sites = {
        s: {myo.body_id(b) for b in HIP_SKIN_BODIES} if s == "pelvis_bottom" else {myo.landmarks[s].body_id} for s in slide_sites if s not in palm_sites
    }
    skin_body_ids = {bid for bids in skin_sites.values() for bid in bids}
    slide0: dict[str, np.ndarray] = {}
    slip: dict[str, np.ndarray] = {}
    max_slide = dict.fromkeys(slide_sites, 0.0)
    rv_pel = Rotation.from_matrix(r_pel_en @ r_pel_st.T).as_rotvec()
    rv_pel_1 = Rotation.from_matrix(r_pel_mid @ r_pel_st.T).as_rotvec() if r_pel_mid is not None else None
    rv_pel_2 = Rotation.from_matrix(r_pel_en @ r_pel_mid.T).as_rotvec() if r_pel_mid is not None else None

    for step in range(n_steps):
        t = step * dt
        if has_pedals:
            s_ped = 0.0 if t < t_settle else (min_jerk((t - t_settle) / t_move) if t < t_settle + t_move else 1.0)
            ds_ped = min_jerk_rate((t - t_settle) / t_move) / t_move if t_settle < t < t_settle + t_move else 0.0
            for side in ("l", "r"):
                _, p0_b, p1_b = ped_sites[side][1]
                off_b, vel_b = pedal_offset(p0_b, p1_b, s_ped, ds_ped, side)
                world.data.ctrl[world.pedal_act_ids[(side, "y")]] = off_b[1] + 0.045 * vel_b[1]
                world.data.ctrl[world.pedal_act_ids[(side, "z")]] = off_b[2] + 0.045 * vel_b[2]
        elif is_rower and seat_sites is not None:
            s_seat = 0.0 if t < t_settle else (min_jerk((t - t_settle) / t_move) if t < t_settle + t_move else 1.0)
            ds_seat = min_jerk_rate((t - t_settle) / t_move) / t_move if t_settle < t < t_settle + t_move else 0.0
            dz = s_seat * (seat_sites[1][2] - seat_sites[0][2])
            vz = ds_seat * (seat_sites[1][2] - seat_sites[0][2])
            world.data.ctrl[world.seat_act_id] = dz + 0.045 * vz
        qfrc_ext, cur_loads = world.evaluate_external_forces()

        if is_bench_touch and 1.10 <= t <= 1.41 and world.has_barbell and world.bar_shaft_geom_id >= 0:
            fn, _ = world.contact_force_between(world.bar_shaft_geom_id, world.thorax_geom_ids)
            max_chest_fn = max(max_chest_fn, fn)

        if step % CONTROL_STEPS == 0:
            com_xy_step = com_xy_mj
            if com_xy_mj is not None and cur_loads:
                m_g = float(world.model.body_subtreemass[1]) * GRAVITY_M_S2
                shift = np.zeros(2, dtype=np.float64)
                for ld in cur_loads:
                    f_mj = np.asarray(ld["forceMj"], dtype=np.float64)
                    if imp.kind == "machine":
                        # The start pose's IK already leaned into a machine's weight; only its push across shifts the balance
                        f_mj = np.array([f_mj[0], f_mj[1], max(f_mj[2], 0.0)])
                    p_mj = np.asarray(ld["pos_mj"], dtype=np.float64)
                    shift[0] += ((p_mj[0] - com_xy_mj[0]) * f_mj[2] - p_mj[2] * f_mj[0]) / m_g
                    shift[1] += ((p_mj[1] - com_xy_mj[1]) * f_mj[2] - p_mj[2] * f_mj[1]) / m_g
                shift = np.clip(shift, -stance.com_shift_limit, stance.com_shift_limit)
                shift0 = shift if shift0 is None else shift0
                com_xy_step = com_xy_mj + shift - shift0
            if world.is_smith and com_xy_step is not None and not swings:
                # The rails hold a Smith bar fore and aft, so the lifter's weight goes where the end pose balanced it, not back over the start
                com_xy_step = com_xy_step + com_lead_mj * min_jerk(float(np.clip((t - t_settle) / t_move, 0.0, 1.0)))
            if swings and com_xy_step is not None and not two_step_split:
                # Forward (MuJoCo y) onto the stance foot before the lift-off; across (x) onto both feet only once the landed one is down
                u = (t - t_settle) / t_move
                com_xy_step = com_xy_step + com_lead_mj * np.array([min_jerk((u - SWING_SPAN[1]) / (1.0 - SWING_SPAN[1])), min_jerk(u / SWING_SPAN[0])])

            w_cur = w_q.copy()
            b_tgt_r: np.ndarray | None = None
            b_vel_r: np.ndarray | None = None
            b_w: np.ndarray | None = None
            hand_tgts: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
            chin_tgt: float | None = None
            chin_w = chin_vel = 0.0
            pel_z_tgt: float | None = None
            pel_z_w = 0.0

            if is_bench_touch:
                s_rate = 0.0
                if t < 0.20:
                    s = 0.0
                elif t < 0.90:
                    s, s_rate = min_jerk((t - 0.20) / 0.70), min_jerk_rate((t - 0.20) / 0.70) / 0.70
                elif t < 1.42:
                    s = 1.0
                elif t < 2.12:
                    s, s_rate = 1.0 - min_jerk((t - 1.42) / 0.70), -min_jerk_rate((t - 1.42) / 0.70) / 0.70
                else:
                    s = 0.0
                q_ref = (1.0 - s) * q_en_h + s * q_st_h
                r_pel = r_pel_st
                if s < 0.15:
                    w_cur[idx["elbow_flex_l"]] = w_cur[idx["elbow_flex_r"]] = 10.0
                if world.has_barbell:
                    b_tgt_r = (1.0 - s) * bar_top_r + s * bar_bot_r
                    b_vel_r = s_rate * (bar_bot_r - bar_top_r)
                    b_w = np.array([22.0, 48.0, 28.0])
            else:
                u_raw = 0.0 if t < t_settle else (float(np.clip((t - t_settle) / t_move, 0.0, 1.0)) if t < t_settle + t_move else 1.0)
                s = min_jerk(u_raw)
                if q_mid_h is not None and r_pel_mid is not None and rv_pel_1 is not None and rv_pel_2 is not None:
                    q_mid_u = CATCH_SWITCH_U if imp.end_bar_mount == "front_shelf" else (SPLIT_JUMP_SPAN[1] if two_step_split else 1.0)
                    if u_raw <= 0.5:
                        u2 = min_jerk(2.0 * u_raw)
                        q_ref = (1.0 - u2) * q_st_h + u2 * q_mid_h
                        r_pel = Rotation.from_rotvec(u2 * rv_pel_1).as_matrix() @ r_pel_st
                        if com_xy_step is not None and com_mid_mj is not None:
                            com_xy_step = (1.0 - u2) * com_xy_step + u2 * com_mid_mj
                    else:
                        u2 = min_jerk(min(1.0, (u_raw - 0.5) / (q_mid_u - 0.5)))
                        q_ref = (1.0 - u2) * q_mid_h + u2 * q_en_h
                        r_pel = Rotation.from_rotvec(u2 * rv_pel_2).as_matrix() @ r_pel_mid
                        if com_xy_step is not None and com_mid_mj is not None:
                            com_xy_step = (1.0 - u2) * com_mid_mj + u2 * com_en_comb_mj
                else:
                    if com_xy_step is not None:
                        com_xy_step = com_xy_step + s * com_lift_mj
                        if stance.end_com_sites is not None and stance.end_com_sites != stance.com_sites and not swings and not is_moving_machine:
                            # Weight shifts onto the new support base before the trailing limb finishes lifting into the hold
                            com_xy_step = com_xy_step + min_jerk(min(1.0, u_raw / 0.65)) * com_lead_mj
                    q_ref = (1.0 - s) * q_st_h + s * q_en_h
                    r_pel = Rotation.from_rotvec(s * rv_pel).as_matrix() @ r_pel_st

                if two_step_split and com_xy_step is not None and com_xy_mj is not None:
                    if u_raw < SPLIT_JUMP_SPAN[0]:
                        com_xy_step = com_xy_mj
                    elif u_raw >= SPLIT_JUMP_SPAN[1]:
                        com_xy_step = com_en_comb_mj

                if world.has_barbell and (imp.bar_mount == "hands" or world.start_unracked) and not world.catch_mounted:
                    if motion.mode == "ohp_clear_face":
                        mid_r = mj_to_render_pos(np.array([com_xy_mj[0], com_xy_mj[1], 0.0])) if com_xy_mj is not None else np.zeros(3)
                        clear_pt = np.array([0.0, k * 1.80, max(bar_st_r[2] + 0.02, 0.135)])
                        lock_pt = np.array([0.0, max(bar_en_r[1], k * 2.04), mid_r[2] + 0.004])
                        if s < 0.55:
                            u = s / 0.55
                            b_tgt_r = (1.0 - u) * bar_st_r + u * clear_pt
                        else:
                            u = (s - 0.55) / 0.45
                            b_tgt_r = (1.0 - u) * clear_pt + u * lock_pt
                        b_w = np.array([18.0, 32.0, 34.0])
                        if s > 0.80:
                            w_cur[idx["elbow_flex_l"]] = w_cur[idx["elbow_flex_r"]] = 12.0
                    else:
                        if bar_mid_r is not None:
                            if imp.end_bar_mount == "front_shelf":
                                if u_raw <= 0.5:
                                    u2 = min_jerk(2.0 * u_raw)
                                    b_tgt_r = (1.0 - u2) * bar_st_r + u2 * bar_mid_r
                                    b_vel_r = ((2.0 / t_move) if t_settle < t < t_settle + t_move else 0.0) * min_jerk_rate(2.0 * u_raw) * (bar_mid_r - bar_st_r)
                                else:
                                    w_catch = CATCH_SWITCH_U - 0.5
                                    s_c = float(np.clip((u_raw - 0.5) / w_catch, 0.0, 1.0))
                                    u2 = min_jerk(s_c)
                                    b_tgt_r = (1.0 - u2) * bar_mid_r + u2 * bar_en_r
                                    b_vel_r = ((1.0 / (t_move * w_catch)) if t_settle < t < t_settle + t_move else 0.0) * min_jerk_rate(s_c) * (bar_en_r - bar_mid_r)
                            else:
                                rate_m = (2.0 / t_move) if t_settle < t < t_settle + t_move else 0.0
                                if u_raw <= 0.5:
                                    u2 = min_jerk(2.0 * u_raw)
                                    b_tgt_r = (1.0 - u2) * bar_st_r + u2 * bar_mid_r
                                    b_vel_r = rate_m * min_jerk_rate(2.0 * u_raw) * (bar_mid_r - bar_st_r)
                                else:
                                    u2 = min_jerk(2.0 * u_raw - 1.0)
                                    b_tgt_r = (1.0 - u2) * bar_mid_r + u2 * bar_en_r
                                    b_vel_r = rate_m * min_jerk_rate(2.0 * u_raw - 1.0) * (bar_en_r - bar_mid_r)
                        elif imp.bar_mount == "leg_lever":
                            b_tgt_r, _ = leg_lever_bar_pose_render(myo, world.data)
                            b_vel_r = np.zeros(3)
                        else:
                            b_tgt_r = (1.0 - s) * bar_st_r + s * bar_en_r
                            # The bar keeps pace with its path, not a damped step behind it pulling the body after it
                            b_vel_r = (min_jerk_rate((t - t_settle) / t_move) / t_move if t_settle < t < t_settle + t_move else 0.0) * (bar_en_r - bar_st_r)
                        if two_step_split and com_xy_step is not None:
                            b_tgt_r[0] = 0.0
                        b_w = np.asarray(motion.bar_pos_w, dtype=np.float64)
                        if not world.is_trap_bar and not (world.is_kettlebell and motion.mode == "deadlift_floor") and imp.bar_mount != "leg_lever":
                            # The legs the bar must clear, at its target height and where it actually is
                            half_w = KB_BELL_RADIUS if world.is_kettlebell else BAR_SHAFT_HALF_LEN
                            fronts = [f for y in (b_tgt_r[1], world.bar_pos_render()[1]) if (f := _leg_front_z(world, leg_hulls, float(y), half_w)) is not None]
                            leg_front = max(fronts, default=None)
                            # A bar held behind the legs stays behind them: its path is the recipe's, not the legs' front
                            behind_legs = bar_st_r[2] < 0.0 and bar_en_r[2] < 0.0
                            clr_pad = 0.036 if world.is_ez_bar else 0.016
                            if s > 0.0 and not behind_legs and leg_front is not None and leg_front + BAR_SHAFT_RADIUS + clr_pad > b_tgt_r[2]:
                                # Ride the bar up the legs instead of driving it through the knees and thighs; on the floor the plates set it against the shins
                                b_tgt_r[2] = leg_front + BAR_SHAFT_RADIUS + clr_pad
                                b_w = np.maximum(b_w, np.array([0.0, 0.0, 120.0]))
                        if motion.mode == "deadlift_floor" and s > 0.70:
                            w_cur[idx["knee_angle_l"]] = w_cur[idx["knee_angle_r"]] = 15.0
                            w_cur[idx["hip_flexion_l"]] = w_cur[idx["hip_flexion_r"]] = 10.0

                if motion.hand_track_w > 0.0:
                    hw = np.full(3, motion.hand_track_w, dtype=np.float64)
                    hand_tgts = {}
                    for side in active_hand_sides:
                        h0, h1 = (h_st_l, h_en_l) if side == "l" else (h_st_r, h_en_r)
                        # A lever's handle swings on its arc about the pivot, not along the chord
                        swing_f = (
                            lever_frame(imp.lever_pivot_r, imp.lever_axis_r, side)
                            if imp.lever_pivot_r is not None
                            else ring_swing_frame(props_list, side)
                        )
                        if swing_f is None:
                            hand_tgts[side] = ((1.0 - s) * h0 + s * h1, hw)
                        else:
                            hand_tgts[side] = (lever_arc_point(h0, h1, s, *swing_f), hw)
                if motion.mode == "pullup_chin":
                    # The chin rises from where this body hangs, not from a height set for another
                    chin_en = recipe.end_pose.chin_y_r or k * 2.38
                    chin_tgt = (1.0 - s) * chin_st + s * chin_en
                    # It keeps pace with its path, not lagging a damped step behind and then rushing to the bar
                    chin_vel = (min_jerk_rate((t - t_settle) / t_move) / t_move if t_settle < t < t_settle + t_move else 0.0) * (chin_en - chin_st)
                    chin_w = 40.0 if s > 0.1 else 4.0
                elif stance.suspended_grip and chin_mid_suspended is not None:
                    rate_mul = (2.0 / t_move) if t_settle < t < t_settle + t_move else 0.0
                    if u_raw <= 0.5:
                        u2 = min_jerk(2.0 * u_raw)
                        chin_tgt = (1.0 - u2) * chin_st + u2 * chin_mid_suspended
                        chin_vel = rate_mul * min_jerk_rate(2.0 * u_raw) * (chin_mid_suspended - chin_st)
                    else:
                        u2 = min_jerk(2.0 * u_raw - 1.0)
                        chin_tgt = (1.0 - u2) * chin_mid_suspended + u2 * chin_en_suspended
                        chin_vel = rate_mul * min_jerk_rate(2.0 * u_raw - 1.0) * (chin_en_suspended - chin_mid_suspended)
                    chin_w = 48.0 if u_raw > 0.05 else 6.0
                if motion.track_pelvis_z:
                    if z_pel_mid is not None:
                        if u_raw <= 0.5:
                            u2 = min_jerk(2.0 * u_raw)
                            pel_z_tgt = (1.0 - u2) * z_pel_st + u2 * z_pel_mid
                        else:
                            u2 = min_jerk(2.0 * u_raw - 1.0)
                            pel_z_tgt = (1.0 - u2) * z_pel_mid + u2 * z_pel_en
                    else:
                        pel_z_tgt = (1.0 - s) * z_pel_st + s * z_pel_en
                    pel_z_w = 68.0 if stance.suspended_grip else (46.0 if imp.bar_mount == "hip_crease" else 24.0)

            # The swing lifts off once the drive is under way and lands before the top, arcing a clearance above both ends
            swing_tgts: dict[str, tuple[np.ndarray, float]] | None = None
            swing_vels: dict[str, np.ndarray] | None = None
            span_cur = SPLIT_JUMP_SPAN if two_step_split else SWING_SPAN
            s_swing = 0.0 if is_bench_touch else float(np.clip((u_raw - span_cur[0]) / (span_cur[1] - span_cur[0]), 0.0, 1.0))
            if swings and 0.0 < s_swing < 1.0:
                u = min_jerk(s_swing)
                up, ua, down = (min_jerk(s_swing / SWING_LIFT), min_jerk((s_swing - SWING_LIFT) / (1.0 - 2.0 * SWING_LIFT)), min_jerk((s_swing - 1.0 + SWING_LIFT) / SWING_LIFT))
                ds_dt = 1.0 / (t_move * (span_cur[1] - span_cur[0]))
                up_v, ua_v, down_v = (
                    ds_dt * min_jerk_rate(s_swing / SWING_LIFT) / SWING_LIFT,
                    ds_dt * min_jerk_rate((s_swing - SWING_LIFT) / (1.0 - 2.0 * SWING_LIFT)) / (1.0 - 2.0 * SWING_LIFT),
                    ds_dt * min_jerk_rate((s_swing - 1.0 + SWING_LIFT) / SWING_LIFT) / SWING_LIFT,
                )
                swing_tgts, swing_vels = {}, {}
                clr_m = 0.08 if two_step_split else SWING_CLEARANCE_M
                sw_w = 240.0 if two_step_split else SWING_W
                if two_step_split:
                    ua, ua_v = u, ds_dt * min_jerk_rate(s_swing)
                for n, p0, p1 in swings:
                    p, v = (1.0 - ua) * p0 + ua * p1, ua_v * (p1 - p0)
                    top = max(p0[1], p1[1]) + clr_m
                    p[1] = p0[1] + up * (top - p0[1]) - down * (top - p1[1])
                    v[1] = up_v * (top - p0[1]) - down_v * (top - p1[1])
                    swing_tgts[n], swing_vels[n] = (p, sw_w), v
                q_ref = q_ref.copy()
                for side in swing_sides:
                    if not two_step_split:
                        for jn, bump in (("hip_flexion", SWING_HIP_DEG), ("knee_angle", SWING_KNEE_DEG), ("ankle_angle", SWING_ANKLE_DEG)):
                            q_ref[idx[f"{jn}_{side}"]] += np.deg2rad(bump) * np.sin(np.pi * u)
                            w_cur[idx[f"{jn}_{side}"]] = 2.0
                    else:
                        q_ref[idx[f"ankle_angle_{side}"]] += np.deg2rad(14.0) * np.sin(np.pi * u)
                        for jn in ("hip_flexion", "knee_angle", "ankle_angle"):
                            w_cur[idx[f"{jn}_{side}"]] = 2.0
            elif swings and s_swing >= 1.0:
                sw_hold = 240.0 if two_step_split else SWING_W
                swing_tgts = {n: (p1 - np.array([0.0, SET_DOWN_M if (not two_step_split or p1[1] < 0.025) else 0.0, 0.0]), sw_hold) for n, _, p1 in swings}
                if not two_step_split:
                    for side in swing_sides:
                        for jn in ("hip_flexion", "knee_angle", "ankle_angle"):
                            w_cur[idx[f"{jn}_{side}"]] = 2.0
            elif has_pedals:
                ds_dt = min_jerk_rate((t - t_settle) / t_move) / t_move if t_settle < t < t_settle + t_move else 0.0
                swing_tgts, swing_vels = {}, {}
                for side in ("l", "r"):
                    for n, p0, p1 in ped_sites[side]:
                        off_p, vel_p = pedal_offset(p0, p1, s, ds_dt, side)
                        swing_tgts[n], swing_vels[n] = (p0 + off_p, 240.0), vel_p
            elif is_rower and seat_sites is not None:
                ds_dt = min_jerk_rate((t - t_settle) / t_move) / t_move if t_settle < t < t_settle + t_move else 0.0
                dz_s = s * (seat_sites[1][2] - seat_sites[0][2])
                vz_s = ds_dt * (seat_sites[1][2] - seat_sites[0][2])
                swing_tgts = {"pelvis_bottom": (seat_sites[0] + np.array([0.0, 0.0, dz_s]), 240.0)}
                swing_vels = {"pelvis_bottom": np.array([0.0, 0.0, vz_s])}
            if not is_bench_touch and world.bar_top_anchors and u_raw >= 0.65:
                world.activate_bar_top_anchors()
            if not is_bench_touch and world.start_mount_eq_ids and u_raw >= UNRACK_SWITCH_U and not world.start_unracked:
                world.deactivate_start_mount()
            if not is_bench_touch and world.catch_mount_eq_ids and u_raw >= CATCH_SWITCH_U and not world.catch_mounted:
                world.activate_catch_mount()
                if q_catch_fingers is not None:
                    world.set_finger_targets(q_catch_fingers)
            if two_step_split and not is_bench_touch:
                if u_raw < SPLIT_JUMP_SPAN[0]:
                    active_sups = stance.support_bodies
                elif u_raw < SPLIT_JUMP_SPAN[1]:
                    active_sups = ()
                else:
                    active_sups = stance.active_support_bodies(True)
            else:
                active_sups = stance.active_support_bodies(not is_bench_touch and s > 0.12) + tuple(sorted(swing_bodies) if s_swing >= 1.0 else ())
            tgt = ControlTarget(
                q_hinge_ref=q_ref,
                q_hinge_w=w_cur,
                pelvis_rot_r=r_pel,
                pelvis_rot_w=motion.pelvis_rot_w,
                pelvis_z_mj=pel_z_tgt,
                pelvis_z_w=pel_z_w,
                com_xy_mj=com_xy_step if not is_bench_touch else None,
                com_xy_w=(
                    (0.0 if (two_step_split and not is_bench_touch and SPLIT_JUMP_SPAN[0] <= u_raw < SPLIT_JUMP_SPAN[1]) else (motion.com_w * min(1.0, max(0.0, (u_raw - 0.52) / 0.18)) if (res_mid is not None and stance.suspended_grip) else motion.com_w))
                    if com_xy_step is not None
                    else 0.0
                )
                if not is_bench_touch
                else 0.0,
                bar_pos_r=b_tgt_r,
                bar_pos_w=b_w,
                bar_vel_r=b_vel_r,
                bar_level_w=18.0 if (world.has_barbell and not world.is_smith and imp.bar_mount != "leg_lever") else 0.0,
                bar_roll_w=bar_roll_w,
                bar_yaw_free=imp.bar_mount == "back_shelf" and abs(q_en_h[idx["axial_rotation"]] - q_st_h[idx["axial_rotation"]]) > 0.05,
                handle_line=imp.handle_line if imp.kind == "dumbbell" else "",
                handle_line_w=HANDLE_LINE_W,
                hand_targets_r=hand_tgts,
                chin_y_r=chin_tgt,
                chin_y_w=chin_w,
                chin_vel=chin_vel,
                # A foot about to swing only touches down, its load already over the other; landed, it bears its share
                support_bodies=tuple(b for b in active_sups if not (is_rower and b == "pelvis")),
                site_targets_r=swing_tgts,
                site_vel_r=swing_vels,
                symmetric=motion.symmetric,
                arm_symmetric=recipe.bilateral_hold,
                moving_supports=has_pedals,
                form_bounds=form_brace,
                form_gain=min(1.0, t / FORM_SETTLE_S),
            )
            world.data.ctrl[: len(idx)] = ctrl.compute_torques(tgt, qfrc_ext_full=qfrc_ext)
        else:
            # The form brace acts on every step: held between ticks, it overshoots joints far lighter than the strength it braces with
            world.data.ctrl[: len(idx)] = ctrl.brace_torques()
        mujoco.mj_step(world.model, world.data)

        if form_brace is not None and t >= FORM_SETTLE_S:
            # Form holds on every step, not just the exported frames
            q_f = np.rad2deg(world.data.qpos[form_qadrs])
            excess = np.maximum(f_lo - q_f, q_f - f_hi)
            i = int(np.argmax(excess))
            if excess[i] > max_form_excess:
                max_form_excess, max_form_joint = float(excess[i]), myo.ind_body_dof_names[6 + f_idx[i]]

        if world.has_barbell and imp.bar_mount in ("back_shelf", "ssb_yoke") and not world.start_unracked and (step % 25 == 0 or step in sample_steps):
            br = world.bar_pos_render()
            hr = mj_to_render_pos(world.data.xpos[myo.body_id("head")])
            min_behind_head_mm = min(min_behind_head_mm, float((hr[2] - br[2]) * 1000.0))

        if min(sample_steps) <= step <= max(sample_steps):
            # Every step between the start and end frames: a planted support slides back and forth unseen by the frames alone
            for site, nrm in palm_sites.items():
                p = mj_to_render_pos(myo.grip_world(site[-1], world.data, myo.palm_point(site[-1]))[0])
                d = p - slide0.setdefault(site, p)
                max_slide[site] = max(max_slide[site], float(np.linalg.norm(d - (d @ nrm) * nrm)))
            # Skin slides where it touches, not at a landmark: a sole or instep rolling over its surface, or lifting off it, stays put
            lm = {s: myo.landmark_world(s, world.data) for s in skin_sites}
            v_f: dict[str, tuple[np.ndarray, float]] = {}
            for bid, pos, v_t, fn in world.support_slips(skin_body_ids):
                near = [(float(np.linalg.norm(lm[s] - pos)), s) for s, bids in skin_sites.items() if bid in bids]
                if near:
                    s = min(near)[1]
                    v, f = v_f.get(s, (0.0, 0.0))
                    v_f[s] = (v + fn * v_t, f + fn)
            for s, (v, f) in v_f.items():
                slip[s] = slip.get(s, 0.0) + dt * v / f
                max_slide[s] = max(max_slide[s], float(np.linalg.norm(slip[s])))

        if step in sample_steps:
            snaps[step] = _capture_snapshot(world, t, sample_steps[step], cur_loads)

    ordered = [snaps[k] for k in sorted(sample_steps)]
    st_sites, en_sites = stance.active_support_sites(False), stance.active_support_sites(True)
    # Mid-rep, a support bears load while it still touches (a crunch's shoulder blades, until they curl up): either end's may
    mid_sites = tuple({s.site: s for s in (*en_sites, *st_sites)}.values())
    # A machine's fixed handles are where the fists hold them through the rep
    d0, grips = mujoco.MjData(myo.model), []
    for snap in ordered:
        d0.qpos[:] = snap.qpos_human
        mujoco.mj_kinematics(myo.model, d0)
        grips.append([mj_to_render_pos(myo.grip_world(s, d0)[0]) for s in ("l", "r")])
    held_grips = dict(zip(("l", "r"), np.mean(grips, axis=0), strict=True))
    start_frame = _export_snapshot_frame(myo, recipe, stance, props_list, st_sites, ordered[0], held_grips, full_biomechanics=True)
    end_frame = _export_snapshot_frame(myo, recipe, stance, props_list, en_sites, ordered[-1], held_grips, full_biomechanics=True)
    traj_frames = (
        [start_frame, end_frame]
        if draft
        else [
            start_frame,
            *(_export_snapshot_frame(myo, recipe, stance, props_list, mid_sites, snap, held_grips, full_biomechanics=False) for snap in ordered[1:4]),
            end_frame,
        ]
    )

    sim_metrics: dict[str, Any] = {
        "simDurationSec": round((n_steps - 1) * dt, 2),
        "startHoldVelMs": round(ordered[0].com_vel_norm, 4),
        "endHoldVelMs": round(ordered[-1].com_vel_norm, 4),
        "maxFormExcessDeg": round(max_form_excess, 2),
        "maxFormExcessJoint": max_form_joint,
        "anchorShiftMm": anchor_shift_mm,
        "supportSlideMm": {site: round(1000.0 * mm, 1) for site, mm in max_slide.items()},
    }
    if is_bench_touch:
        sim_metrics["maxBarChestContactForceN"] = round(max_chest_fn, 1)
    if world.has_barbell and imp.bar_mount in ("back_shelf", "ssb_yoke"):
        sim_metrics["minBarBehindHeadMm"] = round(min_behind_head_mm, 1)
    if world.has_barbell and motion.mode == "ohp_clear_face" and com_xy_mj is not None:
        mid_r = mj_to_render_pos(np.array([com_xy_mj[0], com_xy_mj[1], 0.0]))
        if ordered[-1].bar_pos_r is not None:
            sim_metrics["lockoutBarVsMidfootZMm"] = round(float((ordered[-1].bar_pos_r[2] - mid_r[2]) * 1000.0), 1)
        sim_metrics["lockoutComVsMidfootZMm"] = round(float((ordered[-1].com_r[2] - mid_r[2]) * 1000.0), 1)
    if world.has_barbell and motion.mode == "deadlift_floor" and ordered[0].bar_pos_r is not None and ordered[-1].bar_pos_r is not None:
        sim_metrics["barVerticalLiftMm"] = round(float((ordered[-1].bar_pos_r[1] - ordered[0].bar_pos_r[1]) * 1000.0), 1)
    if motion.mode == "pullup_chin":
        sim_metrics["topChinHeightM"] = round(float(end_frame["landmarks"]["chin"][1]), 4)

    return {
        "version": 9,
        "simulationMode": "mujoco_forward_dynamics_wbc",
        "body": myo.shape.name,
        **recipe.to_meta_dict(),
        "props": props_list,
        "simulationMetrics": sim_metrics,
        "trajectory": traj_frames,
    }
