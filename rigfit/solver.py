"""Physics-coupled reduced-coordinate musculoskeletal warm-start IK solver."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
from qpsolvers import solve_qp
from scipy.spatial.transform import Rotation

from rigfit.biomechanics import HIP_SKIN_BODIES, braced_form_bounds
from rigfit.equipment import (
    AB_WHEEL_HANDLE_RADIUS,
    AB_WHEEL_RADIUS,
    BAR_PLATE_HALF_THICK,
    BAR_PLATE_RADIUS,
    BAR_SHAFT_RADIUS,
    DB_GOBLET_HEAD_RADIUS,
    DB_HALF_LEN,
    DB_HANDLE_LEN,
    DB_HANDLE_RADIUS,
    DB_HEAD_LEN,
    DB_HEAD_RADIUS,
    EZ_BAR_CAMBER_CENTER_Y,
    EZ_BAR_PLATE_HALF_THICK,
    EZ_BAR_PLATE_RADIUS,
    EZ_BAR_PLATE_X,
    HIP_DB_BED,
    KB_BELL_RADIUS,
    KB_HANDLE_Y,
    KB_HORN_MID_X,
    MED_BALL_RADIUS,
    PLATE_HALF_THICK,
    PLATE_RADIUS,
    ROLL_BAR_PLATE_RADIUS,
    SSB_CAMBER_DROP,
    SSB_CAMBER_FWD,
    SSB_HANDLE_OFFSET,
    SSB_HANDLE_PAD_END,
    SSB_HANDLE_TIP,
    TRAP_BAR_HANDLE_Y,
    TRAP_BAR_PLATE_X,
    PropOBB,
    band_anchor_for_side,
    ez_bar_grip_pose,
    ez_bar_local_segments,
    ez_bar_roll_deg,
    goblet_db_pose,
    hip_db_centre,
    kettlebell_goblet_pose,
    kettlebell_hand_pose,
    kettlebell_local_segments,
    lat_bar_grip_axis,
    leg_lever_bar_pose_render,
    med_ball_centre,
    plate_pose_render,
    press_handle_line,
    prop_obbs,
    prop_signed_distance,
    prop_surface_normal_r,
    trap_bar_local_segments,
)
from rigfit.musculoskeletal import (
    GRAVITY_M_S2,
    R_MJ_TO_RENDER,
    R_RENDER_TO_MJ,
    MyoBody,
    clamp_joint_range_rad,
    mj_to_render_pos,
    render_to_mj_mat,
    render_to_mj_pos,
    unit,
)
from rigfit.recipes import (
    ExerciseRecipe,
    ImplementSpec,
    PoseIntent,
    active_sides,
    expand_joint_map,
    expand_joint_names,
)
from rigfit.sim_world import (
    BAR_DELT_BODIES,
    BAR_REST_BODIES,
    machine_loads,
    sole_drops,
    sole_points,
)
from rigfit.skin import capsule_clearance
from rigfit.stances import StanceProfile, SupportSite

GRIP_AXIS_COST = 180.0
FOREARM_VERTICAL_COST = 120.0  # an elbow set under its fist: firmer than the posture, softer than the grip it stands under
CLEARANCE_PENALTY = 400.0
COM_SOLE_MARGIN_M = 0.015  # how far inside its outermost sole landmarks a standing body keeps its CoM
BAR_GUARD_VERTS = 6  # skin vertices per body each bar clearance guards
GOBLET_SPACING_COST = 400.0
ADDUCTOR_THIGH_GAP_M = 2 * 0.028 + 0.02  # two thigh pads between the knees, plus clearance
FLOOR_DETECT_M = 0.02
FLOOR_PATCH_M = 0.04
GUARD_SPACING_M = 0.02  # spacing of the fixed skin points the floor clearance guards
PAD_GUARD_BODIES = (
    "pelvis", "lumbar5", "lumbar3", "lumbar1", "torso", "head",
    "femur_l", "femur_r", "tibia_l", "tibia_r", "calcn_l", "calcn_r", "toes_l", "toes_r",
    "humerus_l", "humerus_r", "radius_l", "radius_r", "ulna_l", "ulna_r",
)
PAD_MARGIN_M = 0.002
PAD_DETECT_M = 0.03
PAD_PRESS_AGREE = 0.5  # length of the mean inward skin normal over a segment's skin inside a pad above which it names the face
FLOOR_PLANT_GAP_M = 0.003  # a segment supported by the floor rests at most this far off it
PINNED_PLANT_GAP_M = 0.0015  # a pinned body (seated, lying) cannot be dropped onto its soles: left hovering, they bear no load and drift
SKIN_EJECT_M = 0.01  # most skin inside the floor or a pad is pushed out per IK iteration, so a deep first guess cannot derail a step
HELD_COST = 400.0
HELD_ROT_COST = 40.0  # per radian: a held body turning 0.1 rad costs as its points 10 cm out moving 1 cm
BAR_SEAT_HALF_SPAN_M = 0.15  # half the width of the back or chest a racked bar rests across
DELT_SEAT_HALF_SPAN_M = 0.22  # half the width of the shoulders, whose front delts a front rack sits on
DELT_REACH_M = 0.10  # how far before and behind the humeral heads the raised delts bulge
FORM_RAMP_START = 60  # IK iteration by which the recipe's form ranges start closing in, if not converged before
FORM_RAMP_ITERS = 15  # IK iterations over which they close in to hard bounds
PALM_W_SET_WRIST = 0.1  # palm target weight left when a form rule sets the wrist
SET_WRIST_SPAN_DEG = 30.0  # a flexion range this narrow sets the wrist


def bench_touch_point(myo: MyoBody, data: mujoco.MjData, footward_m: float) -> tuple[float, float]:
    """Renderer (y, z) where a bench-press bar meets the chest: the highest chest skin footward_m past the sternum landmark."""
    z = float(mj_to_render_pos(myo.landmark_world("chest_sternum", data))[2]) + footward_m
    v_r = mj_to_render_pos(myo.skin.vertices(data, myo.skin.vertex_mask({myo.body_id("torso"), myo.body_id("lumbar1")})))
    under = v_r[(np.abs(v_r[:, 0]) < 0.15) & (np.abs(v_r[:, 2] - z) < BAR_SHAFT_RADIUS)]
    return float(under[:, 1].max()), z


def front_rack_seat(myo: MyoBody, data: mujoco.MjData) -> np.ndarray:
    """Renderer point where a front-racked bar sits: on the raised front delts, back against the throat or chin."""
    v = mj_to_render_pos(myo.skin.vertices(data))
    gh_z = float(mj_to_render_pos(data.xpos[myo.body_id("humerus_r")])[2])
    reach = BAR_SHAFT_RADIUS + 0.003
    delts = myo.skin.vertex_mask({myo.body_id(b) for b in BAR_DELT_BODIES}) & (np.abs(v[:, 2] - gh_z) < DELT_REACH_M)
    y = float(v[delts, 1].max()) + reach
    trunk = myo.skin.vertex_mask({myo.body_id(b) for b in BAR_REST_BODIES["front_shelf"]}) & (np.abs(v[:, 0]) < BAR_SEAT_HALF_SPAN_M)
    return np.array([0.0, y, float(v[trunk & (np.abs(v[:, 1] - y) < reach), 2].max()) + reach])


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _rotation_error_vec(r_cur: np.ndarray, r_target: np.ndarray) -> np.ndarray:
    """World-frame angular error vector e_rot such that J_r @ dq ~= -gain * e_rot drives r_cur -> r_target."""
    return Rotation.from_matrix(r_cur @ r_target.T).as_rotvec()


def _build_grip_target_rot_mj(
    side: str,
    bar_axis_r: np.ndarray,
    palm_dir_r: np.ndarray,
    grip_mode: str = "pronated",
) -> np.ndarray:
    """Build target 3x3 rotation matrix in MuJoCo frame for hand_grip basis [bar_ax, palm_out, third]."""
    ax_r = unit(np.asarray(bar_axis_r, dtype=np.float64))
    medial_r = np.array([-1.0, 0.0, 0.0]) if side == "l" else np.array([1.0, 0.0, 0.0])
    if grip_mode == "supinated":
        ref_r = -medial_r
    elif grip_mode == "neutral":
        ref_r = ax_r
    else:
        ref_r = medial_r

    t_x_r = ax_r if float(np.dot(ax_r, ref_r)) >= 0.0 else -ax_r
    p_r = np.asarray(palm_dir_r, dtype=np.float64)
    t_y_r = p_r - t_x_r * float(np.dot(p_r, t_x_r))
    if float(np.linalg.norm(t_y_r)) < 1e-6:
        t_y_r = np.array([0.0, 1.0, 0.0]) - t_x_r * float(t_x_r[1])
    t_y_r = unit(t_y_r)
    t_z_r = unit(np.cross(t_x_r, t_y_r))
    return np.column_stack([unit(render_to_mj_pos(t_x_r)), unit(render_to_mj_pos(t_y_r)), unit(render_to_mj_pos(t_z_r))])


def resolve_prop_transforms(
    props: list[dict[str, Any]],
    bar_override: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build initial solvedProps map in renderer frame using intrinsic XYZ Euler matching Three.js."""
    resolved: dict[str, dict[str, Any]] = {}
    for spec in props:
        ptype = spec["type"]
        pid = spec.get("id", ptype)
        ov = bar_override if (bar_override is not None and pid == "bar") else {}
        pos = list(ov.get("position", spec.get("position", [0.0, 0.0, 0.0])))
        rot_deg = [0.0, float(spec.get("rotationYDeg", 0.0)), 0.0]
        q_xyzw = ov.get("quaternion", Rotation.from_euler("XYZ", rot_deg, degrees=True).as_quat())
        resolved[pid] = {
            "id": pid,
            "type": ptype,
            "position": [float(x) for x in pos],
            "quaternion": [float(x) for x in q_xyzw],
            "massKg": float(spec.get("massKg", 0.0)),
            "freeBounds": ov.get("freeBounds"),
            "spec": spec,
        }
    return resolved


def finger_styles(recipe: ExerciseRecipe, stance: StanceProfile, is_end: bool = False) -> tuple[str, str]:
    imp = recipe.implement
    mount = imp.mount_at(is_end)
    if stance.hand_floor_sides:
        # A palm bearing the body lies flat, the thumb spread in its plane instead of standing on it; one by a planted forearm stays open
        flat = "open" if stance.forearm_floor else "flat"
        if imp.kind == "dumbbell" and imp.sides == "both":
            return ("dumbbell", "dumbbell")
        if imp.kind in ("dumbbell", "cable", "barbell") and imp.sides in ("left", "right") and len(stance.hand_floor_sides) == 1:
            # The other hand still holds its dumbbell or cable handle beside the steadying palm
            style = "dumbbell" if imp.kind == "dumbbell" else "bar"
            return (style, flat) if imp.sides == "left" else (flat, style)
        return (flat, flat)
    if stance.forearm_floor:
        return ("fist", "fist")
    if imp.kind == "kettlebell":
        if imp.sides == "goblet":
            return ("bar", "bar")
        if imp.sides in ("left", "right"):
            return ("bar", "relaxed") if imp.sides == "left" else ("relaxed", "bar")
        return ("bar", "bar")
    if mount == "front_shelf":
        return ("rack", "rack")  # a front rack rests on the finger pads, which can't close round the bar
    if mount in ("zercher", "feet"):
        return ("fist", "fist")
    if imp.kind in ("barbell", "smith", "trap_bar", "ez_bar", "cable", "band", "machine", "jump_rope") or stance.suspended_grip or stance.hand_anchors or imp.wrist_roller or imp.ab_wheel:
        # Band loops and ankle cuffs are worn on the legs/hips, not gripped in the hands
        if imp.kind == "band" and (imp.band_mode in ("thigh_loop", "ankle_loop", "hip_loop") or imp.attachment == "ankle_cuff"):
            return ("relaxed", "relaxed")
        # A one-handed cable handle lift's free fist holds the tower; an ankle cuff's free hand only steadies itself
        if imp.kind == "cable" and imp.sides in ("left", "right") and imp.attachment != "handle":
            return ("bar", "relaxed") if imp.sides == "left" else ("relaxed", "bar")
        return ("bar", "bar")
    if imp.kind == "dumbbell":
        if imp.sides == "goblet":
            return ("flat", "flat")  # palms press the sides of the top head; no handle in the fists
        if imp.sides in ("left", "right"):
            return ("dumbbell", "relaxed") if imp.sides == "left" else ("relaxed", "dumbbell")
        return ("dumbbell", "dumbbell")
    if imp.kind == "plate":
        return ("plate", "plate")
    if imp.kind == "medicine_ball":
        return ("flat", "flat")
    return ("relaxed", "relaxed")


def _onto_support(target_r: np.ndarray, normal_r: np.ndarray, obbs: list[PropOBB], reach: float = 0.08) -> np.ndarray:
    """Slide a skin contact target along its normal onto the nearest support surface (floor or pad) within reach."""
    n = unit(normal_r)
    gaps = [float(target_r[1]) / max(float(n[1]), 1e-6)] if n[1] > 0.3 else []
    gaps += [float(prop_signed_distance(target_r[None, :], o)[0]) for o in obbs]
    gaps = [g for g in gaps if abs(g) < reach]
    return target_r - min(gaps, key=abs) * n if gaps else target_r


def _support_pad(target_r: np.ndarray, obbs: list[PropOBB], reach: float = 0.08) -> PropOBB | None:
    """The non-structural pad whose surface is nearest a contact target, if within reach."""
    pads = [(abs(float(prop_signed_distance(target_r[None, :], o)[0])), i) for i, o in enumerate(obbs) if not o.structural]
    gap, i = min(pads, default=(np.inf, -1))
    return obbs[i] if gap < reach else None


def _lowest_over_pad(v_r: np.ndarray, pad: PropOBB, normal_r: np.ndarray) -> tuple[int, float]:
    """Index and height (along normal_r, off its face) of the lowest point over the pad's face; (-1, inf) if none."""
    loc = (v_r - pad.center) @ pad.rot
    n_loc = pad.rot.T @ normal_r
    a = int(np.argmax(np.abs(n_loc)))
    across = [i for i in range(3) if i != a]
    over = np.flatnonzero(np.all(np.abs(loc[:, across]) <= pad.half_size[across], axis=1))
    if not len(over):
        return -1, np.inf
    h = np.sign(n_loc[a]) * loc[over, a] - pad.half_size[a]
    return int(over[np.argmin(h)]), float(np.min(h))


def hip_seat_height(myo: MyoBody, qpos: np.ndarray, props: list[dict[str, Any]], site: SupportSite) -> float:
    """Height of the lowest hip skin over the pad a seat site rests on (inf if no pad or none over it)."""
    pad = _support_pad(np.asarray(site.target, dtype=np.float64), prop_obbs(props, include_boxes=True))
    if pad is None:
        return np.inf
    d = mujoco.MjData(myo.model)
    d.qpos[:] = qpos
    mujoco.mj_kinematics(myo.model, d)
    v_r = mj_to_render_pos(myo.skin.vertices(d, myo.skin.vertex_mask({myo.body_id(b) for b in HIP_SKIN_BODIES})))
    return _lowest_over_pad(v_r, pad, unit(np.asarray(site.normal, dtype=np.float64)))[1]


def _seat_contact_row(
    myo: MyoBody,
    data: mujoco.MjData,
    p_mat: np.ndarray,
    sel: np.ndarray,
    pad: PropOBB,
    normal_r: np.ndarray,
    n_var: int,
) -> tuple[np.ndarray, float] | None:
    """Jacobian row and height of the lowest selected skin over the pad's face; None if none is over it."""
    v_mj = myo.skin.vertices(data, sel)
    k, h = _lowest_over_pad(mj_to_render_pos(v_mj), pad, normal_r)
    if k < 0:
        return None
    jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
    mujoco.mj_jac(myo.model, data, jacp, None, v_mj[k], int(myo.skin.owner[sel][k]))
    out = np.zeros(n_var, dtype=np.float64)
    out[: myo.n_body_dofs] = normal_r @ R_MJ_TO_RENDER @ (jacp @ p_mat)
    return out, h


def _bar_seat_row(
    myo: MyoBody, data: mujoco.MjData, p_mat: np.ndarray, bar_r: np.ndarray, sel: np.ndarray, n_var: int, bcol: int, n_out: np.ndarray,
    half_span: float = BAR_SEAT_HALF_SPAN_M,
) -> tuple[np.ndarray, float] | None:
    """Jacobian row and excess over contact (BAR_SHAFT_RADIUS + 3 mm) of the bar's distance to the nearest selected skin under it."""
    v_mj = myo.skin.vertices(data, sel)
    rel = mj_to_render_pos(v_mj) - bar_r
    rel[:, 0] = 0.0  # the racked bar runs along x
    under = np.flatnonzero((rel @ n_out < 0.0) & (np.abs(mj_to_render_pos(v_mj)[:, 0] - bar_r[0]) < half_span))
    if not len(under):
        return None
    dist = np.linalg.norm(rel[under], axis=1)
    k = int(under[np.argmin(dist)])
    u = -rel[k] / max(float(np.linalg.norm(rel[k])), 1e-9)
    jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
    mujoco.mj_jac(myo.model, data, jacp, None, v_mj[k], int(myo.skin.owner[sel][k]))
    row = np.zeros(n_var, dtype=np.float64)
    row[: myo.n_body_dofs] = -u @ R_MJ_TO_RENDER @ (jacp @ p_mat)
    row[bcol : bcol + 3] = u
    return row, float(np.min(dist)) - (BAR_SHAFT_RADIUS + 0.003)


def _body_jacp(myo: MyoBody, data: mujoco.MjData, body: str) -> np.ndarray:
    """Translational Jacobian (MuJoCo frame) of a body's origin."""
    jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
    bid = myo.body_id(body)
    mujoco.mj_jac(myo.model, data, jacp, None, data.xpos[bid], bid)
    return jacp


def _initial_qpos(
    myo: MyoBody,
    pelvis_pos_r: tuple[float, float, float],
    pelvis_deg: tuple[float, float, float],
    joints_deg: dict[str, float],
) -> np.ndarray:
    """Warm-start independent joints in standing-neutral frame."""
    q = myo.qpos_stand.copy()
    q[:3] = render_to_mj_pos(np.asarray(pelvis_pos_r, dtype=np.float64))
    r_r = Rotation.from_euler("XYZ", pelvis_deg, degrees=True).as_matrix()
    q[3:7] = Rotation.from_matrix(render_to_mj_mat(r_r)).as_quat(scalar_first=True)

    for jname, deg in joints_deg.items():
        if jname not in myo.joint_ids:
            continue
        jid = myo.joint_ids[jname]
        lo, hi = clamp_joint_range_rad(jname, *myo.model.jnt_range[jid])
        q[int(myo.model.jnt_qposadr[jid])] = float(np.clip(np.deg2rad(deg), lo + 1e-3, hi - 1e-3))

    myo.apply_couplings(q)
    return q


def _integrate_reduced_step(
    myo: MyoBody,
    qpos: np.ndarray,
    dq_ind: np.ndarray,
    hinge_lo: np.ndarray,
    hinge_hi: np.ndarray,
) -> np.ndarray:
    """Integrate reduced step dq_ind (n_body_dofs,) via native mj_integratePos, enforce ROM, apply the couplings."""
    q_next = qpos.copy()
    v_full = np.zeros(myo.model.nv, dtype=np.float64)
    v_full[:6] = dq_ind[:6]
    v_full[myo.body_hinge_dofs] = dq_ind[6:]
    mujoco.mj_integratePos(myo.model, q_next, v_full, 1.0)
    q_next[myo.body_hinge_qadrs] = np.clip(q_next[myo.body_hinge_qadrs], hinge_lo[6:], hinge_hi[6:])
    myo.apply_couplings(q_next)
    return q_next


def _collect_clearance_inequalities(
    myo: MyoBody,
    data: mujoco.MjData,
    p_mat: np.ndarray,
    bar_vars: dict[str, tuple[int, np.ndarray, float]],
    n_var: int,
    step_scale: float,
    extra_guards: tuple[str, ...] = (),
    radial_guards: tuple[str, ...] = (),
    all_v: np.ndarray | None = None,
    get_normals: Callable[[], np.ndarray] | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    """Generate linearized skin vs barbell-shaft inequalities G v <= h."""
    if not bar_vars:
        return [], []
    guard_bodies = (
        "pelvis", "lumbar5", "lumbar3", "lumbar1", "torso", "head",
        "femur_l", "femur_r", "tibia_l", "tibia_r", "clavicle_l", "clavicle_r", "scapula_l", "scapula_r",
    ) + extra_guards + radial_guards
    g_rows: list[np.ndarray] = []
    h_vals: list[float] = []

    if all_v is None:
        all_v = myo.skin.vertices(data)
    all_n: np.ndarray | None = None
    for b_col, bp_r, bar_r in bar_vars.values():
        bp_mj = render_to_mj_pos(bp_r)
        min_sep = bar_r + 0.003
        detect_sep = min_sep + 0.045

        for bname in guard_bodies:
            bid = myo.body_id(bname)
            sel = myo.skin.vertex_mask({bid}) & (np.abs(all_v[:, 0] - bp_mj[0]) < 0.58)
            if not np.any(sel):
                continue
            vc = all_v[sel]
            dyz = vc[:, 1:] - bp_mj[1:]
            dists = np.hypot(dyz[:, 0], dyz[:, 1])
            # A few nearest vertices, not one: on a curved back the nearest alternates between steps and the bar sinks between them
            near = np.argsort(dists)[:BAR_GUARD_VERTS]
            if float(dists[near[0]]) >= detect_sep:
                continue
            nc = None
            if bname not in radial_guards:
                if all_n is None:
                    all_n = myo.skin.normals(all_v) if get_normals is None else get_normals()
                nc = all_n[sel]
            for imin in near:
                if float(dists[imin]) >= detect_sep:
                    break
                # Signed along the skin's outward normal (bar axis is +x): negative once the bar is inside
                if bname in radial_guards:
                    # A finger is thinner than the shaft and its skin faces every way round it: it clears the shaft along its radius
                    n_mj = np.array([0.0, -dyz[imin, 0], -dyz[imin, 1]])
                else:
                    assert nc is not None
                    n_mj = np.array([0.0, nc[imin, 1], nc[imin, 2]])
                n_mj /= max(float(np.linalg.norm(n_mj)), 1e-9)
                signed = float(-(dyz[imin] @ n_mj[1:]))
                jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
                mujoco.mj_jac(myo.model, data, jacp, None, vc[imin], bid)
                row = np.zeros(n_var, dtype=np.float64)
                row[: myo.n_body_dofs] = n_mj @ (jacp @ p_mat)
                if b_col >= 0:
                    row[b_col : b_col + 3] = -(n_mj @ R_RENDER_TO_MJ)
                g_rows.append(row)
                h_vals.append(step_scale * (signed - min_sep))

    return g_rows, h_vals


def _multi_seg_bar_clearance_inequalities(
    myo: MyoBody,
    data: mujoco.MjData,
    p_mat: np.ndarray,
    solved_props: dict[str, dict[str, Any]],
    free_bars: dict[str, tuple[int, dict[str, Any]]],
    n_var: int,
    step_scale: float,
    all_v: np.ndarray | None = None,
    get_normals: Callable[[], np.ndarray] | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    """Keep skin clear of multi-segment bars (trap bar and EZ bar) and their plates."""
    mbars = [
        (pid, prop)
        for pid, prop in solved_props.items()
        if prop["type"] in ("trap_bar", "ez_bar") or (prop["type"] == "kettlebell" and prop["spec"].get("attachTo") == "two_hand")
    ]
    if not mbars:
        return [], []
    v_all = myo.skin.vertices(data) if all_v is None else all_v
    n_all: np.ndarray | None = None
    g_rows: list[np.ndarray] = []
    h_vals: list[float] = []
    min_sep, detect = 0.004, 0.05
    hand_bids = {myo.body_id(b) for s in ("l", "r") for b in myo.subtree_bodies(f"lunate_{s}")}
    all_bids = set(myo.skin.body_ids.tolist())
    for pid, prop in mbars:
        ptype = prop["type"]
        is_ez = ptype == "ez_bar"
        bp_r = np.asarray(prop["position"], dtype=np.float64)
        rot_r = Rotation.from_quat(prop["quaternion"]).as_matrix()
        b_col = free_bars[pid][0] if pid in free_bars else -1
        if ptype == "kettlebell":
            segs = [(nm, a, b, r) for nm, a, b, r in kettlebell_local_segments() if nm != "handle"]
            hand_exclude = ("horn_",)
            c_mj = render_to_mj_pos(bp_r)
            rel = v_all - c_mj
            rn = np.linalg.norm(rel, axis=1)
            dists = rn - KB_BELL_RADIUS
            for bid in all_bids:
                vi = myo.skin.body_verts[bid]
                k = int(vi[np.argmin(dists[vi])])
                if dists[k] >= detect:
                    continue
                if dists[k] < 0.0:
                    n_all = (myo.skin.normals(v_all) if get_normals is None else get_normals()) if n_all is None else n_all
                    n = -n_all[k]
                else:
                    n = rel[k] / max(float(rn[k]), 1e-9)
                jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
                mujoco.mj_jac(myo.model, data, jacp, None, v_all[k], int(bid))
                row = np.zeros(n_var, dtype=np.float64)
                row[: myo.n_body_dofs] = -(n @ (jacp @ p_mat))
                if b_col >= 0:
                    row[b_col : b_col + 3] = n @ R_RENDER_TO_MJ
                g_rows.append(row)
                h_vals.append(step_scale * (float(dists[k]) - min_sep))
        elif is_ez:
            segs = [(nm, a, b, r) for nm, a, b, r in ez_bar_local_segments() if not nm.startswith("grip_")]
            hand_exclude = ("center_", "outer_")
            plate_x, plate_r, plate_ht = EZ_BAR_PLATE_X, EZ_BAR_PLATE_RADIUS, EZ_BAR_PLATE_HALF_THICK
        else:
            segs = [(nm, a, b, r) for nm, a, b, r in trap_bar_local_segments() if not nm.startswith("handle_")]
            hand_exclude = ("riser_",)
            plate_x, plate_r, plate_ht = TRAP_BAR_PLATE_X, BAR_PLATE_RADIUS, BAR_PLATE_HALF_THICK
        for nm, a_r, b_r, rad in segs:
            a_mj = render_to_mj_pos(bp_r + rot_r @ a_r)
            b_mj = render_to_mj_pos(bp_r + rot_r @ b_r)
            ab = b_mj - a_mj
            ab2 = max(float(np.dot(ab, ab)), 1e-10)
            t = np.clip(((v_all - a_mj) @ ab) / ab2, 0.0, 1.0)
            diff = v_all - (a_mj[None, :] + t[:, None] * ab[None, :])
            rn = np.linalg.norm(diff, axis=1)
            dists = rn - rad
            bids = all_bids - hand_bids if nm.startswith(hand_exclude) else all_bids
            for bid in bids:
                vi = myo.skin.body_verts[bid]
                k = int(vi[np.argmin(dists[vi])])
                if dists[k] >= detect:
                    continue
                if dists[k] < 0.0:
                    n_all = (myo.skin.normals(v_all) if get_normals is None else get_normals()) if n_all is None else n_all
                    n = -n_all[k]
                else:
                    n = diff[k] / max(float(rn[k]), 1e-9)
                jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
                mujoco.mj_jac(myo.model, data, jacp, None, v_all[k], int(bid))
                row = np.zeros(n_var, dtype=np.float64)
                row[: myo.n_body_dofs] = -(n @ (jacp @ p_mat))
                if b_col >= 0:
                    row[b_col : b_col + 3] = n @ R_RENDER_TO_MJ
                g_rows.append(row)
                h_vals.append(step_scale * (float(dists[k]) - min_sep))
        if ptype == "kettlebell":
            continue
        for sgn in (-1.0, 1.0):
            c_mj = render_to_mj_pos(bp_r + rot_r @ np.array([sgn * plate_x, 0.0, 0.0]))
            rel = v_all - c_mj
            dx = np.abs(rel[:, 0]) - plate_ht
            rn = np.hypot(rel[:, 1], rel[:, 2])
            dr = rn - plate_r
            dists = np.where((dx < 0.0) & (dr < 0.0), np.maximum(dx, dr), np.hypot(np.maximum(dx, 0.0), np.maximum(dr, 0.0)))
            for bid in all_bids:
                vi = myo.skin.body_verts[bid]
                k = int(vi[np.argmin(dists[vi])])
                if dists[k] >= detect:
                    continue
                if dists[k] < 0.0:
                    n_all = (myo.skin.normals(v_all) if get_normals is None else get_normals()) if n_all is None else n_all
                    n = -n_all[k]
                elif dr[k] >= dx[k]:
                    n = np.array([0.0, rel[k, 1], rel[k, 2]]) / max(float(rn[k]), 1e-9)
                else:
                    n = np.array([np.sign(rel[k, 0]), 0.0, 0.0])
                jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
                mujoco.mj_jac(myo.model, data, jacp, None, v_all[k], int(bid))
                row = np.zeros(n_var, dtype=np.float64)
                row[: myo.n_body_dofs] = -(n @ (jacp @ p_mat))
                if b_col >= 0:
                    row[b_col : b_col + 3] = n @ R_RENDER_TO_MJ
                g_rows.append(row)
                h_vals.append(step_scale * (float(dists[k]) - min_sep))
    return g_rows, h_vals


def _pad_clearance_inequalities(
    myo: MyoBody,
    data: mujoco.MjData,
    p_mat: np.ndarray,
    pad_boxes: list[PropOBB],
    n_var: int,
    step_scale: float,
    soles: tuple[np.ndarray, np.ndarray],
    extra_guards: tuple[str, ...] = (),
    all_v: np.ndarray | None = None,
    get_normals: Callable[[], np.ndarray] | None = None,
    guarded: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    """Keep trunk, leg and arm skin, extra_guards' skin and the soles PAD_MARGIN_M off every pad, from the signed distance of the nearest point of each patch."""
    if not pad_boxes:
        return [], []
    skin_v = myo.skin.vertices(data) if all_v is None else all_v
    v_mj = np.concatenate([skin_v, soles[0]])
    v_r = mj_to_render_pos(v_mj)
    owner = np.concatenate([myo.skin.owner, soles[1]])
    if guarded is None:
        guarded = np.isin(owner, [myo.body_id(b) for b in (*PAD_GUARD_BODIES, *extra_guards)])
    n_r: np.ndarray | None = None
    g_rows: list[np.ndarray] = []
    h_vals: list[float] = []
    for obb in pad_boxes:
        loc = (v_r - obb.center) @ obb.rot
        if obb.cyl_r > 0.0:
            dx = np.abs(loc[:, 0]) - obb.half_size[0]
            rn = np.hypot(loc[:, 1], loc[:, 2])
            dr = rn - obb.cyl_r
            sd = np.where((dx < 0.0) & (dr < 0.0), np.maximum(dx, dr), np.hypot(np.maximum(dx, 0.0), np.maximum(dr, 0.0)))
            near = np.flatnonzero(guarded & (sd < PAD_DETECT_M))
            if not len(near):
                continue
            loc_n, dx_n, dr_n, rn_n = loc[near], dx[near], dr[near], np.maximum(rn[near], 1e-12)
            rad_n = np.column_stack([np.zeros(len(near)), loc_n[:, 1] / rn_n, loc_n[:, 2] / rn_n])
            ax_n = np.column_stack([np.where(loc_n[:, 0] >= 0.0, 1.0, -1.0), np.zeros(len(near)), np.zeros(len(near))])
            out_n = np.maximum(dx_n, 0.0)[:, None] * ax_n + np.maximum(dr_n, 0.0)[:, None] * rad_n
            out_norm = np.linalg.norm(out_n, axis=1)
            nrm_loc = np.where(
                (out_norm > 1e-12)[:, None],
                out_n / np.maximum(out_norm, 1e-12)[:, None],
                np.where((dx_n > dr_n)[:, None], ax_n, rad_n),
            )
            for bid in np.unique(owner[near]):
                cand = np.flatnonzero(owner[near] == bid)
                while len(cand):
                    i = int(cand[np.argmin(sd[near[cand]])])
                    cand = cand[np.linalg.norm(v_r[near[cand]] - v_r[near[i]], axis=1) > FLOOR_PATCH_M]
                    k = int(near[i])
                    jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
                    mujoco.mj_jac(myo.model, data, jacp, None, v_mj[k], int(bid))
                    row = np.zeros(n_var, dtype=np.float64)
                    row[: myo.n_body_dofs] = -((R_RENDER_TO_MJ @ obb.rot @ nrm_loc[i]) @ (jacp @ p_mat))
                    g_rows.append(row)
                    h_vals.append(step_scale * (max(float(sd[k]), -SKIN_EJECT_M) - PAD_MARGIN_M))
            continue
        out = loc - np.clip(loc, -obb.half_size, obb.half_size)
        sd = np.linalg.norm(out, axis=1)
        near = np.flatnonzero(guarded & (sd < PAD_DETECT_M))
        if not len(near):
            continue
        # Outside, the way out is straight off the nearest surface point
        nrm_loc = out[near] / np.maximum(sd[near], 1e-12)[:, None]
        for bid in np.unique(owner[near]):
            cand = np.flatnonzero(owner[near] == bid)
            inside = cand[sd[near[cand]] == 0.0]
            if len(inside):
                if n_r is None:
                    # A sole's way out of a pad is down, out through its own underside
                    sn = myo.skin.normals(skin_v) if get_normals is None else get_normals()
                    n_r = mj_to_render_pos(np.concatenate([sn, np.tile([0.0, 0.0, -1.0], (len(soles[0]), 1))]))
                face_depth = obb.half_size[None, :, None] - np.stack([loc[near[inside]], -loc[near[inside]]], axis=2)
                a, s = _pad_exit_face(obb, face_depth, -(n_r[near[inside]] @ obb.rot).mean(axis=0), data)
                nrm_loc[inside] = np.eye(3)[a] * (1.0 - 2.0 * s)
                sd[near[inside]] = -face_depth[:, a, s]
            # The nearest point of each patch a few cm apart, so the guarded point never flips between them
            while len(cand):
                i = int(cand[np.argmin(sd[near[cand]])])
                cand = cand[np.linalg.norm(v_r[near[cand]] - v_r[near[i]], axis=1) > FLOOR_PATCH_M]
                k = int(near[i])
                jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
                mujoco.mj_jac(myo.model, data, jacp, None, v_mj[k], int(bid))
                row = np.zeros(n_var, dtype=np.float64)
                row[: myo.n_body_dofs] = -((R_RENDER_TO_MJ @ obb.rot @ nrm_loc[i]) @ (jacp @ p_mat))
                g_rows.append(row)
                h_vals.append(step_scale * (max(float(sd[k]), -SKIN_EJECT_M) - PAD_MARGIN_M))
    return g_rows, h_vals


def _pad_exit_face(obb: PropOBB, face_depth: np.ndarray, press: np.ndarray, data: mujoco.MjData) -> tuple[int, int]:
    """(axis, 0 for + / 1 for -) of the face a segment inside a pad leaves it by, as a whole."""
    push = face_depth.max(axis=0)
    # Never out the far side of the pad from the body
    bulk = (mj_to_render_pos(data.subtree_com[1]) - obb.center) @ obb.rot / obb.half_size
    far = int(np.argmax(np.abs(bulk)))
    push[far, int(bulk[far] > 0.0)] = np.inf
    # Through the face pressing the skin (against its outward normals); where they disagree (it straddles the pad), the least push
    if np.linalg.norm(press) >= PAD_PRESS_AGREE:
        a, s = np.unravel_index(np.argmax(np.where(np.isfinite(push), np.stack([press, -press], axis=1), -np.inf)), (3, 2))
    else:
        a, s = np.unravel_index(np.argmin(push), (3, 2))
    return int(a), int(s)


def _dumbbell_clearance_inequalities(
    myo: MyoBody,
    data: mujoco.MjData,
    p_mat: np.ndarray,
    solved_props: dict[str, dict[str, Any]],
    n_var: int,
    step_scale: float,
    pad_boxes: list[PropOBB],
    all_v: np.ndarray | None = None,
    get_normals: Callable[[], np.ndarray] | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    """Linearized skin and pad vs dumbbell-head inequalities: heads are cylinders carried by the hand(s) or the hips."""
    heads: list[tuple[np.ndarray, np.ndarray, float, float, np.ndarray, set[int], bool]] = []  # centre, axis, r, len, jac, own, in hand
    for prop in solved_props.values():
        if prop["type"] == "plate":
            c_r, rot_r = plate_pose_render(myo, data)
            ax_mj = render_to_mj_pos(rot_r[:, 2])
            jac = np.mean([myo.grip_jacobian(s, data)[0] for s in ("l", "r")], axis=0) @ p_mat
            heads.append((render_to_mj_pos(c_r), ax_mj, PLATE_RADIUS, 2.0 * PLATE_HALF_THICK, jac, set(), True))
            continue
        att = prop["spec"].get("attachTo")
        if prop["type"] != "dumbbell" or att not in ("hand_l", "hand_r", "goblet", "hip_db"):
            continue
        radius = float(prop["spec"].get("headRadius", DB_HEAD_RADIUS))
        if att == "hip_db":
            # It rides the pelvis, resting on the skin under it (clear of that by construction)
            centre, axis = hip_db_centre(myo, data), np.array([1.0, 0.0, 0.0])
            jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
            mujoco.mj_jac(myo.model, data, jacp, None, centre, myo.bid_pelvis)
            jac, own = jacp @ p_mat, {myo.body_id(b) for b in HIP_DB_BED}
        else:
            sides = ("l", "r") if att == "goblet" else (att[-1],)
            if att == "goblet":
                centre, axis = goblet_db_pose(myo, data, arm_axis=prop["spec"].get("armAxis", False))
            else:
                centre, axis = myo.grip_world(sides[0], data)[0], unit(myo.grip_world(sides[0], data)[1][:, 0])
            jac = np.mean([myo.grip_jacobian(s, data)[0] for s in sides], axis=0) @ p_mat
            # A fist owns its handle (the ends still clear the rest); a goblet sits between open palms, which clear it all
            own = set() if att == "goblet" else {myo.body_id(b) for s in sides for b in myo.subtree_bodies(f"radius_{s}")}
        for sgn in (-1.0, 1.0):
            heads.append((centre + sgn * (0.5 * DB_HANDLE_LEN + 0.5 * DB_HEAD_LEN) * axis, axis, radius, DB_HEAD_LEN, jac, own, att in ("hand_l", "hand_r")))
        heads.append((centre, axis, DB_HANDLE_RADIUS, DB_HANDLE_LEN, jac, own, att in ("hand_l", "hand_r")))
    balls: list[tuple[np.ndarray, float, np.ndarray, set[int]]] = [
        (
            med_ball_centre(myo, data),
            float(prop["spec"].get("radius", MED_BALL_RADIUS)),
            0.5 * sum(myo.grip_jacobian(s, data, myo.palm_point(s))[0] for s in ("l", "r")) @ p_mat,
            set(),
        )
        for prop in solved_props.values()
        if prop["type"] == "medicine_ball"
    ]
    for prop in solved_props.values():
        att = prop["spec"].get("attachTo", "")
        if prop["type"] != "kettlebell" or att == "two_hand":
            continue
        if att == "goblet":
            c_kb, _ = kettlebell_goblet_pose(myo, data)
            j_kb = 0.5 * sum(myo.grip_jacobian(s, data)[0] for s in ("l", "r")) @ p_mat
            balls.append((c_kb, KB_BELL_RADIUS, j_kb, set()))
        elif att in ("hand_l", "hand_r", "rack_l", "rack_r"):
            side = att[-1]
            c_kb, _ = kettlebell_hand_pose(myo, data, side, rack=att.startswith("rack_"))
            own_hand = {myo.body_id(b) for b in myo.subtree_bodies(f"lunate_{side}") if b in myo.skin.body_names}
            balls.append((c_kb, KB_BELL_RADIUS, myo.grip_jacobian(side, data)[0] @ p_mat, own_hand))
    if not heads and not balls:
        return [], []
    v_all = myo.skin.vertices(data) if all_v is None else all_v
    g_rows: list[np.ndarray] = []
    h_vals: list[float] = []
    min_sep, detect = 0.003, 0.05
    n_all: np.ndarray | None = None
    for c, rad, jac_c, skip_bids in balls:
        rel = v_all - c
        rn = np.linalg.norm(rel, axis=1)
        d = rn - rad
        for bid in myo.skin.body_ids.tolist():
            if bid in skip_bids:
                continue
            vi = myo.skin.body_verts[bid]
            k = int(vi[np.argmin(d[vi])])
            if d[k] >= detect:
                continue
            dist = float(d[k])
            if dist < 0.0:
                n_all = (myo.skin.normals(v_all) if get_normals is None else get_normals()) if n_all is None else n_all
                n = -n_all[k]
            else:
                n = rel[k] / max(float(rn[k]), 1e-9)
            jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
            mujoco.mj_jac(myo.model, data, jacp, None, v_all[k], int(bid))
            row = np.zeros(n_var, dtype=np.float64)
            row[: myo.n_body_dofs] = -(n @ (jacp @ p_mat - jac_c))
            g_rows.append(row)
            h_vals.append(step_scale * (dist - 0.001))
        c_r = mj_to_render_pos(c)
        if (f_gap := float(c_r[1]) - rad) < detect:
            row = np.zeros(n_var, dtype=np.float64)
            row[: myo.n_body_dofs] = -jac_c[2]
            g_rows.append(row)
            h_vals.append(step_scale * (f_gap - min_sep))
        for obb in pad_boxes:
            sd = float(prop_signed_distance(c_r[None, :], obb)[0])
            if sd - rad >= detect:
                continue
            n_r = prop_surface_normal_r(c_r, obb)
            row = np.zeros(n_var, dtype=np.float64)
            row[: myo.n_body_dofs] = -(R_RENDER_TO_MJ @ n_r) @ jac_c
            g_rows.append(row)
            h_vals.append(step_scale * (sd - rad - min_sep))
    for c, ax, rad, length, jac_c, own, in_hand in heads:
        # Every vertex at once (elementwise, so each body's values match its own slice); k indexes all vertices
        rel = v_all - c
        t = rel @ ax
        radial = rel - np.outer(t, ax)
        rn = np.linalg.norm(radial, axis=1)
        dx, dr = np.abs(t) - 0.5 * length, rn - rad
        d = np.where((dx < 0) & (dr < 0), np.maximum(dx, dr), np.hypot(np.maximum(dx, 0.0), np.maximum(dr, 0.0)))
        for bid in set(myo.skin.body_ids.tolist()) - own:
            vi = myo.skin.body_verts[bid]
            k = int(vi[np.argmin(d[vi])])
            if d[k] >= detect:
                continue
            # Outward normal of the cylinder towards the vertex (radial unless it faces an end cap)
            if dr[k] >= dx[k]:
                n = radial[k] / max(float(rn[k]), 1e-9)
            else:
                n = ax * np.sign(t[k])
            pt, dist = v_all[k], float(d[k])
            if dist < 0.0:
                # Inside, the nearest cylinder face may lie deeper in the body: exit along the skin's normal instead
                n_all = (myo.skin.normals(v_all) if get_normals is None else get_normals()) if n_all is None else n_all
                n = -n_all[k]
            if rad < DB_HEAD_RADIUS:
                # The handle is thinner than the skin's triangles, which it can pierce between their corners
                faces = myo.skin.faces[myo.skin.face_owner == bid]
                clr, kf = capsule_clearance(v_all, faces, c - 0.5 * length * ax, c + 0.5 * length * ax, rad)
                if clr < dist:
                    n_all = (myo.skin.normals(v_all) if get_normals is None else get_normals()) if n_all is None else n_all
                    pt, dist, n = v_all[faces[kf]].mean(axis=0), clr, -unit(n_all[faces[kf]].sum(axis=0))
            jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
            mujoco.mj_jac(myo.model, data, jacp, None, pt, int(bid))
            row = np.zeros(n_var, dtype=np.float64)
            row[: myo.n_body_dofs] = -(n @ (jacp @ p_mat - jac_c))
            g_rows.append(row)
            h_vals.append(step_scale * (dist - min_sep))
        # A hand-held dumbbell swings clear of benches and pads
        if not in_hand:
            continue
        pts_r = mj_to_render_pos(c + np.linspace(-0.5, 0.5, 9)[:, None] * length * ax)
        for obb in pad_boxes:
            sd = prop_signed_distance(pts_r, obb)
            k = int(np.argmin(sd))
            if sd[k] - rad >= detect:
                continue
            n_r = prop_surface_normal_r(pts_r[k], obb)
            row = np.zeros(n_var, dtype=np.float64)
            row[: myo.n_body_dofs] = -(R_RENDER_TO_MJ @ n_r) @ jac_c
            g_rows.append(row)
            h_vals.append(step_scale * (float(sd[k]) - rad - min_sep))
    return g_rows, h_vals


def _thigh_gap_inequality(myo: MyoBody, data: mujoco.MjData, p_mat: np.ndarray, gap: float, n_var: int, step_scale: float) -> tuple[list[np.ndarray], list[float]]:
    """Keep the distal inner thighs at least gap apart (x) for the pads between the knees on an adductor machine."""
    pts = {}
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        bid = myo.body_id(f"femur_{side}")
        v = myo.skin.vertices(data, myo.skin.vertex_mask({bid}))
        hip_mj = data.xpos[bid]
        # Measure at the distal thigh near the adductor pads (-Y is forward in MuJoCo), not the proximal crotch
        dist_mask = (hip_mj[1] - v[:, 1]) > 0.22
        v_sel = v[dist_mask] if np.any(dist_mask) else v
        k = int(np.argmin(sgn * v_sel[:, 0]))  # innermost (towards the midline)
        jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
        mujoco.mj_jac(myo.model, data, jacp, None, v_sel[k], bid)
        pts[side] = (v_sel[k], jacp @ p_mat)
    cur = float(pts["l"][0][0] - pts["r"][0][0])
    row = np.zeros(n_var, dtype=np.float64)
    row[: myo.n_body_dofs] = -(pts["l"][1][0] - pts["r"][1][0])
    return [row], [step_scale * (cur - gap)]


def _cable_lean_r(myo: MyoBody, data: mujoco.MjData, imp: ImplementSpec, com_r: np.ndarray, stance: StanceProfile, is_end: bool = False) -> np.ndarray:
    """Horizontal CoM shift that keeps the centre of pressure where it was under a cable or band pull."""
    if imp.kind not in ("cable", "band") or imp.mass_kg <= 0.0:
        return np.zeros(3)
    if imp.kind == "band":
        if imp.band_mode in ("upper_back", "between_hands", "bar_assist", "thigh_loop", "ankle_loop", "hip_loop"):
            return np.zeros(3)
        sides = active_sides(imp.sides)
        scale = 1.0 if is_end else 0.40
        if imp.attachment == "ankle_cuff":
            pulls = [(myo.landmark_world(f"ankle_back_{s}", data), band_anchor_for_side(imp, s), scale / len(sides)) for s in sides]
        else:
            pulls = [(myo.grip_world(s, data)[0], band_anchor_for_side(imp, s), scale / len(sides)) for s in sides]
    else:
        anc = np.asarray(imp.cable_anchor_r or (0.0, 2.15, 0.65), dtype=np.float64)
        sides = active_sides(imp.sides)
        if imp.attachment == "ankle_cuff":
            pulls = [(myo.landmark_world(f"ankle_back_{s}", data), anc * (np.array([-1.0, 1.0, 1.0]) if imp.dual_pulley and s == "r" else 1.0), 1.0 / len(sides)) for s in sides]
        else:
            pulls = [(myo.grip_world(s, data)[0], anc * (np.array([-1.0, 1.0, 1.0]) if imp.dual_pulley and s == "r" else 1.0), 1.0 / len(sides)) for s in sides]
    c_mj, shift = render_to_mj_pos(com_r), np.zeros(2)
    for p_mj, a_r, share in pulls:
        f_mj = share * imp.mass_kg * GRAVITY_M_S2 * unit(render_to_mj_pos(a_r) - p_mj)
        shift += ((p_mj[:2] - c_mj[:2]) * f_mj[2] - p_mj[2] * f_mj[:2]) / (myo.total_mass_kg * GRAVITY_M_S2)
    return mj_to_render_pos(np.r_[np.clip(shift, -stance.com_shift_limit, stance.com_shift_limit), 0.0])


def _leg_arm_clearance_inequalities(
    myo: MyoBody,
    data: mujoco.MjData,
    p_mat: np.ndarray,
    n_var: int,
    step_scale: float,
    all_v: np.ndarray,
    get_normals: Callable[[], np.ndarray],
) -> tuple[list[np.ndarray], list[float]]:
    """Keep thigh/shin skin outside upper-arm skin when knees rest on triceps in arm balances."""
    g_rows: list[np.ndarray] = []
    h_vals: list[float] = []
    n_all: np.ndarray | None = None
    min_sep, detect = 0.004, 0.05
    for s in ("l", "r"):
        leg_sel = myo.skin.vertex_mask({myo.body_id(f"femur_{s}"), myo.body_id(f"tibia_{s}")})
        arm_sel = myo.skin.vertex_mask({myo.body_id(f"humerus_{s}"), myo.body_id(f"ulna_{s}")})
        lv, av = all_v[leg_sel], all_v[arm_sel]
        lo, ao = myo.skin.owner[leg_sel], myo.skin.owner[arm_sel]
        d2 = np.sum((lv[:, None, :] - av[None, :, :]) ** 2, axis=2)
        ia_all = np.argmin(d2, axis=1)
        cand = np.flatnonzero(d2[np.arange(len(lv)), ia_all] < detect * detect)
        if not len(cand):
            continue
        if n_all is None:
            n_all = get_normals()
        n_arms = n_all[arm_sel][ia_all[cand]]
        signed_cand = np.sum((lv[cand] - av[ia_all[cand]]) * n_arms, axis=1)
        for best in np.argsort(signed_cand)[:4]:
            il, ia, n_arm, signed = int(cand[best]), int(ia_all[cand[best]]), n_arms[best], float(signed_cand[best])
            if signed >= detect:
                break
            jl = np.zeros((3, myo.model.nv), dtype=np.float64)
            ja = np.zeros((3, myo.model.nv), dtype=np.float64)
            mujoco.mj_jac(myo.model, data, jl, None, lv[il], int(lo[il]))
            mujoco.mj_jac(myo.model, data, ja, None, av[ia], int(ao[ia]))
            row = np.zeros(n_var, dtype=np.float64)
            row[: myo.n_body_dofs] = -(n_arm @ ((jl - ja) @ p_mat))
            g_rows.append(row)
            h_vals.append(step_scale * max(signed - min_sep, -SKIN_EJECT_M))
    return g_rows, h_vals


def _floor_clearance_inequalities(
    myo: MyoBody,
    data: mujoco.MjData,
    p_mat: np.ndarray,
    n_var: int,
    step_scale: float,
    bodies: set[int],
    planted: dict[int, float],
    soles: tuple[np.ndarray, np.ndarray],
    flat: bool = False,
    all_v: np.ndarray | None = None,
    guarded: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    """Keep the lowest skin and soles of the given segments out of the floor, and the soles of the planted ones on it."""
    skin_v = myo.skin.vertices(data) if all_v is None else all_v
    g_rows: list[np.ndarray] = []
    h_vals: list[float] = []
    v = np.concatenate([skin_v, soles[0]])
    owner = np.concatenate([myo.skin.owner, soles[1]])
    for bid, rest in planted.items():
        # A planted foot rests on the sole primitives it stands on in the simulation; on a pinned body, which the sim cannot drop onto it, heel and ball both
        gap = PINNED_PLANT_GAP_M if flat else FLOOR_PLANT_GAP_M
        vi = np.flatnonzero(soles[1] == bid) + len(myo.skin.owner)
        along = (v[vi] - data.xpos[bid]) @ data.xmat[bid].reshape(3, 3)[:, 0]
        for half in (vi[along <= np.median(along)], vi[along > np.median(along)]) if flat else (vi,):
            if not len(half):
                continue
            k = int(half[np.argmin(v[half, 2])])
            jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
            mujoco.mj_jac(myo.model, data, jacp, None, v[k], bid)
            row = np.zeros(n_var, dtype=np.float64)
            row[: myo.n_body_dofs] = jacp[2] @ p_mat
            g_rows.append(row)
            h_vals.append(step_scale * max(gap - float(v[k, 2]) + rest, -SKIN_EJECT_M))
    # Fixed points over the skin, and the soles that stand in for the feet's skin: the lowest point of each patch, picked anew each step, flips between steps and the IK with it
    if guarded is None:
        guarded = np.zeros(len(owner), dtype=bool)
        guarded[myo.skin.spread(GUARD_SPACING_M)] = True
        guarded[: len(myo.skin.owner)] &= ~np.isin(myo.skin.owner, soles[1])
        guarded[len(myo.skin.owner) :] = True
    low = np.flatnonzero(guarded & (v[:, 2] < FLOOR_DETECT_M))
    if len(low):
        low_owner = owner[low]
        for bid in bodies:
            for k in low[low_owner == bid]:
                jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
                mujoco.mj_jac(myo.model, data, jacp, None, v[k], bid)
                row = np.zeros(n_var, dtype=np.float64)
                row[: myo.n_body_dofs] = -(jacp[2] @ p_mat)
                g_rows.append(row)
                h_vals.append(step_scale * max(float(v[k, 2]), -SKIN_EJECT_M))
    return g_rows, h_vals


@dataclass
class FrameSolveResult:
    """Warm-start IK output consumed by forward-dynamics simulation."""

    qpos: np.ndarray
    solved_props: dict[str, dict[str, Any]]


def solve_frame(
    myo: MyoBody,
    recipe: ExerciseRecipe,
    stance: StanceProfile,
    pose: PoseIntent,
    props_spec: list[dict[str, Any]],
    is_end: bool = False,
    max_iters: int = 100,
    held: list[tuple[str, np.ndarray]] | None = None,
    held_rot: dict[str, np.ndarray] | None = None,
    q_init: np.ndarray | None = None,
) -> FrameSolveResult:
    """Solve one weightlifting keyframe via physics-coupled reduced-coordinate QP; held pins landmarks (renderer) and held_rot body orientations (MuJoCo), q_init warm-starts it."""
    imp = recipe.implement
    mount = imp.mount_at(is_end)
    joints_deg = expand_joint_map(pose.joints)
    pel_pos = pose.pelvis_pos_r or stance.default_pelvis_pos_r
    pel_deg = pose.pelvis_deg or (0.0, 0.0, 0.0)
    palm_dir = list(pose.resolved_palm_dir_r)
    sites = stance.active_support_sites(is_end)

    # Static joint limits including shared anti-hyperextension bounds (elbow, knee, lumbar) and the recipe's form rules
    f_idx, f_lo, f_hi = braced_form_bounds(myo, recipe)
    rom_lo = np.zeros(myo.n_body_dofs, dtype=np.float64)
    rom_hi = np.zeros(myo.n_body_dofs, dtype=np.float64)
    for col in range(6, myo.n_body_dofs):
        jname = myo.ind_body_dof_names[col]
        rom_lo[col], rom_hi[col] = clamp_joint_range_rad(jname, *myo.model.jnt_range[myo.joint_ids[jname]])
    hinge_lo, hinge_hi = rom_lo.copy(), rom_hi.copy()
    hinge_lo[6 + f_idx] = np.maximum(rom_lo[6 + f_idx], np.deg2rad(f_lo))
    hinge_hi[6 + f_idx] = np.minimum(rom_hi[6 + f_idx], np.deg2rad(f_hi))

    q = _initial_qpos(myo, pel_pos, pel_deg, joints_deg) if q_init is None else q_init.copy()
    mount_cfg = {
        # A racked bar rests on its mount; the hands only steady it, so the mount outweighs the grip
        "back_shelf": ("bar_shelf", np.array([0.0, 0.0, BAR_SHAFT_RADIUS + 0.002]), np.array([120.0, 600.0, 600.0])),
        "ssb_yoke": ("bar_shelf", np.array([0.0, 0.0, BAR_SHAFT_RADIUS + 0.002]), np.array([120.0, 600.0, 600.0])),
        "front_shelf": ("front_shelf", np.array([0.0, 0.0, -(BAR_SHAFT_RADIUS + 0.002)]), np.array([120.0, 560.0, 560.0])),
        "hip_crease": ("pelvis_front", np.array([0.0, -(BAR_SHAFT_RADIUS + 0.002), 0.0]), np.array([100.0, 560.0, 560.0])),
    }

    bar_override: dict[str, Any] | None = None
    touch = False
    dip_y = 0.0
    if (imp.kind in ("barbell", "smith", "trap_bar", "ez_bar") and imp.bar_mount != "floor_roll") or (imp.kind == "kettlebell" and imp.sides == "two_hand") or imp.ab_wheel:
        if mount == "leg_lever":
            d0 = mujoco.MjData(myo.model)
            d0.qpos[:] = q
            mujoco.mj_kinematics(myo.model, d0)
            bp_l, rot_l = leg_lever_bar_pose_render(myo, d0)
            bar_override = {"position": [float(x) for x in bp_l], "quaternion": [float(x) for x in Rotation.from_matrix(rot_l).as_quat()]}
        else:
            bpos = list(pose.bar_pos_r or (0.0, AB_WHEEL_RADIUS if imp.ab_wheel else 1.0, 0.25 if imp.ab_wheel else 0.05))
        if mount != "leg_lever":
            racked = mount in mount_cfg or mount in ("zercher", "feet")
            min_y = AB_WHEEL_RADIUS if imp.ab_wheel else (KB_BELL_RADIUS if imp.kind == "kettlebell" else BAR_PLATE_RADIUS)
            on_floor = not racked and bpos[1] <= min_y + (0.005 if imp.kind == "kettlebell" else 0.0)
            ez_quat = (
                Rotation.from_euler("x", ez_bar_roll_deg(imp.grip, palm_dir), degrees=True).as_quat()
                if imp.kind == "ez_bar"
                else None
            )
            bar_yaw_quat = None
            if racked:
                # A racked bar starts on its skin mount: from inside the body it could be pushed out the wrong side
                d0 = mujoco.MjData(myo.model)
                d0.qpos[:] = q
                mujoco.mj_kinematics(myo.model, d0)
                if mount == "zercher":
                    bpos = [float(x) for x in 0.5 * (mj_to_render_pos(myo.landmark_world("elbow_crook_l", d0)) + mj_to_render_pos(myo.landmark_world("elbow_crook_r", d0))) + np.array([0.0, 0.050, 0.020])]
                elif mount == "feet":
                    mid_f = 0.5 * sum(0.5 * mj_to_render_pos(myo.landmark_world(f"heel_sole_{s}", d0)) + 0.5 * mj_to_render_pos(myo.landmark_world(f"ball_sole_{s}", d0)) for s in ("l", "r"))
                    fv = mj_to_render_pos(myo.skin.vertices(d0, myo.skin.vertex_mask({myo.body_id(b) for b in ("calcn_l", "calcn_r", "toes_l", "toes_r")})))
                    over = fv[np.abs(fv[:, 2] - mid_f[2]) < BAR_SHAFT_RADIUS + 0.02]
                    y_sole = float(over[:, 1].max()) if len(over) else float(mid_f[1])
                    bpos = [0.0, y_sole + BAR_SHAFT_RADIUS + 0.004, float(mid_f[2])]
                else:
                    sname, off_r, _ = mount_cfg[mount]
                    if mount == "back_shelf" and (abs(pose.joints.get("lumbar_rot", 0.0)) > 1.0 or abs(pel_deg[1]) > 1.0):
                        sh_d = mj_to_render_pos(d0.xpos[myo.body_id("humerus_l")] - d0.xpos[myo.body_id("humerus_r")])
                        yaw = float(np.arctan2(-sh_d[2], sh_d[0]))
                        if abs(yaw) > 1e-3:
                            r_yaw = Rotation.from_euler("y", yaw)
                            off_r = r_yaw.apply(off_r)
                            bar_yaw_quat = r_yaw.as_quat()
                    bpos = [float(x) for x in mj_to_render_pos(myo.landmark_world(sname, d0)) - off_r]
                    if mount == "front_shelf":
                        # The delt shelf only forms with the arms raised: from the chest's front the bar would sweep back through the hands
                        bpos = [float(x) for x in front_rack_seat(myo, d0)]
            touch = recipe.motion.mode == "bench_touch" and not is_end
            if touch:
                # The press starts with the bar on the chest skin, wherever this body's chest is (the solve follows it as it moves)
                d0 = mujoco.MjData(myo.model)
                d0.qpos[:] = q
                mujoco.mj_kinematics(myo.model, d0)
                y_chest, z_touch = bench_touch_point(myo, d0, recipe.motion.touch_footward_m)
                dip_y = float((Rotation.from_quat(ez_quat).as_matrix() @ np.array([0.0, EZ_BAR_CAMBER_CENTER_Y, 0.0]))[1]) if ez_quat is not None else 0.0
                bpos = [bpos[0], y_chest + BAR_SHAFT_RADIUS + 0.002 - dip_y, z_touch]
            # The press locks out where the controller drives the bar, so the end pose must balance the body under it there
            lockout = recipe.motion.mode == "ohp_clear_face" and is_end
            span = 0.5 if racked else (0.15 if touch else 0.08)  # a racked bar goes wherever its mount does
            # A Smith bar runs on a vertical track, set where the start pose rests it
            track = next(float(p["position"][2]) for p in props_spec if p["type"] == "barbell") if (is_end and imp.kind == "smith") else (None if racked else bpos[2])
            fb: dict[str, Any] = {
                # A bar on the floor rests on its plates over the midfoot: the lifter sets up to it, it never rolls out to meet the hands
                # Its plates rest on the floor at the lowest: a bar racked on low hips rides above them on its plates
                "y": [bpos[1], bpos[1]] if on_floor else [max(bpos[1] - span, min_y), bpos[1] + span],
                "z": [track - 0.01, track + 0.01] if imp.kind == "smith" and track is not None else ([bpos[2], bpos[2]] if on_floor else [bpos[2] - span, bpos[2] + span]),
                "prefer": bpos,
                "preferCost": [0.0, 0.0, 0.0] if racked else ([0.0, 150.0, 60.0] if touch else [0.0, 10.0, 150.0 if lockout else 12.0]),
            }
            if imp.kind != "smith" and not recipe.motion.symmetric:
                # Off-centre stances balance over one side; a bar pinned laterally would hold the trunk off it
                fb["x"] = [bpos[0] - span, bpos[0] + span]
            bar_override = {"position": bpos, "freeBounds": fb}
            if ez_quat is not None:
                bar_override["quaternion"] = [float(x) for x in ez_quat]
            elif bar_yaw_quat is not None:
                bar_override["quaternion"] = [float(x) for x in bar_yaw_quat]

    solved_props = resolve_prop_transforms(props_spec, bar_override)
    # The raised front delts cradle a front-racked bar: they rise under it, never through it
    delt_guards = ("humerus_l", "humerus_r") if mount == "front_shelf" else ()
    # The hands under a front rack rest on it, never in it; a fist owns the bar it closes round
    rack_hand_guards = tuple(
        b for s in ("l", "r") for b in sorted(myo.subtree_bodies(f"capitate_{s}")) if myo.skin.vertex_mask({myo.body_id(b)}).any()
    ) if mount == "front_shelf" else ()
    # A palm planted on a pad rests on it, fingers and all, rather than sinking in around the point it is set by
    palm_pad_guards = tuple(b for s in stance.hand_floor_sides for b in sorted(myo.subtree_bodies(f"capitate_{s}")) if myo.skin.vertex_mask({myo.body_id(b)}).any())

    # A set wrist lets the forearm aim the palm; a full-weight palm target would pin the wrist at its range edge (a free hand still aims its own)
    set_wrist = {myo.ind_body_dof_names[6 + i][-1] for i, lo, hi in zip(f_idx, f_lo, f_hi) if myo.ind_body_dof_names[6 + i].startswith("flexion_") and hi - lo <= SET_WRIST_SPAN_DEG}
    palm_w = {s: PALM_W_SET_WRIST if s in set_wrist else 1.0 for s in ("l", "r")}
    bell_att = {p["spec"].get("attachTo") for p in solved_props.values()} & {"goblet", "hip_db", "hands_ball"}
    goblet_db = imp.kind == "dumbbell" and "goblet" in bell_att
    goblet_kb = imp.kind == "kettlebell" and "goblet" in bell_att
    goblet, hip_db, med_ball = goblet_db or goblet_kb, "hip_db" in bell_att, "hands_ball" in bell_att
    has_plate = any(p["type"] == "plate" for p in solved_props.values())
    # Build hand grip targets directly from recipe + stance
    hand_grips: list[dict[str, Any]] = []
    if (imp.kind in ("barbell", "smith", "trap_bar", "ez_bar") and mount not in ("zercher", "feet", "leg_lever", "floor_roll")) or (imp.kind == "kettlebell" and imp.sides == "two_hand") or imp.ab_wheel:
        for sgn, sfx in ((1.0, "l"), (-1.0, "r")):
            hand_grips.append(
                {
                    "side": sfx, "prop": "bar", "offset": sgn * imp.grip_offset,
                    # A racked bar's fists close round it as a held bar's do; the mount, not the hand, sets how it rolls in them
                    "grip": imp.grip,
                    "palmDir": [-sgn, 0.0, 0.0] if (imp.kind == "trap_bar" or mount == "ssb_yoke") else palm_dir,
                    "positionCost": 220.0,
                    "orientationCost": palm_w[sfx] * (4.0 if mount in mount_cfg else 24.0),
                }
            )
            if mount == "ssb_yoke":
                hx, hy, hz = SSB_HANDLE_OFFSET
                grip_ax = np.array([0.0, SSB_HANDLE_PAD_END[1] - SSB_HANDLE_TIP[1], SSB_HANDLE_PAD_END[2] - SSB_HANDLE_TIP[2]])
                hand_grips[-1].update(
                    localPt=[sgn * hx, hy, hz],
                    localAxis=unit(grip_ax).tolist(),
                )
            elif mount == "front_shelf":
                # A fist can't close round a front rack: the index and middle finger pads cradle it from under, side by side along it
                pad, pad_n = myo.finger_pad(sfx, "rack")
                hand_grips[-1].update(
                    at=pad, palmLocal=myo.hand_grips[sfx].local_rot.T @ pad_n, standoff=BAR_SHAFT_RADIUS + 0.003, palmAxis=palm_dir, orientationCost=0.0, positionCost=220.0, axisCost=10.0,
                    padLineCost=60.0,
                )
    elif stance.suspended_grip and "pbar" in solved_props:
        gh = solved_props["pbar"]["spec"].get("gripHeight")
        for sgn, sfx in ((1.0, "l"), (-1.0, "r")):
            hand_grips.append(
                {
                    "side": sfx, "prop": "pbar", "offset": sgn * imp.grip_offset,
                    "grip": imp.grip, "palmDir": [-sgn, 0.0, 0.0] if (gh is not None and imp.grip == "neutral") else palm_dir,
                    "positionCost": 240.0, "orientationCost": 32.0,
                }
            )
    elif stance.suspended_grip and any(p["type"] in ("dip_bars", "rings") for p in props_spec):
        bars = next(p for p in props_spec if p["type"] in ("dip_bars", "rings"))
        # Rings turn out so the palms face a little forward; swinging rings ride a pendulum arc around their overhead anchor
        turn_s, turn_c = np.sin(np.deg2rad(bars.get("turnOutDeg", 0.0))), np.cos(np.deg2rad(bars.get("turnOutDeg", 0.0)))
        for sgn, sfx in ((1.0, "l"), (-1.0, "r")):
            if bars.get("swing"):
                anc = np.asarray(bars.get("anchor", [0.0, 2.50, 0.0]), dtype=np.float64)
                piv = np.array([sgn * 0.5 * bars["width"], float(anc[1]), float(anc[2])], dtype=np.float64)
                radius = abs(piv[1] - float(bars["height"]))
                h_des = getattr(pose, f"hand_pos_{sfx}_r")
                tgt = np.array([piv[0], float(bars["height"]), piv[2]], dtype=np.float64) if h_des is None else (
                    piv + radius * unit(np.array([0.0, float(h_des[1]) - piv[1], float(h_des[2]) - piv[2]]))
                )
                strap = unit(piv - tgt)
                bar_ax = [1.0, 0.0, 0.0] if imp.grip == "pronated" else [0.0, -float(strap[2]), float(strap[1])]
                p_dir = palm_dir if imp.grip == "pronated" else [-sgn, 0.0, 0.0]
                hand_grips.append(
                    {
                        "side": sfx, "target": tgt.tolist(), "barAxis": bar_ax,
                        "palmDir": p_dir, "grip": imp.grip, "positionCost": 220.0, "orientationCost": 22.0,
                    }
                )
            else:
                hand_grips.append(
                    {
                        "side": sfx, "target": [sgn * 0.5 * bars["width"], bars["height"], 0.0], "barAxis": [sgn * turn_s, 0.0, turn_c],
                        "palmDir": [-sgn * turn_c, 0.0, turn_s], "grip": "neutral", "positionCost": 220.0, "orientationCost": 22.0,
                    }
                )
    else:
        for sfx, hpos in (("l", pose.hand_pos_l_r), ("r", pose.hand_pos_r_r)):
            if hpos is None:
                continue
            on_floor_db = imp.kind == "dumbbell" and sfx in stance.hand_floor_sides and sfx in active_sides(imp.sides)
            pdir = [palm_dir[0] if sfx == "l" else -palm_dir[0], palm_dir[1], palm_dir[2]] if (imp.bar_mount == "floor_roll" or on_floor_db) else palm_dir
            spec = {
                "side": sfx, "target": list(hpos),
                # Hands turned in about the palm normal, each toward the other
                "barAxis": Rotation.from_rotvec(np.deg2rad(imp.hand_turn_deg if sfx == "l" else -imp.hand_turn_deg) * unit(np.asarray(pdir))).apply(
                    [1.0, 0.0, 0.0] if imp.grip != "neutral" else [0.0, 0.0, 1.0]
                ).tolist(),
                "palmDir": pdir, "grip": imp.grip, "positionCost": 240.0 if imp.bar_mount == "floor_roll" else 180.0, "orientationCost": 0.0 if imp.wrist_roller else palm_w[sfx] * 16.0,
                # A rope, or a hand holding nothing, has no rigid handle for the fist to line up with; a held dumbbell's turns with the fist, unless pressed across like a bar
                "axisCost": 0.0 if imp.attachment == "rope" or (imp.kind == "bodyweight" and not imp.wrist_roller) or (imp.kind == "dumbbell" and imp.sides != "goblet" and not imp.handle_line and not on_floor_db) else GRIP_AXIS_COST,
            }
            if imp.kind == "dumbbell" and imp.handle_line:
                spec["line"] = imp.handle_line
            if goblet_db:
                # Flat palms press the sides of the top head (clearance keeps them on its skin); fingers point anywhere
                sgn = 1.0 if sfx == "l" else -1.0
                spec.update(target=[sgn * (DB_GOBLET_HEAD_RADIUS - DB_HANDLE_RADIUS), hpos[1], hpos[2]], palmAxis=[-sgn, 0.0, 0.0], orientationCost=0.0)
            elif goblet_kb:
                # Closed fists wrap around the side horns of the kettlebell, which tilts naturally with the fists
                sgn = 1.0 if sfx == "l" else -1.0
                x_mid = 0.5 * (pose.hand_pos_l_r[0] + pose.hand_pos_r_r[0]) if (pose.hand_pos_l_r and pose.hand_pos_r_r) else 0.0
                spec.update(target=[x_mid + sgn * KB_HORN_MID_X, hpos[1], hpos[2]], palmAxis=[-sgn, 0.0, 0.0], orientationCost=0.0)
            elif med_ball:
                sgn = 1.0 if sfx == "l" else -1.0
                rad = float(next(p["spec"].get("radius", MED_BALL_RADIUS) for p in solved_props.values() if p["type"] == "medicine_ball"))
                spec.update(target=[sgn * (rad + 0.002), hpos[1], hpos[2]], at=myo.palm_point(sfx), palmAxis=[-sgn, 0.0, 0.0], orientationCost=0.0)
            elif has_plate:
                # Curled fingers grip the 3 and 9 o'clock outer rim of the weight plate without piercing its faces
                sgn = 1.0 if sfx == "l" else -1.0
                spec.update(target=[sgn * (PLATE_RADIUS - 0.011), hpos[1], hpos[2]], palmAxis=[-sgn, 0.0, 0.0], orientationCost=0.0)
            elif hip_db:
                # Flat palms press the end faces of the dumbbell lying across the hips, wherever it lies
                spec.update(palmAxis=[-1.0 if sfx == "l" else 1.0, 0.0, 0.0], orientationCost=0.0)
            elif imp.attachment == "lat_bar" and pose.hand_pos_l_r is not None and pose.hand_pos_r_r is not None:
                # The fist closes on the lat bar's angled grip, not its straight middle
                mid = 0.5 * (np.asarray(pose.hand_pos_l_r) + np.asarray(pose.hand_pos_r_r))
                pull = np.asarray(imp.cable_anchor_r) - mid if imp.kind == "cable" else np.asarray(imp.load_dir_r)
                spec.update(barAxis=lat_bar_grip_axis(sfx, pull).tolist())
            elif imp.attachment == "v_bar" or (imp.grip == "neutral" and imp.lever_pivot_r is not None):
                # The palms face each other on a V-bar's or a lever's handles, which pitch on the swivel or lever to sit square in the fists
                spec.update(palmAxis=[-1.0 if sfx == "l" else 1.0, 0.0, 0.0], orientationCost=0.0)
            elif imp.attachment == "stirrup":
                # Both hands wrap naturally around a vertical stirrup handle in front of the rotated chest
                spec.update(barAxis=[0.0, 1.0, 0.0], orientationCost=0.0)
            elif imp.machine_kind == "assisted_dip":
                spec.update(barAxis=[0.0, 0.0, 1.0], palmDir=[-1.0 if sfx == "l" else 1.0, 0.0, 0.0], positionCost=220.0, orientationCost=22.0)
            elif mount == "leg_lever" and sfx == "r":
                # Proximal shaft runs along the outer thigh toward the ankle (-X) with right palm resting down on it
                spec.update(barAxis=[1.0, 0.0, 0.0], palmDir=[0.0, -1.0, 0.0], positionCost=200.0, orientationCost=12.0, axisCost=GRIP_AXIS_COST)
            elif imp.machine_kind == "assisted_pullup":
                spec.update(barAxis=[1.0, 0.0, 0.0], palmDir=pdir, positionCost=220.0, orientationCost=32.0)
            elif stance.name == "captains_chair":
                spec.update(barAxis=[0.0, 1.0, 0.0], palmDir=[-1.0 if sfx == "l" else 1.0, 0.0, 0.0], positionCost=220.0, orientationCost=22.0)
            hand_grips.append(spec)

    # The fingers as the simulation shapes them, so the clearances see the hands it will have
    for side, style in zip(("l", "r"), finger_styles(recipe, stance, is_end)):
        myo.set_finger_grip(q, side, style)
    myo.apply_couplings(q)
    for gspec in hand_grips:
        if gspec["side"] in stance.hand_floor_sides:
            # A palm bearing the body is planted as firmly as a foot; a hand on a floor dumbbell stays on its grip center
            gspec["positionCost"] = HELD_COST
            if not (imp.kind == "dumbbell" and gspec["side"] in active_sides(imp.sides)):
                gspec["at"] = myo.palm_point(gspec["side"])
            if len(stance.hand_floor_sides) == 2 and not is_end and recipe.lockout_hands_under != "free":
                # Both arms locked out under the body: the wrists stack under the shoulders or sternum, wherever this body puts them
                gspec["under"] = "chest_sternum" if recipe.lockout_hands_under == "sternum" else f"humerus_{gspec['side']}"

    # Extra landmark targets (bar mounts + chin clearance)
    support_obbs = prop_obbs(solved_props, include_frame=True, include_boxes=True)
    extra_site_targets: list[tuple[str, np.ndarray, np.ndarray, str | None, np.ndarray | None]] = [
        (s.site, _onto_support(np.asarray(s.target, dtype=np.float64), np.asarray(s.normal, dtype=np.float64), support_obbs),
         np.asarray(s.cost, dtype=np.float64), None, None)
        for s in sites
    ]
    # Skin resting on a pad must touch it; where along the pad matters less than for feet on the floor
    # Toe pads likewise: their distance from the ball differs between bodies, so only their height is firm
    pad_normals = {
        s.site: unit(np.asarray(s.normal, dtype=np.float64)) for s in sites if float(s.target[1]) > 0.02 or s.site.startswith("toe_tip")
    }
    extra_site_targets += [(lname, np.asarray(tgt, dtype=np.float64), np.full(3, HELD_COST), None, None) for lname, tgt in held or ()]
    floor_guarded = set(myo.skin.body_ids.tolist())
    # Blended buttock skin moves with hip flexion, so the lowest posed hip skin meets a seat, not a pelvis-fixed point
    hip_sel = myo.skin.vertex_mask({myo.body_id(b) for b in HIP_SKIN_BODIES})
    seat_pad = next((_support_pad(np.asarray(s.target, dtype=np.float64), support_obbs) for s in sites if s.site == "pelvis_bottom"), None)
    if pose.chin_y_r is not None:
        cx = pose.pelvis_pos_r[0] if (not recipe.motion.symmetric and pose.pelvis_pos_r is not None) else 0.0
        extra_site_targets.append(("chin", np.array([cx, pose.chin_y_r, -0.09]), np.array([30.0, 120.0, 40.0]), None, None))
    if imp.kind in ("barbell", "smith") and mount in mount_cfg:
        sname, off_r, cost_r = mount_cfg[mount]
        extra_site_targets.append((sname, np.zeros(3), cost_r, "bar", off_r))
    rest_sel = myo.skin.vertex_mask({myo.body_id(b) for b in BAR_REST_BODIES.get(mount, ())})
    if mount == "front_shelf":
        # A front rack sits back against the throat, never on the chin, which the head lifts clear of it
        rest_sel = rest_sel & ((myo.skin.owner != myo.body_id("head")) | (myo.skin.vertices(myo.data)[:, 2] < myo.landmark_world("chin")[2]))
    delt_sel = myo.skin.vertex_mask({myo.body_id(b) for b in BAR_DELT_BODIES}) if mount == "front_shelf" else None

    # Free barbell optimization variables
    free_bars: dict[str, tuple[int, dict[str, Any]]] = {}
    n_bar_vars = 0
    for pid, prop in solved_props.items():
        if (prop["type"] in ("barbell", "trap_bar", "ez_bar") or (prop["type"] == "kettlebell" and prop["spec"].get("attachTo") == "two_hand")) and prop.get("freeBounds"):
            free_bars[pid] = (myo.n_body_dofs + n_bar_vars, prop["freeBounds"])
            n_bar_vars += 3
    nb = myo.n_body_dofs
    n_var = nb + n_bar_vars

    # A foot whose heel and ball rest at one height (the floor, a box) stands flat on that surface
    sole_y = {s.site: float(s.target[1]) for s in sites}
    flat_foot_sides = [
        s for s in ("l", "r") if f"heel_sole_{s}" in sole_y and f"ball_sole_{s}" in sole_y and abs(sole_y[f"heel_sole_{s}"] - sole_y[f"ball_sole_{s}"]) < 0.008
    ]
    # Such a foot is a contact: its sole rests on the surface, wherever along it its targets put it
    floor_planted = {myo.body_id(f"calcn_{s}"): sole_y[f"heel_sole_{s}"] for s in flat_foot_sides}

    # Joint hint targets
    stiff_set = set(expand_joint_names(recipe.motion.stiff_joints))
    joint_hints: list[tuple[int, int, float, float]] = []
    for jn, deg in joints_deg.items():
        if jn not in myo.joint_ids:
            continue
        jid = myo.joint_ids[jn]
        dadr = int(myo.model.jnt_dofadr[jid])
        if dadr in myo.ind_body_dof_to_col:
            joint_hints.append(
                (myo.ind_body_dof_to_col[dadr], int(myo.model.jnt_qposadr[jid]), float(np.deg2rad(deg)), 32.0 if jn in stiff_set else 7.5)
            )
    if "flex_extension" not in joints_deg:
        jid = myo.joint_ids["flex_extension"]
        # A spine held by a form rule is braced at neutral as firmly as a stiff joint
        braced = "flex_extension" in stiff_set or "flex_extension" in {myo.ind_body_dof_names[6 + i] for i in f_idx}
        joint_hints.append(
            (myo.ind_body_dof_to_col[int(myo.model.jnt_dofadr[jid])], int(myo.model.jnt_qposadr[jid]), 0.0, 28.0 if braced else 16.0)
        )

    # CoM target
    com_target_r: np.ndarray | None = None
    com_cost_r: np.ndarray | None = None
    com_band_z: tuple[float, float] | None = None
    if stance.suspended_grip and not sites:
        com_target_r = np.array([0.0, 1.25, 0.0], dtype=np.float64)
        com_cost_r = np.array([45.0, 0.0, 95.0], dtype=np.float64)
    elif stance.com_sites:
        com_sites, com_off = stance.active_com(is_end)
        hand_targets = {"palm_l": pose.hand_pos_l_r, "palm_r": pose.hand_pos_r_r}
        pts = [np.asarray(s.target, dtype=np.float64) for s in sites if s.site in com_sites] + [
            np.asarray(hand_targets[p], dtype=np.float64)
            for p in com_sites
            if p in hand_targets and hand_targets[p] is not None
        ]
        if pts:
            c_r = np.mean(pts, axis=0)
            c_r[0] += com_off[0]
            c_r[2] += com_off[1]
            c_r[1] = 0.90
            com_target_r = c_r
            com_cost_r = np.array([85.0, 0.0, 95.0], dtype=np.float64)
            # Whatever the authored angles, the body never leans off its feet (or palm-to-finger base of support)
            z_soles = [float(s.target[2]) for s in sites if s.site.startswith(("heel_sole_", "ball_sole_", "toe_tip_", "instep_"))]
            if not z_soles:
                z_palms = [float(hand_targets[p][2]) for p in com_sites if p in hand_targets and hand_targets[p] is not None]
                if z_palms:
                    z_soles = [min(z_palms) - 0.015, max(z_palms) + 0.065]
            if z_soles and max(z_soles) - min(z_soles) > 2.0 * COM_SOLE_MARGIN_M:
                com_band_z = (min(z_soles) + COM_SOLE_MARGIN_M, max(z_soles) - COM_SOLE_MARGIN_M)

    # Hoist static pad OBBs and invariant masks/bases outside the iteration loop
    pad_boxes = prop_obbs(solved_props, include_frame=False, include_boxes=True)
    drop = sole_drops(myo)
    pad_bases = {
        sname: np.column_stack([n_r, np.linalg.svd(np.eye(3) - np.outer(n_r, n_r))[0][:, :2]]).T
        for sname, n_r in pad_normals.items()
    }
    sole_owners0 = sole_points(myo, myo.data, drop)[1]
    owner_with_soles = np.concatenate([myo.skin.owner, sole_owners0])
    pad_guarded_mask = np.isin(owner_with_soles, [myo.body_id(b) for b in (*PAD_GUARD_BODIES, *palm_pad_guards)])
    floor_guarded_mask = np.zeros(len(owner_with_soles), dtype=bool)
    floor_guarded_mask[myo.skin.spread(GUARD_SPACING_M)] = True
    floor_guarded_mask[: len(myo.skin.owner)] &= ~np.isin(myo.skin.owner, sole_owners0)
    floor_guarded_mask[len(myo.skin.owner) :] = True
    r_pel_target_mj = render_to_mj_mat(Rotation.from_euler("XYZ", pel_deg, degrees=True).as_matrix()) @ myo.r_pelvis_stand
    sym_pairs, sym_zeros = myo.symmetry_pairs
    is_symmetric = recipe.motion.symmetric
    data = mujoco.MjData(myo.model)
    bid_torso = myo.body_id("torso")
    # The trunk's axis is the thorax's own vertical when standing tall: sacrum to head leans back ~10 deg in a neutral spine
    d_stand = mujoco.MjData(myo.model)
    d_stand.qpos[:] = myo.qpos_stand
    mujoco.mj_kinematics(myo.model, d_stand)
    torso_up_local = d_stand.xmat[bid_torso].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])

    posture_w = np.full(myo.n_body_dofs - 6, 0.18, dtype=np.float64)
    for i, jname in enumerate(myo.ind_body_dof_names[6:]):
        if jname == "flex_extension":
            posture_w[i] = 4.5
        elif jname in ("lat_bending", "axial_rotation"):
            posture_w[i] = 9.0
        elif jname.startswith(("girdle_", "neck_")):
            # A girdle or neck a form rule frees leaves its humeral rhythm or neutral only as far as a task needs
            posture_w[i] = 2.0
        elif jname in ("shoulder_rot_l", "shoulder_rot_r"):
            posture_w[i] = 5.0
        elif stance.suspended_grip and jname.startswith(("hip_adduction_", "hip_rotation_")):
            # Hanging legs would otherwise cross or turn to shift the CoM by what the arms leave of it: held at 0.18 they ran to their stops
            posture_w[i] = 2.0
        elif jname in ("deviation_l", "deviation_r"):
            posture_w[i] = 1.6
        elif jname in ("subtalar_angle_l", "subtalar_angle_r", "mtp_angle_l", "mtp_angle_r"):
            posture_w[i] = 1.8

    w_damp_sq = np.full(n_var, 0.25 * 0.25, dtype=np.float64)
    w_damp_sq[:6] = 0.12 * 0.12

    # Form ranges close in gradually once the pose has found its basin; imposed from step one they trap it in a worse one
    lo_it, hi_it = rom_lo, rom_hi
    ramp_start = FORM_RAMP_START
    prev_dv = np.zeros(n_var, dtype=np.float64)
    osc_damp = np.zeros(n_var, dtype=np.float64)
    for it in range(max_iters):
        com_rows: list[tuple[np.ndarray, float]] = []
        if ramp_start <= it:
            if it == ramp_start:
                q0 = np.concatenate([np.zeros(6), q[myo.body_hinge_qadrs]])
                lo0, hi0 = np.minimum(hinge_lo, q0), np.maximum(hinge_hi, q0)
            t = min(1.0, (it - ramp_start + 1) / FORM_RAMP_ITERS)
            lo_it, hi_it = lo0 + t * (hinge_lo - lo0), hi0 + t * (hinge_hi - hi0)
            q[myo.body_hinge_qadrs] = np.clip(q[myo.body_hinge_qadrs], lo_it[6:], hi_it[6:])
            myo.apply_couplings(q)
        data.qpos[:] = q
        mujoco.mj_forward(myo.model, data)
        p_mat = myo.coupling_jacobian(q)

        h_mat = np.diag(w_damp_sq + osc_damp)
        g_vec = np.zeros(n_var, dtype=np.float64)

        def add_task(
            jac: np.ndarray,
            err: np.ndarray,
            weights: np.ndarray | float,
            gain: float = 0.85,
            _h: np.ndarray = h_mat,
            _g: np.ndarray = g_vec,
        ) -> None:
            w = np.broadcast_to(np.asarray(weights, dtype=np.float64), err.shape)
            wj = jac * w[:, None]
            _h[:] += wj.T @ wj
            _g[:] += wj.T @ ((gain * err) * w)

        # 1. Neutral posture regularization (diagonal on 6:nb)
        posture_err = q[myo.body_hinge_qadrs] - myo.qpos_stand[myo.body_hinge_qadrs]
        h_mat[6:nb, 6:nb] += np.diag(posture_w * posture_w)
        g_vec[6:nb] += (posture_w * posture_w) * (0.6 * posture_err)

        # 2. Bilateral symmetry (or just the arms, for a load both hands share)
        pairs = sym_pairs if is_symmetric else (myo.arm_symmetry_pairs if recipe.bilateral_hold else [])
        zeros = sym_zeros if is_symmetric else []
        n_pel = 4 if is_symmetric else 0
        j_sym = np.zeros((n_pel + len(pairs) + len(zeros), n_var), dtype=np.float64)
        e_sym = np.zeros(len(j_sym), dtype=np.float64)
        if is_symmetric:
            j_sym[0, 0] = 1.0
            e_sym[0] = q[0]
            left_mj = data.xmat[myo.bid_pelvis].reshape(3, 3) @ myo.pelvis_left_local
            jacr_pel = np.zeros((3, myo.model.nv), dtype=np.float64)
            mujoco.mj_jacBody(myo.model, data, None, jacr_pel, myo.bid_pelvis)
            skew_l = np.array(
                [[0.0, -left_mj[2], left_mj[1]], [left_mj[2], 0.0, -left_mj[0]], [-left_mj[1], left_mj[0], 0.0]]
            )
            j_sym[1:4, : myo.n_body_dofs] = -(skew_l @ jacr_pel) @ p_mat
            e_sym[1:4] = left_mj - np.array([1.0, 0.0, 0.0])
        for row_i, (ql, qr, cl, cr, sgn) in enumerate(pairs, n_pel):
            j_sym[row_i, cl] = 1.0
            j_sym[row_i, cr] = -sgn
            e_sym[row_i] = q[ql] - sgn * q[qr]
        for row_i, (qadr, c0) in enumerate(zeros, n_pel + len(pairs)):
            j_sym[row_i, c0] = 1.0
            e_sym[row_i] = q[qadr]
        if len(j_sym):
            add_task(j_sym, e_sym, 28.0, gain=0.9)

        # 3. Pelvis orientation hint
        e_ori_mj = _rotation_error_vec(data.xmat[myo.bid_pelvis].reshape(3, 3), r_pel_target_mj)
        jacr = np.zeros((3, myo.model.nv), dtype=np.float64)
        mujoco.mj_jacBody(myo.model, data, None, jacr, myo.bid_pelvis)
        j_full = np.zeros((3, n_var), dtype=np.float64)
        j_full[:, : myo.n_body_dofs] = R_MJ_TO_RENDER @ jacr @ p_mat
        add_task(j_full, mj_to_render_pos(e_ori_mj), np.array([24.0, 55.0, 42.0]), gain=0.8)

        # 4. Joint preference hints (diagonal)
        for col, qadr, tgt_rad, wt in joint_hints:
            w2 = wt * wt
            h_mat[col, col] += w2
            g_vec[col] += w2 * 0.8 * (q[qadr] - tgt_rad)

        # 5. Landmark world-point targets
        for sname, target_r, cost_r, att_prop, prop_off in extra_site_targets:
            pos_r = mj_to_render_pos(myo.landmark_world(sname, data))
            j_full = np.zeros((3, n_var), dtype=np.float64)
            j_full[:, : myo.n_body_dofs] = R_MJ_TO_RENDER @ (myo.landmark_jacobian(sname, data) @ p_mat)
            if att_prop is not None and att_prop in free_bars:
                bcol = free_bars[att_prop][0]
                bp_r = np.asarray(solved_props[att_prop]["position"], dtype=np.float64)
                j_full[:, bcol : bcol + 3] = -np.eye(3)
                err = pos_r - (bp_r + prop_off)
                # Off the skin the bar rests on the skin as posed (the arms reshape it), not on the landmark; along it, at the landmark
                lm_bid = myo.landmarks[sname].body_id
                rot = R_MJ_TO_RENDER @ data.xmat[lm_bid].reshape(3, 3) @ d_stand.xmat[lm_bid].reshape(3, 3).T @ R_RENDER_TO_MJ
                n_out = -unit(rot @ prop_off)
                t_lat = unit(np.array([1.0, 0.0, 0.0]) - n_out[0] * n_out)
                basis = np.stack([n_out, t_lat, np.cross(n_out, t_lat)])
                j_b, e_b = basis @ j_full, basis @ err
                if (seat := _bar_seat_row(myo, data, p_mat, bp_r, rest_sel, n_var, bcol, n_out)) is not None:
                    j_b[0], e_b[0] = seat
                # A front rack also sits down on the raised front delts, so it rides up as they rise
                if delt_sel is not None and (seat := _bar_seat_row(myo, data, p_mat, bp_r, delt_sel, n_var, bcol, basis[2], DELT_SEAT_HALF_SPAN_M)) is not None:
                    j_b[2], e_b[2] = seat
                a = int(np.argmax(np.abs(prop_off)))
                add_task(j_b, e_b, np.array([cost_r[a], cost_r[0], cost_r[3 - a]]), gain=0.88)
                continue
            else:
                err = pos_r - target_r
            if sname in pad_normals:
                n_r = pad_normals[sname]
                basis = pad_bases[sname]
                cmax = float(np.max(cost_r))
                j_b, e_b = basis @ j_full, basis @ err
                if sname == "pelvis_bottom" and seat_pad is not None and (seat := _seat_contact_row(myo, data, p_mat, hip_sel, seat_pad, n_r, n_var)):
                    j_b[0], e_b[0] = seat
                add_task(j_b, e_b, np.array([cmax, 0.45 * cmax, 0.45 * cmax]), gain=0.88)
                continue
            add_task(j_full, err, cost_r, gain=0.88)

        if imp.kind in ("barbell", "smith") and mount == "zercher" and "bar" in free_bars:
            bcol = free_bars["bar"][0]
            bp_r = np.asarray(solved_props["bar"]["position"], dtype=np.float64)
            for sgn, sfx in ((1.0, "l"), (-1.0, "r")):
                sname = f"elbow_crook_{sfx}"
                pos_r = mj_to_render_pos(myo.landmark_world(sname, data))
                sh_r = mj_to_render_pos(data.xpos[myo.body_id(f"humerus_{sfx}")])
                el_r = mj_to_render_pos(data.xpos[myo.body_id(f"ulna_{sfx}")])
                wr_r = mj_to_render_pos(myo.grip_world(sfx, data)[0])
                u_yz = unit(np.array([0.0, sh_r[1] - el_r[1], sh_r[2] - el_r[2]]))
                f_yz = unit(np.array([0.0, wr_r[1] - el_r[1], wr_r[2] - el_r[2]]))
                bisect = unit(0.45 * u_yz + 1.55 * f_yz)
                j_full = np.zeros((3, n_var), dtype=np.float64)
                j_full[:, : myo.n_body_dofs] = R_MJ_TO_RENDER @ (myo.landmark_jacobian(sname, data) @ p_mat)
                j_full[:, bcol : bcol + 3] = -np.eye(3)
                err = pos_r + 0.055 * bisect - (bp_r + np.array([sgn * imp.grip_offset, 0.0, 0.0]))
                add_task(j_full, err, np.array([140.0, 420.0, 420.0]), gain=0.88)

        elif imp.kind in ("barbell", "smith") and mount == "feet" and "bar" in free_bars:
            bcol = free_bars["bar"][0]
            bp_r = np.asarray(solved_props["bar"]["position"], dtype=np.float64)
            fv_all = mj_to_render_pos(myo.skin.vertices(data, myo.skin.vertex_mask({myo.body_id(b) for b in ("calcn_l", "calcn_r", "toes_l", "toes_r")})))
            over_bar = np.abs(fv_all[:, 2] - bp_r[2]) < BAR_SHAFT_RADIUS + 0.025
            mid_all = 0.5 * sum(0.5 * mj_to_render_pos(myo.landmark_world(f"heel_sole_{s}", data)) + 0.5 * mj_to_render_pos(myo.landmark_world(f"ball_sole_{s}", data)) for s in ("l", "r"))
            y_skin_off = float(np.clip(fv_all[over_bar, 1].max() - mid_all[1], 0.0, 0.006)) if np.any(over_bar) else 0.003
            for sgn, sfx in ((1.0, "l"), (-1.0, "r")):
                jb_tot = np.zeros((3, n_var), dtype=np.float64)
                p_mid = np.zeros(3, dtype=np.float64)
                for part in ("heel_sole", "ball_sole"):
                    sname = f"{part}_{sfx}"
                    p_mid += 0.5 * mj_to_render_pos(myo.landmark_world(sname, data))
                    jb_tot[:, : myo.n_body_dofs] += 0.5 * (R_MJ_TO_RENDER @ (myo.landmark_jacobian(sname, data) @ p_mat))
                jb_tot[:, bcol : bcol + 3] = -np.eye(3)
                err = p_mid + np.array([0.0, y_skin_off + BAR_SHAFT_RADIUS + 0.004, 0.0]) - (bp_r + np.array([sgn * 0.14, 0.0, 0.0]))
                add_task(jb_tot, err, np.array([120.0, 420.0, 420.0]), gain=0.88)

        # 5b. Knee-on-triceps shelf contact for arm balances (e.g. crow pose)
        if stance.knee_arm_contact:
            for s in ("l", "r"):
                p_hum = data.xpos[myo.body_id(f"humerus_{s}")]
                p_uln = data.xpos[myo.body_id(f"ulna_{s}")]
                shelf_mj = 0.85 * p_uln + 0.15 * p_hum + np.array([0.0, 0.03, 0.085])
                jk = myo.landmark_jacobian(f"knee_front_{s}", data)
                jh = _body_jacp(myo, data, f"humerus_{s}")
                ju = _body_jacp(myo, data, f"ulna_{s}")
                j_rel = np.zeros((3, n_var), dtype=np.float64)
                j_rel[:, : myo.n_body_dofs] = R_MJ_TO_RENDER @ ((jk - (0.78 * ju + 0.22 * jh)) @ p_mat)
                err_r = mj_to_render_pos(myo.landmark_world(f"knee_front_{s}", data) - shelf_mj)
                add_task(j_rel, err_r, 55.0, gain=0.85)

        # A planted body keeps the orientation it starts with, as the simulation holds it
        for bname, r_tgt in (held_rot or {}).items():
            bid = myo.body_id(bname)
            jacr = np.zeros((3, myo.model.nv), dtype=np.float64)
            mujoco.mj_jacBody(myo.model, data, None, jacr, bid)
            j_full = np.zeros((3, n_var), dtype=np.float64)
            j_full[:, : myo.n_body_dofs] = jacr @ p_mat
            err = Rotation.from_matrix(data.xmat[bid].reshape(3, 3) @ r_tgt.T).as_rotvec()
            add_task(j_full, err, HELD_ROT_COST, gain=0.88)

        # 6. Flat-foot level constraint
        for side in ("l", "r") if (mount == "feet" and is_end) else flat_foot_sides:
            bid = myo.body_id(f"calcn_{side}")
            up_mj = data.xmat[bid].reshape(3, 3) @ myo.calcn_up_local[side]
            jacr = np.zeros((3, myo.model.nv), dtype=np.float64)
            mujoco.mj_jacBody(myo.model, data, None, jacr, bid)
            skew_u = np.array(
                [[0.0, -up_mj[2], up_mj[1]], [up_mj[2], 0.0, -up_mj[0]], [-up_mj[1], up_mj[0], 0.0]]
            )
            j_full = np.zeros((3, n_var), dtype=np.float64)
            j_full[:, : myo.n_body_dofs] = -(skew_u @ jacr) @ p_mat
            add_task(j_full, up_mj - np.array([0.0, 0.0, -1.0 if mount == "feet" else 1.0]), 12.0 if mount == "feet" else 40.0, gain=0.88)

        # 7. Hand grip SE(3) tasks + external mass collection for CoM balancing
        external_loads_cur: list[tuple[int, np.ndarray, float]] = []
        if hip_db:
            c_r = mj_to_render_pos(hip_db_centre(myo, data))
            for gspec in hand_grips:
                sgn = 1.0 if gspec["side"] == "l" else -1.0
                gspec["target"] = list(c_r + np.array([sgn * (DB_HALF_LEN - DB_HANDLE_RADIUS), 0.0, 0.0]))
        for gspec in hand_grips:
            side = gspec["side"]
            b_col = -1
            if "prop" in gspec:
                pid = gspec["prop"]
                prop = solved_props[pid]
                ppos_r = np.asarray(prop["position"], dtype=np.float64)
                prot_r = Rotation.from_quat(prop["quaternion"]).as_matrix()
                off = float(gspec["offset"])
                if prop["type"] == "pullup_bar":
                    gh = prop["spec"].get("gripHeight")
                    local_pt = np.array([off, float(gh if gh is not None else prop["spec"].get("height", 2.28)), 0.0])
                    local_ax = np.array([0.0, 1.0, 0.0] if gh is not None else [1.0, 0.0, 0.0])
                elif prop["type"] == "trap_bar":
                    local_pt = np.array([off, TRAP_BAR_HANDLE_Y, 0.0])
                    local_ax = np.array([0.0, 0.0, 1.0])
                elif prop["type"] == "ez_bar":
                    local_pt, local_ax = ez_bar_grip_pose(abs(off), side)
                elif prop["type"] == "kettlebell":
                    local_pt = np.array([off, KB_HANDLE_Y, 0.0])
                    local_ax = np.array([1.0, 0.0, 0.0])
                elif "localPt" in gspec:
                    local_pt = np.asarray(gspec["localPt"], dtype=np.float64)
                    local_ax = np.asarray(gspec.get("localAxis", [1.0, 0.0, 0.0]), dtype=np.float64)
                else:
                    local_pt = np.array([off, 0.0, 0.0])
                    local_ax = np.array([1.0, 0.0, 0.0])
                target_pt_r = ppos_r + prot_r @ local_pt
                if "standoff" in gspec:
                    # Finger pads resting on the bar meet its surface on the side they face
                    target_pt_r = target_pt_r - gspec["standoff"] * unit(np.asarray(gspec["palmAxis"], dtype=np.float64))
                bar_axis_r = prot_r @ local_ax
                if pid in free_bars:
                    b_col = free_bars[pid][0]
                # A Smith bar's rails take its horizontal load, so its weight moment need not be balanced over the feet
                if prop["type"] != "pullup_bar" and prop["massKg"] > 0.0 and mount not in mount_cfg and imp.kind != "smith":
                    gpos_mj, _ = myo.grip_world(side, data)
                    external_loads_cur.append((myo.hand_grips[side].body_id, gpos_mj, 0.5 * prop["massKg"]))
            else:
                target_pt_r = np.asarray(gspec["target"], dtype=np.float64)
                bar_axis_r = np.asarray(gspec["barAxis"], dtype=np.float64)
                if "line" in gspec:
                    # A pressed dumbbell's handle follows the arm it is pressed by, across the shoulders or along the upper arm
                    bar_axis_r = mj_to_render_pos(press_handle_line(gspec["line"], lambda b: data.xpos[myo.body_id(b)], side)[0])
                elif mount == "leg_lever" and side == "r":
                    # The leg-lever barbell pitches with the abducting leg, so the fist closes round that shaft line
                    bar_axis_r = leg_lever_bar_pose_render(myo, data)[1][:, 0]

            cur_pos_mj, cur_rot_mj = myo.grip_world(side, data, gspec.get("at"))
            jacp_mj, jacr_mj = myo.grip_jacobian(side, data, gspec.get("at"))
            j_pos = np.zeros((3, n_var), dtype=np.float64)
            j_pos[:, : myo.n_body_dofs] = R_MJ_TO_RENDER @ (jacp_mj @ p_mat)
            if b_col >= 0:
                j_pos[:, b_col : b_col + 3] = -np.eye(3)
            if "under" in gspec:
                # Across and down the palm holds its target; fore and aft the wrist follows its stacking point
                add_task(j_pos, mj_to_render_pos(cur_pos_mj) - target_pt_r, np.array([1.0, 1.0, 0.0]) * gspec["positionCost"], gain=0.88)
                ref = gspec["under"]
                ref_p = myo.landmark_world(ref, data) if ref in myo.landmarks else data.xpos[myo.body_id(ref)]
                ref_j = myo.landmark_jacobian(ref, data) if ref in myo.landmarks else _body_jacp(myo, data, ref)
                wrist = myo.hand_grips[side].body_name.replace("capitate", "lunate")
                j_rel = np.zeros((1, n_var), dtype=np.float64)
                j_rel[0, : myo.n_body_dofs] = (R_MJ_TO_RENDER @ ((_body_jacp(myo, data, wrist) - ref_j) @ p_mat))[2]
                err = mj_to_render_pos(data.xpos[myo.body_id(wrist)] - ref_p)[2:]
                add_task(j_rel, err, gspec["positionCost"], gain=0.88)
            else:
                add_task(j_pos, mj_to_render_pos(cur_pos_mj) - target_pt_r, gspec["positionCost"], gain=0.88)
            if pose.forearms_vertical:
                # The elbow stands straight under the fist: across and fore and aft, the grip's place sets it
                elbow = f"ulna_{side}"
                j_fa = np.zeros((2, n_var), dtype=np.float64)
                j_fa[:, : myo.n_body_dofs] = (R_MJ_TO_RENDER @ ((_body_jacp(myo, data, elbow) - jacp_mj) @ p_mat))[[0, 2]]
                add_task(j_fa, mj_to_render_pos(data.xpos[myo.body_id(elbow)] - cur_pos_mj)[[0, 2]], FOREARM_VERTICAL_COST, gain=0.88)

            if gspec["orientationCost"] > 0.0:
                target_rot_mj = _build_grip_target_rot_mj(side, bar_axis_r, gspec["palmDir"], gspec["grip"])
                e_rot_mj = _rotation_error_vec(cur_rot_mj, target_rot_mj)
                j_ori = np.zeros((3, n_var), dtype=np.float64)
                j_ori[:, : myo.n_body_dofs] = R_MJ_TO_RENDER @ (jacr_mj @ p_mat)
                add_task(j_ori, mj_to_render_pos(e_rot_mj), gspec["orientationCost"], gain=0.85)
            axes: list[tuple[np.ndarray, np.ndarray, float]] = []
            if "palmAxis" in gspec:
                # The palm (or the finger pads touching the bar) faces its target direction; roll about it is free
                a_hand = cur_rot_mj @ gspec["palmLocal"] if "palmLocal" in gspec else cur_rot_mj[:, 1]
                axes.append((a_hand, unit(render_to_mj_pos(np.asarray(gspec["palmAxis"], dtype=np.float64))), gspec.get("axisCost", GRIP_AXIS_COST)))
            if "palmAxis" not in gspec or "padLineCost" in gspec:
                # The handle must run along the fitted grip axis or it exits through the fingers (or misses a finger pad); roll is free
                a_hand, b_bar = cur_rot_mj[:, 0], unit(render_to_mj_pos(bar_axis_r))
                axes.append((a_hand, b_bar if float(a_hand @ b_bar) >= 0.0 else -b_bar, gspec.get("padLineCost", gspec.get("axisCost", GRIP_AXIS_COST))))
            for a_hand, b_bar, cost in axes:
                j_axis = np.zeros((3, n_var), dtype=np.float64)
                j_axis[:, : myo.n_body_dofs] = _skew(b_bar) @ _skew(a_hand) @ (jacr_mj @ p_mat)
                add_task(j_axis, np.cross(a_hand, b_bar), cost, gain=0.85)

        if goblet or has_plate:
            # One rigid bell or plate between both palms: their spacing is set by it, wherever the recipe puts it
            if has_plate:
                sep_x = 2.0 * (PLATE_RADIUS - 0.011)
            elif goblet_kb:
                sep_x = 2.0 * KB_HORN_MID_X
            else:
                sep_x = 2.0 * (DB_GOBLET_HEAD_RADIUS - DB_HANDLE_RADIUS)
            jp_l, jp_r = myo.grip_jacobian("l", data)[0], myo.grip_jacobian("r", data)[0]
            j_sep = np.zeros((3, n_var), dtype=np.float64)
            j_sep[:, : myo.n_body_dofs] = R_MJ_TO_RENDER @ ((jp_l - jp_r) @ p_mat)
            sep_r = mj_to_render_pos(myo.grip_world("l", data)[0] - myo.grip_world("r", data)[0])
            if abs(pose.joints.get("lumbar_rot", 0.0)) > 1.0 or abs(pel_deg[1]) > 1.0:
                sh_lr = mj_to_render_pos(data.xpos[myo.body_id("humerus_l")] - data.xpos[myo.body_id("humerus_r")])
                sep_dir = unit(np.array([sh_lr[0], 0.0, sh_lr[2]])) if np.hypot(sh_lr[0], sh_lr[2]) > 0.05 else np.array([1.0, 0.0, 0.0])
            else:
                sep_dir = np.array([1.0, 0.0, 0.0])
            add_task(j_sep, sep_r - sep_x * sep_dir, GOBLET_SPACING_COST, gain=0.88)
        elif med_ball:
            rad = float(next(p["spec"].get("radius", MED_BALL_RADIUS) for p in solved_props.values() if p["type"] == "medicine_ball"))
            jp_l, jp_r = (myo.grip_jacobian(s, data, myo.palm_point(s))[0] for s in ("l", "r"))
            p_l, p_r = (myo.grip_world(s, data, myo.palm_point(s))[0] for s in ("l", "r"))
            j_sep = np.zeros((3, n_var), dtype=np.float64)
            j_sep[:, : myo.n_body_dofs] = R_MJ_TO_RENDER @ ((jp_l - jp_r) @ p_mat)
            add_task(j_sep, mj_to_render_pos(p_l - p_r) - np.array([2.0 * (rad + 0.002), 0.0, 0.0]), GOBLET_SPACING_COST, gain=0.88)

        # Include hand-held, goblet, medicine ball, plate, and battle-rope masses in IK CoM balance
        for prop in solved_props.values():
            if prop["type"] == "medicine_ball" and prop["massKg"] > 0.0:
                for side in ("l", "r"):
                    external_loads_cur.append((myo.hand_grips[side].body_id, myo.grip_world(side, data, myo.palm_point(side))[0], 0.5 * prop["massKg"]))
                continue
            if prop["type"] in ("plate", "battle_ropes", "jump_rope") and prop["massKg"] > 0.0:
                for side in ("l", "r"):
                    external_loads_cur.append((myo.hand_grips[side].body_id, myo.grip_world(side, data)[0], 0.5 * prop["massKg"]))
                continue
            if prop["type"] not in ("dumbbell", "kettlebell") or prop["massKg"] <= 0.0:
                continue
            att = prop["spec"].get("attachTo")
            if att in ("hand_l", "hand_r", "rack_l", "rack_r"):
                side = att[-1]
                external_loads_cur.append((myo.hand_grips[side].body_id, myo.grip_world(side, data)[0], prop["massKg"]))
            elif att == "goblet":
                for side in ("l", "r"):
                    external_loads_cur.append((myo.hand_grips[side].body_id, myo.grip_world(side, data)[0], 0.5 * prop["massKg"]))

        # 8. Optional torso direction task
        if pose.torso_dir_r is not None:
            jr_torso = np.zeros((3, myo.model.nv), dtype=np.float64)
            mujoco.mj_jacBody(myo.model, data, None, jr_torso, bid_torso)
            d_mj = data.xmat[bid_torso].reshape(3, 3) @ torso_up_local
            tdir_mj = unit(render_to_mj_pos(np.asarray(pose.torso_dir_r, dtype=np.float64)))
            j_dir = np.zeros((3, n_var), dtype=np.float64)
            j_dir[:, : myo.n_body_dofs] = -_skew(d_mj) @ (jr_torso @ p_mat)
            add_task(j_dir, d_mj - tdir_mj, 26.0, gain=0.85)

        # A racked bar's weight sits on its mount, wherever the hands reach
        if imp.kind in ("barbell", "smith") and mount in mount_cfg and "bar" in solved_props:
            sname, off_r, _ = mount_cfg[mount]
            if mount == "front_shelf":
                bar_mj = render_to_mj_pos(np.asarray(solved_props["bar"]["position"], dtype=np.float64))
                external_loads_cur += [(bid, pt, 0.5 * solved_props["bar"]["massKg"]) for bid, pt in myo.front_rack_points(bar_mj, data)]
            else:
                lm_body = myo.landmarks[sname].body_id
                mount_mj = myo.landmark_world(sname, data) - render_to_mj_pos(off_r)
                if mount == "ssb_yoke":
                    mount_mj = mount_mj + render_to_mj_pos(np.array([0.0, -SSB_CAMBER_DROP, SSB_CAMBER_FWD]))
                external_loads_cur.append((lm_body, mount_mj, solved_props["bar"]["massKg"]))
        elif imp.kind in ("barbell", "smith") and mount == "zercher" and "bar" in solved_props:
            for sfx in ("l", "r"):
                external_loads_cur.append((myo.landmarks[f"elbow_crook_{sfx}"].body_id, myo.landmark_world(f"elbow_crook_{sfx}", data), 0.5 * solved_props["bar"]["massKg"]))
        elif imp.kind in ("barbell", "smith") and mount == "feet" and "bar" in solved_props:
            for sfx in ("l", "r"):
                mid = 0.5 * (myo.landmark_world(f"heel_sole_{sfx}", data) + myo.landmark_world(f"ball_sole_{sfx}", data))
                external_loads_cur.append((myo.landmarks[f"ball_sole_{sfx}"].body_id, mid, 0.5 * solved_props["bar"]["massKg"]))

        # A machine's fixed load weighs on the body where it acts, so the pose leans into its downward share
        for name, mag, dir_r in machine_loads(imp) if imp.kind == "machine" else ():
            down_kg = -mag * float(unit(np.asarray(dir_r, dtype=np.float64))[1]) / GRAVITY_M_S2
            if down_kg <= 0.0:
                continue
            if name in ("l", "r"):
                external_loads_cur.append((myo.hand_grips[name].body_id, myo.grip_world(name, data)[0], down_kg))
            else:
                external_loads_cur.append((myo.landmarks[name].body_id, myo.landmark_world(name, data), down_kg))
        if imp.wrist_roller and imp.mass_kg > 0.0:
            for side in ("l", "r"):
                external_loads_cur.append((myo.hand_grips[side].body_id, myo.grip_world(side, data)[0], 0.5 * imp.mass_kg))

        # 9. Combined Human + Load CoM Balance Task
        if com_target_r is not None and com_cost_r is not None:
            m_body = myo.total_mass_kg
            com_w = m_body * data.subtree_com[1].copy()
            j_com_mj = np.zeros((3, myo.model.nv), dtype=np.float64)
            mujoco.mj_jacSubtreeCom(myo.model, data, j_com_mj, 1)
            j_w = m_body * (j_com_mj @ p_mat)
            m_tot = m_body
            for bid_l, pos_l, mass_l in external_loads_cur:
                jp_l = np.zeros((3, myo.model.nv), dtype=np.float64)
                mujoco.mj_jac(myo.model, data, jp_l, None, pos_l, bid_l)
                com_w += mass_l * pos_l
                j_w += mass_l * (jp_l @ p_mat)
                m_tot += mass_l
            j_com_full = np.zeros((3, n_var), dtype=np.float64)
            j_com_full[:, : myo.n_body_dofs] = R_MJ_TO_RENDER @ (j_w / m_tot)
            add_task(j_com_full, mj_to_render_pos(com_w / m_tot) - com_target_r - _cable_lean_r(myo, data, imp, com_target_r, stance, is_end), com_cost_r, gain=0.85)
            if com_band_z is not None:
                z_com = float(mj_to_render_pos(com_w / m_tot)[2])
                com_rows = [(-j_com_full[2], z_com - com_band_z[0]), (j_com_full[2], com_band_z[1] - z_com)]

        # 10. Soft preference on free barbell position
        if touch:
            y_chest, z_touch = bench_touch_point(myo, data, recipe.motion.touch_footward_m)
            free_bars["bar"][1]["prefer"] = [0.0, y_chest + BAR_SHAFT_RADIUS + 0.002 - dip_y, z_touch]
            if imp.kind == "smith":
                # The Smith track is set where the bar touches the chest, so it follows the chest too
                free_bars["bar"][1]["z"] = [z_touch - 0.005, z_touch + 0.005]
        for pid, (b_col, bspec) in free_bars.items():
            pref = bspec.get("prefer")
            pcost = np.asarray(bspec.get("preferCost", [0.0, 0.0, 0.0]), dtype=np.float64)
            if pref is not None and np.any(pcost > 0):
                bp_r = np.asarray(solved_props[pid]["position"], dtype=np.float64)
                w2 = pcost * pcost
                h_mat[b_col : b_col + 3, b_col : b_col + 3] += np.diag(w2)
                g_vec[b_col : b_col + 3] += w2 * 0.85 * (bp_r - np.asarray(pref, dtype=np.float64))

        step_lim = 0.09 if it < 60 else 0.04
        lb = np.full(n_var, -step_lim, dtype=np.float64)
        ub = np.full(n_var, step_lim, dtype=np.float64)
        lb[6:nb] = np.maximum(-step_lim, lo_it[6:] - q[myo.body_hinge_qadrs])
        ub[6:nb] = np.minimum(step_lim, hi_it[6:] - q[myo.body_hinge_qadrs])

        for pid, (b_col, bspec) in free_bars.items():
            bp_r = solved_props[pid]["position"]
            for axis_i, axis_k in enumerate(("x", "y", "z")):
                if axis_k in bspec:
                    blo, bhi = float(bspec[axis_k][0]), float(bspec[axis_k][1])
                    # A bar starting off its bounds (a racked Smith bar off its track) steps toward them, not into an infeasible QP
                    lb[b_col + axis_i] = np.clip(blo - bp_r[axis_i], -step_lim, step_lim)
                    ub[b_col + axis_i] = np.clip(bhi - bp_r[axis_i], -step_lim, step_lim)
                else:
                    lb[b_col + axis_i] = 0.0
                    ub[b_col + axis_i] = 0.0

        bar_vars_info = {
            pid: (
                free_bars[pid][0] if pid in free_bars else -1,
                np.asarray(prop["position"], dtype=np.float64),
                AB_WHEEL_HANDLE_RADIUS if prop["type"] == "ab_wheel" else BAR_SHAFT_RADIUS,
            )
            for pid, prop in solved_props.items()
            if prop["type"] in ("barbell", "ab_wheel") and mount != "leg_lever"
        }
        if stance.name == "hanging_bar" and pose.pelvis_pos_r is not None and pose.pelvis_pos_r[1] > 1.5:
            pbar = next((p for p in props_spec if p["type"] == "pullup_bar"), None)
            if pbar is not None:
                bar_vars_info["pbar"] = (-1, np.array([0.0, float(pbar.get("height", 2.28)), 0.0]), 0.016)
        v_all = myo.skin.vertices(data)
        n_box: list[np.ndarray] = []

        def get_normals(_v: np.ndarray = v_all, _box: list[np.ndarray] = n_box) -> np.ndarray:
            if not _box:
                _box.append(myo.skin.normals(_v))
            return _box[0]

        g_rows, h_vals = _collect_clearance_inequalities(
            myo, data, p_mat, bar_vars_info, n_var, step_scale=0.65, extra_guards=delt_guards, radial_guards=rack_hand_guards, all_v=v_all, get_normals=get_normals
        )
        soles = sole_points(myo, data, drop)
        g_pad, h_pad = _pad_clearance_inequalities(
            myo, data, p_mat, pad_boxes, n_var, step_scale=0.65, soles=soles, extra_guards=palm_pad_guards, all_v=v_all, get_normals=get_normals, guarded=pad_guarded_mask
        )
        g_db, h_db = _dumbbell_clearance_inequalities(
            myo, data, p_mat, solved_props, n_var, step_scale=0.65, pad_boxes=pad_boxes, all_v=v_all, get_normals=get_normals
        )
        g_fl, h_fl = _floor_clearance_inequalities(
            myo, data, p_mat, n_var, step_scale=0.65, bodies=floor_guarded, planted=floor_planted, soles=soles, flat=not stance.drop_to_floor, all_v=v_all, guarded=floor_guarded_mask
        )
        g_tb, h_tb = _multi_seg_bar_clearance_inequalities(
            myo, data, p_mat, solved_props, free_bars, n_var, step_scale=0.65, all_v=v_all, get_normals=get_normals
        )
        g_rows, h_vals = g_rows + g_tb + g_pad + g_db + g_fl + [g for g, _ in com_rows], h_vals + h_tb + h_pad + h_db + h_fl + [0.65 * h for _, h in com_rows]
        if stance.knee_arm_contact:
            g_ka, h_ka = _leg_arm_clearance_inequalities(myo, data, p_mat, n_var, step_scale=0.65, all_v=v_all, get_normals=get_normals)
            g_rows, h_vals = g_rows + g_ka, h_vals + h_ka
        if imp.kind == "machine" and imp.machine_kind == "hip_adductor":
            g_th, h_th = _thigh_gap_inequality(myo, data, p_mat, ADDUCTOR_THIGH_GAP_M, n_var, step_scale=0.65)
            g_rows, h_vals = g_rows + g_th, h_vals + h_th

        h_mat = 0.5 * (h_mat + h_mat.T) + 1e-6 * np.eye(n_var)
        g_mat = np.vstack(g_rows) if g_rows else None
        h_vec = np.asarray(h_vals, dtype=np.float64) if h_vals else None

        dv = solve_qp(P=h_mat, q=g_vec, G=g_mat, h=h_vec, lb=lb, ub=ub, solver="daqp")
        if dv is None and g_mat is not None:
            # Infeasible this step: keep pushing violated clearances out as stiff penalties instead of dropping them
            viol = h_vec < 0.0
            gv = g_mat[viol] * CLEARANCE_PENALTY
            dv = solve_qp(P=h_mat + gv.T @ gv, q=g_vec - gv.T @ (h_vec[viol] * CLEARANCE_PENALTY), lb=lb, ub=ub, solver="daqp")
        if dv is None:
            dv = solve_qp(P=h_mat, q=g_vec, lb=lb, ub=ub, solver="daqp")
        if dv is None:
            break

        # Damp two-cycle Gauss-Newton reversals on inverted hand-balanced levers
        if it >= 10 and len(stance.hand_floor_sides) == 2 and stance.com_sites:
            flip = (dv * prev_dv) < -1e-5
            osc_damp[flip] = np.minimum(osc_damp[flip] * 2.0 + 50.0, 2000.0)
            osc_damp[~flip] *= 0.95
        prev_dv[:] = dv

        q = _integrate_reduced_step(myo, q, dv[: myo.n_body_dofs], lo_it, hi_it)
        for pid, (b_col, bspec) in free_bars.items():
            bp_r = np.asarray(solved_props[pid]["position"], dtype=np.float64) + dv[b_col : b_col + 3]
            for axis_i, axis_k in enumerate(("x", "y", "z")):
                if axis_k in bspec:
                    bp_r[axis_i] = float(np.clip(bp_r[axis_i], bspec[axis_k][0], bspec[axis_k][1]))
            solved_props[pid]["position"] = [round(float(x), 5) for x in bp_r]

        if float(np.linalg.norm(dv)) < 1e-4 and it > 25:
            q_h = q[myo.body_hinge_qadrs]
            if it >= ramp_start + FORM_RAMP_ITERS or (it < ramp_start and np.all((q_h >= hinge_lo[6:]) & (q_h <= hinge_hi[6:]))):
                break
            ramp_start = min(ramp_start, it + 1)

    if mount == "leg_lever" and "bar" in solved_props:
        d_fin = mujoco.MjData(myo.model)
        d_fin.qpos[:] = q
        mujoco.mj_kinematics(myo.model, d_fin)
        bp_fin, rot_fin = leg_lever_bar_pose_render(myo, d_fin)
        solved_props["bar"]["position"] = [round(float(x), 5) for x in bp_fin]
        solved_props["bar"]["quaternion"] = [round(float(x), 6) for x in Rotation.from_matrix(rot_fin).as_quat()]
    if any(p["type"] == "rolling_barbell" for p in solved_props.values()):
        data.qpos[:] = q
        mujoco.mj_kinematics(myo.model, data)
        for prop in solved_props.values():
            if prop["type"] == "rolling_barbell":
                g_r = mj_to_render_pos(myo.grip_world(prop["spec"]["side"], data)[0])
                prop["position"] = [round(float(g_r[0]), 5), ROLL_BAR_PLATE_RADIUS, round(float(g_r[2]), 5)]

    return FrameSolveResult(qpos=q, solved_props=solved_props)
