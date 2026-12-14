"""Real MuJoCo inverse dynamics, friction-cone equilibrium, 416-muscle static optimization, and 3D audits."""

from __future__ import annotations

import itertools
from typing import Any

import mujoco
import numpy as np
from qpsolvers import solve_qp
from scipy.spatial.transform import Rotation

from rigfit.equipment import (
    AB_WHEEL_HALF_WIDTH,
    AB_WHEEL_HANDLE_HALF_LEN,
    AB_WHEEL_HANDLE_RADIUS,
    AB_WHEEL_RADIUS,
    BAND_RADIUS,
    BAR_PLATE_HALF_THICK,
    BAR_PLATE_RADIUS,
    BAR_PLATE_X,
    BAR_SHAFT_HALF_LEN,
    BAR_SHAFT_RADIUS,
    DB_HALF_LEN,
    DB_HANDLE_LEN,
    DB_HANDLE_RADIUS,
    DB_HEAD_LEN,
    DB_HEAD_RADIUS,
    EZ_BAR_PLATE_HALF_THICK,
    EZ_BAR_PLATE_RADIUS,
    EZ_BAR_PLATE_X,
    KB_BELL_RADIUS,
    LEG_LEVER_PLATE_HALF_THICK,
    LEG_LEVER_PLATE_RADIUS,
    LEG_LEVER_PLATE_X,
    LEG_LEVER_SHAFT_HALF_LEN,
    MED_BALL_RADIUS,
    PLATE_HALF_THICK,
    PLATE_RADIUS,
    ROLL_BAR_PLATE_HALF_THICK,
    ROLL_BAR_PLATE_RADIUS,
    ROLL_BAR_PLATE_Z,
    ROLL_BAR_SHAFT_HALF_LEN,
    SHOULDER_TOP_BODIES,
    SSB_CAMBER_DROP,
    SSB_CAMBER_FWD,
    TRAP_BAR_PLATE_X,
    PropOBB,
    ez_bar_local_segments,
    kettlebell_local_segments,
    obb_signed_distance,
    prop_obbs,
    prop_signed_distance,
    segment_obb_penetration_mm,
    segment_point_dists,
    ssb_bar_segments,
    surface_distance_mm,
    trap_bar_local_segments,
)
from rigfit.musculoskeletal import (
    FRICTION_MU,
    GRAVITY_M_S2,
    MUSCLE_GROUP_LABELS,
    MyoBody,
    clamp_joint_range_rad,
    friction_pyramid_rows,
    mj_to_render_pos,
    render_to_mj_pos,
    tangent_basis,
    unit,
)
from rigfit.recipes import ExerciseRecipe, expand_joint_ranges
from rigfit.skin import capsule_clearance

# Allowed overlap (mm): skin compression against rigid steel (bars, handles); against pads, which are rigid boxes
# here, the 1-2 cm a gym's 3-5 cm upholstery compresses under a body plus the skin
RIGID_CONTACT_TOL_MM = 3.0
PAD_CONTACT_TOL_MM = 18.0

# Max gap (mm) from a physical support surface for a unilateral landmark to bear support force
MAX_UNILATERAL_CONTACT_GAP_MM = 35.0
HIP_SKIN_BODIES = ("pelvis", "lumbar5", "femur_l", "femur_r")  # skin that rests on a seat
# How far inside its form range a braced spine is planned and held, so the lift's sway never carries it to the edge
SPINE_BRACE_MARGIN_DEG = 2.0


def _normalize_external_loads(
    external_loads: list[dict[str, Any]],
) -> list[tuple[int, np.ndarray, np.ndarray, float, str | None]]:
    """Normalize mixed forceMj / massKg loads into (body_id, pos_mj, force_mj, mass_kg, side)."""
    g_vec_mj = np.array([0.0, 0.0, -GRAVITY_M_S2], dtype=np.float64)
    out: list[tuple[int, np.ndarray, np.ndarray, float, str | None]] = []
    for load in external_loads:
        pos_mj = np.asarray(load["pos_mj"], dtype=np.float64)
        bid = int(load["body_id"])
        side = load.get("side")
        if "forceMj" in load and load["forceMj"] is not None:
            f_ext = np.asarray(load["forceMj"], dtype=np.float64)
            if float(np.linalg.norm(f_ext)) > 1e-6:
                out.append((bid, pos_mj, f_ext, 0.0, side))
        else:
            mass = float(load.get("massKg", 0.0))
            if mass > 0.0:
                out.append((bid, pos_mj, mass * g_vec_mj, mass, side))
    return out


def _build_contact_patches(
    myo: MyoBody,
    data: mujoco.MjData,
    contact_specs: list[dict[str, Any]],
    support_obbs: list[PropOBB],
    solved_props: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Expand physically verified support contacts into support-area patches; drop hovering unilateral sites."""
    patches: list[dict[str, Any]] = []
    contact_audits: list[dict[str, Any]] = []
    aw = (solved_props or {}).get("bar")
    if aw is not None and aw.get("type") != "ab_wheel":
        aw = None

    for cs in contact_specs:
        kind = cs.get("kind", "landmark")
        normal_mj = unit(render_to_mj_pos(np.asarray(cs.get("normal", [0.0, 1.0, 0.0]), dtype=np.float64)))
        bilateral = bool(cs.get("bilateral", False))

        if kind == "smith_rail":
            side = cs["side"]
            pos_mj, _ = myo.grip_world(side, data)
            patches.append(
                {
                    "name": f"smith_rail_{side}",
                    "body_id": myo.hand_grips[side].body_id,
                    "pos_mj": pos_mj,
                    "normal_mj": normal_mj,
                    "bilateral": True,
                    "has_torque": False,
                    "horizontal_only": True,
                }
            )
            continue

        if kind == "grip":
            side = cs["side"]
            pos_mj, r_mj = myo.grip_world(side, data)
            if solved_props and (pid := cs.get("propId")) and pid in solved_props:
                pos_r = mj_to_render_pos(pos_mj)
                prop = solved_props[pid]
                bp = np.asarray(prop["position"], dtype=np.float64)
                if prop["type"] == "dumbbell":
                    gap_mm = (float(np.linalg.norm(pos_r - bp)) + abs(float(bp[1]) - DB_HEAD_RADIUS)) * 1000.0
                else:
                    ax = Rotation.from_quat(prop["quaternion"]).apply(np.array([0.0, 0.0, 1.0]))
                    d_shaft = float(segment_point_dists(pos_r[None, :], bp - ROLL_BAR_SHAFT_HALF_LEN * ax, bp + ROLL_BAR_SHAFT_HALF_LEN * ax)[0])
                    gap_mm = (d_shaft + abs(float(bp[1]) - ROLL_BAR_PLATE_RADIUS)) * 1000.0
            elif not bilateral and aw is not None:
                aw_pos = np.asarray(aw["position"], dtype=np.float64)
                aw_ax = Rotation.from_quat(aw["quaternion"]).apply([1.0, 0.0, 0.0])
                d = mj_to_render_pos(pos_mj) - aw_pos
                off_mm = float(np.linalg.norm(d - (d @ aw_ax) * aw_ax)) * 1000.0
                floor_gap_mm = abs(float(aw_pos[1]) - AB_WHEEL_RADIUS) * 1000.0
                gap_mm = max(off_mm, floor_gap_mm)
            elif not bilateral:
                palm_mj, r_palm = myo.grip_world(side, data, myo.palm_point(side))
                g_grip = surface_distance_mm(mj_to_render_pos(pos_mj), support_obbs)
                g_palm = surface_distance_mm(mj_to_render_pos(palm_mj), support_obbs)
                if g_palm <= g_grip:
                    pos_mj, r_mj, gap_mm = palm_mj, r_palm, g_palm
                else:
                    gap_mm = g_grip
            else:
                gap_mm = 0.0
            active = bilateral or gap_mm <= MAX_UNILATERAL_CONTACT_GAP_MM
            contact_audits.append({"name": f"grip_{side}", "surfaceGapMm": round(gap_mm, 2), "active": active, "bilateral": bilateral})
            if not active:
                continue
            # Flat palm and finger pads form a 2D contact patch (heel of palm to finger pads, across knuckles)
            if not bilateral and abs(float(r_mj[:, 1] @ normal_mj)) > 0.6:
                foot_pts = [
                    (tag, pos_mj + du * r_mj[:, 0] + df * r_mj[:, 2])
                    for tag, du, df in (("hm", -0.025, -0.02), ("hl", 0.025, -0.02), ("fm", -0.025, 0.07), ("fl", 0.025, 0.07))
                ]
                on_surf = [(tag, pt) for tag, pt in foot_pts if surface_distance_mm(mj_to_render_pos(pt), support_obbs) <= MAX_UNILATERAL_CONTACT_GAP_MM]
                if on_surf:
                    for tag, pt in on_surf:
                        patches.append(
                            {
                                "name": f"grip_{side}_{tag}",
                                "body_id": myo.hand_grips[side].body_id,
                                "pos_mj": pt,
                                "normal_mj": normal_mj,
                                "bilateral": False,
                                "has_torque": False,
                            }
                        )
                    continue
            patches.append(
                {
                    "name": f"grip_{side}",
                    "body_id": myo.hand_grips[side].body_id,
                    "pos_mj": pos_mj,
                    "normal_mj": normal_mj,
                    "bilateral": bilateral,
                    "has_torque": bilateral,
                }
            )
            continue

        lname = cs["landmark"]
        lm = myo.landmarks[lname]
        pos_mj = myo.landmark_world(lname, data)
        pos_r = mj_to_render_pos(pos_mj)
        gap_mm = surface_distance_mm(pos_r, support_obbs)
        if gap_mm > MAX_UNILATERAL_CONTACT_GAP_MM:
            # The body part may rest on the support beside its landmark (bent toes, a rolled pelvis): use the
            # skin around the landmark nearest the support instead
            near = myo.skin.vertices(data)
            if lname == "pelvis_bottom":
                # A seat bears the hips' skin wherever it meets it, buttocks or thighs, as the solver seats them
                near = near[myo.skin.vertex_mask({myo.body_id(b) for b in HIP_SKIN_BODIES})]
            else:
                near = near[np.linalg.norm(near - pos_mj, axis=1) < 0.12]
            if len(near):
                gaps = [surface_distance_mm(mj_to_render_pos(p), support_obbs) for p in near]
                k = int(np.argmin(gaps))
                if gaps[k] < gap_mm:
                    pos_mj, gap_mm = near[k], gaps[k]
        active = bilateral or gap_mm <= MAX_UNILATERAL_CONTACT_GAP_MM
        contact_audits.append({"name": lname, "surfaceGapMm": round(gap_mm, 2), "active": active, "bilateral": bilateral})
        if not active:
            continue

        if lname.startswith(("heel_sole_", "ball_sole_")):
            offsets = (("med", -0.038, 0.0), ("lat", 0.038, 0.0))
        elif lname == "pelvis_back":
            # Supine sacrum + gluteal contact footprint extending across lower back (+Y_mj = -Z_render)
            offsets = (("fl", 0.09, -0.06), ("fr", -0.09, -0.06), ("bl", 0.09, 0.10), ("br", -0.09, 0.10))
        elif lname == "pelvis_front":
            # Prone anterior pelvis + lower belly + upper thigh footprint (-Y_mj = +Z_render headward)
            offsets = (("fl", 0.09, -0.14), ("fr", -0.09, -0.14), ("bl", 0.09, 0.06), ("br", -0.09, 0.06))
        elif lname in ("upper_back", "lower_back", "chest_sternum", "bar_shelf"):
            offsets = (("l", 0.08, 0.0), ("r", -0.08, 0.0))
        elif lname == "pelvis_bottom":
            offsets = (("fl", 0.09, -0.09), ("fr", -0.09, -0.09), ("bl", 0.09, 0.07), ("br", -0.09, 0.07))
        else:
            offsets = (("", 0.0, 0.0),)

        for tag, dx, dy in offsets:
            patches.append(
                {
                    "name": f"{lname}_{tag}" if tag else lname,
                    "body_id": lm.body_id,
                    "pos_mj": pos_mj + np.array([dx, dy, 0.0]),
                    "normal_mj": normal_mj,
                    "bilateral": bilateral,
                    "has_torque": False,
                }
            )
    return patches, contact_audits


def _solve_contact_equilibrium(
    myo: MyoBody,
    data: mujoco.MjData,
    patches: list[dict[str, Any]],
    norm_loads: list[tuple[int, np.ndarray, np.ndarray, float, str | None]],
) -> tuple[bool, float, np.ndarray, list[dict[str, Any]], float, np.ndarray]:
    """Solve 6D Newton-Euler static equilibrium under unilateral friction cones via DAQP."""
    m_body = myo.total_mass_kg
    com_body_mj = data.subtree_com[1].copy()
    f_grav = m_body * np.array([0.0, 0.0, -GRAVITY_M_S2], dtype=np.float64)
    tau_grav = np.cross(com_body_mj, f_grav)
    m_total = m_body
    com_weighted = m_body * com_body_mj

    for _, pos_mj, f_ext, mass_kg, _ in norm_loads:
        f_grav = f_grav + f_ext
        tau_grav = tau_grav + np.cross(pos_mj, f_ext)
        if mass_kg > 0.0:
            m_total += mass_kg
            com_weighted = com_weighted + mass_kg * pos_mj

    combined_com_mj = com_weighted / m_total
    b_eq = np.concatenate([-f_grav, -tau_grav])
    expected_vertical_n = float(-f_grav[2])

    col_slices: list[tuple[int, int, dict[str, Any], np.ndarray]] = []
    n_vars = 0
    for p in patches:
        dim = 6 if p["has_torque"] else 3
        col_slices.append((n_vars, n_vars + dim, p, tangent_basis(p["normal_mj"])))
        n_vars += dim

    if n_vars == 0:
        return False, float(np.linalg.norm(b_eq)), np.zeros(myo.model.nv), [], expected_vertical_n, combined_com_mj

    n_tot = n_vars + 6
    a_eq = np.zeros((6, n_tot), dtype=np.float64)
    g_rows: list[np.ndarray] = []
    lb = np.full(n_tot, -np.inf, dtype=np.float64)
    ub = np.full(n_tot, np.inf, dtype=np.float64)

    for c0, c1, p, basis in col_slices:
        pos = p["pos_mj"]
        a_eq[0:3, c0 : c0 + 3] = basis
        for k in range(3):
            a_eq[3:6, c0 + k] = np.cross(pos, basis[:, k])
        if p.get("horizontal_only"):
            lb[c0] = 0.0
            ub[c0] = 0.0
        elif not p["bilateral"]:
            lb[c0] = 0.0
            g_rows.extend(friction_pyramid_rows(n_tot, c0, FRICTION_MU))
        if p["has_torque"]:
            a_eq[3:6, c0 + 3 : c1] = np.eye(3)
            lb[c0 + 3 : c1] = -45.0
            ub[c0 + 3 : c1] = 45.0

    a_eq[:, n_vars:] = np.eye(6)
    p_diag = np.ones(n_tot, dtype=np.float64)
    for c0, c1, p, _ in col_slices:
        if p["has_torque"]:
            p_diag[c0 + 3 : c1] = 25.0
        if p.get("horizontal_only"):
            p_diag[c0 + 1 : c0 + 3] = 500.0
    p_diag[n_vars:] = 1e8

    g_mat = np.vstack(g_rows) if g_rows else None
    h_vec = np.zeros(len(g_rows), dtype=np.float64) if g_rows else None
    sol = solve_qp(P=np.diag(p_diag), q=np.zeros(n_tot), G=g_mat, h=h_vec, A=a_eq, b=b_eq, lb=lb, ub=ub, solver="daqp")
    if sol is None:
        return False, float(np.linalg.norm(b_eq)), np.zeros(myo.model.nv), [], expected_vertical_n, combined_com_mj

    residual = float(np.linalg.norm(sol[n_vars:]))
    feasible = residual < 1e-2

    qfrc_contacts = np.zeros(myo.model.nv, dtype=np.float64)
    forces_out: list[dict[str, Any]] = []
    for c0, c1, p, basis in col_slices:
        f_world = basis @ sol[c0 : c0 + 3]
        jacp = np.zeros((3, myo.model.nv), dtype=np.float64)
        jacr = np.zeros((3, myo.model.nv), dtype=np.float64)
        mujoco.mj_jac(myo.model, data, jacp, jacr, p["pos_mj"], p["body_id"])
        qfrc_contacts += jacp.T @ f_world
        if p["has_torque"]:
            qfrc_contacts += jacr.T @ sol[c0 + 3 : c1]
        forces_out.append(
            {
                "name": p["name"],
                "forceRenderN": [round(float(x), 2) for x in mj_to_render_pos(f_world)],
                "posRenderM": [round(float(x), 4) for x in mj_to_render_pos(p["pos_mj"])],
            }
        )

    return feasible, residual, qfrc_contacts, forces_out, expected_vertical_n, combined_com_mj


def _cylinder_clearance(pts: np.ndarray, center: np.ndarray, axis: np.ndarray, half_len: float, radius: float) -> tuple[float, int]:
    """Signed distance (negative inside) from points to a solid cylinder, and the index of the closest point."""
    rel = pts - center
    t = rel @ axis
    dx = np.abs(t) - half_len
    dr = np.linalg.norm(rel - np.outer(t, axis), axis=1) - radius
    d = np.where((dx < 0) & (dr < 0), np.maximum(dx, dr), np.hypot(np.maximum(dx, 0.0), np.maximum(dr, 0.0)))
    k = int(np.argmin(d))
    return float(d[k]), k


def audit_skin_collisions_render(
    myo: MyoBody,
    data: mujoco.MjData,
    solved_props: dict[str, dict[str, Any]],
    primary_support: tuple[tuple[str, str], ...] = (),
) -> dict[str, Any]:
    """Audit the skin (hands included) against floor, barbells, dumbbells, benches, pads & machines."""
    skin = myo.skin
    v_all = mj_to_render_pos(skin.vertices(data))
    faces = skin.faces
    name_of = {int(b): n for b, n in zip(skin.body_ids, skin.body_names)}
    min_floor_y = float(v_all[:, 1].min())
    side_faces = {side: skin.face_mask({myo.body_id(b) for b in myo.subtree_bodies(f"lunate_{side[0]}")}) for side in ("left", "right")}
    hand_faces = side_faces["left"] | side_faces["right"]

    def capsule(a: np.ndarray, b: np.ndarray, radius: float, mask: np.ndarray | None = None) -> tuple[float, str]:
        f = faces if mask is None else faces[mask]
        clr, k = capsule_clearance(v_all, f, a, b, radius)
        owners = skin.face_owner if mask is None else skin.face_owner[mask]
        return clr, name_of.get(int(owners[k]), "") if k >= 0 else ""

    # 1. Barbells, trap bars, EZ bars & rolling barbells: exact shaft/frame capsules vs every skin triangle, plates vs skin vertices
    bar_audits: list[dict[str, Any]] = []
    for pid, prop in solved_props.items():
        if prop["type"] not in ("barbell", "trap_bar", "ez_bar", "rolling_barbell", "ab_wheel"):
            continue
        bp = np.asarray(prop["position"], dtype=np.float64)
        rot = Rotation.from_quat(prop["quaternion"]).as_matrix()
        bar_ax = rot @ np.array([0.0, 0.0, 1.0] if prop["type"] == "rolling_barbell" else [1.0, 0.0, 0.0])
        if prop["type"] == "ab_wheel":
            sa, sb = bp - AB_WHEEL_HANDLE_HALF_LEN * bar_ax, bp + AB_WHEEL_HANDLE_HALF_LEN * bar_ax
            min_clr, closest = capsule(sa, sb, AB_WHEEL_HANDLE_RADIUS)
            hand_clr = {side: round(capsule(sa, sb, AB_WHEEL_HANDLE_RADIUS, mask)[0] * 1000.0, 2) for side, mask in side_faces.items()}
            d_wheel, k = _cylinder_clearance(v_all, bp, bar_ax, AB_WHEEL_HALF_WIDTH, AB_WHEEL_RADIUS)
            if d_wheel < min_clr:
                min_clr, closest = d_wheel, f"{name_of.get(int(skin.owner[k]), '')}(wheel)"
            bar_audits.append(
                {
                    "propId": pid,
                    "barRadiusMm": round(AB_WHEEL_HANDLE_RADIUS * 1000.0, 1),
                    "clearanceMm": round(min_clr * 1000.0, 2),
                    "handClearanceMm": hand_clr,
                    "closestBody": closest,
                    "clipsBody": bool(min_clr * 1000.0 < -RIGID_CONTACT_TOL_MM),
                }
            )
            continue
        is_ssb = bool(prop["spec"].get("ssb", False))
        is_leg = bool(prop["spec"].get("legLever", False))
        plate_r, plate_ht = BAR_PLATE_RADIUS, BAR_PLATE_HALF_THICK
        if prop["type"] in ("trap_bar", "ez_bar"):
            is_ez = prop["type"] == "ez_bar"
            local_segs = ez_bar_local_segments() if is_ez else trap_bar_local_segments()
            segs = [(nm, bp + rot @ a, bp + rot @ b, rad) for nm, a, b, rad in local_segs]
            h_pfx = "grip_" if is_ez else "handle_"
            handles = {nm: (sa, sb, rad) for nm, sa, sb, rad in segs if nm.startswith(h_pfx)}
            hand_clr = {
                side: round(capsule(*handles[f"{h_pfx}{side[0]}"], side_faces[side])[0] * 1000.0, 2)
                for side in ("left", "right")
            }
            min_clr, closest = 1e9, ""
            for nm, sa, sb, rad in segs:
                mask = ~hand_faces if (not is_ez and nm.startswith("riser_")) else None
                clr, body = capsule(sa, sb, rad, mask)
                if clr < min_clr:
                    min_clr, closest = clr, body
            if is_ez:
                plate_x, plate_r, plate_ht = EZ_BAR_PLATE_X, EZ_BAR_PLATE_RADIUS, EZ_BAR_PLATE_HALF_THICK
            else:
                plate_x = TRAP_BAR_PLATE_X
        elif is_ssb:
            ssb_segs = ssb_bar_segments(bp, rot)
            min_clr, closest = min(
                (capsule(a, b, rad, ~hand_faces if is_h else None) for a, b, rad, is_h in ssb_segs),
                key=lambda item: item[0],
            )
            hand_clr = {side: round(min(capsule(a, b, rad, mask)[0] for a, b, rad, _ in ssb_segs) * 1000.0, 2) for side, mask in side_faces.items()}
            plate_x = BAR_PLATE_X
        elif is_leg:
            sa, sb = bp - LEG_LEVER_SHAFT_HALF_LEN * bar_ax, bp + LEG_LEVER_SHAFT_HALF_LEN * bar_ax
            min_clr, closest = capsule(sa, sb, BAR_SHAFT_RADIUS)
            hand_clr = {side: round(capsule(sa, sb, BAR_SHAFT_RADIUS, mask)[0] * 1000.0, 2) for side, mask in side_faces.items()}
            plate_x, plate_r, plate_ht = LEG_LEVER_PLATE_X, LEG_LEVER_PLATE_RADIUS, LEG_LEVER_PLATE_HALF_THICK
        elif prop["type"] == "rolling_barbell":
            sa, sb = bp - ROLL_BAR_SHAFT_HALF_LEN * bar_ax, bp + ROLL_BAR_SHAFT_HALF_LEN * bar_ax
            min_clr, closest = capsule(sa, sb, BAR_SHAFT_RADIUS)
            hand_clr = {side: round(capsule(sa, sb, BAR_SHAFT_RADIUS, mask)[0] * 1000.0, 2) for side, mask in side_faces.items()}
            plate_x, plate_r, plate_ht = ROLL_BAR_PLATE_Z, ROLL_BAR_PLATE_RADIUS, ROLL_BAR_PLATE_HALF_THICK
        else:
            sa, sb = bp - BAR_SHAFT_HALF_LEN * bar_ax, bp + BAR_SHAFT_HALF_LEN * bar_ax
            min_clr, closest = capsule(sa, sb, BAR_SHAFT_RADIUS)
            hand_clr = {side: round(capsule(sa, sb, BAR_SHAFT_RADIUS, mask)[0] * 1000.0, 2) for side, mask in side_faces.items()}
            plate_x = BAR_PLATE_X
        for sgn in ((1.0,) if is_leg else (-1.0, 1.0)):
            p_off = rot @ np.array([sgn * plate_x, -SSB_CAMBER_DROP, SSB_CAMBER_FWD]) if is_ssb else sgn * plate_x * bar_ax
            d_plate, k = _cylinder_clearance(v_all, bp + p_off, bar_ax, plate_ht, plate_r)
            if d_plate < min_clr:
                min_clr, closest = d_plate, f"{name_of.get(int(skin.owner[k]), '')}(plate)"
        bar_audits.append(
            {
                "propId": pid,
                "barRadiusMm": round(BAR_SHAFT_RADIUS * 1000.0, 1),
                "clearanceMm": round(min_clr * 1000.0, 2),
                "handClearanceMm": hand_clr,
                "closestBody": closest,
                "clipsBody": bool(min_clr * 1000.0 < -RIGID_CONTACT_TOL_MM),
            }
        )

    # 2. Dumbbells, medicine balls, kettlebells, and weight plates vs every skin triangle
    dumbbell_audits: list[dict[str, Any]] = []
    for pid, prop in solved_props.items():
        if prop["type"] == "medicine_ball":
            c = np.asarray(prop["position"], dtype=np.float64)
            rad = float(prop["spec"].get("radius", MED_BALL_RADIUS))
            clr, closest = capsule(c, c, rad)
            hand_clr = {side: round(capsule(c, c, rad, mask)[0] * 1000.0, 2) for side, mask in side_faces.items()}
            dumbbell_audits.append(
                {
                    "propId": pid,
                    "clearanceMm": round(clr * 1000.0, 2),
                    "handClearanceMm": hand_clr,
                    "closestBody": closest,
                    "clipsBody": bool(clr * 1000.0 < -RIGID_CONTACT_TOL_MM),
                }
            )
            continue
        if prop["type"] == "plate":
            c = np.asarray(prop["position"], dtype=np.float64)
            ax = Rotation.from_quat(prop["quaternion"]).apply(np.array([0.0, 0.0, 1.0]))
            pr = float(prop["spec"].get("headRadius", PLATE_RADIUS))
            clr, k = _cylinder_clearance(v_all, c, ax, PLATE_HALF_THICK, pr)
            dumbbell_audits.append(
                {
                    "propId": pid,
                    "clearanceMm": round(clr * 1000.0, 2),
                    "closestBody": name_of.get(int(skin.owner[k]), ""),
                    "clipsBody": bool(clr * 1000.0 < -RIGID_CONTACT_TOL_MM),
                }
            )
            continue
        if prop["type"] == "kettlebell":
            bp = np.asarray(prop["position"], dtype=np.float64)
            rot = Rotation.from_quat(prop["quaternion"]).as_matrix()
            segs = [(nm, bp + rot @ a, bp + rot @ b, rad) for nm, a, b, rad in kettlebell_local_segments()]
            clr, closest = capsule(bp, bp, KB_BELL_RADIUS)
            for _, sa, sb, rad in segs:
                s_clr, s_body = capsule(sa, sb, rad)
                if s_clr < clr:
                    clr, closest = s_clr, s_body
            att = prop["spec"].get("attachTo")
            entry: dict[str, Any] = {
                "propId": pid,
                "clearanceMm": round(clr * 1000.0, 2),
                "closestBody": closest,
                "clipsBody": bool(clr * 1000.0 < -RIGID_CONTACT_TOL_MM),
            }
            if att == "two_hand":
                _, h_a, h_b, h_r = segs[0]
                entry["barRadiusMm"] = round(h_r * 1000.0, 1)
                entry["handClearanceMm"] = {s: round(capsule(h_a, h_b, h_r, mask)[0] * 1000.0, 2) for s, mask in side_faces.items()}
                bar_audits.append(entry)
            else:
                if att == "goblet":
                    horns = {"left": segs[1][1:], "right": segs[2][1:]}
                    entry["handClearanceMm"] = {s: round(capsule(*horns[s], side_faces[s])[0] * 1000.0, 2) for s in ("left", "right")}
                dumbbell_audits.append(entry)
            continue
        if prop["type"] != "dumbbell":
            continue
        c = np.asarray(prop["position"], dtype=np.float64)
        ax = Rotation.from_quat(prop["quaternion"]).apply(np.array([0.0, 0.0, 1.0]))
        head_r = float(prop["spec"].get("headRadius", DB_HEAD_RADIUS))
        h0 = 0.5 * DB_HANDLE_LEN
        clr, closest = capsule(c - h0 * ax, c + h0 * ax, DB_HANDLE_RADIUS)
        for sgn in (-1.0, 1.0):
            d_head, k = _cylinder_clearance(v_all, c + sgn * (h0 + 0.5 * DB_HEAD_LEN) * ax, ax, 0.5 * DB_HEAD_LEN, head_r)
            if d_head < clr:
                clr, closest = d_head, name_of.get(int(skin.owner[k]), "")
        dumbbell_audits.append(
            {
                "propId": pid,
                "clearanceMm": round(clr * 1000.0, 2),
                "closestBody": closest,
                "clipsBody": bool(clr * 1000.0 < -RIGID_CONTACT_TOL_MM),
            }
        )

    all_verts_r = [(name_of[b], v_all[skin.owner == b]) for b in name_of]
    # Support regions as they touch pads: the back includes the shoulder blades, the seat the thighs
    torso_ids = {myo.body_id(b) for b in ("torso", "lumbar1", "lumbar3", "scapula_l", "scapula_r", "clavicle_l", "clavicle_r")}
    pelvis_ids = {myo.body_id(b) for b in ("pelvis", "lumbar5", "femur_l", "femur_r")}
    torso_verts = [v_all[skin.vertex_mask(torso_ids)]]
    # The hips bear through the skin at the pelvis's level, a lower belly bound to the lumbar spine included
    r_p, p_p = data.xmat[myo.bid_pelvis].reshape(3, 3), data.xpos[myo.bid_pelvis]
    up = myo.data.xmat[myo.bid_pelvis].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])
    crest = float(((myo.body_mesh_world_verts("pelvis", data) - p_p) @ r_p @ up).max())
    low_trunk = skin.vertex_mask({myo.body_id(b) for b in ("lumbar1", "lumbar3")}).copy()
    low_trunk[low_trunk] = ((skin.vertices(data, low_trunk) - p_p) @ r_p @ up) <= crest
    pelvis_verts = [v_all[skin.vertex_mask(pelvis_ids) | low_trunk]]

    # 3. Dynamic gym_machine parts    # 3. Dynamic gym_machine parts (footplates, rollers, thigh/shoulder/knee pads) vs ALL 102 bones
    machine_audits: list[dict[str, Any]] = []
    for pid, prop in solved_props.items():
        if prop["type"] not in ("gym_machine", "battle_ropes", "jump_rope"):
            continue
        parts = prop.get("parts") or {}
        # Steel arms and levers clear the body; the fists close on their ends
        for seg in parts.get("segments", []):
            clr, closest = capsule(np.asarray(seg["a"], dtype=np.float64), np.asarray(seg["b"], dtype=np.float64), float(seg["radius"]), ~hand_faces)
            if clr < 0.0:
                machine_audits.append(
                    {
                        "partId": f"{pid}_{seg['id']}",
                        "penetrationMm": round(-clr * 1000.0, 2),
                        "closestBody": closest,
                        "clipsMachine": bool(-clr * 1000.0 > RIGID_CONTACT_TOL_MM),
                    }
                )
        for part_name, pdata in parts.items():
            if not isinstance(pdata, dict):
                continue
            max_pen_mm = 0.0
            worst_bone = ""
            if "halfSize" in pdata:
                c = np.asarray(pdata["center"], dtype=np.float64)
                hs = np.asarray(pdata["halfSize"], dtype=np.float64)
                rot = Rotation.from_euler("XYZ", pdata.get("eulerDeg", [0.0, 0.0, 0.0]), degrees=True).as_matrix()
                for bname, v_r in all_verts_r:
                    sd = obb_signed_distance(v_r, c, hs, rot)
                    pen = float(max(0.0, -float(sd.min())) * 1000.0)
                    if pen > max_pen_mm:
                        max_pen_mm = pen
                        worst_bone = bname
            elif "radius" in pdata and "halfLen" in pdata:
                c = np.asarray(pdata["center"], dtype=np.float64)
                rad = float(pdata["radius"])
                hl = float(pdata["halfLen"])
                a_pt = c + np.array([-hl, 0.0, 0.0])
                b_pt = c + np.array([hl, 0.0, 0.0])
                for bname, v_r in all_verts_r:
                    d_min = float(segment_point_dists(v_r, a_pt, b_pt).min())
                    pen = max(0.0, (rad - d_min) * 1000.0)
                    if pen > max_pen_mm:
                        max_pen_mm = pen
                        worst_bone = bname
            else:
                continue
            if max_pen_mm > 0.0:
                machine_audits.append(
                    {
                        "partId": f"{pid}_{part_name}",
                        "penetrationMm": round(max_pen_mm, 2),
                        "closestBody": worst_bone,
                        "clipsMachine": bool(max_pen_mm > PAD_CONTACT_TOL_MM),
                    }
                )

    # 4. Benches & machine_pads vs the skin + explicit primary_support gap check
    pad_boxes = prop_obbs(solved_props, include_frame=True)
    pad_by_name = {obb.name: obb for obb in pad_boxes}
    pad_audits: list[dict[str, Any]] = []
    support_gap_audits: list[dict[str, Any]] = []

    # Shoulder pads bear down on the top of the shoulders, deltoids included: how far each underside floats over that skin
    shoulder_v = v_all[skin.vertex_mask({myo.body_id(b) for b in SHOULDER_TOP_BODIES})]
    for pid, prop in solved_props.items():
        if prop["type"] not in ("gym_machine", "battle_ropes", "jump_rope"):
            continue
        for part_name, pdata in (prop.get("parts") or {}).items():
            if not part_name.startswith("shoulderPad"):
                continue
            c, hs = np.asarray(pdata["center"], dtype=np.float64), np.asarray(pdata["halfSize"], dtype=np.float64)
            rot = Rotation.from_euler("XYZ", pdata.get("eulerDeg", [0.0, 0.0, 0.0]), degrees=True).as_matrix()
            loc = (shoulder_v - c) @ rot
            under = np.all(np.abs(loc[:, [0, 2]]) <= hs[[0, 2]], axis=1)
            gap = -hs[1] - float(loc[under, 1].max()) if np.any(under) else float(obb_signed_distance(shoulder_v, c, hs, rot).min())
            support_gap_audits.append({"padId": f"{pid}_{part_name}", "region": "shoulders", "gapMm": round(max(0.0, gap) * 1000.0, 2)})

    if pad_boxes:
        for obb in pad_boxes:
            max_pen_mm = 0.0
            worst_bone = ""
            for bname, v_r in all_verts_r:
                sd = prop_signed_distance(v_r, obb)
                pen = float(max(0.0, -float(sd.min())) * 1000.0)
                if pen > max_pen_mm:
                    max_pen_mm = pen
                    worst_bone = bname
            if max_pen_mm > 0.0:
                pad_audits.append(
                    {
                        "padId": obb.name,
                        "penetrationMm": round(max_pen_mm, 2),
                        "deepestPoint": worst_bone,
                        "clipsPad": bool(max_pen_mm > PAD_CONTACT_TOL_MM),
                    }
                )

        torso_cat = np.vstack(torso_verts) if torso_verts else np.zeros((0, 3))
        pelvis_cat = np.vstack(pelvis_verts) if pelvis_verts else np.zeros((0, 3))
        for pad_id, region in primary_support:
            obb = pad_by_name.get(pad_id)
            ref_v = torso_cat if region == "torso" else pelvis_cat
            if obb is None or len(ref_v) == 0:
                continue
            sd = prop_signed_distance(ref_v, obb)
            gap_mm = float(max(0.0, float(sd.min())) * 1000.0)
            support_gap_audits.append({"padId": pad_id, "region": region, "gapMm": round(gap_mm, 2)})

    # 5. Equipment-vs-equipment collisions (barbells, dumbbells, T-bar segments, cables vs benches/pads/frames)
    equipment_audits: list[dict[str, Any]] = []
    if pad_boxes:
        eq_segments: list[tuple[str, np.ndarray, np.ndarray, float]] = []
        for pid, prop in solved_props.items():
            ptype, spec = prop["type"], prop["spec"]
            if ptype == "barbell":
                bp = np.asarray(prop["position"], dtype=np.float64)
                bar_x = Rotation.from_quat(prop["quaternion"]).apply(np.array([1.0, 0.0, 0.0]))
                hl = LEG_LEVER_SHAFT_HALF_LEN if spec.get("legLever") else BAR_SHAFT_HALF_LEN
                eq_segments.append((pid, bp - hl * bar_x, bp + hl * bar_x, BAR_SHAFT_RADIUS))
            elif ptype == "rolling_barbell":
                bp = np.asarray(prop["position"], dtype=np.float64)
                bar_z = Rotation.from_quat(prop["quaternion"]).apply(np.array([0.0, 0.0, 1.0]))
                eq_segments.append((pid, bp - ROLL_BAR_SHAFT_HALF_LEN * bar_z, bp + ROLL_BAR_SHAFT_HALF_LEN * bar_z, BAR_SHAFT_RADIUS))
            elif ptype in ("trap_bar", "ez_bar"):
                bp = np.asarray(prop["position"], dtype=np.float64)
                rot = Rotation.from_quat(prop["quaternion"]).as_matrix()
                local_segs = ez_bar_local_segments() if ptype == "ez_bar" else trap_bar_local_segments()
                for nm, a, b, rad in local_segs:
                    eq_segments.append((f"{pid}_{nm}", bp + rot @ a, bp + rot @ b, rad))
            elif ptype == "dumbbell":
                c_db = np.asarray(prop["position"], dtype=np.float64)
                ax_db = Rotation.from_quat(prop["quaternion"]).apply(np.array([0.0, 0.0, 1.0]))
                head_r = float(spec.get("headRadius", DB_HEAD_RADIUS))
                eq_segments.append((pid, c_db - DB_HALF_LEN * ax_db, c_db + DB_HALF_LEN * ax_db, head_r))
            elif ptype == "medicine_ball":
                c_mb = np.asarray(prop["position"], dtype=np.float64)
                eq_segments.append((pid, c_mb, c_mb, float(spec.get("radius", MED_BALL_RADIUS))))
            elif ptype == "kettlebell":
                bp = np.asarray(prop["position"], dtype=np.float64)
                rot = Rotation.from_quat(prop["quaternion"]).as_matrix()
                eq_segments.append((f"{pid}_bell", bp, bp, KB_BELL_RADIUS))
                for nm, a, b, rad in kettlebell_local_segments():
                    eq_segments.append((f"{pid}_{nm}", bp + rot @ a, bp + rot @ b, rad))
            elif ptype == "plate":
                c_pl = np.asarray(prop["position"], dtype=np.float64)
                ax_pl = Rotation.from_quat(prop["quaternion"]).apply(np.array([0.0, 0.0, 1.0]))
                pr = float(spec.get("headRadius", PLATE_RADIUS))
                eq_segments.append((pid, c_pl - PLATE_HALF_THICK * ax_pl, c_pl + PLATE_HALF_THICK * ax_pl, pr))
            elif ptype == "gym_machine":
                for seg in (prop.get("parts") or {}).get("segments", []):
                    eq_segments.append(
                        (f"{pid}_{seg['id']}", np.asarray(seg["a"], dtype=np.float64), np.asarray(seg["b"], dtype=np.float64), float(seg["radius"]))
                    )
            elif ptype == "cable_tower":
                pts_c = prop.get("attachPoints") or {}
                anc = np.asarray(spec.get("anchor", [0.0, 2.15, 0.65]), dtype=np.float64)
                att = spec.get("attachment", "straight_bar")
                if spec.get("dualPulley"):
                    if "left" in pts_c:
                        eq_segments.append((f"{pid}_wire_l", anc, np.asarray(pts_c["left"], dtype=np.float64), 0.005))
                    if "right" in pts_c:
                        eq_segments.append((f"{pid}_wire_r", np.array([-anc[0], anc[1], anc[2]]), np.asarray(pts_c["right"], dtype=np.float64), 0.005))
                else:
                    pl = np.asarray(pts_c["left"], dtype=np.float64) if "left" in pts_c else None
                    pr = np.asarray(pts_c["right"], dtype=np.float64) if "right" in pts_c else None
                    mid = 0.5 * (pl + pr) if (pl is not None and pr is not None) else (pl if pl is not None else pr)
                    if mid is not None:
                        eq_segments.append((f"{pid}_wire", anc, mid, 0.005))
                    if pl is not None and pr is not None and att not in ("rope", "ankle_cuff"):
                        eq_segments.append((f"{pid}_bar", pl, pr, 0.015))
            elif ptype == "band":
                for si, strand in enumerate((prop.get("parts") or {}).get("strands", [])):
                    for seg_i, (a_pt, b_pt) in enumerate(itertools.pairwise(strand)):
                        eq_segments.append((f"{pid}_s{si}_{seg_i}", np.asarray(a_pt, dtype=np.float64), np.asarray(b_pt, dtype=np.float64), BAND_RADIUS))

        for eq_name, sa, sb, rad in eq_segments:
            for obb in pad_boxes:
                pen_mm = segment_obb_penetration_mm(sa, sb, rad, obb)
                if pen_mm > 0.0:
                    equipment_audits.append(
                        {
                            "equipId": eq_name,
                            "padId": obb.name,
                            "penetrationMm": round(pen_mm, 2),
                            "clipsEquipment": bool(pen_mm > 5.0),
                        }
                    )

    return {
        "minFloorYMm": round(min_floor_y * 1000.0, 2),
        "barAudits": bar_audits,
        "dumbbellAudits": dumbbell_audits,
        "machineAudits": machine_audits,
        "padAudits": pad_audits,
        "equipmentAudits": equipment_audits,
        "supportGapAudits": support_gap_audits,
    }


def frame_clips(ca: dict[str, Any]) -> list[str]:
    """Names of everything penetrating the skin (or other equipment) beyond tolerance in one frame."""
    out = [a["closestBody"] for a in ca["barAudits"] if a["clipsBody"]]
    out += [a["propId"] for a in ca["dumbbellAudits"] if a["clipsBody"]]
    out += [a["partId"] for a in ca["machineAudits"] if a["clipsMachine"]]
    out += [a["padId"] for a in ca["padAudits"] if a["clipsPad"]]
    out += [a["equipId"] for a in ca["equipmentAudits"] if a["clipsEquipment"]]
    return out


def form_bounds(myo: MyoBody, recipe: ExerciseRecipe) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Body-hinge indices and (min_deg, max_deg) of the recipe's form rules; raises on rules no joint can hold."""
    form = expand_joint_ranges(recipe.form)
    if bad := sorted(set(form) - myo.body_hinge_idx.keys()):
        raise ValueError(f"{recipe.id}: form rules name non-independent joints {bad}")
    for jn, (lo, hi) in form.items():
        rom_lo, rom_hi = clamp_joint_range_rad(jn, *myo.model.jnt_range[myo.joint_ids[jn]])
        if max(rom_lo, np.deg2rad(lo)) > min(rom_hi, np.deg2rad(hi)):
            raise ValueError(f"{recipe.id}: form range for {jn} lies outside its joint range")
    idx = np.array([myo.body_hinge_idx[jn] for jn in form], dtype=np.intp)
    return idx, np.array([lo for lo, _ in form.values()]), np.array([hi for _, hi in form.values()])


def braced_form_bounds(myo: MyoBody, recipe: ExerciseRecipe) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """form_bounds with the spine held clear of its range's ends: a braced trunk sits inside neutral, never on its edge."""
    idx, lo, hi = form_bounds(myo, recipe)
    spine = np.array([myo.ind_body_dof_names[6 + i] == "flex_extension" for i in idx], dtype=bool)
    return idx, np.where(spine, lo + SPINE_BRACE_MARGIN_DEG, lo), np.where(spine, hi - SPINE_BRACE_MARGIN_DEG, hi)


def form_audit(myo: MyoBody, qpos: np.ndarray, recipe: ExerciseRecipe) -> list[dict[str, Any]]:
    """Every form-ruled joint's angle, read from the full qpos."""
    f_idx = form_bounds(myo, recipe)[0]
    return [{"joint": myo.ind_body_dof_names[6 + i], "deg": round(float(np.rad2deg(qpos[myo.body_hinge_qadrs[i]])), 2)} for i in f_idx]


def analyze_musculoskeletal_frame(
    myo: MyoBody,
    qpos: np.ndarray,
    contact_specs: list[dict[str, Any]],
    external_loads: list[dict[str, Any]],
    solved_props: dict[str, dict[str, Any]],
    primary_support: tuple[tuple[str, str], ...] = (),
) -> dict[str, Any]:
    """Run exact inverse dynamics, friction-cone equilibrium, and 416-muscle static optimization."""
    model = myo.model
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qvel[:] = 0.0
    data.qacc[:] = 0.0
    data.act[:] = 0.0
    mujoco.mj_forward(model, data)

    # Read passive Hill forces + bias + dense moment arms from single act=0 pass
    f_passive = data.actuator_force.copy()
    qfrc_grav = data.qfrc_bias.copy()
    r_mat = np.zeros((model.nu, model.nv), dtype=np.float64)
    mujoco.mju_sparse2dense(r_mat, data.actuator_moment, data.moment_rownnz, data.moment_rowadr, data.moment_colind)

    # 1. Surface-verified 6D static equilibrium contact forces
    support_obbs = prop_obbs(solved_props, include_frame=False, include_boxes=True)
    patches, support_contact_audits = _build_contact_patches(myo, data, contact_specs, support_obbs, solved_props)
    norm_loads = _normalize_external_loads(external_loads)
    feasible, residual_n, qfrc_contacts, contact_forces, expected_weight_n, com_mj = _solve_contact_equilibrium(
        myo, data, patches, norm_loads
    )

    # 2. Generalized external load torques
    qfrc_ext = np.zeros(model.nv, dtype=np.float64)
    held_load_per_hand: dict[str, float] = {"l": 0.0, "r": 0.0}
    for bid, pos_mj, f_ext, _, side in norm_loads:
        jacp = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jac(model, data, jacp, None, pos_mj, bid)
        qfrc_ext += jacp.T @ f_ext
        if side in ("l", "r"):
            held_load_per_hand[side] += float(np.linalg.norm(f_ext))

    tau_req_full = qfrc_grav - qfrc_ext - qfrc_contacts
    # MyoFullBody has no scapulothoracic or neck muscles: the girdle offsets and the neck are held outside the muscles' share
    cols = [c for c in range(6, myo.n_body_dofs) if not myo.ind_body_dof_names[c].startswith(("girdle_", "neck_"))]
    p_int = myo.coupling_jacobian(qpos)[:, cols]
    tau_req_int = p_int.T @ tau_req_full

    # 3. Reuse same MjData with act=1.0 for exact Hill active capacity (1.5x athletic scaling)
    collision_audit = audit_skin_collisions_render(myo, data, solved_props, primary_support=primary_support)
    data.act[:] = 1.0
    mujoco.mj_forward(model, data)
    f_active_max = 1.5 * (data.actuator_force - f_passive)

    r_int = r_mat @ p_int
    tau_passive_int = r_int.T @ f_passive
    m_active = r_int.T * f_active_max[None, :]
    tau_target = tau_req_int - tau_passive_int

    # 4. Crowninshield-Brand / OpenSim Static Optimization QP
    n_act, n_dof = model.nu, tau_target.shape[0]
    n_var = n_act + n_dof
    p_diag = np.ones(n_var, dtype=np.float64)
    p_diag[n_act:] = 5e3
    a_eq = np.hstack([m_active, np.eye(n_dof, dtype=np.float64)])
    lb = np.concatenate([np.zeros(n_act), np.full(n_dof, -np.inf)])
    ub = np.concatenate([np.ones(n_act), np.full(n_dof, np.inf)])

    sol = solve_qp(P=np.diag(p_diag), q=np.zeros(n_var), A=a_eq, b=tau_target, lb=lb, ub=ub, solver="daqp")
    if sol is None:
        activations = np.zeros(n_act, dtype=np.float64)
        tau_residual = tau_target.copy()
    else:
        activations = np.clip(sol[:n_act], 0.0, 1.0)
        tau_residual = sol[n_act:]

    # Isometric finger/forearm grip recruitment for hands carrying bar/pullup load
    for cf in contact_forces:
        if cf["name"].startswith("grip_l"):
            held_load_per_hand["l"] += float(np.linalg.norm(cf["forceRenderN"]))
        elif cf["name"].startswith("grip_r"):
            held_load_per_hand["r"] += float(np.linalg.norm(cf["forceRenderN"]))
    for m in myo.muscle_meta:
        nm = m["name"]
        if nm.startswith(("FDS", "FDP", "FPL")):
            side = "l" if nm.endswith("_left") else "r"
            grip_act = float(np.clip(held_load_per_hand[side] / 900.0, 0.0, 0.85))
            activations[m["index"]] = max(activations[m["index"]], grip_act)

    # Aggregate activations and forces using precomputed group index arrays
    group_stats: dict[str, dict[str, Any]] = {}
    abs_fmax = np.abs(f_active_max)
    for gname, idxs in myo.muscle_group_indices.items():
        if len(idxs) == 0:
            continue
        acts = activations[idxs]
        forces = abs_fmax[idxs] * acts
        fmax_sum = float(np.sum(abs_fmax[idxs]))
        group_stats[gname] = {
            "label": MUSCLE_GROUP_LABELS[gname],
            "meanActivation": round(float(np.sum(forces) / max(fmax_sum, 1.0)), 4),
            "peakActivation": round(float(np.max(acts)), 4),
            "activeForceN": round(float(np.sum(forces)), 1),
        }

    top_groups = sorted(
        ({"group": k, **v} for k, v in group_stats.items() if k != "hand_intrinsic" and v["activeForceN"] > 5.0),
        key=lambda item: (item["activeForceN"], item["peakActivation"]),
        reverse=True,
    )[:8]

    joint_torques_nm = {myo.ind_body_dof_names[c]: round(float(tau_req_int[i]), 2) for i, c in enumerate(cols)}
    total_support_y = sum(float(cf["forceRenderN"][1]) for cf in contact_forces)

    out: dict[str, Any] = {
        "staticEquilibriumFeasible": feasible,
        "equilibriumResidualN": round(residual_n, 4),
        "expectedWeightN": round(expected_weight_n, 2),
        "totalSupportForceYN": round(total_support_y, 2),
        "combinedComRenderM": [round(float(x), 4) for x in mj_to_render_pos(com_mj)],
        "contactForces": contact_forces,
        "supportContactAudits": support_contact_audits,
        "jointTorquesNm": joint_torques_nm,
        "muscleResidualTorqueNormNm": round(float(np.linalg.norm(tau_residual)), 2),
        "activations": activations,
        "groupStats": group_stats,
        "topActivatedGroups": top_groups,
        "collisionAudit": collision_audit,
    }
    return out
