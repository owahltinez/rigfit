"""Single source of truth for gym equipment OBBs, dimensions, and dynamic machine part poses."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from rigfit.musculoskeletal import (
    BAR_RADIUS_M,
    MyoBody,
    mj_to_render_mat,
    mj_to_render_pos,
    render_to_mj_pos,
    unit,
)
from rigfit.recipes import ImplementSpec, active_sides

# Canonical dimensions shared across MuJoCo physics, collision audits, and Three.js builders
BAR_SHAFT_HALF_LEN = 0.64
BAR_SHAFT_RADIUS = BAR_RADIUS_M
BAR_PLATE_X = 0.72
BAR_PLATE_RADIUS = 0.225
BAR_PLATE_HALF_THICK = 0.045
LEG_LEVER_SHAFT_HALF_LEN = 0.84
LEG_LEVER_GRIP_X = -0.46
LEG_LEVER_PLATE_X = 0.63
LEG_LEVER_PLATE_RADIUS = 0.115
LEG_LEVER_PLATE_HALF_THICK = 0.018
SSB_HANDLE_OFFSET = (0.18, -0.075, 0.285)  # front handle grip center (renderer frame) relative to yoke center
SSB_HANDLE_PAD_END = (0.18, -0.025, 0.215)  # transition from horizontal shoulder pad to angled front grip
SSB_HANDLE_TIP = (0.18, -0.125, 0.355)  # distal tip of the 36-deg angled front grip
SSB_CAMBER_DROP = 0.08
SSB_CAMBER_FWD = 0.02
SSB_YOKE_HALF_X = 0.26

ROLL_BAR_SHAFT_HALF_LEN = 0.38
ROLL_BAR_PLATE_Z = 0.43
ROLL_BAR_PLATE_RADIUS = 0.140
ROLL_BAR_PLATE_HALF_THICK = 0.022

TRAP_BAR_HANDLE_X = 0.30
TRAP_BAR_HANDLE_Y = 0.09
TRAP_BAR_HANDLE_HALF_LEN = 0.10
TRAP_BAR_SIDE_HALF_Z = 0.16
TRAP_BAR_END_HALF_X = 0.18
TRAP_BAR_END_Z = 0.36
TRAP_BAR_SLEEVE_START = 0.37
TRAP_BAR_SLEEVE_END = 0.70
TRAP_BAR_PLATE_X = 0.43
TRAP_BAR_RISER_RADIUS = 0.013
TRAP_BAR_SLEEVE_RADIUS = 0.025

EZ_BAR_SHAFT_HALF_LEN = 0.42
EZ_BAR_SLEEVE_END = 0.60
EZ_BAR_SLEEVE_RADIUS = 0.025
EZ_BAR_PLATE_X = 0.455
EZ_BAR_PLATE_RADIUS = 0.170
EZ_BAR_PLATE_HALF_THICK = 0.028
EZ_BAR_CAMBER_CENTER_Y = -0.024
EZ_BAR_CAMBER_PEAK_X = 0.090
EZ_BAR_CAMBER_PEAK_Y = 0.036
EZ_BAR_CAMBER_VALLEY_X = 0.280
EZ_BAR_CAMBER_VALLEY_Y = -0.036
EZ_BAR_OUTER_X = 0.350
EZ_BAR_GRIP_HALF_LEN = 0.102  # half the length of the angled grip segment [0.090, 0.280]

DB_HANDLE_LEN = 0.135
DB_HANDLE_RADIUS = BAR_RADIUS_M
DB_HEAD_LEN = 0.072
DB_HEAD_RADIUS = 0.072
DB_GOBLET_HEAD_RADIUS = 0.088
DB_HALF_LEN = 0.5 * DB_HANDLE_LEN + DB_HEAD_LEN  # 0.1395 m
MED_BALL_RADIUS = 0.120  # 24 cm diameter slam / medicine ball held between both palms
KB_BELL_RADIUS = 0.078
KB_HANDLE_Y = 0.184
KB_HANDLE_RADIUS = BAR_RADIUS_M
KB_HANDLE_HALF_LEN = 0.096
KB_HORN_BASE_X = 0.056
KB_HORN_BASE_Y = 0.046
KB_HORN_MID_X = 0.092
KB_HORN_MID_Y = 0.122
PLATE_RADIUS = 0.175
PLATE_HALF_THICK = 0.022
LEVER_RADIUS = 0.022
HANDLE_HALF_LEN = 0.075  # a machine handle, lever-borne or fixed
CALF_HANDLE_OFFSET = (0.178, -0.027, 0.068)  # a standing calf yoke's handles from their pads' centres, square to the upper back: forward, up, outward
SHOULDER_TOP_BODIES = ("torso", "clavicle_l", "clavicle_r", "scapula_l", "scapula_r", "humerus_l", "humerus_r")  # skin a load on the shoulders rests on
FOOTREST_HS = (0.05, 0.012, 0.12)
LAT_BAR_BEND_DEG = 20.0  # a lat bar's grips angle away from the pull, square to the fists of arms spread in a V
HIP_DB_BED = ("pelvis", "lumbar5", "lumbar3", "lumbar1", "femur_l", "femur_r")  # skin a dumbbell across the hips rests on
UPPER_ARM_LINE_SPAN = (0.2, 0.5)  # share of the upper arm reaching out to the side over which a pressed handle turns from the shoulder line onto it
BAND_RADIUS = 0.006  # 12 mm diameter elastic tube/band
BAND_STRAP_LEN = 0.085  # D-handle V-strap junction distance from fist toward anchor
AB_WHEEL_RADIUS = 0.095
AB_WHEEL_HALF_WIDTH = 0.024
AB_WHEEL_HANDLE_HALF_LEN = 0.165
AB_WHEEL_HANDLE_RADIUS = 0.015


def trap_bar_local_segments() -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    """Canonical trap bar frame, handle, and sleeve capsules in local renderer coordinates."""
    ex, ez = TRAP_BAR_END_HALF_X, TRAP_BAR_END_Z
    hx, hy, hl = TRAP_BAR_HANDLE_X, TRAP_BAR_HANDLE_Y, TRAP_BAR_HANDLE_HALF_LEN
    sz = TRAP_BAR_SIDE_HALF_Z
    r, rr, sr = BAR_SHAFT_RADIUS, TRAP_BAR_RISER_RADIUS, TRAP_BAR_SLEEVE_RADIUS
    segs: list[tuple[str, np.ndarray, np.ndarray, float]] = [
        ("front_bar", np.array([-ex, 0.0, ez]), np.array([ex, 0.0, ez]), r),
        ("rear_bar", np.array([-ex, 0.0, -ez]), np.array([ex, 0.0, -ez]), r),
    ]
    for sgn, sfx in ((1.0, "l"), (-1.0, "r")):
        segs.extend(
            [
                (f"diag_f_{sfx}", np.array([sgn * ex, 0.0, ez]), np.array([sgn * hx, 0.0, sz]), r),
                (f"diag_b_{sfx}", np.array([sgn * ex, 0.0, -ez]), np.array([sgn * hx, 0.0, -sz]), r),
                (f"side_{sfx}", np.array([sgn * hx, 0.0, -sz]), np.array([sgn * hx, 0.0, sz]), r),
                (f"riser_f_{sfx}", np.array([sgn * hx, 0.0, hl]), np.array([sgn * hx, hy, hl]), rr),
                (f"riser_b_{sfx}", np.array([sgn * hx, 0.0, -hl]), np.array([sgn * hx, hy, -hl]), rr),
                (f"handle_{sfx}", np.array([sgn * hx, hy, -hl]), np.array([sgn * hx, hy, hl]), r),
                (f"stub_{sfx}", np.array([sgn * hx, 0.0, 0.0]), np.array([sgn * TRAP_BAR_SLEEVE_START, 0.0, 0.0]), r),
                (f"sleeve_{sfx}", np.array([sgn * TRAP_BAR_SLEEVE_START, 0.0, 0.0]), np.array([sgn * TRAP_BAR_SLEEVE_END, 0.0, 0.0]), sr),
            ]
        )
    return segs


def ez_bar_local_segments() -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    """Canonical EZ curl bar camber, outer shaft, and sleeve capsules in local renderer coordinates."""
    cy = EZ_BAR_CAMBER_CENTER_Y
    px, py = EZ_BAR_CAMBER_PEAK_X, EZ_BAR_CAMBER_PEAK_Y
    vx, vy = EZ_BAR_CAMBER_VALLEY_X, EZ_BAR_CAMBER_VALLEY_Y
    ox, sx, ex = EZ_BAR_OUTER_X, EZ_BAR_SHAFT_HALF_LEN, EZ_BAR_SLEEVE_END
    r, sr = BAR_SHAFT_RADIUS, EZ_BAR_SLEEVE_RADIUS
    segs: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    for sgn, sfx in ((1.0, "l"), (-1.0, "r")):
        segs.extend(
            [
                (f"center_{sfx}", np.array([0.0, cy, 0.0]), np.array([sgn * px, py, 0.0]), r),
                (f"grip_{sfx}", np.array([sgn * px, py, 0.0]), np.array([sgn * vx, vy, 0.0]), r),
                (f"outer_{sfx}", np.array([sgn * vx, vy, 0.0]), np.array([sgn * ox, 0.0, 0.0]), r),
                (f"stub_{sfx}", np.array([sgn * ox, 0.0, 0.0]), np.array([sgn * sx, 0.0, 0.0]), r),
                (f"sleeve_{sfx}", np.array([sgn * sx, 0.0, 0.0]), np.array([sgn * ex, 0.0, 0.0]), sr),
            ]
        )
    return segs


def ez_bar_grip_pose(offset_x: float, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Point and unit +x-directed grip axis along the EZ bar angled grip segment for side ('l' | 'r')."""
    sgn = 1.0 if side == "l" else -1.0
    x = float(np.clip(abs(offset_x), EZ_BAR_CAMBER_PEAK_X, EZ_BAR_CAMBER_VALLEY_X))
    t = (x - EZ_BAR_CAMBER_PEAK_X) / (EZ_BAR_CAMBER_VALLEY_X - EZ_BAR_CAMBER_PEAK_X)
    y = EZ_BAR_CAMBER_PEAK_Y + t * (EZ_BAR_CAMBER_VALLEY_Y - EZ_BAR_CAMBER_PEAK_Y)
    dx = EZ_BAR_CAMBER_VALLEY_X - EZ_BAR_CAMBER_PEAK_X
    dy = EZ_BAR_CAMBER_VALLEY_Y - EZ_BAR_CAMBER_PEAK_Y
    return np.array([sgn * x, y, 0.0]), unit(np.array([dx, sgn * dy, 0.0]))


def ez_bar_roll_deg(grip: str, palm_dir_r: tuple[float, float, float]) -> float:
    """X-axis roll (deg) aligning the EZ bar's camber plane with the palms at a key pose."""
    _, py, pz = palm_dir_r
    if grip == "supinated":
        return float(np.degrees(np.arctan2(-pz, -py)))
    # Pronated presses/skullcrushers/reverse wrist curls keep the center dip pointing away from the palm/upward camber
    return float(np.degrees(np.arctan2(-py, pz))) if (abs(py) > 1e-4 or abs(pz) > 1e-4) else 0.0


def kettlebell_local_segments() -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    """Canonical kettlebell continuous arch handle segments in local renderer coordinates (bell centre at origin)."""
    hx, hy, mx, my, bx, by, r = (
        KB_HANDLE_HALF_LEN, KB_HANDLE_Y, KB_HORN_MID_X, KB_HORN_MID_Y, KB_HORN_BASE_X, KB_HORN_BASE_Y, KB_HANDLE_RADIUS,
    )
    return [
        ("handle", np.array([-hx, hy, 0.0]), np.array([hx, hy, 0.0]), r),
        ("horn_l", np.array([mx, my, 0.0]), np.array([hx, hy, 0.0]), r),
        ("horn_r", np.array([-mx, my, 0.0]), np.array([-hx, hy, 0.0]), r),
        ("horn_l_base", np.array([bx, by, 0.0]), np.array([mx, my, 0.0]), r),
        ("horn_r_base", np.array([-bx, by, 0.0]), np.array([-mx, my, 0.0]), r),
    ]


def kettlebell_goblet_pose(myo: MyoBody, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    """Bell sphere centre (MuJoCo frame) and renderer rotation for a kettlebell gripped by both fists on its horns."""
    gl_mj, rl_mj = myo.grip_world("l", data)
    gr_mj, rr_mj = myo.grip_world("r", data)
    x_ax = unit(mj_to_render_pos(gl_mj - gr_mj))
    # Both fists' pinky-to-index axes point toward the handle top, keeping the bell rigidly locked to the hands
    avg_ax = unit(mj_to_render_pos(rl_mj[:, 0]) + mj_to_render_pos(rr_mj[:, 0]))
    y_ax = unit(avg_ax - float(avg_ax @ x_ax) * x_ax)
    mid_r = 0.5 * mj_to_render_pos(gl_mj + gr_mj)
    return render_to_mj_pos(mid_r - KB_HORN_MID_Y * y_ax), np.column_stack([x_ax, y_ax, unit(np.cross(x_ax, y_ax))])


def kettlebell_hand_pose(myo: MyoBody, data: mujoco.MjData, side: str, rack: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Bell sphere centre (MuJoCo frame) and renderer rotation for a single-hand hanging or racked kettlebell."""
    gpos_mj, grot_mj = myo.grip_world(side, data)
    gpos_r = mj_to_render_pos(gpos_mj)
    x_kb = unit(mj_to_render_pos(grot_mj[:, 0]))
    pocket = 0.65 * mj_to_render_pos(data.xpos[myo.body_id(f"ulna_{side}")]) + 0.35 * mj_to_render_pos(data.xpos[myo.body_id(f"humerus_{side}")])
    if not rack or gpos_r[1] < pocket[1]:
        # Hanging below the fist when unracked or when the arm hangs below the forearm pocket
        y_kb = unit(np.array([0.0, 1.0, 0.0]) - float(x_kb[1]) * x_kb)
    else:
        # Racked or pressed bell hangs as close to gravity as possible strictly on the dorsal side of the wrist and forearm
        dorsal_r = -unit(mj_to_render_pos(grot_mj[:, 1]))
        g_down = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        d_grav = g_down - float(np.dot(g_down, x_kb)) * x_kb
        if float(np.linalg.norm(d_grav)) < 0.15:
            d_grav = (pocket - gpos_r) - float(np.dot(pocket - gpos_r, x_kb)) * x_kb
        d_grav = unit(d_grav)
        d_dors = dorsal_r - float(np.dot(dorsal_r, x_kb)) * x_kb
        d_dors = d_dors - float(np.dot(d_dors, d_grav)) * d_grav
        d_dors = unit(d_dors) if float(np.linalg.norm(d_dors)) > 1e-4 else unit(np.cross(x_kb, d_grav))
        arm_v = _body_verts_r(
            myo, data,
            f"capitate_{side}", f"lunate_{side}", f"radius_{side}", f"ulna_{side}",
            f"humerus_{side}", "torso", f"clavicle_{side}", f"scapula_{side}",
        )
        alphas = np.linspace(0.0, 1.50, 61)
        bell_dirs = np.cos(alphas)[:, None] * d_grav[None, :] + np.sin(alphas)[:, None] * d_dors[None, :]
        c_cands = gpos_r[None, :] + KB_HANDLE_Y * bell_dirs
        min_clrs = np.min(np.linalg.norm(arm_v[None, :, :] - c_cands[:, None, :], axis=2), axis=1) - KB_BELL_RADIUS
        dorsal_ok = (bell_dirs @ dorsal_r) >= 0.05
        ok = np.flatnonzero(dorsal_ok & (min_clrs >= 0.003))
        if len(ok):
            best = int(ok[0])
        else:
            cand = np.flatnonzero(dorsal_ok)
            best = int(cand[np.argmax(min_clrs[cand])]) if len(cand) else int(np.argmax(min_clrs))
        y_kb = -bell_dirs[best]
    bell_r = gpos_r - KB_HANDLE_Y * y_kb
    return render_to_mj_pos(bell_r), np.column_stack([x_kb, y_kb, unit(np.cross(x_kb, y_kb))])


@dataclass(frozen=True)
class PropOBB:
    """Oriented bounding box in renderer (+X left, +Y up, +Z fwd) coordinates."""

    name: str
    center: np.ndarray
    half_size: np.ndarray
    rot: np.ndarray
    structural: bool = False
    sphere_r: float = 0.0
    cyl_r: float = 0.0


def prop_signed_distance(pts: np.ndarray, obb: PropOBB) -> np.ndarray:
    """Signed distance (m; negative inside) from N points to a PropOBB (box, sphere, or X-cylinder)."""
    if obb.sphere_r > 0.0:
        return np.linalg.norm(pts - obb.center, axis=1) - obb.sphere_r
    if obb.cyl_r > 0.0:
        loc = (pts - obb.center) @ obb.rot
        dx = np.abs(loc[:, 0]) - obb.half_size[0]
        dr = np.hypot(loc[:, 1], loc[:, 2]) - obb.cyl_r
        return np.where((dx < 0.0) & (dr < 0.0), np.maximum(dx, dr), np.hypot(np.maximum(dx, 0.0), np.maximum(dr, 0.0)))
    return obb_signed_distance(pts, obb.center, obb.half_size, obb.rot)


def prop_surface_normal_r(pt_r: np.ndarray, obb: PropOBB) -> np.ndarray:
    """Outward surface normal (renderer frame) from a PropOBB toward pt_r."""
    if obb.sphere_r > 0.0:
        return unit(pt_r - obb.center)
    loc = (pt_r - obb.center) @ obb.rot
    if obb.cyl_r > 0.0:
        dx = abs(float(loc[0])) - float(obb.half_size[0])
        rn = float(np.hypot(loc[1], loc[2]))
        dr = rn - obb.cyl_r
        rad_u = np.array([0.0, loc[1] / rn, loc[2] / rn]) if rn > 1e-12 else np.array([0.0, 1.0, 0.0])
        ax_u = np.array([1.0 if loc[0] >= 0.0 else -1.0, 0.0, 0.0])
        if dx > 0.0 and dr > 0.0:
            return obb.rot @ unit(dx * ax_u + dr * rad_u)
        return obb.rot @ (ax_u if dx > dr else rad_u)
    out = loc - np.clip(loc, -obb.half_size, obb.half_size)
    if np.any(out):
        return obb.rot @ unit(out)
    a = int(np.argmin(obb.half_size - np.abs(loc)))
    return obb.rot @ (np.eye(3)[a] * np.sign(loc[a]))


def obb_signed_distance(
    pts: np.ndarray, c: np.ndarray, hs: np.ndarray, rot: np.ndarray
) -> np.ndarray:
    """Return signed distance (m; negative inside) from N points to an OBB (c, hs, rot)."""
    loc = (pts - c) @ rot
    outside = np.maximum(np.abs(loc) - hs, 0.0)
    dist_out = np.linalg.norm(outside, axis=1)
    inside_depth = np.min(hs - np.abs(loc), axis=1)
    return np.where(dist_out > 0.0, dist_out, -inside_depth)


def segment_point_dists(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from each point in pts (N, 3) to finite line segment [a, b]."""
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-10:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip(((pts - a) @ ab) / ab2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=1)


def segment_obb_penetration_mm(
    a: np.ndarray, b: np.ndarray, radius: float, obb: PropOBB
) -> float:
    """Return max penetration (mm) of a capsule (a->b, radius) into an OBB."""
    ts = np.linspace(0.0, 1.0, 29)[:, None]
    pts = a[None, :] + ts * (b - a)[None, :]
    sd = prop_signed_distance(pts, obb)
    return float(max(0.0, (radius - float(sd.min())) * 1000.0))


def ssb_handle_segment(bp: np.ndarray, rot_r: np.ndarray, sgn: float) -> tuple[np.ndarray, np.ndarray]:
    """Renderer-frame (a, b) endpoints of one angled front grip handle on a Safety Squat Bar."""
    px, py, pz = SSB_HANDLE_PAD_END
    tx, ty, tz = SSB_HANDLE_TIP
    a = bp + rot_r @ np.array([sgn * px, py, pz])
    b = bp + rot_r @ np.array([sgn * tx, ty, tz])
    return a, b


def ssb_bar_segments(bp: np.ndarray, rot_r: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float, bool]]:
    """Renderer-frame (a, b, radius, is_handle) capsules forming a Safety Squat Bar."""
    segs: list[tuple[np.ndarray, np.ndarray, float, bool]] = [
        (bp + rot_r @ np.array([-SSB_YOKE_HALF_X, 0.0, 0.0]), bp + rot_r @ np.array([SSB_YOKE_HALF_X, 0.0, 0.0]), BAR_SHAFT_RADIUS, False),
    ]
    px, py, pz = SSB_HANDLE_PAD_END
    for sgn in (1.0, -1.0):
        shoulder = bp + rot_r @ np.array([sgn * SSB_YOKE_HALF_X, 0.0, 0.0])
        camber_in = bp + rot_r @ np.array([sgn * SSB_YOKE_HALF_X, -SSB_CAMBER_DROP, SSB_CAMBER_FWD])
        sleeve_end = bp + rot_r @ np.array([sgn * BAR_SHAFT_HALF_LEN, -SSB_CAMBER_DROP, SSB_CAMBER_FWD])
        segs.append((shoulder, camber_in, BAR_SHAFT_RADIUS, False))
        segs.append((camber_in, sleeve_end, BAR_SHAFT_RADIUS, False))
        pad_a = bp + rot_r @ np.array([sgn * px, 0.0, 0.03])
        pad_b = bp + rot_r @ np.array([sgn * px, py, pz])
        segs.append((pad_a, pad_b, BAR_SHAFT_RADIUS, True))
        ha, hb = ssb_handle_segment(bp, rot_r, sgn)
        segs.append((ha, hb, BAR_SHAFT_RADIUS, True))
    return segs


def prop_obbs(
    props: list[dict[str, Any]] | dict[str, dict[str, Any]],
    include_frame: bool = True,
    include_boxes: bool = False,
) -> list[PropOBB]:
    """Extract canonical OBBs for benches, machine_pads, and optionally boxes/calf_blocks."""
    items = props.values() if isinstance(props, dict) else props
    obbs: list[PropOBB] = []
    for idx, entry in enumerate(items):
        spec = entry.get("spec", entry)
        ptype = entry.get("type", spec.get("type", ""))
        pid = entry.get("id") or spec.get("id") or f"{ptype}_{idx}"

        if ptype == "machine_pad":
            c = np.asarray(spec["center"], dtype=np.float64)
            hs = np.asarray(spec["halfSize"], dtype=np.float64)
            rot = Rotation.from_euler("XYZ", spec.get("eulerDeg", [0.0, 0.0, 0.0]), degrees=True).as_matrix()
            cyl_r = float(min(hs[1], hs[2])) if spec.get("shape") == "cylinder" else 0.0
            obbs.append(PropOBB(pid, c, hs, rot, bool(spec.get("structural", False)), cyl_r=cyl_r))

        elif ptype == "bench":
            bp = np.asarray(entry.get("position", spec.get("position", [0.0, 0.0, 0.0])), dtype=np.float64)
            bh = float(spec.get("height", 0.44))
            bl = float(spec.get("length", 1.24))
            bw = float(spec.get("width", 0.30))
            inc = float(spec.get("inclineDeg", 0.0))
            ry = float(spec.get("rotationYDeg", 0.0))
            r_y = Rotation.from_euler("y", ry, degrees=True).as_matrix()
            pad_h = 0.06
            seat_len = bl * 0.30
            back_len = bl * 0.67
            hinge_z = bl * 0.16

            c_seat = bp + r_y @ np.array([0.0, bh - pad_h * 0.5, hinge_z + seat_len * 0.5 + 0.015])
            obbs.append(PropOBB(f"{pid}_seat", c_seat, np.array([bw * 0.5, pad_h * 0.5, seat_len * 0.5]), r_y, False))

            r_inc = Rotation.from_euler("x", inc, degrees=True).as_matrix()
            c_back = bp + r_y @ (np.array([0.0, bh - pad_h, hinge_z]) + r_inc @ np.array([0.0, pad_h * 0.5, -back_len * 0.5]))
            obbs.append(PropOBB(f"{pid}_back", c_back, np.array([bw * 0.5, pad_h * 0.5, back_len * 0.5]), r_y @ r_inc, False))

            if include_frame:
                seat_bot_y = bh - pad_h
                if inc < 0.0:
                    leg_f_z = bl * 0.36
                    leg_b_z = -bl * 0.36
                    rear_top_y = max(0.14, seat_bot_y + (hinge_z - leg_b_z) * float(np.tan(np.deg2rad(inc))))
                    obbs.append(PropOBB(f"{pid}_legB", bp + r_y @ np.array([0.0, rear_top_y * 0.5, leg_b_z]), np.array([0.025, rear_top_y * 0.5, 0.025]), r_y, True))
                    obbs.append(PropOBB(f"{pid}_legF", bp + r_y @ np.array([0.0, seat_bot_y * 0.5, leg_f_z]), np.array([0.025, seat_bot_y * 0.5, 0.025]), r_y, True))
                    obbs.append(PropOBB(f"{pid}_rail", bp + r_y @ np.array([0.0, 0.10, 0.0]), np.array([0.0225, 0.0225, bl * 0.36]), r_y, True))
                    seat_rail_end = leg_f_z + 0.06
                    obbs.append(PropOBB(f"{pid}_seatRail", bp + r_y @ np.array([0.0, seat_bot_y - 0.025, 0.5 * (hinge_z + seat_rail_end)]), np.array([0.0275, 0.025, 0.5 * (seat_rail_end - hinge_z)]), r_y, True))
                    c_brail = bp + r_y @ (np.array([0.0, seat_bot_y, hinge_z]) + r_inc @ np.array([0.0, -0.0225, -back_len * 0.44]))
                    obbs.append(PropOBB(f"{pid}_backRail", c_brail, np.array([0.0275, 0.0225, back_len * 0.44]), r_y @ r_inc, True))
                else:
                    rail_y = max(0.16, seat_bot_y - 0.025)
                    obbs.append(PropOBB(f"{pid}_rail", bp + r_y @ np.array([0.0, rail_y, 0.0]), np.array([0.0275, 0.025, bl * 0.42]), r_y, True))
                    for z_sgn, tag in ((-1, "legB"), (1, "legF")):
                        lz = z_sgn * bl * 0.36
                        obbs.append(PropOBB(f"{pid}_{tag}", bp + r_y @ np.array([0.0, rail_y * 0.5, lz]), np.array([0.025, rail_y * 0.5, 0.025]), r_y, True))

        elif ptype == "stability_ball":
            bp = np.asarray(entry.get("position", spec.get("position", [0.0, 0.28, -0.32])), dtype=np.float64)
            r = float(spec.get("radius", 0.28))
            obbs.append(PropOBB(pid, bp, np.full(3, r), np.eye(3), False, sphere_r=r))

        elif include_boxes and ptype == "wall" and "center" in spec:
            c = np.asarray(spec["center"], dtype=np.float64)
            hs = np.asarray(spec["halfSize"], dtype=np.float64)
            obbs.append(PropOBB(pid, c, hs, np.eye(3), False))

        elif include_boxes and ptype in ("calf_block", "box", "wall"):
            bp = np.asarray(entry.get("position", spec.get("position", [0.0, 0.0, 0.0])), dtype=np.float64)
            default_h = 0.075 if ptype == "calf_block" else (2.35 if ptype == "wall" else 0.36)
            default_w = 1.10 if ptype == "wall" else 0.52
            default_d = 0.16 if ptype == "calf_block" else (0.04 if ptype == "wall" else 0.48)
            bh = float(spec.get("height", default_h))
            bw = float(spec.get("width", default_w))
            bd = float(spec.get("depth", default_d))
            obbs.append(PropOBB(pid, np.array([bp[0], bh * 0.5, bp[2]]), np.array([bw * 0.5, bh * 0.5, bd * 0.5]), np.eye(3), False))

        elif include_boxes and ptype == "gym_machine":
            for part_name, pdata in (entry.get("parts") or {}).items():
                if part_name.startswith(("pedal", "seatPad")) and isinstance(pdata, dict) and "halfSize" in pdata:
                    c = np.asarray(pdata["center"], dtype=np.float64)
                    hs = np.asarray(pdata["halfSize"], dtype=np.float64)
                    rot = Rotation.from_euler("XYZ", pdata.get("eulerDeg", [0.0, 0.0, 0.0]), degrees=True).as_matrix()
                    obbs.append(PropOBB(f"{pid}_{part_name}", c, hs, rot, False))

    return obbs


def surface_distance_mm(pt_r: np.ndarray, support_obbs: list[PropOBB]) -> float:
    """Minimum distance (mm) from a renderer-frame point to floor y=0 or any support OBB."""
    min_d = abs(float(pt_r[1]))
    p_arr = pt_r[None, :]
    for obb in support_obbs:
        sd = float(prop_signed_distance(p_arr, obb)[0])
        min_d = min(min_d, max(0.0, sd))
    return min_d * 1000.0


def _body_verts_r(myo: MyoBody, data: mujoco.MjData, *body_names: str) -> np.ndarray:
    """Skin vertices (renderer frame) owned by the given bodies."""
    sel = myo.skin.vertex_mask({myo.body_id(bn) for bn in body_names})
    return mj_to_render_pos(myo.skin.vertices(data, sel))


def med_ball_centre(myo: MyoBody, data: mujoco.MjData) -> np.ndarray:
    """Centre (MuJoCo frame) of a medicine ball squeezed between both palms."""
    return 0.5 * sum(
        data.xpos[myo.hand_grips[s].body_id] + data.xmat[myo.hand_grips[s].body_id].reshape(3, 3) @ myo.palm_point(s)
        for s in ("l", "r")
    )


def goblet_db_pose(myo: MyoBody, data: mujoco.MjData, arm_axis: bool | str = False) -> tuple[np.ndarray, np.ndarray]:
    """Centre and unit handle axis (MuJoCo frame) of a dumbbell held between both palms."""
    mid = 0.5 * (myo.grip_world("l", data)[0] + myo.grip_world("r", data)[0])
    if not arm_axis:
        ax = np.array([0.0, 0.0, 1.0])
        sgn = -1.0
    else:
        elbows = 0.5 * (data.xpos[myo.body_id("ulna_l")] + data.xpos[myo.body_id("ulna_r")])
        ax = unit(mid - elbows)
        sgn = 1.0 if arm_axis == "arm_out" else -1.0
    return mid + sgn * (0.5 * DB_HANDLE_LEN + 0.5 * DB_HEAD_LEN) * ax, ax


def hip_db_centre(myo: MyoBody, data: mujoco.MjData) -> np.ndarray:
    """Centre (MuJoCo frame) of the goblet dumbbell lying across the supine hips (axis x), resting on the highest skin under it."""
    c = myo.landmark_world("pelvis_front", data) + np.array([0.0, -0.015, 0.0])
    v = myo.skin.vertices(data, myo.skin.vertex_mask({myo.body_id(b) for b in HIP_DB_BED}))
    dy, ax = v[:, 1] - c[1], np.abs(v[:, 0] - c[0])
    # Heads at the ends, handle between them: the lowest centre height that clears every vertex below
    r = np.where(ax > 0.5 * DB_HANDLE_LEN, DB_GOBLET_HEAD_RADIUS, DB_HANDLE_RADIUS)
    sel = (ax < DB_HALF_LEN) & (np.abs(dy) < r)
    c[2] = float(np.max(v[sel, 2] + np.sqrt(r[sel] ** 2 - dy[sel] ** 2))) + 0.002
    return c


def plate_pose_render(myo: MyoBody, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    """Centre and rotation matrix (renderer frame, col2 = disc normal) of a weight plate held rigidly at 3 and 9 o'clock."""
    gl_mj, rl_mj = myo.grip_world("l", data)
    gr_mj, rr_mj = myo.grip_world("r", data)
    gl, gr = mj_to_render_pos(gl_mj), mj_to_render_pos(gr_mj)
    x_ax = unit(gl - gr)
    # Lock the plate's 12-o'clock axis to the fists' pinky-to-index axes so the rim grip never shifts mid-rep
    avg_up = unit(mj_to_render_pos(rl_mj[:, 0]) + mj_to_render_pos(rr_mj[:, 0]))
    y_ax = unit(avg_up - float(avg_up @ x_ax) * x_ax)
    z_ax = unit(np.cross(x_ax, y_ax))
    return 0.5 * (gl + gr), np.column_stack([x_ax, y_ax, z_ax])


def leg_lever_bar_pose_render(myo: MyoBody, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    """Centre and rotation matrix (renderer frame, col0 = hip->foot shaft axis) of a single-loaded side-lying leg-lever barbell."""
    g_r = mj_to_render_pos(myo.grip_world("r", data)[0])
    # Rest the distal shaft directly on the outer foot (calcn_r/toes_r) right before the plate
    calcn_v = _body_verts_r(myo, data, "calcn_r")
    foot_top = calcn_v[int(np.argmax(calcn_v[:, 1]))]
    dir0 = unit((foot_top + np.array([0.0, BAR_SHAFT_RADIUS + 0.004, 0.0])) - g_r)
    up_n = unit(np.array([0.0, 1.0, 0.0]) - float(dir0[1]) * dir0)
    z_ax = unit(np.cross(dir0, up_n))
    foot_v = _body_verts_r(myo, data, "calcn_r", "toes_r")
    rel = foot_v - g_r
    t = rel @ dir0
    sel = (t >= 0.70) & (np.abs(rel @ z_ax) < 0.08)
    theta = 0.0
    if np.any(sel):
        ts, hs = t[sel], rel[sel] @ up_n
        r_sep = BAR_SHAFT_RADIUS + 0.004
        norms = np.hypot(ts, hs)
        angs = np.arctan2(hs, ts) + np.arcsin(np.clip(r_sep / np.maximum(norms, 1e-6), -1.0, 1.0))
        theta = float(np.clip(np.max(angs), 0.0, 0.25))
    ax_r = unit(np.cos(theta) * dir0 + np.sin(theta) * up_n)
    up_bar = unit(np.cross(z_ax, ax_r))
    return g_r - LEG_LEVER_GRIP_X * ax_r, np.column_stack([ax_r, up_bar, z_ax])


def lever_frame(pivot_l_r: tuple[float, float, float], axis_l_r: tuple[float, float, float], side: str) -> tuple[np.ndarray, np.ndarray]:
    """One handle's lever pivot and unit swing axis (renderer frame): the left lever's, mirrored for the right."""
    mirror = np.array([1.0 if side == "l" else -1.0, 1.0, 1.0])
    return np.asarray(pivot_l_r, dtype=np.float64) * mirror, unit(np.asarray(axis_l_r, dtype=np.float64) * mirror)


def lever_arc_point(h0: np.ndarray, h1: np.ndarray, s: float, pivot: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Point s of the way from h0 to h1 along a handle's arc about its lever pivot and axis."""
    u = unit(np.asarray(axis, dtype=np.float64))
    d0, d1 = h0 - pivot, h1 - pivot
    r0, r1 = d0 - (d0 @ u) * u, d1 - (d1 @ u) * u
    e0 = unit(r0)
    e1 = np.cross(u, e0)
    a = s * np.arctan2(float(r1 @ e1), float(r1 @ e0))
    rad = (1.0 - s) * np.linalg.norm(r0) + s * np.linalg.norm(r1)
    return pivot + ((1.0 - s) * (d0 @ u) + s * (d1 @ u)) * u + rad * (np.cos(a) * e0 + np.sin(a) * e1)


def ring_swing_frame(props: list[dict[str, Any]], side: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Overhead strap pivot and swing axis (renderer frame) for swinging rings, or None."""
    rings = next((p for p in props if p.get("type") == "rings" and p.get("swing")), None)
    if rings is None:
        return None
    anc = rings.get("anchor", [0.0, 2.50, 0.0])
    sgn = 1.0 if side == "l" else -1.0
    return np.array([sgn * 0.5 * float(rings["width"]), float(anc[1]), float(anc[2])], dtype=np.float64), np.array([1.0, 0.0, 0.0], dtype=np.float64)


def press_handle_line(line: str, pos: Callable[[str], np.ndarray], side: str) -> tuple[np.ndarray, np.ndarray]:
    """Unit line a dumbbell's handle runs along in pos's frame, and the reference plane normal.

    "across" lies along the shoulders; "sagittal" runs front-to-back (parallel neutral); "upper_arm" follows the upper arm.
    """
    sh_l, sh_r = np.asarray(pos("humerus_l")), np.asarray(pos("humerus_r"))
    across = unit(sh_l - sh_r)
    out = across if side == "l" else -across
    up = 0.5 * (sh_l + sh_r) - 0.5 * (np.asarray(pos("femur_l")) + np.asarray(pos("femur_r")))
    normal = unit(np.cross(across, up))
    if line == "sagittal":
        forearm = np.asarray(pos(f"capitate_{side}")) - np.asarray(pos(f"ulna_{side}"))
        return unit(np.cross(across, forearm)), across
    arm = np.asarray(pos(f"ulna_{side}")) - (sh_l if side == "l" else sh_r)
    # An arm raised to the ceiling, or tilted only head to foot, lies along no line the hand could follow: the handle turns onto the shoulders'
    lo, hi = UPPER_ARM_LINE_SPAN
    w = 0.0 if line == "across" else float(np.clip((abs(arm @ across) / np.linalg.norm(arm) - lo) / (hi - lo), 0.0, 1.0))
    return (unit(w * unit(arm - (arm @ normal) * normal) + (1.0 - w) * out) if w > 0.0 else out), normal


def lat_bar_grip_axis(side: str, pull_r: np.ndarray) -> np.ndarray:
    """Axis of a lat bar's angled grip at one hand (renderer frame): outward along the bar, bent away from the pull on it."""
    away = -np.asarray(pull_r, dtype=np.float64) * np.array([0.0, 1.0, 1.0])
    t = np.deg2rad(LAT_BAR_BEND_DEG)
    return np.cos(t) * np.array([1.0 if side == "l" else -1.0, 0.0, 0.0]) + np.sin(t) * unit(away)


def _rlist(arr: np.ndarray | list[float], ndigits: int = 4) -> list[float]:
    return [round(float(x), ndigits) for x in arr]


def _side_handles(held_grips: dict[str, np.ndarray], z0: float, z1: float) -> dict[str, Any]:
    """Handles fixed to the frame either side of the seat, running fore and aft, where the fists hold them."""
    return {f"handle{s.upper()}": {"a": _rlist([*held_grips[s][:2], z0]), "b": _rlist([*held_grips[s][:2], z1])} for s in ("l", "r")}


def compute_machine_parts(
    machine_kind: str,
    myo: MyoBody,
    data: mujoco.MjData,
    attach_pts: dict[str, list[float]],
    held_grips: dict[str, np.ndarray],
    lever_pivot: tuple[float, float, float] | None = None,
    lever_axis: tuple[float, float, float] = (1.0, 0.0, 0.0),
    sides: str = "both",
) -> dict[str, Any]:
    """Compute exact collision-free dynamic gym_machine parts shared by Python audit & Three.js; held_grips are where the fists hold fixed handles."""
    parts: dict[str, Any] = {}
    act = active_sides(sides)

    if lever_pivot is not None and machine_kind not in ("lateral_raise", "elliptical"):
        # A rigid lever from each pivot out across its axis, then along it to the near end of the handle the fist closes on
        segs = []
        for s in ("l", "r"):
            g_mj, rot_mj = myo.grip_world(s, data)
            g, ax = mj_to_render_pos(g_mj), unit(mj_to_render_pos(rot_mj[:, 0]))
            piv, u = lever_frame(lever_pivot, lever_axis, s)
            ax = ax if float(ax @ (piv - g)) >= 0.0 else -ax
            end = g + HANDLE_HALF_LEN * ax
            bend = end - float((end - piv) @ u) * u
            segs.append({"id": f"lever_{s}", "a": _rlist(piv), "b": _rlist(bend), "radius": LEVER_RADIUS})
            segs.append({"id": f"lever_{s}_tip", "a": _rlist(bend), "b": _rlist(end), "radius": LEVER_RADIUS})
            parts[f"handle{s.upper()}"] = {"a": _rlist(g - HANDLE_HALF_LEN * ax), "b": _rlist(end)}
        parts["segments"] = segs

    if machine_kind == "lateral_raise" and lever_pivot is not None:
        # Frontal-plane lever runs behind the backrest and outside the arm to a forearm pad and handle
        segs = []
        hs = np.array([0.042, 0.024, 0.095], dtype=np.float64)
        for s, sgn in (("l", 1.0), ("r", -1.0)):
            g_mj, rot_mj = myo.grip_world(s, data)
            g, ax = mj_to_render_pos(g_mj), unit(mj_to_render_pos(rot_mj[:, 0]))
            piv, _ = lever_frame(lever_pivot, lever_axis, s)
            sh_r = mj_to_render_pos(data.xpos[myo.body_id(f"humerus_{s}")])
            el_r = mj_to_render_pos(data.xpos[myo.body_id(f"ulna_{s}")])
            u_xy = unit(np.array([el_r[0] - sh_r[0], el_r[1] - sh_r[1], 0.0]))
            n_out = np.array([-sgn * u_xy[1], sgn * u_xy[0], 0.0])
            fa_dir = unit(g - el_r)
            n_pad = unit(n_out - float(n_out @ fa_dir) * fa_dir)
            ax = ax if float(ax @ n_pad) >= 0.0 else -ax
            side_ax = unit(np.cross(n_pad, fa_dir))
            fa_mid = 0.62 * el_r + 0.38 * g
            arm_v = _body_verts_r(myo, data, f"humerus_{s}", f"ulna_{s}", f"radius_{s}")
            near = (np.abs((arm_v - fa_mid) @ fa_dir) < hs[2] + 0.025) & (np.abs((arm_v - fa_mid) @ side_ax) < hs[0] + 0.025)
            base_v = arm_v[near] if np.any(near) else arm_v
            max_proj = float((base_v @ n_pad).max())
            c_pad = fa_mid + (max_proj - float(fa_mid @ n_pad) + hs[1] + 0.005) * n_pad
            outer_pt = c_pad + (hs[1] + 0.04) * n_pad
            outer_rear = np.array([outer_pt[0], outer_pt[1], piv[2]])
            min_clr = float(segment_point_dists(arm_v, outer_rear, outer_pt).min())
            if min_clr < LEVER_RADIUS + 0.02:
                push = LEVER_RADIUS + 0.02 - min_clr
                outer_pt = outer_pt + push * n_pad
                outer_rear = np.array([outer_pt[0], outer_pt[1], piv[2]])
            euler = Rotation.from_matrix(np.column_stack([side_ax, n_pad, fa_dir])).as_euler("XYZ", degrees=True)
            parts[f"armPad{s.upper()}"] = {"center": _rlist(c_pad), "halfSize": _rlist(hs), "eulerDeg": _rlist(euler, 2)}
            segs.append({"id": f"lever_{s}", "a": _rlist(piv), "b": _rlist(outer_rear), "radius": LEVER_RADIUS})
            segs.append({"id": f"lever_{s}_fwd", "a": _rlist(outer_rear), "b": _rlist(outer_pt), "radius": LEVER_RADIUS})
            segs.append({"id": f"lever_{s}_pad", "a": _rlist(outer_pt), "b": _rlist(c_pad), "radius": 0.016})
            parts[f"handle{s.upper()}"] = {"a": _rlist(g - HANDLE_HALF_LEN * ax), "b": _rlist(g + HANDLE_HALF_LEN * ax)}
        parts["segments"] = segs

    if machine_kind in ("leg_press", "calf_press"):
        s45 = float(np.sqrt(0.5))
        u = np.array([0.0, s45, s45], dtype=np.float64)
        v = np.array([0.0, s45, -s45], dtype=np.float64)
        f_verts = _body_verts_r(myo, data, *(f"{b}_{s}" for s in act for b in ("calcn", "toes")))
        f_mid = np.mean([np.asarray(attach_pts[f"foot{s.upper()}"]) for s in act], axis=0)
        u_max = float((f_verts @ u).max()) if len(f_verts) else float(f_mid @ u) + 0.04
        v_mid = float((f_verts @ v).mean()) if len(f_verts) else float(f_mid @ v)
        along = 0.10 if machine_kind == "calf_press" else -0.02
        half_thick = 0.0225
        c_pos = (u_max + half_thick + 0.005) * u + (v_mid + along) * v
        parts["footplate"] = {
            "center": _rlist([0.0, c_pos[1], c_pos[2]]),
            "halfSize": [0.29, 0.22, half_thick],
            "eulerDeg": [-45.0, 0.0, 0.0],
        }
        parts |= _side_handles(held_grips, -0.04, 0.20)

    elif machine_kind == "seated_leg_press":
        f_verts = _body_verts_r(myo, data, *(f"{b}_{s}" for s in act for b in ("calcn", "toes")))
        f_mid = np.mean([np.asarray(attach_pts[f"foot{s.upper()}"]) for s in act], axis=0)
        z_max = float(f_verts[:, 2].max()) if len(f_verts) else float(f_mid[2]) + 0.04
        y_mid = max(0.24, float(f_verts[:, 1].mean()) if len(f_verts) else float(f_mid[1]))
        half_thick = 0.0225
        parts["footplate"] = {
            "center": _rlist([0.0, y_mid, z_max + half_thick + 0.005]),
            "halfSize": [0.28, 0.20, half_thick],
            "eulerDeg": [0.0, 0.0, 0.0],
        }

    elif machine_kind in ("leg_extension", "seated_leg_curl", "lying_leg_curl", "reverse_hyper"):
        # Compute anterior/posterior normal strictly perpendicular to the knee-to-ankle tibia shaft in YZ
        shin_mid = np.mean([np.asarray(attach_pts[f"shin{s.upper()}"]) for s in act], axis=0)
        ank_mid = np.mean([np.asarray(attach_pts[f"ankle{s.upper()}"]) for s in act], axis=0)
        knee_mid = np.mean([np.asarray(attach_pts[f"knee{s.upper()}"]) for s in act], axis=0)
        heel_mid = np.mean([mj_to_render_pos(data.xpos[myo.body_id(f"calcn_{s}")]) for s in act], axis=0)
        tibia_yz = np.array([0.0, knee_mid[1] - heel_mid[1], knee_mid[2] - heel_mid[2]], dtype=np.float64)
        ant_n = unit(np.array([0.0, -tibia_yz[2], tibia_yz[1]], dtype=np.float64))
        if float(ant_n @ (shin_mid - ank_mid)) < 0.0:
            ant_n = -ant_n
        n_dir = ant_n if machine_kind == "leg_extension" else -ant_n
        # Leg curl and reverse hyper rollers sit on the lower Achilles right above the heels, not mid-calf
        c_ref = shin_mid if machine_kind == "leg_extension" else (0.35 * ank_mid + 0.65 * heel_mid)
        rad = 0.046
        # Push roller cleanly past lower-leg skin at the contact slice along n_dir
        leg_verts = _body_verts_r(myo, data, *(f"{b}_{s}" for s in act for b in ("tibia", "calcn", "toes")))
        tang = unit(tibia_yz)
        near = np.abs((leg_verts - c_ref) @ tang) < (rad + 0.02)
        if np.any(near):
            max_proj = float((leg_verts[near] @ n_dir).max())
            shift = max(0.0, max_proj - float(c_ref @ n_dir)) + rad + 0.006
        else:
            shift = rad + 0.032
        rc = c_ref + shift * n_dir
        # Iso-lateral single-leg roller spans only the working shin/ankle so the resting leg stays clear
        rx = 0.0 if len(act) == 2 else float(c_ref[0])
        rhl = 0.24 if len(act) == 2 else 0.105
        parts["roller"] = {
            "center": _rlist([rx, rc[1], rc[2]]),
            "radius": rad,
            "halfLen": rhl,
        }
        if machine_kind in ("lying_leg_curl", "reverse_hyper"):
            for s in ("l", "r"):
                g = held_grips[s]
                parts[f"handle{s.upper()}"] = {"a": _rlist([g[0], g[1] - 0.06, g[2]]), "b": _rlist([g[0], g[1] + 0.06, g[2]])}
        if machine_kind == "seated_leg_curl":
            # Thigh restraint roller anchored cleanly above the distal quads
            th_mid = 0.5 * (np.asarray(attach_pts["thighL"]) + np.asarray(attach_pts["thighR"]))
            th_v = _body_verts_r(myo, data, "femur_l", "femur_r", "patella_l", "patella_r")
            near_th = np.abs(th_v[:, 2] - float(th_mid[2])) < 0.07
            top_y = float(th_v[near_th, 1].max()) if np.any(near_th) else float(th_mid[1]) + 0.06
            parts["thighRoller"] = {
                "center": _rlist([0.0, top_y + 0.044 + 0.006, float(th_mid[2])]),
                "radius": 0.044,
                "halfLen": 0.24,
            }

    elif machine_kind in ("hip_abductor", "hip_adductor"):
        is_abd = machine_kind == "hip_abductor"
        hs = [0.028, 0.068, 0.105]
        for sfx, key, sgn in (("l", "thighPadL", 1.0), ("r", "thighPadR", -1.0)):
            hip_r = mj_to_render_pos(data.xpos[myo.body_id(f"femur_{sfx}")])
            kn_r = np.asarray(attach_pts["kneeL" if sfx == "l" else "kneeR"])
            fem_xz = np.array([kn_r[0] - hip_r[0], 0.0, kn_r[2] - hip_r[2]], dtype=np.float64)
            fem_dir = unit(fem_xz)
            # Horizontal normal perpendicular to femur in X-Z plane (+outward for abductor, inward for adductor)
            n_out = unit(np.array([fem_dir[2], 0.0, -fem_dir[0]], dtype=np.float64))
            if n_out[0] * sgn < 0.0:
                n_out = -n_out
            n_pad = n_out if is_abd else -n_out
            th_r = np.asarray(attach_pts["thighL" if sfx == "l" else "thighR"])
            # The pad's knee end reaches over the top of the shin, whose skin it must clear too
            fem_v = _body_verts_r(myo, data, f"femur_{sfx}", f"patella_{sfx}", f"tibia_{sfx}")
            near = np.abs((fem_v - th_r) @ fem_dir) < (hs[2] + 0.02)
            base_v = fem_v[near] if np.any(near) else fem_v
            max_proj = float((base_v @ n_pad).max()) if len(base_v) else float(th_r @ n_pad) + 0.04
            shift = max(0.0, max_proj - float(th_r @ n_pad)) + hs[0] + 0.008
            c_pad = th_r + shift * n_pad
            if not is_abd:
                # Prevent inner adductor pads from crossing sagittal midline into each other
                c_pad[0] = sgn * max(abs(float(c_pad[0])), hs[0] + 0.006)
            yaw_deg = float(np.degrees(np.arctan2(fem_dir[0], fem_dir[2])))
            parts[key] = {
                "center": _rlist(c_pad),
                "halfSize": hs,
                "eulerDeg": [0.0, round(yaw_deg, 2), 0.0],
            }
            # The foot rides a peg on the same swinging arm, just under the sole
            f_v = _body_verts_r(myo, data, f"calcn_{sfx}", f"toes_{sfx}")
            heel, toe = f_v[np.argmin(f_v[:, 2])], f_v[np.argmax(f_v[:, 2])]
            f_dir = unit(np.array([toe[0] - heel[0], 0.0, toe[2] - heel[2]], dtype=np.float64))
            c_rest = f_v.mean(axis=0)
            c_rest[1] = float(f_v[:, 1].min()) - FOOTREST_HS[1] - 0.003
            parts[f"footrest{sfx.upper()}"] = {
                "center": _rlist(c_rest),
                "halfSize": list(FOOTREST_HS),
                "eulerDeg": [0.0, round(float(np.degrees(np.arctan2(f_dir[0], f_dir[2]))), 2), 0.0],
            }

    elif machine_kind == "standing_hip_abductor":
        # Outer right-thigh roller pad plus twin front side handles
        hip_r = mj_to_render_pos(data.xpos[myo.body_id("femur_r")])
        kn_r = np.asarray(attach_pts["kneeR"])
        th_r = np.asarray(attach_pts["thighR"])
        fem_dir = unit(kn_r - hip_r)
        n_out = unit(np.cross(fem_dir, np.array([0.0, 0.0, 1.0])))
        if n_out[0] > 0.0:
            n_out = -n_out
        hs = [0.042, 0.085, 0.042]
        fem_v = _body_verts_r(myo, data, "femur_r", "patella_r")
        near = np.abs((fem_v - th_r) @ fem_dir) < (hs[1] + 0.02)
        base_v = fem_v[near] if np.any(near) else fem_v
        max_proj = float((base_v @ n_out).max()) if len(base_v) else float(th_r @ n_out) + 0.05
        shift = max(0.0, max_proj - float(th_r @ n_out)) + hs[0] + 0.008
        c_pad = th_r + shift * n_out
        roll_deg = float(np.degrees(np.arctan2(fem_dir[0], -fem_dir[1])))
        parts["thighPadR"] = {"center": _rlist(c_pad), "halfSize": hs, "eulerDeg": [0.0, 0.0, round(roll_deg, 2)]}
        parts |= _side_handles(held_grips, 0.16, 0.34)

    elif machine_kind == "hip_thrust":
        # The belt pad lies across the hips on the highest skin under it
        hip = np.asarray(attach_pts["hipFront"])
        hs = [0.22, 0.04, 0.06]
        v = _body_verts_r(myo, data, *HIP_DB_BED)
        near = (np.abs(v[:, 0] - hip[0]) < hs[0]) & (np.abs(v[:, 2] - hip[2]) < hs[2])
        top = float(v[near, 1].max()) if near.any() else float(hip[1])
        parts["beltPad"] = {"center": _rlist([hip[0], top + hs[1] + 0.004, hip[2]]), "halfSize": hs, "eulerDeg": [0.0, 0.0, 0.0]}

    elif machine_kind in ("standing_calf", "leverage_squat"):
        hs = np.array([0.05, 0.03, 0.11])
        sh = np.asarray(attach_pts["shoulder"], dtype=np.float64)
        top_v = _body_verts_r(myo, data, *SHOULDER_TOP_BODIES)
        neck_v = _body_verts_r(myo, data, "head")
        r_t = data.xmat[myo.body_id("torso")].reshape(3, 3)
        r_t_rel = r_t @ myo.data.xmat[myo.body_id("torso")].reshape(3, 3).T
        t_lat_r = unit(mj_to_render_pos(r_t_rel[:, 0]))
        t_up_r = unit(mj_to_render_pos(r_t_rel[:, 2]))
        pitch_deg = float(np.degrees(np.arctan2(t_up_r[2], t_up_r[1]))) if machine_kind == "leverage_squat" else 0.0
        rot_pad = Rotation.from_euler("XYZ", [pitch_deg, 0.0, 0.0], degrees=True).as_matrix()
        # Center shoulder pads over the actual shoulder joints (humerus), not behind on upper_back
        sh_joint_z = 0.5 * (float(mj_to_render_pos(data.xpos[myo.body_id("humerus_l")])[2]) + float(mj_to_render_pos(data.xpos[myo.body_id("humerus_r")])[2]))
        z = sh_joint_z - 0.01 if machine_kind == "standing_calf" else float(sh[2]) + 0.02
        # The neck as high as the pads reach over the shoulders: each pad clears its root, bearing on the top of the shoulder
        neck_v = neck_v[(neck_v[:, 1] < top_v[:, 1].max() + 2.0 * hs[1]) & (np.abs(neck_v[:, 2] - z) < hs[2])]
        pad_x = float(np.abs((neck_v - sh) @ t_lat_r).max()) + hs[0] + 0.025
        fwd, up, out = CALF_HANDLE_OFFSET
        for sfx, sgn in (("L", 1.0), ("R", -1.0)):
            # Each pad rests on the highest skin under it in the pad's own tilted frame
            c_ref = np.array([float(sh[0]), float(sh[1]), z]) + (sgn * pad_x) * t_lat_r
            loc = (top_v - c_ref) @ rot_pad
            under = np.all(np.abs(loc[:, [0, 2]]) <= hs[[0, 2]], axis=1)
            y_off = (float(loc[under, 1].max()) if np.any(under) else float(loc[:, 1].max())) + hs[1] + 0.002
            c = c_ref + y_off * rot_pad[:, 1]
            parts[f"shoulderPad{sfx}"] = {"center": _rlist(c), "halfSize": _rlist(hs), "eulerDeg": [round(pitch_deg, 2), 0.0, 0.0]}
            if machine_kind == "leverage_squat":
                h = np.asarray(attach_pts["handL" if sfx == "L" else "handR"], dtype=np.float64)
                ax = mj_to_render_pos(r_t[:, 0])
            else:
                # The handles ride the yoke with the pads, which sits square on the upper back: just outside and ahead of them, pointing forward
                h, ax = c + mj_to_render_pos(r_t @ [fwd, up, -sgn * out]), mj_to_render_pos(r_t[:, 0])
            parts[f"handle{sfx}"] = {"a": _rlist(h - HANDLE_HALF_LEN * ax), "b": _rlist(h + HANDLE_HALF_LEN * ax)}

    elif machine_kind == "seated_calf":
        rad = 0.052
        for sfx, key, sgn in (("l", "kneePadL", 1.0), ("r", "kneePadR", -1.0)):
            kn = np.asarray(attach_pts["kneeL" if sfx == "l" else "kneeR"])
            leg_v = _body_verts_r(myo, data, f"femur_{sfx}", f"patella_{sfx}")
            pad_z = float(kn[2]) - 0.05
            near = np.abs(leg_v[:, 2] - pad_z) < rad + 0.03
            # Each pad rides its own thigh, over the middle of it, wherever the knees track
            pad_x = float(leg_v[near, 0].mean()) if np.any(near) else sgn * 0.14
            top_y = float(leg_v[near, 1].max()) if np.any(near) else float(kn[1]) + 0.03
            parts[key] = {
                "center": _rlist([pad_x, top_y + rad + 0.008, pad_z]),
                "radius": rad,
                "halfLen": 0.08,
            }
        if len(act) == 1:
            # Rigid crossbar follows the loaded thigh while clearing the resting thigh below it
            ak, ik = (f"kneePad{act[0].upper()}", f"kneePad{'R' if act[0] == 'l' else 'L'}")
            parts[ik]["center"][1] = max(parts[ak]["center"][1], parts[ik]["center"][1])
            parts[ik]["center"][2] = parts[ak]["center"][2]
        if "handL" in attach_pts and "handR" in attach_pts:
            hl = np.asarray(attach_pts["handL"], dtype=np.float64)
            hr = np.asarray(attach_pts["handR"], dtype=np.float64)
            ax = unit(hl - hr)
            parts["handleL"] = {"a": _rlist(hl - 0.06 * ax), "b": _rlist(hl + 0.06 * ax)}
            parts["handleR"] = {"a": _rlist(hr + 0.06 * ax), "b": _rlist(hr - 0.06 * ax)}

    elif machine_kind == "t_bar_row":
        hl = np.asarray(attach_pts["handL"], dtype=np.float64)
        hr = np.asarray(attach_pts["handR"], dtype=np.float64)
        hmid = 0.5 * (hl + hr)
        piv = np.array([0.0, 0.08, -0.95], dtype=np.float64)
        collar = np.array([0.0, max(float(hmid[1]) - 0.20, 0.22), max(float(hmid[2]) + 0.08, 0.26)], dtype=np.float64)
        u = unit(collar - piv)
        tip = piv + 1.62 * u
        plate_pos = piv + 1.50 * u
        parts["platePos"] = _rlist(plate_pos)
        parts["boomDir"] = _rlist(u)
        parts["handleL"] = {"a": _rlist([float(hl[0]) - 0.04, float(hl[1]), float(hl[2])]), "b": _rlist([float(hl[0]) + 0.09, float(hl[1]), float(hl[2])])}
        parts["handleR"] = {"a": _rlist([float(hr[0]) + 0.04, float(hr[1]), float(hr[2])]), "b": _rlist([float(hr[0]) - 0.09, float(hr[1]), float(hr[2])])}
        parts["segments"] = [
            {"id": "boom", "a": _rlist(piv), "b": _rlist(tip), "radius": 0.022},
            {"id": "yoke_l", "a": _rlist(collar), "b": _rlist([float(hl[0]) - 0.04, float(hl[1]), float(hl[2])]), "radius": 0.017},
            {"id": "yoke_r", "a": _rlist(collar), "b": _rlist([float(hr[0]) + 0.04, float(hr[1]), float(hr[2])]), "radius": 0.017},
        ]

    elif machine_kind in ("assisted_dip", "assisted_pullup"):
        if machine_kind == "assisted_dip":
            parts |= _side_handles(held_grips, -0.14, 0.14)
        else:
            parts |= {
                f"handle{s.upper()}": {
                    "a": _rlist([held_grips[s][0] - 0.075, *held_grips[s][1:]]),
                    "b": _rlist([held_grips[s][0] + 0.075, *held_grips[s][1:]]),
                }
                for s in ("l", "r")
            }
        hs = [0.22, 0.035, 0.16]
        kn_mid = 0.5 * (np.asarray(attach_pts["kneeL"]) + np.asarray(attach_pts["kneeR"]))
        leg_v = _body_verts_r(myo, data, "patella_l", "patella_r", "tibia_l", "tibia_r", "femur_l", "femur_r")
        pad_z = float(kn_mid[2]) - 0.10
        near = (np.abs(leg_v[:, 0]) < hs[0] + 0.02) & (np.abs(leg_v[:, 2] - pad_z) < hs[2] + 0.02)
        bot_y = float(leg_v[near, 1].min()) if np.any(near) else float(kn_mid[1]) - 0.04
        parts["kneePad"] = {"center": _rlist([0.0, bot_y - hs[1] - 0.003, pad_z]), "halfSize": hs, "eulerDeg": [0.0, 0.0, 0.0]}

    elif machine_kind == "seated_good_morning":
        hl = np.asarray(attach_pts["handL"], dtype=np.float64)
        hr = np.asarray(attach_pts["handR"], dtype=np.float64)
        ax = unit(hl - hr)
        parts["handleL"] = {"a": _rlist(hl + 0.06 * ax), "b": _rlist(hl - 0.06 * ax)}
        parts["handleR"] = {"a": _rlist(hr + 0.06 * ax), "b": _rlist(hr - 0.06 * ax)}

    elif machine_kind == "elliptical" and lever_pivot is not None:
        # Moving foot pedals under each sole, side linkage rails, and fore-aft swinging upright handlebars
        segs = []
        ped_hs = [0.085, 0.018, 0.165]
        for s, sgn in (("l", 1.0), ("r", -1.0)):
            f_v = _body_verts_r(myo, data, f"calcn_{s}", f"toes_{s}")
            heel, toe = f_v[np.argmin(f_v[:, 2])], f_v[np.argmax(f_v[:, 2])]
            f_dir = unit(np.array([toe[0] - heel[0], 0.0, toe[2] - heel[2]], dtype=np.float64))
            c_ped = np.array([float(f_v[:, 0].mean()), float(f_v[:, 1].min()) - ped_hs[1] - 0.002, 0.5 * float(heel[2] + toe[2])])
            yaw_deg = float(np.degrees(np.arctan2(f_dir[0], f_dir[2])))
            parts[f"pedal{s.upper()}"] = {"center": _rlist(c_ped), "halfSize": ped_hs, "eulerDeg": [0.0, round(yaw_deg, 2), 0.0]}

            g_mj, rot_mj = myo.grip_world(s, data)
            g, ax = mj_to_render_pos(g_mj), unit(mj_to_render_pos(rot_mj[:, 0]))
            ax = ax if ax[1] >= 0.0 else -ax
            piv, _ = lever_frame(lever_pivot, lever_axis, s)
            h_bot, h_top = g - HANDLE_HALF_LEN * ax, g + HANDLE_HALF_LEN * ax
            parts[f"handle{s.upper()}"] = {"a": _rlist(h_bot), "b": _rlist(h_top)}
            crank_bot = np.array([piv[0], 0.34, 0.52 - 0.25 * (g[2] - piv[2])])
            ped_front = np.array([c_ped[0] + sgn * ped_hs[0], c_ped[1], c_ped[2] + ped_hs[2]])
            segs.append({"id": f"lever_{s}", "a": _rlist(piv), "b": _rlist(h_bot), "radius": 0.016})
            segs.append({"id": f"lever_{s}_low", "a": _rlist(piv), "b": _rlist(crank_bot), "radius": 0.016})
            segs.append({"id": f"rail_{s}", "a": _rlist(crank_bot), "b": _rlist(ped_front), "radius": 0.015})
        parts["segments"] = segs

    elif machine_kind == "stationary_bike":
        # Moving crank pedals under each sole, crank arms clearing feet, and fixed handlebar grips
        segs = []
        ped_hs = [0.055, 0.014, 0.075]
        crank_y, crank_z = 0.255, 0.140
        for s, sgn in (("l", 1.0), ("r", -1.0)):
            f_v = _body_verts_r(myo, data, f"calcn_{s}", f"toes_{s}")
            heel, toe = f_v[np.argmin(f_v[:, 2])], f_v[np.argmax(f_v[:, 2])]
            f_dir = unit(np.array([toe[0] - heel[0], 0.0, toe[2] - heel[2]], dtype=np.float64))
            c_ped = np.array([float(f_v[:, 0].mean()), float(f_v[:, 1].min()) - ped_hs[1] - 0.002, 0.5 * float(heel[2] + toe[2])])
            yaw_deg = float(np.degrees(np.arctan2(f_dir[0], f_dir[2])))
            parts[f"pedal{s.upper()}"] = {"center": _rlist(c_ped), "halfSize": ped_hs, "eulerDeg": [0.0, round(yaw_deg, 2), 0.0]}

            g_mj, rot_mj = myo.grip_world(s, data)
            g, ax = mj_to_render_pos(g_mj), unit(mj_to_render_pos(rot_mj[:, 0]))
            parts[f"handle{s.upper()}"] = {"a": _rlist(g - HANDLE_HALF_LEN * ax), "b": _rlist(g + HANDLE_HALF_LEN * ax)}
            crank_x = sgn * 0.056
            ped_in = c_ped[0] - sgn * ped_hs[0]
            segs.append({"id": f"crank_{s}", "a": _rlist([crank_x, crank_y, crank_z]), "b": _rlist([crank_x, c_ped[1], c_ped[2]]), "radius": 0.011})
            segs.append({"id": f"axle_{s}", "a": _rlist([crank_x, c_ped[1], c_ped[2]]), "b": _rlist([ped_in, c_ped[1], c_ped[2]]), "radius": 0.010})
        parts["crank"] = [0.0, crank_y, crank_z]
        parts["segments"] = segs

    elif machine_kind in ("rowing_erg", "rowing_cable"):
        # Sliding seat pad directly beneath the pelvis plus shared straight rowing handle
        seat_hs = [0.15, 0.020, 0.12]
        pel_r = mj_to_render_pos(myo.landmark_world("pelvis_bottom", data))
        seat_v = _body_verts_r(myo, data, "pelvis", "lumbar5", "femur_l", "femur_r")
        near_seat = seat_v[(np.abs(seat_v[:, 0]) < 0.16) & (np.abs(seat_v[:, 2] - pel_r[2]) < 0.12)]
        min_y = float(near_seat[:, 1].min()) if len(near_seat) else float(pel_r[1])
        c_seat = [0.0, min_y - seat_hs[1] - 0.002, float(pel_r[2])]
        parts["seatPad"] = {"center": _rlist(c_seat), "halfSize": seat_hs, "eulerDeg": [0.0, 0.0, 0.0]}
        hl = np.asarray(attach_pts["handL"], dtype=np.float64)
        hr = np.asarray(attach_pts["handR"], dtype=np.float64)
        ax = unit(hl - hr)
        parts["handleL"] = {"a": _rlist(hl + 0.06 * ax), "b": _rlist(hl - 0.06 * ax)}
        parts["handleR"] = {"a": _rlist(hr + 0.06 * ax), "b": _rlist(hr - 0.06 * ax)}

    return parts


def compute_battle_rope_parts(g_l_r: np.ndarray, g_r_r: np.ndarray, anchor_r: np.ndarray) -> dict[str, Any]:
    """Compute twin damped sinusoidal battle-rope waves from each fist to the floor anchor post."""
    parts: dict[str, Any] = {"anchor": _rlist(anchor_r)}
    segs: list[dict[str, Any]] = []
    high_left = float(g_l_r[1]) >= float(g_r_r[1])
    ts = np.linspace(0.0, 1.0, 25)
    for s, g_r, x_off, is_high in (("l", g_l_r, 0.04, high_left), ("r", g_r_r, -0.04, not high_left)):
        anc_s = np.array([float(anchor_r[0]) + x_off, float(anchor_r[1]), float(anchor_r[2])])
        # High hand dives into a trough while low hand stays level out of the fist and crosses into a wave
        sgn_w = -1.0 if is_high else 1.0
        amp = 0.28 if is_high else 0.15
        pts: list[list[float]] = []
        for t in ts:
            x = (1.0 - t) * float(g_r[0]) + t * float(anc_s[0])
            z = (1.0 - t) * float(g_r[2]) + t * float(anc_s[2])
            y_base = (1.0 - t) * float(g_r[1]) + t * float(anc_s[1])
            wave = amp * sgn_w * float(np.sin(2.5 * np.pi * t) * np.exp(-0.55 * t) * (1.0 - 0.35 * t))
            y = max(0.045, y_base + wave) if t > 0.05 else y_base + wave
            pts.append(_rlist([x, y, z]))
        parts[f"rope{s.upper()}"] = pts
        for k in range(2, len(pts) - 1):
            segs.append({"id": f"rope_{s}_{k}", "a": pts[k], "b": pts[k + 1], "radius": 0.020})
    parts["segments"] = segs
    return parts


def compute_jump_rope_parts(tip_l_r: np.ndarray, tip_r_r: np.ndarray, progress: float) -> dict[str, Any]:
    """Smooth overhead-to-floor jump rope spline between outer handle tips for frame progress in [0, 1]."""
    s = float(np.clip(progress, 0.0, 1.0))
    theta = (0.56 * np.pi) * (1.0 - s) + (-0.36 * np.pi) * s
    rad = 1.06 * (1.0 - s) + 1.02 * s
    dy_apex, dz_apex = float(rad * np.sin(theta)), float(rad * np.cos(theta))
    pts: list[list[float]] = []
    for u in np.linspace(0.0, 1.0, 29):
        base = (1.0 - u) * tip_l_r + u * tip_r_r
        arch = float(np.sin(np.pi * u) ** 0.72)
        x = float(base[0]) + 0.22 * float(np.sin(2.0 * np.pi * u))
        y = max(0.015, float(base[1]) + arch * dy_apex) if s > 0.6 else float(base[1]) + arch * dy_apex
        z = float(base[2]) + arch * dz_apex
        pts.append(_rlist([x, y, z]))
    segs = [{"id": f"rope_{k}", "a": pts[k], "b": pts[k + 1], "radius": 0.005} for k in range(1, len(pts) - 2)]
    return {"rope": pts, "segments": segs}


def slingshot_parts(myo: MyoBody, data: mujoco.MjData) -> dict[str, Any]:
    """Upper-arm cuffs above the elbows and a chest-clearing elastic strap spanning between them."""
    chest_pt = mj_to_render_pos(myo.landmark_world("chest_sternum", data))
    out = unit(chest_pt - mj_to_render_pos(myo.landmark_world("upper_back", data)))
    torso_v = _body_verts_r(myo, data, "torso")
    parts: dict[str, Any] = {}
    anchors: list[np.ndarray] = []
    for s, key in (("l", "cuffL"), ("r", "cuffR")):
        sh = mj_to_render_pos(data.xpos[myo.body_id(f"humerus_{s}")])
        el = mj_to_render_pos(data.xpos[myo.body_id(f"ulna_{s}")])
        u = unit(el - sh)
        cuff = sh + 0.72 * (el - sh)
        arm_v = _body_verts_r(myo, data, f"humerus_{s}")
        near = arm_v[np.abs((arm_v - cuff) @ u) < 0.025]
        r_arm = (
            float(np.percentile(np.linalg.norm(near - cuff - ((near - cuff) @ u)[:, None] * u[None, :], axis=1), 90)) + 0.004
            if len(near)
            else 0.06
        )
        parts[key] = {"a": _rlist(cuff - 0.045 * u), "b": _rlist(cuff + 0.045 * u), "radius": round(r_arm, 4)}
        anchors.append(cuff + r_arm * out)
    # Sample across the chest and lift interior points clear of the torso skin
    pts: list[list[float]] = []
    for t in np.linspace(0.0, 1.0, 11):
        p = (1.0 - t) * anchors[0] + t * anchors[1]
        if 0.0 < t < 1.0 and len(torso_v):
            d_perp = np.linalg.norm((torso_v - p) - ((torso_v - p) @ out)[:, None] * out[None, :], axis=1)
            near_t = torso_v[d_perp < 0.06]
            if len(near_t):
                need = float(np.max((near_t - p) @ out)) + 0.014
                if need > 0.0:
                    p = p + need * out
        pts.append(_rlist(p))
    parts["strap"] = pts
    return parts


def wrist_roller_parts(myo: MyoBody, data: mujoco.MjData, progress: float) -> dict[str, Any]:
    """Horizontal wrist-roller bar held between both fists with a center cord winding up a hanging weight plate."""
    g_l = mj_to_render_pos(myo.grip_world("l", data)[0])
    g_r = mj_to_render_pos(myo.grip_world("r", data)[0])
    ax = unit(g_l - g_r)
    mid = 0.5 * (g_l + g_r)
    cord_len = 0.85 - 0.45 * float(np.clip(progress, 0.0, 1.0))
    cord_bot = mid - np.array([0.0, cord_len, 0.0])
    return {
        "barA": _rlist(g_l + 0.07 * ax),
        "barB": _rlist(g_r - 0.07 * ax),
        "spoolA": _rlist(mid + 0.04 * ax),
        "spoolB": _rlist(mid - 0.04 * ax),
        "cordTop": _rlist(mid),
        "cordBot": _rlist(cord_bot),
    }


def band_anchor_for_side(imp: ImplementSpec, side: str) -> np.ndarray:
    """Renderer-frame anchor point for one side ('l' | 'r') of a resistance band."""
    anc = imp.cable_anchor_r or (0.18, 0.008, 0.0)
    if imp.sides in ("left", "right", "two_hand"):
        return np.array(anc, dtype=np.float64)
    if imp.band_mode == "under_lead_foot":
        return np.array([float(anc[0]) + (0.055 if side == "l" else -0.055), float(anc[1]), float(anc[2])], dtype=np.float64)
    ax = abs(float(anc[0]))
    return np.array([ax if side == "l" else -ax, float(anc[1]), float(anc[2])], dtype=np.float64)


def _limb_verts(myo: MyoBody, data: mujoco.MjData, body_name: str, center_r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Limb bone axis and skin vertices (renderer frame) within a cross-section slice around center_r."""
    u = unit(mj_to_render_mat(data.xmat[myo.body_id(body_name)].reshape(3, 3))[:, 2])
    v = _body_verts_r(myo, data, body_name)
    near = v[np.abs((v - center_r) @ u) < 0.03]
    return center_r, u, near


def _support_pt(c: np.ndarray, near: np.ndarray, d_vec: np.ndarray, fallback: float = 0.055) -> np.ndarray:
    """Point on limb cross-section extreme along unit direction d_vec plus band clearance."""
    r = float(np.percentile((near - c) @ d_vec, 97)) if len(near) else fallback
    return c + (max(r, 0.024) + BAND_RADIUS + 0.003) * d_vec


def _limb_loop_strands(myo: MyoBody, data: mujoco.MjData, body_pair: tuple[str, str], centers: tuple[np.ndarray, np.ndarray]) -> list[list[float]]:
    """Closed stadium-shaped loop polyline wrapping tightly around both left and right limb skins."""
    c_l, u_l, v_l = _limb_verts(myo, data, body_pair[0], centers[0])
    c_r, u_r, v_r = _limb_verts(myo, data, body_pair[1], centers[1])
    sep = unit(c_r - c_l)
    out_l = unit(-sep - float(-sep @ u_l) * u_l)
    out_r = unit(sep - float(sep @ u_r) * u_r)
    side_l = unit(np.cross(u_l, out_l))
    side_r = unit(np.cross(u_r, out_r))
    if float(side_l @ side_r) < 0.0:
        side_r = -side_r
    arc_l = [_support_pt(c_l, v_l, unit(np.cos(a) * out_l + np.sin(a) * side_l)) for a in np.linspace(-0.5 * np.pi, 0.5 * np.pi, 7)]
    arc_r = [_support_pt(c_r, v_r, unit(np.cos(a) * out_r + np.sin(a) * side_r)) for a in np.linspace(0.5 * np.pi, -0.5 * np.pi, 7)]
    pts = [_rlist(p) for p in [*arc_l, *arc_r]]
    return [*pts, pts[0]]


def _limb_ring(myo: MyoBody, data: mujoco.MjData, body_name: str, center_r: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Limb bone axis (renderer frame) and skin radius around center_r."""
    c, u, near = _limb_verts(myo, data, body_name, center_r)
    if not len(near):
        return c, u, 0.055
    rel = near - c
    perp = rel - np.outer(rel @ u, u)
    rad = float(np.percentile(np.linalg.norm(perp, axis=1), 95)) + BAND_RADIUS + 0.004
    return c, u, rad


def compute_band_parts(
    imp: ImplementSpec,
    myo: MyoBody,
    data: mujoco.MjData,
    props_list: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute collision-free 3D band strand polylines and D-handles shared by audit & Three.js."""
    if imp.band_mode == "between_hands":
        g_l = mj_to_render_pos(myo.grip_world("l", data)[0])
        g_r = mj_to_render_pos(myo.grip_world("r", data)[0])
        ax = unit(g_l - g_r)
        return {"strands": [[_rlist(g_l + 0.04 * ax), _rlist(g_r - 0.04 * ax)]], "handles": []}

    if imp.band_mode == "thigh_loop":
        c_l = mj_to_render_pos(myo.landmark_world("thigh_dist_l", data))
        c_r = mj_to_render_pos(myo.landmark_world("thigh_dist_r", data))
        return {"strands": [_limb_loop_strands(myo, data, ("femur_l", "femur_r"), (c_l, c_r))], "handles": []}

    if imp.band_mode == "ankle_loop":
        c_l = 0.5 * (mj_to_render_pos(myo.landmark_world("shin_low_l", data)) + mj_to_render_pos(myo.landmark_world("ankle_back_l", data)))
        c_r = 0.5 * (mj_to_render_pos(myo.landmark_world("shin_low_r", data)) + mj_to_render_pos(myo.landmark_world("ankle_back_r", data)))
        return {"strands": [_limb_loop_strands(myo, data, ("tibia_l", "tibia_r"), (c_l, c_r))], "handles": []}

    if imp.band_mode == "hip_loop":
        al, ar = band_anchor_for_side(imp, "l"), band_anchor_for_side(imp, "r")
        hip_r = mj_to_render_pos(myo.landmark_world("pelvis_front", data))
        bed_v = _body_verts_r(myo, data, *HIP_DB_BED)
        lat = unit(al - ar)
        up = unit(np.array([0.0, 1.0, 0.0]) - float(lat[1]) * lat)
        fwd = unit(np.cross(lat, up))
        # Slice vertices along the hip crease and keep a smooth convex upper envelope over the lap
        rel = bed_v - hip_r
        slice_v = bed_v[np.abs(rel @ fwd) < 0.06]
        xs = np.linspace(0.17, -0.17, 9)
        heights = np.array([
            float(np.max((slice_v[np.abs((slice_v - hip_r) @ lat - x) < 0.035] - hip_r) @ up)) + BAND_RADIUS + 0.005
            if np.any(np.abs((slice_v - hip_r) @ lat - x) < 0.035) else 0.04
            for x in xs
        ])
        # Enforce a convex upper arch (no dip between thighs)
        for i in range(1, len(heights) - 1):
            heights[i] = max(heights[i], 0.5 * (heights[i - 1] + heights[i + 1]))
        pts = [_rlist(al), *(_rlist(hip_r + x * lat + h * up) for x, h in zip(xs, heights)), _rlist(ar)]
        return {"strands": [pts], "handles": []}

    if imp.band_mode == "upper_back":
        palm_l = mj_to_render_pos(myo.grip_world("l", data, myo.palm_point("l"))[0])
        palm_r = mj_to_render_pos(myo.grip_world("r", data, myo.palm_point("r"))[0])
        ub_z = float(mj_to_render_pos(myo.landmark_world("upper_back", data))[2])
        back_v = _body_verts_r(myo, data, "torso", "scapula_l", "scapula_r", "humerus_l", "humerus_r")
        sh_l = mj_to_render_pos(data.xpos[myo.body_id("humerus_l")])
        sh_r = mj_to_render_pos(data.xpos[myo.body_id("humerus_r")])
        xl, xr = float(sh_l[0]) + 0.012, float(sh_r[0]) - 0.012
        arc: list[list[float]] = []
        for x in np.linspace(xl, xr, 9):
            sel = (np.abs(back_v[:, 0] - x) < 0.04) & (np.abs(back_v[:, 2] - ub_z) < 0.07)
            y_top = float(back_v[sel, 1].max()) + 0.006 if np.any(sel) else float(max(sh_l[1], sh_r[1])) + 0.05
            arc.append(_rlist([x, y_top, ub_z]))
        pts = [
            _rlist([palm_l[0], max(float(palm_l[1]), 0.007), palm_l[2]]),
            _rlist([palm_l[0] + 0.025, max(float(palm_l[1]), 0.008), palm_l[2]]),
            *arc,
            _rlist([palm_r[0] - 0.025, max(float(palm_r[1]), 0.008), palm_r[2]]),
            _rlist([palm_r[0], max(float(palm_r[1]), 0.007), palm_r[2]]),
        ]
        return {"strands": [pts], "handles": []}

    if imp.band_mode == "bar_assist":
        al, ar = band_anchor_for_side(imp, "l"), band_anchor_for_side(imp, "r")
        kl = mj_to_render_pos(myo.landmark_world("knee_front_l", data))
        kr = mj_to_render_pos(myo.landmark_world("knee_front_r", data))
        pts = [
            _rlist(al),
            _rlist([max(float(kl[0]) + 0.055, float(al[0])), float(kl[1]) + 0.03, float(kl[2])]),
            _rlist([float(kl[0]) + 0.02, float(kl[1]) - 0.032, float(kl[2]) - 0.01]),
            _rlist([float(kr[0]) - 0.02, float(kr[1]) - 0.032, float(kr[2]) - 0.01]),
            _rlist([min(float(kr[0]) - 0.055, float(ar[0])), float(kr[1]) + 0.03, float(kr[2])]),
            _rlist(ar),
        ]
        return {"strands": [pts], "handles": []}

    if imp.attachment == "ankle_cuff":
        cuffs: list[dict[str, Any]] = []
        strands_c: list[list[list[float]]] = []
        for s in active_sides(imp.sides):
            c_s = 0.5 * (
                mj_to_render_pos(myo.landmark_world(f"shin_low_{s}", data))
                + mj_to_render_pos(myo.landmark_world(f"ankle_back_{s}", data))
            )
            _, u_s, r_s = _limb_ring(myo, data, f"tibia_{s}", c_s)
            anc_r = band_anchor_for_side(imp, s)
            d = anc_r - c_s
            cuff_r = r_s - BAND_RADIUS
            attach_pt = c_s + cuff_r * unit(d - float(d @ u_s) * u_s)
            cuffs.append({"center": _rlist(c_s), "axis": _rlist(u_s), "radius": round(cuff_r, 4)})
            strands_c.append([_rlist(anc_r), _rlist(attach_pt)])
        return {"strands": strands_c, "handles": [], "cuffs": cuffs}

    if imp.sides == "two_hand":
        g_l = mj_to_render_pos(myo.grip_world("l", data)[0])
        g_r = mj_to_render_pos(myo.grip_world("r", data)[0])
        g_mid = 0.5 * (g_l + g_r)
        sep = g_l - g_r
        gax_r = unit(sep) if float(np.linalg.norm(sep)) > 1e-3 else unit(mj_to_render_mat(myo.grip_world("l", data)[1])[:, 0])
        anc_r = band_anchor_for_side(imp, "l")
        ring_r = g_mid + BAND_STRAP_LEN * unit(anc_r - g_mid)
        return {"strands": [[_rlist(anc_r), _rlist(ring_r)]], "handles": [{"pos": _rlist(g_mid), "axis": _rlist(gax_r), "ring": _rlist(ring_r)}]}

    handles: list[dict[str, Any]] = []
    rings: dict[str, np.ndarray] = {}
    anchors: dict[str, np.ndarray] = {}
    for s in active_sides(imp.sides):
        gpos_mj, grot_mj = myo.grip_world(s, data)
        gpos_r = mj_to_render_pos(gpos_mj)
        gax_r = unit(mj_to_render_mat(grot_mj)[:, 0])
        anc_r = band_anchor_for_side(imp, s)
        ring_r = gpos_r + BAND_STRAP_LEN * unit(anc_r - gpos_r)
        anchors[s] = anc_r
        rings[s] = ring_r
        handles.append({"pos": _rlist(gpos_r), "axis": _rlist(gax_r), "ring": _rlist(ring_r)})

    strands: list[list[list[float]]] = []
    if imp.band_mode == "bench_wrap" and "l" in rings and "r" in rings:
        bench = next((p for p in props_list if p.get("type") == "bench"), {})
        bh = float(bench.get("height", 0.44))
        inc = float(bench.get("inclineDeg", 0.0))
        bl = float(bench.get("length", 1.24))
        pad_h = 0.06 * (bh / 0.44)
        dec_drop = float(np.sin(np.deg2rad(-inc)) * bl * 0.68) if inc < 0.0 else 0.0
        rail_y = max(0.16, bh - pad_h - 0.025 * (bh / 0.44) - dec_drop)
        by_bot = rail_y - 0.025 * (bh / 0.44) - BAND_RADIUS - 0.002
        al, ar = anchors["l"], anchors["r"]
        strands.append([
            _rlist(rings["l"]),
            _rlist(al),
            _rlist([al[0], by_bot, al[2]]),
            _rlist([ar[0], by_bot, ar[2]]),
            _rlist(ar),
            _rlist(rings["r"]),
        ])
    elif imp.band_mode in ("under_foot", "under_lead_foot") and "l" in rings and "r" in rings:
        al, ar = anchors["l"], anchors["r"]
        if imp.band_mode == "under_foot" and float(al[1]) < 0.04 and float(ar[1]) < 0.04:
            # Route standing under-foot bands beneath the midfoot arches and outside the lateral sole edges, clear of toes
            foot_pts: dict[str, np.ndarray] = {}
            for s, sgn in (("l", 1.0), ("r", -1.0)):
                fv = _body_verts_r(myo, data, f"calcn_{s}", f"toes_{s}")
                if len(fv):
                    z_arch = 0.55 * float(fv[:, 2].min()) + 0.45 * float(fv[:, 2].max())
                    x_edge = (float(fv[:, 0].max()) if sgn > 0 else float(fv[:, 0].min())) + sgn * (BAND_RADIUS + 0.006)
                    foot_pts[s] = np.array([x_edge, max(BAND_RADIUS, float(al[1])), z_arch], dtype=np.float64)
            if "l" in foot_pts and "r" in foot_pts:
                al, ar = foot_pts["l"], foot_pts["r"]
        strands.append([_rlist(rings["l"]), _rlist(al), _rlist(ar), _rlist(rings["r"])])
    else:
        for s in active_sides(imp.sides):
            strands.append([_rlist(anchors[s]), _rlist(rings[s])])

    return {"strands": strands, "handles": handles}
