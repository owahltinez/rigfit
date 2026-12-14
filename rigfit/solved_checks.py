"""Checks a solved exercise must pass to ship: physics, contact, form and reach on every frame."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from rigfit.biomechanics import frame_clips
from rigfit.body_shape import ROM_OVERRIDES_DEG
from rigfit.catalog import all_recipes
from rigfit.engine import CATCH_SWITCH_U, UNRACK_SWITCH_U, planted_slide_sites
from rigfit.equipment import (
    AB_WHEEL_HANDLE_HALF_LEN,
    AB_WHEEL_RADIUS,
    BAR_PLATE_RADIUS,
    BAR_SHAFT_RADIUS,
    EZ_BAR_GRIP_HALF_LEN,
    KB_BELL_RADIUS,
    KB_HANDLE_HALF_LEN,
    KB_HANDLE_Y,
    LEG_LEVER_GRIP_X,
    LEG_LEVER_PLATE_X,
    MED_BALL_RADIUS,
    ROLL_BAR_PLATE_RADIUS,
    ROLL_BAR_SHAFT_HALF_LEN,
    TRAP_BAR_HANDLE_HALF_LEN,
    TRAP_BAR_HANDLE_Y,
    ez_bar_grip_pose,
    lever_frame,
    press_handle_line,
    prop_obbs,
    prop_signed_distance,
    segment_point_dists,
    ssb_handle_segment,
)
from rigfit.recipes import JOINT_SHORTHAND, active_sides, expand_joint_ranges
from rigfit.solver import finger_styles
from rigfit.stances import STANCES

FORM_TOL_DEG = 2.0  # sim jitter allowed past a recipe's form range
ELV_PLANE_MIN_SHOULDER_DEG = 25.0  # below this the elevation plane is ill-defined (gimbal at the hanging arm)
MIN_FOOT_GAP_M = 0.10  # inner edges of the feet: at least hip-width tracks
MIN_KNEE_GAP_M = 0.05  # knees track over the feet, never into each other
MAX_LOCKOUT_HAND_LEAD_M = 0.04  # wrist ahead of or behind mid-upper-arm at a push-up lockout
MAX_ANCHOR_SHIFT_MM = 15.0  # world anchors pin the body where the start IK put it, not where the sim must drag it
MAX_SUPPORT_SLIDE_MM = 10.0  # a planted sole, palm or seat stays where it was set down, on every step from the start frame to the end
MAX_LEVER_RING_MM = 20.0  # a handle stays on one circle about its lever's axis through the whole rep
MAX_PLATE_LIFT_MM = 3.0  # a bar pulled from the floor rests on its plates until the pull, not hovering in the hands
MAX_GRIP_OFF_AXIS_MM = 5.0  # the fitted fist clears its bar by millimetres: further off its axis, the shaft presses into the fingers or palm
MAX_FINGER_GAP_MM = 5.0  # fingers resting a bar on their pads touch it: the solver seats them 3 mm off its shaft, plus sim jitter
MAX_PAD_REST_GAP_MM = 5.0  # a pad bearing on the shoulders rests on their skin: fitted 2 mm over it, plus sim jitter
MAX_HANDLE_OFF_LINE_DEG = 15.0  # a pressed dumbbell's handle off its line: further, it turns toward a hammer grip or past the arm
MAX_RIGID_GRIP_DRIFT_DEG = 15.0  # a hand's grip on a plate, goblet kettlebell, or single-hand dumbbell stays constant through the rep
ELBOW_MAX_DEG = ROM_OVERRIDES_DEG["elbow_flex"][1] + 5.0  # the elbow's flexion range plus sim jitter
RECIPES = {r.id: r for r in all_recipes()}


class CheckFailed(Exception):
    """A solved exercise broke one of its checks."""


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise CheckFailed(msg)


def check_solved(res: dict) -> str | None:
    """The first check a solved exercise fails, or None if it passes them all."""
    try:
        _check(res)
    except CheckFailed as e:
        return str(e)
    return None


def _stands_on_both_feet(stance: str) -> bool:
    feet = {s.site[-1] for s in STANCES[stance].support_sites if s.site.startswith(("heel_sole", "ball_sole", "toe_tip", "instep"))}
    return stance.startswith(("standing", "split", "step")) and feet == {"l", "r"}


def _check(res: dict) -> None:
    ex_id = res["id"]
    recipe = RECIPES[ex_id]
    symmetric = recipe.motion.symmetric
    _require(res["version"] == 9, f"{ex_id} stale schema version={res.get('version')}")
    _require(res["simulationMode"] == "mujoco_forward_dynamics_wbc", f"{ex_id} not a forward-dynamics solve: {res['simulationMode']}")
    traj = res["trajectory"]
    _require(len(traj) == 5, f"{ex_id} has {len(traj)} frames, not 5")

    sm = res["simulationMetrics"]
    _require(sm["startHoldVelMs"] < 0.22, f"{ex_id} unstable start vel={sm['startHoldVelMs']}")
    _require(sm["endHoldVelMs"] < 0.20, f"{ex_id} unstable end vel={sm['endHoldVelMs']}")
    _require(sm["maxFormExcessDeg"] <= FORM_TOL_DEG, f"{ex_id} form: {sm['maxFormExcessJoint']} {sm['maxFormExcessDeg']:.1f} deg outside its range mid-sim")
    _require(set(sm["anchorShiftMm"]) == set(STANCES[res["stance"]].world_anchors), f"{ex_id} stale anchor shifts {sm['anchorShiftMm']}")
    for lname, mm in sm["anchorShiftMm"].items():
        _require(mm <= MAX_ANCHOR_SHIFT_MM, f"{ex_id} world anchor {lname} moved {mm:.0f}mm off the solved start pose")
    _require(set(sm["supportSlideMm"]) == set(planted_slide_sites(STANCES[res["stance"]])), f"{ex_id} stale support slides {sm['supportSlideMm']}")
    for site, mm in sm["supportSlideMm"].items():
        _require(mm <= MAX_SUPPORT_SLIDE_MM, f"{ex_id} planted {site} slid {mm:.0f}mm during the rep")

    # The rep reaches its end positions: presses lock out; a one-arm lift's free arm is braced, so only the loaded arm reaches
    for fname, ranges in recipe.reach.items():
        fr = traj[0 if fname == "start" else -1]
        ang = {a["joint"]: a["deg"] for a in fr["biomechanics"]["formAudit"]} | fr["jointAnglesDeg"]
        for jn, (lo, hi) in ranges.items():
            # A key already suffixed _l/_r or a single central joint names one joint directly
            sh = JOINT_SHORTHAND.get(jn, ())
            if jn in ang or jn.endswith(("_l", "_r")):
                keys: tuple[str, ...] = (jn,)
            elif len(sh) == 1:
                keys = ("lumbar_flex_ext",) if jn == "lumbar" and sh[0] not in ang else sh
            else:
                keys = tuple(f"{jn}_{s}" for s in active_sides(recipe.implement.sides))
            for key in keys:
                _require(lo <= ang[key] <= hi, f"{ex_id}/{fname} reach: {key}={ang[key]:.1f} outside [{lo:g}, {hi:g}]")

    # Enforce equilibrium, velocity, anatomical ROM, and skin clearance on ALL 5 trajectory frames
    for ti, fr in enumerate(traj):
        ca = fr["biomechanics"]["collisionAudit"]
        _require(ca["minFloorYMm"] >= -15.0, f"{ex_id}/traj[{ti}] skin sinks {ca['minFloorYMm']}mm into the floor")
        _require(not frame_clips(ca), f"{ex_id}/traj[{ti}] penetrations: {frame_clips(ca)}")
        ang = fr["jointAnglesDeg"]
        bio = fr["biomechanics"]
        _require(len(fr["bones"]) == 102, f"{ex_id}/traj[{ti}] has {len(fr['bones'])} bones, not 102")
        _require(fr["skin"], f"{ex_id}/traj[{ti}] missing skin transforms")
        _require(len(fr["muscles"]) == 416, f"{ex_id}/traj[{ti}] has {len(fr['muscles'])} muscles, not 416")
        _require(bio["staticEquilibriumFeasible"], f"{ex_id}/traj[{ti}] equilibrium failed")
        _require(bio["equilibriumResidualN"] < 1e-2, f"{ex_id}/traj[{ti}] residual={bio['equilibriumResidualN']}")
        _require(abs(bio["totalSupportForceYN"] - bio["expectedWeightN"]) < 1.0, f"{ex_id}/traj[{ti}] supports carry {bio['totalSupportForceYN']:.1f}N of {bio['expectedWeightN']:.1f}N")
        _require(fr["simState"]["comVelNormMs"] < 1.0, f"{ex_id}/traj[{ti}] velocity spike={fr['simState']['comVelNormMs']}")

        _require(1.0 <= ang["elbow_l"] <= ELBOW_MAX_DEG, f"{ex_id}/traj[{ti}] elbow_l={ang['elbow_l']}")
        _require(1.0 <= ang["elbow_r"] <= ELBOW_MAX_DEG, f"{ex_id}/traj[{ti}] elbow_r={ang['elbow_r']}")
        _require(-2.0 <= ang["knee_l"] <= 125.0, f"{ex_id}/traj[{ti}] knee_l={ang['knee_l']}")
        _require(-2.0 <= ang["knee_r"] <= 125.0, f"{ex_id}/traj[{ti}] knee_r={ang['knee_r']}")
        _require(-29.0 <= ang["lumbar_flex_ext"] <= 16.0, f"{ex_id}/traj[{ti}] lumbar={ang['lumbar_flex_ext']}")

        if _stands_on_both_feet(res["stance"]):
            # Each foot and knee stays on its own side (+x is the lifter's left): legs never cross like an X
            lm = fr["landmarks"]
            gap = min(lm["heel_sole_l"][0], lm["ball_sole_l"][0]) - max(lm["heel_sole_r"][0], lm["ball_sole_r"][0])
            _require(gap >= MIN_FOOT_GAP_M, f"{ex_id}/traj[{ti}] feet cross: gap {gap * 1000:.0f}mm")
            gap = lm["knee_front_l"][0] - lm["knee_front_r"][0]
            _require(gap >= MIN_KNEE_GAP_M, f"{ex_id}/traj[{ti}] knees cross: gap {gap * 1000:.0f}mm")

        # Every form rule of the recipe holds on every frame, read from the full pose
        form = expand_joint_ranges(recipe.form)
        audit = {a["joint"]: a for a in bio["formAudit"]}
        _require(audit.keys() == form.keys(), f"{ex_id}/traj[{ti}] stale form audit {sorted(audit)} vs {sorted(form)}")
        for jn, (lo, hi) in form.items():
            deg = audit[jn]["deg"]
            _require(lo - FORM_TOL_DEG <= deg <= hi + FORM_TOL_DEG, f"{ex_id}/traj[{ti}] form: {jn}={deg:.1f} outside [{lo:g}, {hi:g}]")

    imp = recipe.implement
    if imp.lever_pivot_r is not None:
        # A rigid lever carries each handle around one circle about its pivot axis, mid-rep as at either end
        for side in ("left", "right"):
            u = lever_frame(imp.lever_pivot_r, imp.lever_axis_r, side[0])[1]
            rings = []
            for fr in traj:
                piv = next(s["a"] for s in fr["solvedProps"]["machine"]["parts"]["segments"] if s["id"] == f"lever_{side[0]}")
                d = np.subtract(fr["grips"][side], piv)
                rings.append((float(np.linalg.norm(d - (d @ u) * u)), float(d @ u)))
            (r0, a0) = rings[0]
            for ti, (r1, a1) in enumerate(rings[1:], 1):
                _require(abs(r1 - r0) <= MAX_LEVER_RING_MM / 1000.0 and abs(a1 - a0) <= MAX_LEVER_RING_MM / 1000.0, (
                    f"{ex_id}/traj[{ti}] {side} handle leaves its lever's circle: radius {r0:.3f}->{r1:.3f} m, axial {a0:.3f}->{a1:.3f} m"
                ))

    start_bar = recipe.start_pose.bar_pos_r
    if imp.kind in ("barbell", "trap_bar") and imp.bar_mount != "leg_lever" and start_bar is not None and start_bar[1] <= BAR_PLATE_RADIUS:
        # A pull from the floor starts with the plates resting on it
        lift_mm = (traj[0]["solvedProps"]["bar"]["position"][1] - BAR_PLATE_RADIUS) * 1000.0
        _require(abs(lift_mm) <= MAX_PLATE_LIFT_MM, f"{ex_id}/start plates {lift_mm:+.1f}mm off the floor")
    if imp.kind == "kettlebell" and imp.sides == "two_hand" and start_bar is not None and start_bar[1] <= KB_BELL_RADIUS + 0.005:
        lift_mm = (traj[0]["solvedProps"]["bar"]["position"][1] - KB_BELL_RADIUS) * 1000.0
        _require(abs(lift_mm) <= MAX_PLATE_LIFT_MM, f"{ex_id}/start kettlebell {lift_mm:+.1f}mm off the floor")

    if imp.kind != "kettlebell" and "front_shelf" in (imp.bar_mount, imp.end_bar_mount):
        # Front rack: the bar sits under the chin against the throat, the index and middle fingertips reaching under it from in front
        for ti, fr in enumerate(traj):
            if imp.mount_at(fr["progress"] >= CATCH_SWITCH_U) != "front_shelf":
                continue
            bar, lm, bones = fr["solvedProps"]["bar"]["position"], fr["landmarks"], fr["bones"]
            _require(lm["chin"][1] > bar[1] + BAR_SHAFT_RADIUS, f"{ex_id}/traj[{ti}] bar up against the chin, not under it")
            for dip in (f"{f}distph_{s}" for f in "23" for s in "lr"):
                p = bones[dip]["pos"]
                _require(p[1] < bar[1] and p[2] > bar[2], f"{ex_id}/traj[{ti}] {dip} not under the front of the bar")

    if (imp.kind in ("barbell", "smith", "trap_bar", "ez_bar") and imp.bar_mount != "floor_roll") or (imp.kind == "kettlebell" and imp.sides == "two_hand") or imp.ab_wheel:
        # Both hands hold the bar, racked or not: a fist closes round its axis, a front rack's fingers (under its front, above) rest on it
        for ti, fr in enumerate(traj):
            sw_u = UNRACK_SWITCH_U if imp.end_bar_mount == "hands" else CATCH_SWITCH_U
            is_catch = imp.end_bar_mount is not None and fr["progress"] >= sw_u
            mount = imp.mount_at(is_catch)
            styles = finger_styles(recipe, STANCES[res["stance"]], is_end=is_catch)
            bar = fr["solvedProps"]["bar"]
            rot_bar = Rotation.from_quat(bar["quaternion"])
            bar_rot = rot_bar.as_matrix()
            hand_mm = next(a for a in fr["biomechanics"]["collisionAudit"]["barAudits"] if a["propId"] == "bar")["handClearanceMm"]
            grip_sides = active_sides(imp.sides) if mount == "leg_lever" else ("l", "r")
            for sgn, side, style in zip((1.0, -1.0), ("left", "right"), styles):
                if side[0] not in grip_sides:
                    continue
                if mount == "zercher":
                    axis = rot_bar.apply([1.0, 0.0, 0.0])
                    d = np.subtract(fr["landmarks"][f"elbow_crook_{side[0]}"], bar["position"])
                    off_mm = float(np.linalg.norm(d - (d @ axis) * axis)) * 1000.0
                    _require(off_mm <= 58.0, f"{ex_id}/traj[{ti}] {side} elbow crook {off_mm:.0f}mm off the bar's axis")
                    continue
                if mount == "feet":
                    ba = next(a for a in fr["biomechanics"]["collisionAudit"]["barAudits"] if a["propId"] == "bar")
                    _require(ba["closestBody"] in ("calcn_l", "calcn_r", "toes_l", "toes_r", "tibia_l", "tibia_r") and ba["clearanceMm"] <= 20.0, (
                        f"{ex_id}/traj[{ti}] bar {ba['clearanceMm']:.1f}mm off {ba['closestBody']}, not resting on feet"
                    ))
                    continue
                if mount == "ssb_yoke":
                    ha, hb = ssb_handle_segment(np.asarray(bar["position"]), bar_rot, sgn)
                    off_mm = float(segment_point_dists(np.array([fr["grips"][side]]), ha, hb)[0]) * 1000.0
                else:
                    if imp.kind == "ez_bar":
                        local_pt, local_ax = ez_bar_grip_pose(imp.grip_offset, side[0])
                        handle_c = np.asarray(bar["position"]) + rot_bar.apply(local_pt)
                        axis = rot_bar.apply(local_ax)
                    elif imp.kind == "trap_bar":
                        handle_c = np.asarray(bar["position"]) + rot_bar.apply([sgn * imp.grip_offset, TRAP_BAR_HANDLE_Y, 0.0])
                        axis = rot_bar.apply([0.0, 0.0, 1.0])
                    elif imp.kind == "kettlebell":
                        handle_c = np.asarray(bar["position"]) + rot_bar.apply([sgn * imp.grip_offset, KB_HANDLE_Y, 0.0])
                        axis = rot_bar.apply([1.0, 0.0, 0.0])
                    elif mount == "leg_lever":
                        handle_c = np.asarray(bar["position"]) + rot_bar.apply([LEG_LEVER_GRIP_X, 0.0, 0.0])
                        axis = rot_bar.apply([1.0, 0.0, 0.0])
                    else:
                        handle_c = bar["position"]
                        axis = rot_bar.apply([1.0, 0.0, 0.0])
                    d = np.subtract(fr["grips"][side], handle_c)
                    off_mm = float(np.linalg.norm(d - (d @ axis) * axis)) * 1000.0
                if style == "rack":
                    _require(hand_mm[side] <= MAX_FINGER_GAP_MM, f"{ex_id}/traj[{ti}] {side} fingers {hand_mm[side]:.0f}mm off the bar")
                else:
                    _require(off_mm <= MAX_GRIP_OFF_AXIS_MM, f"{ex_id}/traj[{ti}] {side} fist {off_mm:.0f}mm off the bar's axis")
                    if imp.kind == "trap_bar":
                        _require(abs(float(d @ axis)) <= TRAP_BAR_HANDLE_HALF_LEN, f"{ex_id}/traj[{ti}] {side} fist off the handle length")
                    elif imp.kind == "ez_bar":
                        _require(abs(float(d @ axis)) <= EZ_BAR_GRIP_HALF_LEN, f"{ex_id}/traj[{ti}] {side} fist off the EZ grip")
                    elif imp.kind == "kettlebell":
                        _require(abs(float(d @ axis)) <= KB_HANDLE_HALF_LEN, f"{ex_id}/traj[{ti}] {side} fist off the kettlebell handle")
                    elif imp.ab_wheel:
                        _require(abs(float(d @ axis)) <= AB_WHEEL_HANDLE_HALF_LEN, f"{ex_id}/traj[{ti}] {side} fist off the ab wheel handle")
            if mount == "leg_lever":
                # Side-lying barbell rests directly on the outer foot right before the distal plate across every frame
                axis = rot_bar.apply([1.0, 0.0, 0.0])
                bp = np.asarray(bar["position"], dtype=np.float64)
                foot_c = np.asarray(fr["landmarks"]["instep_r"], dtype=np.float64)
                d_foot = foot_c - bp
                foot_x = float(d_foot @ axis)
                foot_off_mm = float(np.linalg.norm(d_foot - foot_x * axis)) * 1000.0
                _require(0.38 <= foot_x <= LEG_LEVER_PLATE_X - 0.02, f"{ex_id}/traj[{ti}] foot at bar x={foot_x:.2f}m, not before plate")
                _require(foot_off_mm <= 65.0, f"{ex_id}/traj[{ti}] barbell floats {foot_off_mm:.0f}mm off right foot")
            if imp.ab_wheel:
                wheel_gap_mm = (bar["position"][1] - AB_WHEEL_RADIUS) * 1000.0
                _require(-3.0 <= wheel_gap_mm <= 6.0, f"{ex_id}/traj[{ti}] ab wheel {wheel_gap_mm:+.1f}mm off floor")

    if imp.kind == "barbell" and imp.bar_mount == "floor_roll":
        # Dual Z-aligned rolling barbells stay on the floor on their plates and in each fist
        for ti, fr in enumerate(traj):
            for s, side in (("l", "left"), ("r", "right")):
                bar = fr["solvedProps"][f"bar_{s}"]
                plate_mm = (bar["position"][1] - ROLL_BAR_PLATE_RADIUS) * 1000.0
                _require(abs(plate_mm) <= MAX_PLATE_LIFT_MM, f"{ex_id}/traj[{ti}] bar_{s} plates {plate_mm:+.1f}mm off the floor")
                axis = Rotation.from_quat(bar["quaternion"]).apply([0.0, 0.0, 1.0])
                d = np.subtract(fr["grips"][side], bar["position"])
                off_mm = float(np.linalg.norm(d - (d @ axis) * axis)) * 1000.0
                _require(off_mm <= MAX_GRIP_OFF_AXIS_MM, f"{ex_id}/traj[{ti}] {side} fist {off_mm:.0f}mm off bar_{s} axis")
                _require(abs(float(d @ axis)) <= ROLL_BAR_SHAFT_HALF_LEN, f"{ex_id}/traj[{ti}] {side} fist off bar_{s} shaft")

    if imp.kind == "kettlebell" and imp.sides == "goblet":
        # Both palms press the kettlebell's horns upright and the bell clears the floor on every frame
        for ti, fr in enumerate(traj):
            kb = fr["solvedProps"]["kb_goblet"]
            floor_mm = (kb["position"][1] - KB_BELL_RADIUS) * 1000.0
            _require(floor_mm >= -3.0, f"{ex_id}/traj[{ti}] kettlebell sinks {-floor_mm:.1f}mm into the floor")
            hand_mm = next(a for a in fr["biomechanics"]["collisionAudit"]["dumbbellAudits"] if a["propId"] == "kb_goblet")["handClearanceMm"]
            for side in ("left", "right"):
                _require(hand_mm[side] <= MAX_FINGER_GAP_MM, f"{ex_id}/traj[{ti}] {side} palm {hand_mm[side]:.1f}mm off kettlebell horn")

    if imp.kind == "machine":
        # Shoulder pads rest on the shoulders, and fists close round the handles the machine gives them, mid-rep as at either end
        for ti, fr in enumerate(traj):
            for ga in fr["biomechanics"]["collisionAudit"]["supportGapAudits"]:
                if ga["region"] == "shoulders":
                    _require(ga["gapMm"] <= MAX_PAD_REST_GAP_MM, f"{ex_id}/traj[{ti}] {ga['padId']} floats {ga['gapMm']:.0f}mm over the shoulders")
            parts = fr["solvedProps"]["machine"].get("parts", {})
            for side in ("left", "right"):
                if (h := parts.get(f"handle{side[0].upper()}")) is not None:
                    off_mm = float(segment_point_dists(np.array([fr["grips"][side]]), np.asarray(h["a"]), np.asarray(h["b"]))[0]) * 1000.0
                    _require(off_mm <= MAX_GRIP_OFF_AXIS_MM, f"{ex_id}/traj[{ti}] {side} fist {off_mm:.0f}mm off its handle")

    if imp.kind == "dumbbell" and imp.handle_line in ("across", "upper_arm", "sagittal"):
        # Seen square to the chest, pressed dumbbells lie along their line, across the shoulders or along the upper arms, mid-rep as at either end
        for ti, fr in enumerate(traj):
            joints = {b: t["pos"] for b, t in fr["skin"].items()}
            for s in active_sides(imp.sides):
                line, normal = press_handle_line(imp.handle_line, joints.__getitem__, s)
                handle = Rotation.from_quat(fr["solvedProps"][f"db_{s}"]["quaternion"]).apply([0.0, 0.0, 1.0])
                flat = handle - (handle @ normal) * normal
                # A handle standing up off the chest lies along no line in it
                off = float(np.degrees(np.arccos(min(1.0, abs(flat @ line) / np.linalg.norm(flat))))) if np.linalg.norm(flat) >= 0.5 else 90.0
                _require(off <= MAX_HANDLE_OFF_LINE_DEG, f"{ex_id}/traj[{ti}] db_{s} handle {off:.0f} deg off its {imp.handle_line} line")

    if imp.kind == "medicine_ball":
        # Both palms stay on the sides of the ball and the ball clears the floor on every frame
        for ti, fr in enumerate(traj):
            ball = fr["solvedProps"]["med_ball"]
            rad = float(ball["spec"].get("radius", MED_BALL_RADIUS))
            floor_mm = (ball["position"][1] - rad) * 1000.0
            _require(floor_mm >= -3.0, f"{ex_id}/traj[{ti}] medicine ball sinks {-floor_mm:.1f}mm into the floor")
            hand_mm = next(a for a in fr["biomechanics"]["collisionAudit"]["dumbbellAudits"] if a["propId"] == "med_ball")["handClearanceMm"]
            for side in ("left", "right"):
                _require(hand_mm[side] <= MAX_FINGER_GAP_MM, f"{ex_id}/traj[{ti}] {side} palm {hand_mm[side]:.1f}mm off the ball")

    # Rigid hand-held props (plates, goblet kettlebells, single-hand dumbbells) keep a constant orientation in the hands through the rep
    rigid_pairs: list[tuple[str, tuple[str, ...]]] = []
    if imp.kind == "plate":
        rigid_pairs.append(("plate", ("l", "r")))
    elif imp.kind == "kettlebell" and imp.sides == "goblet":
        rigid_pairs.append(("kb_goblet", ("l", "r")))
    elif imp.kind == "dumbbell" and imp.sides in ("both", "left", "right"):
        rigid_pairs.extend((f"db_{s}", (s,)) for s in active_sides(imp.sides))
    for pid, sides in rigid_pairs:
        if pid not in traj[0]["solvedProps"]:
            continue
        rp0 = Rotation.from_quat(traj[0]["solvedProps"][pid]["quaternion"]).as_matrix()
        rel0 = {s: Rotation.from_quat(traj[0]["skin"][f"capitate_{s}"]["quat"]).as_matrix().T @ rp0 for s in sides}
        for ti, fr in enumerate(traj[1:], 1):
            rp = Rotation.from_quat(fr["solvedProps"][pid]["quaternion"]).as_matrix()
            for s in sides:
                rel = Rotation.from_quat(fr["skin"][f"capitate_{s}"]["quat"]).as_matrix().T @ rp
                drift = float(np.degrees(Rotation.from_matrix(rel0[s].T @ rel).magnitude()))
                _require(drift <= MAX_RIGID_GRIP_DRIFT_DEG, f"{ex_id}/traj[{ti}] {pid} rotated {drift:.1f} deg in {s} hand")

    if res["stance"] == "seated_preacher":
        # Preacher curls: distal humerus (elbow joint) and lower triceps stay resting on the angled preacher pad through every frame
        pad_obbs = [o for o in prop_obbs(res.get("props") or []) if o.name == "preacher_pad"]
        _require(bool(pad_obbs), f"{ex_id} missing preacher_pad")
        for ti, fr in enumerate(traj):
            for s in ("l", "r"):
                uln = np.asarray(fr["skin"][f"ulna_{s}"]["pos"], dtype=np.float64)
                hum = np.asarray(fr["skin"][f"humerus_{s}"]["pos"], dtype=np.float64)
                low_triceps = 0.30 * hum + 0.70 * uln
                uln_gap_mm = float(prop_signed_distance(uln[None, :], pad_obbs[0])[0]) * 1000.0
                tri_gap_mm = float(prop_signed_distance(low_triceps[None, :], pad_obbs[0])[0]) * 1000.0
                _require(uln_gap_mm <= 75.0, f"{ex_id}/traj[{ti}] elbow_{s} floats {uln_gap_mm:.0f}mm off preacher_pad")
                _require(tri_gap_mm <= 85.0, f"{ex_id}/traj[{ti}] low_triceps_{s} floats {tri_gap_mm:.0f}mm off preacher_pad")

    if imp.kind == "machine" and imp.machine_kind in ("hip_abductor", "hip_adductor"):
        # Seated hip abductor/adductor: shins stay vertical under the knees with no valgus knee cave-in
        for ti, fr in enumerate(traj):
            lm = fr["landmarks"]
            for s in ("l", "r"):
                dx_mm = abs(float(lm[f"knee_front_{s}"][0]) - float(lm[f"heel_sole_{s}"][0])) * 1000.0
                _require(dx_mm <= 80.0, f"{ex_id}/traj[{ti}] knee_{s} caves {dx_mm:.0f}mm off heel_{s}")

    if ex_id == "shrimpsquat_bodyweight":
        # Shrimp squat: trailing hand holds the trailing ankle/foot through the entire descent
        for ti, fr in enumerate(traj):
            grip_r = np.asarray(fr["grips"]["right"], dtype=np.float64)
            foot_pts = [np.asarray(fr["landmarks"][k], dtype=np.float64) for k in ("ankle_back_r", "heel_sole_r", "instep_r") if k in fr["landmarks"]]
            dist_mm = min(float(np.linalg.norm(grip_r - p)) for p in foot_pts) * 1000.0
            _require(dist_mm <= 50.0, f"{ex_id}/traj[{ti}] right hand {dist_mm:.0f}mm off trailing ankle/foot")

    if res["stance"] == "floor_prone_hands" and recipe.lockout_hands_under != "free":
        # Push-up lockout: hands stacked under the shoulders, arms vertical, or as the recipe stacks them
        b = traj[0]["bones"]
        under = recipe.lockout_hands_under
        for s in ("l", "r"):
            ref_z = traj[0]["landmarks"]["chest_sternum"][2] if under == "sternum" else b[f"humerus_{s}"]["pos"][2]
            lead = b[f"lunate_{s}"]["pos"][2] - ref_z
            _require(abs(lead) <= MAX_LOCKOUT_HAND_LEAD_M, f"{ex_id}/start hand {s} {lead * 1000:.0f}mm off the {under} line")

    # Audit completeness, symmetry, and support-surface checks on start & end frames
    for fname, fr in (("start", traj[0]), ("end", traj[-1])):
        ang = fr["jointAnglesDeg"]
        bio = fr["biomechanics"]
        ca = bio["collisionAudit"]

        # Unconditionally require every audit section (no silent skipping on stale JSONs)
        for req_key in ("barAudits", "dumbbellAudits", "machineAudits", "padAudits", "equipmentAudits", "supportGapAudits"):
            _require(req_key in ca, f"{ex_id}/{fname} missing {req_key}")

        if symmetric:
            for pair, tol in (
                (("elbow_l", "elbow_r"), 12.0),
                (("knee_l", "knee_r"), 12.0),
                (("hip_l", "hip_r"), 12.0),
                (("ankle_l", "ankle_r"), 14.0),
                (("pro_sup_l", "pro_sup_r"), 15.0),
                (("shoulder_elv_l", "shoulder_elv_r"), 12.0),
            ):
                diff = abs(ang[pair[0]] - ang[pair[1]])
                _require(diff <= tol, f"{ex_id}/{fname} symmetric {pair} diverged by {diff:.1f} deg")
            if min(ang["shoulder_elv_l"], ang["shoulder_elv_r"]) >= ELV_PLANE_MIN_SHOULDER_DEG:
                diff = abs(ang["elv_angle_l"] - ang["elv_angle_r"])
                _require(diff <= 15.0, f"{ex_id}/{fname} symmetric elevation planes diverged by {diff:.1f} deg")
        elif recipe.bilateral_hold:
            # Both hands share the load: the arms mirror even when the legs don't
            for pair in (("elbow_l", "elbow_r"), ("shoulder_elv_l", "shoulder_elv_r"), ("elv_angle_l", "elv_angle_r"), ("pro_sup_l", "pro_sup_r")):
                if pair[0] == "elv_angle_l" and min(ang["shoulder_elv_l"], ang["shoulder_elv_r"]) < ELV_PLANE_MIN_SHOULDER_DEG:
                    continue
                diff = abs(ang[pair[0]] - ang[pair[1]])
                _require(diff <= 12.0, f"{ex_id}/{fname} bilateral hold {pair} diverged by {diff:.1f} deg")

        # No phantom air support forces on active unilateral or seated pelvis contacts
        for sca in bio["supportContactAudits"]:
            if sca["active"] and (not sca["bilateral"] or sca["name"] == "pelvis_bottom"):
                _require(sca["surfaceGapMm"] <= 35.0, (
                    f"{ex_id}/{fname} active contact {sca['name']} floats {sca['surfaceGapMm']}mm off surface"
                ))

        for ga in ca["supportGapAudits"]:
            _require(ga["gapMm"] <= 45.0, f"{ex_id}/{fname} ({ga['region']}) floats {ga['gapMm']}mm off {ga['padId']}")


