"""Scalable derivation of unilateral MovementTemplates from bilateral catalog recipes."""

from __future__ import annotations

from dataclasses import replace

from rigfit.catalog.form_rules import SQUARE_UNILATERAL
from rigfit.recipes import (
    ExerciseRecipe,
    ImplementSpec,
    MotionPlan,
    MovementTemplate,
    PoseIntent,
    VariantSpec,
)

# Bilateral shorthand keys and full coordinate stems belonging to each limb
_LEG_KEYS = ("hip", "hip_add", "hip_rot", "knee", "ankle")
_ARM_KEYS = ("elv", "shoulder", "shoulder_rot", "elbow", "pro_sup", "wrist_flex", "wrist_dev")
_LEG_STEMS = ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle")
_ARM_STEMS = ("elv_angle", "shoulder_elv", "shoulder_rot", "elbow_flex", "pro_sup", "flexion", "deviation")

# Clean resting poses for the non-working arm on single-arm cable lifts
_STAND_REST_ARM = {"elv": 22, "shoulder": 14, "shoulder_rot": 8, "elbow": 18, "pro_sup": 0}
_SEAT_REST_ARM = {"elv": 20, "shoulder": 14, "shoulder_rot": 6, "elbow": 34, "pro_sup": 0}
_SUPINE_REST_ARM = {"elv": 0, "shoulder": 26, "shoulder_rot": 0, "elbow": 15, "pro_sup": 0}


def _split_pose(
    pose: PoseIntent,
    limb: str,
    rest_joints: dict[str, float],
    work_joints: dict[str, float] | None = None,
    clear_bar_pos: bool = False,
    clear_hand_work: bool = False,
) -> PoseIntent:
    """Derive a right-side unilateral PoseIntent by scoping working-limb joints and parking the left limb."""
    work, rest = "r", "l"
    keys = _LEG_KEYS if limb == "leg" else _ARM_KEYS
    joints: dict[str, float] = {}
    for k, v in pose.joints.items():
        if k in keys:
            joints[f"{k}_{work}"] = v
        else:
            joints[k] = v
    for k, v in rest_joints.items():
        joints[f"{k}_{rest}"] = v
    if work_joints:
        for k, v in work_joints.items():
            joints[f"{k}_{work}" if k in keys else k] = v
    hl, hr = pose.hand_pos_l_r, pose.hand_pos_r_r
    if limb == "arm":
        hl = None
        if clear_hand_work:
            hr = None
    return replace(
        pose,
        joints=joints,
        bar_pos_r=None if clear_bar_pos else pose.bar_pos_r,
        hand_pos_l_r=hl,
        hand_pos_r_r=hr,
    )


def _scope_rules(rules: dict[str, tuple[float, float]], limb: str, work: str) -> dict[str, tuple[float, float]]:
    """Narrow bilateral limb form/reach rules to the working side and allow unilateral trunk bracing."""
    keys = set(_LEG_KEYS if limb == "leg" else _ARM_KEYS) | set(_LEG_STEMS if limb == "leg" else _ARM_STEMS)
    out: dict[str, tuple[float, float]] = {}
    for k, rng in rules.items():
        if k in ("lumbar_lat", "lumbar_rot"):
            lo, hi = SQUARE_UNILATERAL[k]
            out[k] = (min(rng[0], lo), max(rng[1], hi))
        elif k in keys:
            out[f"{k}_{work}"] = rng
        else:
            out[k] = rng
    return out


def _scope_stiff(stiff: tuple[str, ...], limb: str, work: str, rest: str) -> tuple[str, ...]:
    """Keep bilateral stiff joints on the working limb and add resting-limb posture stabilization."""
    keys = _LEG_KEYS if limb == "leg" else _ARM_KEYS
    out: list[str] = []
    for k in stiff:
        if k in keys:
            out.append(f"{k}_{work}")
        else:
            out.append(k)
    rest_lock = ("hip", "hip_add", "knee", "ankle") if limb == "leg" else ("elv", "shoulder", "shoulder_rot", "elbow")
    for k in rest_lock:
        tok = f"{k}_{rest}"
        if tok not in out:
            out.append(tok)
    for k in ("lumbar_lat", "lumbar_rot"):
        if k not in out:
            out.append(k)
    return tuple(out)


def unilateral_template(
    base: ExerciseRecipe,
    *,
    limb: str,
    rest_joints: dict[str, float],
    stance: str | None = None,
    mass_kg: float | None = None,
    cable_anchor_r: tuple[float, float, float] | None = None,
    start_work_joints: dict[str, float] | None = None,
    end_work_joints: dict[str, float] | None = None,
    extra_reach: dict[str, dict[str, tuple[float, float]]] | None = None,
    pelvis_rot_w: float | None = None,
    hand_track_w: float | None = None,
    soft_joints: tuple[str, ...] | None = None,
) -> MovementTemplate:
    """Derive a canonical `_unilateral` MovementTemplate from an existing bilateral ExerciseRecipe."""
    work, rest = "r", "l"
    imp: ImplementSpec = base.implement
    new_mass = mass_kg if mass_kg is not None else round(0.5 * imp.mass_kg, 1)
    if imp.kind == "cable":
        anc = cable_anchor_r
        if anc is None and imp.cable_anchor_r is not None:
            ax, ay, az = imp.cable_anchor_r
            anc = (-abs(ax) if imp.dual_pulley else (-0.20 if abs(ax) < 1e-4 else ax), ay, az)
        imp = replace(imp, sides="right", mass_kg=new_mass, dual_pulley=False, attachment="handle", cable_anchor_r=anc)
    else:
        imp = replace(imp, sides="right", mass_kg=new_mass)

    clear_bar = imp.kind == "cable"
    clear_hw = limb == "arm" and hand_track_w == 0.0
    start_pose = _split_pose(base.start_pose, limb, rest_joints, start_work_joints, clear_bar, clear_hw)
    end_pose = _split_pose(base.end_pose, limb, rest_joints, end_work_joints, clear_bar, clear_hw)

    form = _scope_rules(base.form, limb, work)
    reach = extra_reach if extra_reach else {k: _scope_rules(v, limb, work) for k, v in base.reach.items()}

    mot: MotionPlan = replace(
        base.motion,
        symmetric=False,
        pelvis_rot_w=pelvis_rot_w if pelvis_rot_w is not None else max(base.motion.pelvis_rot_w, 32.0),
        hand_track_w=hand_track_w if hand_track_w is not None else base.motion.hand_track_w,
        stiff_joints=_scope_stiff(
            (*base.motion.stiff_joints, "elbow", "shoulder", "elv") if clear_hw else base.motion.stiff_joints,
            limb,
            work,
            rest,
        ),
        soft_joints=soft_joints if soft_joints is not None else base.motion.soft_joints,
    )
    base_name = base.name.rsplit(" (", 1)[0]
    return MovementTemplate(
        ez_id=base.ez_id,
        name=base_name,
        stance=stance or base.stance,
        muscles=base.muscles,
        form=form,
        reach=reach,
        camera=base.camera,
        start_pose=start_pose,
        end_pose=end_pose,
        lockout_hands_under=base.lockout_hands_under,
        modifiers=(*base.modifiers, "unilateral"),
        variants=(VariantSpec(implement=imp, motion=mot),),
    )


def build_unilateral_templates(base_templates: list[MovementTemplate]) -> list[MovementTemplate]:
    """Derive unilateral lower-body machine and single-arm cable templates from bilateral bases."""
    by_id = {r.id: r for t in base_templates for r in t.expand()}
    return [
        # --- Lower-body leverage machines (single-leg, right working leg in foreground) ---
        unilateral_template(
            by_id["legextension_leveragemachine"],
            limb="leg",
            rest_joints={"hip": 84, "hip_add": -6, "knee": 100, "ankle": 0},
        ),
        unilateral_template(
            by_id["seatedlegcurl_leveragemachine"],
            limb="leg",
            rest_joints={"hip": 84, "hip_add": -6, "knee": 68, "ankle": 0},
        ),
        unilateral_template(
            by_id["lyinglegcurl_leveragemachine"],
            limb="leg",
            rest_joints={"hip": 10, "knee": 10, "ankle": -8},
        ),
        unilateral_template(
            by_id["legpress_leveragemachine"],
            limb="leg",
            rest_joints={"hip": 52, "hip_add": -20, "knee": 92, "ankle": 0},
            start_work_joints={"hip_add": -8},
            end_work_joints={"hip_add": -8},
        ),
        unilateral_template(
            by_id["seatedlegpress_leveragemachine"],
            limb="leg",
            rest_joints={"hip": 78, "hip_add": -10, "knee": 92, "ankle": 0},
        ),
        unilateral_template(
            by_id["calfpressonlegpress_leveragemachine"],
            limb="leg",
            mass_kg=12.0,
            rest_joints={"hip": 70, "hip_add": -18, "knee": 98, "ankle": 0},
            pelvis_rot_w=42.0,
            extra_reach={"start": {"ankle_r": (5, 30)}, "end": {"ankle_r": (-45, -10)}},
        ),
        unilateral_template(
            by_id["calfpressonseatedlegpress_leveragemachine"],
            limb="leg",
            rest_joints={"hip": 78, "hip_add": -10, "knee": 92, "ankle": 0},
        ),
        unilateral_template(
            by_id["seatedcalfraise_leveragemachine"],
            limb="leg",
            stance="seated_calf_unilateral_r",
            rest_joints={"hip": 82, "hip_add": 0, "hip_rot": 0, "knee": 104, "ankle": 10},
            soft_joints=("mtp_angle_r",),
        ),
        # --- Single-arm cables (right working arm, single D-handle) ---
        unilateral_template(
            by_id["latpulldown_cable"],
            limb="arm",
            rest_joints=_SEAT_REST_ARM,
            cable_anchor_r=(-0.24, 2.18, 0.24),
            hand_track_w=0.0,
            start_work_joints={"elv": 60, "shoulder": 156, "elbow": 12},
            end_work_joints={"elv": 26, "shoulder": 36, "shoulder_rot": -10, "elbow": 120},
        ),
        unilateral_template(
            by_id["seatedrow_cable"],
            limb="arm",
            rest_joints=_SEAT_REST_ARM,
            cable_anchor_r=(-0.18, 0.76, 1.05),
            hand_track_w=0.0,
            pelvis_rot_w=48.0,
            start_work_joints={"elv": 82, "shoulder": 70, "elbow": 10},
            end_work_joints={"elv": -38, "shoulder": 34, "elbow": 104},
        ),
        unilateral_template(
            by_id["standingrow_cable"],
            limb="arm",
            rest_joints=_STAND_REST_ARM,
            cable_anchor_r=(-0.24, 1.06, 0.92),
        ),
        unilateral_template(
            by_id["highrow_cable"],
            limb="arm",
            rest_joints=_SEAT_REST_ARM,
            cable_anchor_r=(-0.18, 2.18, 0.24),
            hand_track_w=0.0,
            start_work_joints={"elv": 80, "shoulder": 152, "elbow": 12},
            end_work_joints={"elv": 52, "shoulder": 30, "shoulder_rot": -6, "elbow": 122},
        ),
        unilateral_template(
            by_id["tricepspushdown_cable"],
            limb="arm",
            rest_joints=_STAND_REST_ARM,
            cable_anchor_r=(-0.18, 2.08, 0.42),
        ),
        unilateral_template(
            by_id["tricepsextension_cable"],
            limb="arm",
            rest_joints=_STAND_REST_ARM,
            cable_anchor_r=(-0.16, 0.45, -0.78),
            hand_track_w=0.0,
        ),
        unilateral_template(
            by_id["bicepcurl_cable"],
            limb="arm",
            rest_joints=_STAND_REST_ARM,
            cable_anchor_r=(-0.20, 0.16, 0.62),
        ),
        unilateral_template(
            by_id["hammercurl_cable"],
            limb="arm",
            rest_joints=_STAND_REST_ARM,
            cable_anchor_r=(-0.20, 0.16, 0.62),
        ),
        unilateral_template(
            by_id["chestfly_cable"],
            limb="arm",
            rest_joints=_SUPINE_REST_ARM,
            cable_anchor_r=(-0.95, 0.44, -0.18),
        ),
        unilateral_template(
            by_id["cablecrossover_cable"],
            limb="arm",
            rest_joints=_STAND_REST_ARM,
            cable_anchor_r=(-0.95, 1.82, -0.02),
            hand_track_w=0.0,
            pelvis_rot_w=64.0,
            end_work_joints={"elv": 90, "shoulder": 48, "shoulder_rot": 32, "elbow": 18},
        ),
    ]
