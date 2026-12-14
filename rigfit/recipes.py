"""Declarative schema for composable weightlifting exercises, implements, and variants."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from rigfit.body_shape import FREEABLE_DOFS

DEFAULT_PALM_DIR_R: tuple[float, float, float] = (0.0, 0.0, -1.0)
# Every hand-held dumbbell sits square to the forearm, within 6 deg: the handle crosses the fingers square to the hand, square at ~5 deg radial
SQUARE_DUMBBELL: dict[str, tuple[float, float]] = {"wrist_dev": (-1, 11)}
# A bar on the upper back rests on the shelf the squeezed-back shoulder blades make, not in the hands: wrists set back 35 deg at most, never cocked
BACK_RACK: dict[str, tuple[float, float]] = {"wrist_flex": (-35, 0)}
HAND_RULES = ("wrist_flex", "wrist_dev")  # bilateral rules that bind only the hand(s) holding the load

# Shorthand anatomical joint names -> exact MyoFullBody independent coordinate names
JOINT_SHORTHAND: dict[str, tuple[str, ...]] = {
    "lumbar": ("flex_extension",),
    "lumbar_lat": ("lat_bending",),
    "lumbar_rot": ("axial_rotation",),
    "elv": ("elv_angle_l", "elv_angle_r"),
    "elv_l": ("elv_angle_l",),
    "elv_r": ("elv_angle_r",),
    "shoulder": ("shoulder_elv_l", "shoulder_elv_r"),
    "shoulder_l": ("shoulder_elv_l",),
    "shoulder_r": ("shoulder_elv_r",),
    "shoulder_rot": ("shoulder_rot_l", "shoulder_rot_r"),
    "shoulder_rot_l": ("shoulder_rot_l",),
    "shoulder_rot_r": ("shoulder_rot_r",),
    "girdle_pro": ("girdle_protraction_l", "girdle_protraction_r"),
    "girdle_elv": ("girdle_elevation_l", "girdle_elevation_r"),
    "neck": ("neck_flexion",),
    "elbow": ("elbow_flex_l", "elbow_flex_r"),
    "elbow_l": ("elbow_flex_l",),
    "elbow_r": ("elbow_flex_r",),
    "pro_sup": ("pro_sup_l", "pro_sup_r"),
    "pro_sup_l": ("pro_sup_l",),
    "pro_sup_r": ("pro_sup_r",),
    "wrist_flex": ("flexion_l", "flexion_r"),
    "wrist_flex_l": ("flexion_l",),
    "wrist_flex_r": ("flexion_r",),
    "wrist_dev": ("deviation_l", "deviation_r"),
    "wrist_dev_l": ("deviation_l",),
    "wrist_dev_r": ("deviation_r",),
    "hip": ("hip_flexion_l", "hip_flexion_r"),
    "hip_l": ("hip_flexion_l",),
    "hip_r": ("hip_flexion_r",),
    "hip_add": ("hip_adduction_l", "hip_adduction_r"),
    "hip_add_l": ("hip_adduction_l",),
    "hip_add_r": ("hip_adduction_r",),
    "hip_rot": ("hip_rotation_l", "hip_rotation_r"),
    "hip_rot_l": ("hip_rotation_l",),
    "hip_rot_r": ("hip_rotation_r",),
    "knee": ("knee_angle_l", "knee_angle_r"),
    "knee_l": ("knee_angle_l",),
    "knee_r": ("knee_angle_r",),
    "ankle": ("ankle_angle_l", "ankle_angle_r"),
    "ankle_l": ("ankle_angle_l",),
    "ankle_r": ("ankle_angle_r",),
}


def expand_joint_map(joints: dict[str, float]) -> dict[str, float]:
    """Expand shorthand keys (e.g. 'knee': 95, 'ankle_l': -30) into exact MyoFullBody joint names."""
    out: dict[str, float] = {}
    for k, v in joints.items():
        if k in JOINT_SHORTHAND:
            for full_name in JOINT_SHORTHAND[k]:
                out[full_name] = float(v)
        else:
            out[k] = float(v)
    return out


def expand_joint_ranges(form: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    """Expand shorthand form-rule keys into exact MyoFullBody joint names with (min_deg, max_deg)."""
    return {full: (float(lo), float(hi)) for k, (lo, hi) in form.items() for full in JOINT_SHORTHAND.get(k, (k,))}


def freed_dofs(form: dict[str, tuple[float, float]]) -> tuple[str, ...]:
    """The FREEABLE_DOFS a recipe's form rules set; the girdle keeps to its humeral rhythm and the neck stays locked in the rest."""
    ruled = {jn.removesuffix("_l").removesuffix("_r") for jn in expand_joint_ranges(form)}
    return tuple(g for g in FREEABLE_DOFS if g in ruled)


def expand_joint_names(names: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    for k in names:
        if k in JOINT_SHORTHAND:
            out.extend(JOINT_SHORTHAND[k])
        else:
            out.append(k)
    return out


def _loaded_hand_rules(form: dict[str, tuple[float, float]], sides: str) -> dict[str, tuple[float, float]]:
    """Narrow bilateral hand rules to the loaded hand of a one-handed lift; the free hand rests where it may."""
    if sides not in ("left", "right"):
        return form
    s = active_sides(sides)[0]
    return {f"{k}_{s}" if k in HAND_RULES else k: r for k, r in form.items()}


def active_sides(sides: str) -> tuple[str, ...]:
    """Expand implement side selector into active hand suffixes ('l', 'r')."""
    if sides == "left":
        return ("l",)
    if sides == "right":
        return ("r",)
    return ("l", "r")


def slug_token(s: str) -> str:
    """Normalize an exercise, equipment, or modifier name into a lowercase alphanumeric slug token."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def recipe_slug(exercise: str, equipment: str, modifiers: tuple[str, ...] = ()) -> str:
    """Canonical guessable slug: <exercise>_<equipment>[_<sorted_modifiers>]."""
    mods = sorted({t for m in modifiers if (t := slug_token(m))})
    return "_".join([slug_token(exercise), slug_token(equipment), *mods])


@dataclass(frozen=True)
class ImplementSpec:
    """Physical load/equipment specification independent of body stance and motion."""

    kind: str = "bodyweight"  # "bodyweight" | "barbell" | "trap_bar" | "ez_bar" | "dumbbell" | "kettlebell" | "medicine_ball" | "plate" | "battle_ropes" | "smith" | "cable" | "band" | "machine"
    mass_kg: float = 0.0
    sides: str = "both"  # "both" | "left" | "right" | "goblet" | "two_hand"
    grip: str = "pronated"  # "pronated" | "supinated" | "neutral"
    grip_offset: float = 0.32
    hand_turn_deg: float = 0.0  # hands set on the floor turned in about the palm, fingers toward each other
    handle_line: str = ""  # pressed dumbbells' handles: "across" the shoulders like a bar, or along the "upper_arm" in the chest plane
    bar_mount: str = "hands"  # "hands" | "back_shelf" | "front_shelf" | "hip_crease" | "ssb_yoke" | "zercher" | "feet"
    end_bar_mount: str | None = None  # optional end-frame mount for lifts that catch on a shelf (e.g. clean)
    plate_count: int = 2
    slingshot: bool = False
    wrist_roller: bool = False
    ab_wheel: bool = False
    # Cable pulley parameters (renderer coords: +X left, +Y up, +Z forward)
    cable_anchor_r: tuple[float, float, float] | None = None
    dual_pulley: bool = False
    attachment: str = "straight_bar"  # "lat_bar" | "straight_bar" | "v_bar" | "rope" | "handle" | "ankle_cuff"
    band_mode: str = "under_foot"  # "under_foot" | "bench_wrap" | "anchor_post" | "frame_anchor" | "upper_back" | "between_hands" | "bar_assist" | "thigh_loop" | "ankle_loop" | "hip_loop"
    # Machine parameters
    machine_kind: str = ""
    load_target: str = "hands"  # "hands" | "feet" | "shins" | "ankles" | "thighs_out" | "thighs_in" | "shoulders" | "knees" | "upper_back" | "hips"
    load_dir_r: tuple[float, float, float] | None = None  # force direction ON human body
    # Left handle's lever pivot (the right mirrors it) and swing axis: the handles ride arcs about it, loaded across the lever
    lever_pivot_r: tuple[float, float, float] | None = None
    lever_axis_r: tuple[float, float, float] = (1.0, 0.0, 0.0)

    @property
    def ez_equipment(self) -> str:
        if self.kind == "machine":
            if self.machine_kind in ("stationary_bike", "rowing_erg"):
                return "bodyweight"
            if self.machine_kind == "rowing_cable":
                return "cable"
            return "leverage machine"
        if self.kind == "trap_bar":
            return "trap bar"
        if self.kind == "ez_bar":
            return "ez bar"
        if self.kind == "medicine_ball":
            return "medicine ball"
        if self.kind in ("plate", "battle_ropes", "jump_rope"):
            return "bodyweight"
        return self.kind

    def mount_at(self, is_end: bool) -> str:
        """Bar mount at start (is_end=False) or end (is_end=True) of the rep."""
        return self.end_bar_mount if (is_end and self.end_bar_mount is not None) else self.bar_mount


@dataclass(frozen=True)
class PoseIntent:
    """High-level anatomical intent for start or end key state (used to warm-start & guide WBC)."""

    joints: dict[str, float] = field(default_factory=dict)
    pelvis_deg: tuple[float, float, float] | None = None
    pelvis_pos_r: tuple[float, float, float] | None = None
    torso_dir_r: tuple[float, float, float] | None = None
    bar_pos_r: tuple[float, float, float] | None = None
    hand_pos_l_r: tuple[float, float, float] | None = None
    hand_pos_r_r: tuple[float, float, float] | None = None
    palm_dir_r: tuple[float, float, float] | None = None
    chin_y_r: float | None = None
    forearms_vertical: bool = False  # the elbows stand straight under the hands, as at a dumbbell press's bottom

    @property
    def resolved_palm_dir_r(self) -> tuple[float, float, float]:
        return self.palm_dir_r if self.palm_dir_r is not None else DEFAULT_PALM_DIR_R

    def merged(self, override: PoseIntent | None) -> PoseIntent:
        if override is None:
            return self
        return PoseIntent(
            joints={**self.joints, **override.joints},
            pelvis_deg=override.pelvis_deg if override.pelvis_deg is not None else self.pelvis_deg,
            pelvis_pos_r=override.pelvis_pos_r if override.pelvis_pos_r is not None else self.pelvis_pos_r,
            torso_dir_r=override.torso_dir_r if override.torso_dir_r is not None else self.torso_dir_r,
            bar_pos_r=override.bar_pos_r if override.bar_pos_r is not None else self.bar_pos_r,
            hand_pos_l_r=override.hand_pos_l_r if override.hand_pos_l_r is not None else self.hand_pos_l_r,
            hand_pos_r_r=override.hand_pos_r_r if override.hand_pos_r_r is not None else self.hand_pos_r_r,
            palm_dir_r=override.palm_dir_r if override.palm_dir_r is not None else self.palm_dir_r,
            chin_y_r=override.chin_y_r if override.chin_y_r is not None else self.chin_y_r,
            forearms_vertical=override.forearms_vertical or self.forearms_vertical,
        )


@dataclass(frozen=True)
class MotionPlan:
    """Continuous forward-dynamics rollout profile for mj_step + WBC-QP."""

    mode: str = "joint_drive"  # "joint_drive" | "bench_touch" | "ohp_clear_face" | "deadlift_floor" | "pullup_chin" | "calf_raise"
    duration_s: float = 1.55
    symmetric: bool = True
    track_pelvis_z: bool = False  # drive the pelvis height to the end pose's along the rep
    com_w: float = 52.0
    pelvis_rot_w: float = 14.0
    bar_pos_w: tuple[float, float, float] = (14.0, 22.0, 14.0)
    hand_track_w: float = 0.0
    touch_footward_m: float = 0.045  # bench_touch: the bar meets the nipple line, this far toward the feet from the sternum landmark
    stiff_joints: tuple[str, ...] = ()
    soft_joints: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExerciseRecipe:
    """Complete declarative recipe for one (exercise, equipment) variant."""

    ez_id: str
    equipment: str
    name: str
    category: str  # "freeweights" | "bodyweight" | "cables" | "machines"
    stance: str
    implement: ImplementSpec
    start_pose: PoseIntent
    end_pose: PoseIntent
    motion: MotionPlan = field(default_factory=MotionPlan)
    camera: tuple[float, float] = (48.0, 16.0)
    muscles: tuple[str, ...] = ()
    # Hard per-joint (min_deg, max_deg) ranges every frame must hold: coaching cues, not preferences
    form: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Bilateral joint ranges the rep must reach, keyed by the frame that reaches them ("start" | "end")
    reach: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    # Floor push-ups lock out with the wrists stacked under the "shoulders" (arms vertical) or the "sternum" (hands together); "free" leans the shoulders past the hands
    lockout_hands_under: str = "shoulders"
    mid_pose: PoseIntent | None = None
    modifiers: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        return recipe_slug(self.ez_id, self.equipment, self.modifiers)

    @property
    def bilateral_hold(self) -> bool:
        """Both hands share the load (one bar or rope, or a weight each), so the arms mirror even in a split stance."""
        if not self.motion.symmetric and (
            self.end_pose.joints.get("elbow_l") != self.end_pose.joints.get("elbow_r")
            or self.end_pose.joints.get("elv_l") != self.end_pose.joints.get("elv_r")
            or (self.end_pose.hand_pos_l_r is None) != (self.end_pose.hand_pos_r_r is None)
        ):
            return False
        return (
            self.implement.sides in ("both", "two_hand", "goblet")
            and (self.implement.kind not in ("bodyweight", "battle_ropes") or self.implement.ab_wheel)
            and self.implement.machine_kind != "elliptical"
        )

    def to_meta_dict(self) -> dict[str, Any]:
        mods = sorted({t for m in self.modifiers if (t := slug_token(m))})
        return {
            "id": self.id,
            "ezId": self.ez_id,
            "equipment": [self.equipment],
            "modifiers": mods,
            "name": self.name,
            "category": self.category,
            "stance": self.stance,
            "camera": {"azimuthDeg": self.camera[0], "elevationDeg": self.camera[1]},
            "muscles": list(self.muscles),
        }


@dataclass(frozen=True)
class VariantSpec:
    """Equipment-specific override attached to a shared MovementTemplate."""

    implement: ImplementSpec
    stance: str | None = None
    start_override: PoseIntent | None = None
    end_override: PoseIntent | None = None
    motion: MotionPlan = field(default_factory=MotionPlan)
    form: dict[str, tuple[float, float]] = field(default_factory=dict)  # merged over the template's rules
    reach: dict[str, dict[str, tuple[float, float]]] | None = None
    camera: tuple[float, float] | None = None
    modifiers: tuple[str, ...] = ()


@dataclass(frozen=True)
class MovementTemplate:
    """Single movement pattern expanding cleanly into all valid BB/DB/BW/Cable/Machine variants."""

    ez_id: str
    name: str
    stance: str
    start_pose: PoseIntent
    end_pose: PoseIntent
    variants: tuple[VariantSpec, ...]
    camera: tuple[float, float] = (48.0, 16.0)
    muscles: tuple[str, ...] = ()
    form: dict[str, tuple[float, float]] = field(default_factory=dict)
    reach: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    lockout_hands_under: str = "shoulders"
    mid_pose: PoseIntent | None = None
    modifiers: tuple[str, ...] = ()

    def expand(self) -> list[ExerciseRecipe]:
        out: list[ExerciseRecipe] = []
        for v in self.variants:
            eq = v.implement.ez_equipment
            mods = tuple(sorted({t for m in (*self.modifiers, *v.modifiers) if (t := slug_token(m))}))
            held = BACK_RACK if v.implement.bar_mount == "back_shelf" else SQUARE_DUMBBELL if v.implement.kind == "dumbbell" and v.implement.sides != "goblet" else {}
            if v.implement.kind == "cable" or v.implement.machine_kind == "rowing_cable":
                cat = "cables"
            elif v.implement.kind in ("machine", "smith"):
                cat = "machines"
            elif v.implement.kind == "bodyweight":
                cat = "bodyweight"
            else:
                cat = "freeweights"
            raw_form = {**held, **self.form, **v.form}
            if v.implement.kind == "dumbbell" and v.implement.sides != "goblet":
                # Hand-held dumbbells keep the tighter square-to-forearm band even when a template carries NEUTRAL_WRIST
                raw_form |= SQUARE_DUMBBELL
            label_parts = [eq.title(), *(m.title() for m in mods)]
            out.append(
                ExerciseRecipe(
                    ez_id=self.ez_id,
                    equipment=eq,
                    name=f"{self.name} ({', '.join(label_parts)})",
                    category=cat,
                    stance=v.stance or self.stance,
                    implement=v.implement,
                    start_pose=self.start_pose.merged(v.start_override),
                    end_pose=self.end_pose.merged(v.end_override),
                    motion=v.motion,
                    camera=v.camera if v.camera is not None else self.camera,
                    muscles=self.muscles,
                    form=_loaded_hand_rules(raw_form, v.implement.sides),
                    reach=v.reach if v.reach is not None else self.reach,
                    lockout_hands_under=self.lockout_hands_under,
                    mid_pose=self.mid_pose,
                    modifiers=mods,
                )
            )
        return out
