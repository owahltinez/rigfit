"""Deadlift, hip hinge, hamstring, glute bridge, hip thrust, and kettlebell lower MovementTemplates."""

from __future__ import annotations

from rigfit.catalog.form_rules import (
    BACK_RACK_ARMS,
    BACK_RACK_GRIP_M,
    BACK_RACK_PALM,
    HIPS_LOCKED,
    KNEES_OVER_TOES,
    NEUTRAL_NECK,
    NEUTRAL_NECK_DEG,
    NEUTRAL_SPINE,
    NEUTRAL_SPINE_UNILATERAL,
    NEUTRAL_WRIST,
    PARALLEL_DEPTH,
    SHOULDERS_OVER_BAR,
    SQUARE,
    SQUARE_UNILATERAL,
    STANDING_LOCKOUT,
    STRAIGHT_ARMS,
)
from rigfit.equipment import (
    KB_BELL_RADIUS,
    KB_HORN_MID_X,
    TRAP_BAR_HANDLE_X,
)
from rigfit.recipes import (
    ImplementSpec,
    MotionPlan,
    MovementTemplate,
    PoseIntent,
    VariantSpec,
)

TRAP_BAR_DEADLIFT_MOTION = MotionPlan(
    mode="deadlift_floor",
    duration_s=1.85,
    com_w=64.0,
    pelvis_rot_w=14.0,
    bar_pos_w=(14.0, 26.0, 14.0),
    stiff_joints=("elbow", "lumbar"),
    soft_joints=("ankle",),
)

TRAP_BAR_FORM = {
    **NEUTRAL_WRIST,
    **NEUTRAL_SPINE,
    **NEUTRAL_NECK,
    **STRAIGHT_ARMS,
    **SHOULDERS_OVER_BAR,
    **KNEES_OVER_TOES,
}

# Side-lying arms: bottom arm resting along the floor under the head, top palm posted in front of chest
SIDE_LYING_ARMS = {
    "elv_l": 180,
    "shoulder_l": 162,
    "shoulder_rot_l": 0,
    "elbow_l": 12,
    "pro_sup_l": 0,
    "elv_r": 90,
    "shoulder_r": 52,
    "shoulder_rot_r": 35,
    "elbow_r": 84,
    "pro_sup_r": 70,
}

# Safety squat bar arms: reaching forward to hold the padded front yoke handles at chest/collarbone height
SSB_ARMS_START = {"elv": 66, "shoulder": 48, "shoulder_rot": 0, "elbow": 98, "pro_sup": 0, "wrist_flex": 0, "wrist_dev": 0}

SSB_ARMS_END = {"elv": 66, "shoulder": 62, "shoulder_rot": 0, "elbow": 96, "pro_sup": 0, "wrist_flex": 0, "wrist_dev": 0}

SSB_PALM = (-1.0, 0.0, 0.0)

# Floor bridge arms: palms resting beside the hips without dipping into the floor mid-lift
FLOOR_ARMS_START = {"elv": -38, "shoulder": 26, "elbow": 12, "pro_sup": -80}

FLOOR_ARMS_END = {"elv": -50, "shoulder": 35, "elbow": 12, "pro_sup": -80}

BENCH_ARMS_START = {"elv": -46, "shoulder": 30, "elbow": 12, "pro_sup": -80}

BENCH_ARMS_END = {"elv": -62, "shoulder": 50, "elbow": 12, "pro_sup": -80}

BRIDGE_STIFF = ("hip_l", "hip_r", "knee_r", "lumbar", "lumbar_lat", "lumbar_rot", "shoulder", "elv", "elbow")

BRIDGE_FORM = {
    "lumbar": (-10, 8),
    **SQUARE_UNILATERAL,
    "neck": (-20, 15),
    "elbow": (0, 20),
    "hip_l": (-10, 78),
    "hip_rot_l": (-20, 10),
    "hip_add_l": (-12, 12),
}

# Hip thrust bodyweight arms folded over the chest so elbows clear the sideways bench
HT_BW_ARMS = {"elv": 78, "shoulder": 18, "shoulder_rot": 58, "elbow": 112, "pro_sup": 45}

# Hip thrust machine arms on side grips
HT_MACH_ARMS = {"elv": 20, "shoulder": 16, "elbow": 30, "pro_sup": 0}

HT_FORM = {"lumbar": (-10, 8), **SQUARE_UNILATERAL, **NEUTRAL_NECK, "hip_l": (-10, 75), "hip_rot_l": (-20, 10), "hip_add_l": (-12, 12)}

# Both hands rest on the hips, the elbows out
_HIP_ABD_ARMS = {"elv_l": 10, "shoulder_l": 20, "elbow_l": 100, "elv_r": 10, "shoulder_r": 20, "elbow_r": 100}

# On the cable the standing-side hand holds the tower beside it
TOWER_ARM = {"elv_l": 10, "shoulder_l": 55, "elbow_l": 20}

# Hands rest on the grips at the sides of the belt
_HIP_THRUST_ARMS = {"elv": 20, "shoulder": 16, "elbow": 30, "pro_sup": 0}

# Machine arms reach forward to grip the twin front handles
MACHINE_ARMS = {"elv": 68, "shoulder": 118, "shoulder_rot": -55, "elbow": 86, "pro_sup": 0}

# Incline bench arms wrap forward and down to grip the bench rails under the backrest
BENCH_ARMS = {"elv": 68, "shoulder": 86, "shoulder_rot": -40, "elbow": 96, "pro_sup": 0}

HINGE_GLUTE_TEMPLATES: list[MovementTemplate] = [
    # --- deadlift_variants ---
    MovementTemplate(
        ez_id="deadlift",
        name="Deadlift",
        stance="standing_bilateral",
        muscles=("Gluteus Maximus", "Hamstrings", "Erector Spinae"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **STRAIGHT_ARMS},
        reach={"end": STANDING_LOCKOUT},
        camera=(56.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 128, "knee": 80, "ankle": 10, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 58, "shoulder_rot": 0, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.58, -0.29),
            pelvis_deg=(58.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.62, 0.78),
            bar_pos_r=(0.0, 0.225, 0.09),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 4, "knee": 4, "ankle": 2, "neck": NEUTRAL_NECK_DEG, "elv": 60, "shoulder": 16, "shoulder_rot": 0, "elbow": 4, "pro_sup": 75, "girdle_pro": 0},
            pelvis_pos_r=(0.0, 0.93, -0.02),
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
            bar_pos_r=(0.0, 0.73, 0.09),
            palm_dir_r=(0.0, -0.34, -0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="smith", mass_kg=90.0, grip_offset=0.225, plate_count=2),
                form=SHOULDERS_OVER_BAR,
                # The Smith bar runs on one vertical track, set a hand's width ahead of the shins
                start_override=PoseIntent(bar_pos_r=(0.0, 0.225, 0.09)),
                end_override=PoseIntent(bar_pos_r=(0.0, 0.73, 0.09)),
                motion=MotionPlan(mode="deadlift_floor", duration_s=1.85, com_w=64.0, pelvis_rot_w=14.0, bar_pos_w=(14.0, 26.0, 14.0), stiff_joints=("elbow", "lumbar"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                # A handle in each fist at the sides, the cables running back and down to low pulleys behind the lifter
                implement=ImplementSpec(kind="cable", mass_kg=10.0, grip="neutral", cable_anchor_r=(0.12, 0.08, -0.82), dual_pulley=True, attachment="handle"),
                start_override=PoseIntent(joints={"hip": 98, "knee": 54, "ankle": 14, "pro_sup": 0, "shoulder": 48}, pelvis_pos_r=(0.0, 0.72, -0.22), torso_dir_r=(0.0, 0.56, 0.83)),
                end_override=PoseIntent(joints={"hip": 0, "knee": 2, "pro_sup": 0, "shoulder": 8}),
                motion=MotionPlan(mode="joint_drive", duration_s=1.85, com_w=68.0, pelvis_rot_w=28.0, stiff_joints=("elbow", "lumbar", "hip", "knee"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                # Hands on neutral side handles, the lever hinged behind the heels; hips set lower than for the bar, torso more upright
                implement=ImplementSpec(kind="machine", machine_kind="deadlift_lever", mass_kg=60.0, grip="neutral", load_target="hands", lever_pivot_r=(0.30, 0.30, -0.80)),
                start_override=PoseIntent(joints={"hip": 104, "knee": 92, "ankle": 18, "pro_sup": 0, "shoulder": 40}, pelvis_pos_r=(0.0, 0.60, -0.22), pelvis_deg=(40.0, 0.0, 0.0), torso_dir_r=(0.0, 0.72, 0.69)),
                end_override=PoseIntent(joints={"hip": 0, "knee": 2, "pro_sup": 0, "shoulder": 8}),
                motion=MotionPlan(mode="joint_drive", duration_s=1.85, com_w=54.0, pelvis_rot_w=16.0, stiff_joints=("elbow", "lumbar", "hip", "knee"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # --- deficit_deadlift ---
    MovementTemplate(
        ez_id="deficitDeadlift",
        name="Deficit Deadlift",
        stance="standing_deficit",
        muscles=("Gluteus Maximus",),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **STRAIGHT_ARMS},
        reach={"end": STANDING_LOCKOUT},
        camera=(56.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 144, "knee": 98, "ankle": 15, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 60, "shoulder_rot": 0, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.56, -0.31),
            pelvis_deg=(69.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.55, 0.835),
            bar_pos_r=(0.0, 0.225, 0.02),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 4, "knee": 4, "ankle": 2, "neck": NEUTRAL_NECK_DEG, "elv": 60, "shoulder": 16, "shoulder_rot": 0, "elbow": 4, "pro_sup": 75, "girdle_pro": 0},
            pelvis_pos_r=(0.0, 0.97, -0.02),
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
            bar_pos_r=(0.0, 0.77, 0.04),
            palm_dir_r=(0.0, -0.34, -0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=80.0, grip_offset=0.225, plate_count=2),
                form=SHOULDERS_OVER_BAR,
                motion=MotionPlan(mode="deadlift_floor", duration_s=1.85, com_w=64.0, pelvis_rot_w=14.0, bar_pos_w=(14.0, 26.0, 14.0), stiff_joints=("elbow", "lumbar"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # --- stiff_leg_deadlift ---
    MovementTemplate(
        ez_id="stiffLegDeadlift",
        name="Stiff Leg Deadlift",
        stance="standing_bilateral",
        muscles=("Hamstrings", "Gluteus Maximus", "Erector Spinae"),
        # Legs stay nearly straight (knees fixed, not locked) and the back flat
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **STRAIGHT_ARMS, "lumbar": (-2, 10), "knee": (0, 12)},
        reach={"start": HIPS_LOCKED, "end": {"hip": (80, 110)}},
        camera=(58.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 2, "knee": 4, "ankle": 2, "neck": NEUTRAL_NECK_DEG, "elv": 45, "shoulder": 8, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.93, -0.02),
            pelvis_deg=(0.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.74, 0.11),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 92, "knee": 6, "ankle": 4, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 50, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.86, -0.27),
            pelvis_deg=(74.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.28, 0.96),
            bar_pos_r=(0.0, 0.40, 0.04),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=60.0, grip_offset=0.28, plate_count=2),
                motion=MotionPlan(mode="joint_drive", com_w=58.0, pelvis_rot_w=18.0, bar_pos_w=(12.0, 16.0, 12.0), stiff_joints=("knee", "elbow", "lumbar", "hip_add"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=20.0, sides="both", grip="pronated"),
                motion=MotionPlan(mode="joint_drive", com_w=58.0, pelvis_rot_w=18.0, stiff_joints=("knee", "elbow", "lumbar", "hip"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # --- trap_bar ---
    MovementTemplate(
        ez_id="trapBarDeadlift",
        name="Trap Bar Deadlift",
        stance="standing_bilateral",
        muscles=("Gluteus Maximus",),
        form=TRAP_BAR_FORM,
        reach={"start": {"hip": (95, 125), "knee": (75, 105)}, "end": STANDING_LOCKOUT},
        camera=(52.0, 16.0),
        start_pose=PoseIntent(
            joints={
                "hip": 106,
                "knee": 86,
                "ankle": 18,
                "neck": NEUTRAL_NECK_DEG,
                "elv": 70,
                "shoulder": 42,
                "shoulder_rot": 0,
                "elbow": 4,
                "pro_sup": 0,
            },
            pelvis_pos_r=(0.0, 0.60, -0.22),
            pelvis_deg=(44.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.72, 0.69),
            bar_pos_r=(0.0, 0.225, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "hip": 4,
                "knee": 4,
                "ankle": 2,
                "neck": NEUTRAL_NECK_DEG,
                "elv": 60,
                "shoulder": 8,
                "shoulder_rot": 0,
                "elbow": 4,
                "pro_sup": 0,
                "girdle_pro": 0,
            },
            pelvis_pos_r=(0.0, 0.93, -0.02),
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
            bar_pos_r=(0.0, 0.64, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="trap_bar",
                    mass_kg=90.0,
                    grip="neutral",
                    grip_offset=TRAP_BAR_HANDLE_X,
                    plate_count=2,
                ),
                motion=TRAP_BAR_DEADLIFT_MOTION,
            ),
        ),
    ),
    MovementTemplate(
        ez_id="deficitDeadlift",
        name="Deficit Deadlift",
        stance="standing_deficit",
        muscles=("Gluteus Maximus",),
        form=TRAP_BAR_FORM,
        reach={"start": {"hip": (105, 135), "knee": (80, 110)}, "end": STANDING_LOCKOUT},
        camera=(56.0, 16.0),
        start_pose=PoseIntent(
            joints={
                "hip": 114,
                "knee": 94,
                "ankle": 20,
                "neck": NEUTRAL_NECK_DEG,
                "elv": 70,
                "shoulder": 46,
                "shoulder_rot": 0,
                "elbow": 4,
                "pro_sup": 0,
            },
            pelvis_pos_r=(0.0, 0.60, -0.24),
            pelvis_deg=(48.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.67, 0.74),
            bar_pos_r=(0.0, 0.225, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "hip": 4,
                "knee": 4,
                "ankle": 2,
                "neck": NEUTRAL_NECK_DEG,
                "elv": 60,
                "shoulder": 8,
                "shoulder_rot": 0,
                "elbow": 4,
                "pro_sup": 0,
                "girdle_pro": 0,
            },
            pelvis_pos_r=(0.0, 0.97, -0.02),
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
            bar_pos_r=(0.0, 0.68, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="trap_bar",
                    mass_kg=80.0,
                    grip="neutral",
                    grip_offset=TRAP_BAR_HANDLE_X,
                    plate_count=2,
                ),
                motion=TRAP_BAR_DEADLIFT_MOTION,
            ),
        ),
    ),
    # --- glute_hinge_extra ---
    # 1. Romanian Deadlift (Bodyweight): standing tall -> hip hinge on soft knees with arms hanging down legs
    MovementTemplate(
        ez_id="romanianDeadlift",
        name="Romanian Deadlift",
        stance="standing_bilateral",
        muscles=("Hamstrings", "Gluteus Maximus", "Erector Spinae"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **STRAIGHT_ARMS, **KNEES_OVER_TOES, "lumbar": (-2, 10), "knee": (5, 25)},
        reach={"start": HIPS_LOCKED, "end": {"hip": (70, 100)}},
        camera=(58.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 2, "knee": 10, "ankle": 2, "neck": NEUTRAL_NECK_DEG, "elv": 45, "shoulder": 8, "elbow": 4, "pro_sup": 20},
            pelvis_pos_r=(0.0, 0.93, -0.02),
            pelvis_deg=(0.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 84, "knee": 16, "ankle": 4, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 52, "elbow": 4, "pro_sup": 20},
            pelvis_pos_r=(0.0, 0.84, -0.22),
            pelvis_deg=(68.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.36, 0.93),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", com_w=58.0, pelvis_rot_w=18.0, stiff_joints=("knee", "elbow", "lumbar", "hip"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 2. Single Leg Deadlift (Bodyweight): stand left leg, hinge forward with rear leg extended in line with trunk
    MovementTemplate(
        ez_id="deadlift",
        name="Deadlift",
        modifiers=("unilateral",),
        stance="standing_unilateral_l",
        muscles=("Hamstrings", "Gluteus Maximus"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, **STRAIGHT_ARMS, "knee_l": (5, 25), "hip_r": (-20, 4), "hip_add_l": (-10, 10), "hip_add_r": (-10, 8), "knee_r": (0, 20), "hip_rot_r": (-12, 12)},
        reach={"start": {"hip_l": (-5, 20), "hip_r": (-18, -2)}, "end": {"hip_l": (50, 110)}},
        camera=(60.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 8, "knee_l": 10, "ankle_l": 2, "hip_r": -8, "hip_add_r": -2, "knee_r": 14, "shoulder": 14, "elbow": 5, "pro_sup": 0},
            pelvis_pos_r=(0.06, 0.92, -0.01),
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.06),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 78, "knee_l": 16, "ankle_l": 6, "hip_r": -10, "hip_add_r": -2, "knee_r": 8, "lumbar": 0, "elv": 80, "shoulder": 66, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.06, 0.84, -0.08),
            pelvis_deg=(66.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.40, 0.92),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=1.95, symmetric=False, com_w=68.0, pelvis_rot_w=24.0, stiff_joints=("knee_l", "hip_l", "hip_r", "hip_add_r", "knee_r", "lumbar"), soft_joints=("ankle_l",)),
            ),
        ),
    ),
    # 3. Side Hip Abductor (Bodyweight): side-lying on left hip with bottom knee bent, lifting straight top leg in coronal plane
    MovementTemplate(
        ez_id="sideHipAbductor",
        name="Side Hip Abductor",
        stance="floor_side_lying_l",
        muscles=("Gluteus Medius", "Tensor Fasciae Latae"),
        form={"lumbar": (-6, 8), "lumbar_lat": (-8, 8), "lumbar_rot": (-6, 6), **NEUTRAL_NECK, "hip_r": (-10, 12), "knee_r": (0, 12), "hip_rot_r": (-10, 12), "hip_add_r": (-48, 4)},
        reach={"start": {"hip_adduction_r": (-12, 4)}, "end": {"hip_adduction_r": (-48, -32)}},
        camera=(10.0, 30.0),
        start_pose=PoseIntent(
            joints={"hip_l": 40, "knee_l": 90, "ankle_l": 0, "hip_add_l": -4, "hip_r": 0, "knee_r": 4, "ankle_r": 0, "hip_add_r": -2, "hip_rot_r": 0, "neck": NEUTRAL_NECK_DEG, **SIDE_LYING_ARMS},
            pelvis_pos_r=(0.0, 0.14, 0.02),
            pelvis_deg=(0.0, 0.0, -90.0),
            hand_pos_r_r=(0.30, 0.02, 0.26),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 40, "knee_l": 90, "ankle_l": 0, "hip_add_l": -4, "hip_r": 0, "knee_r": 4, "ankle_r": 0, "hip_add_r": -44, "hip_rot_r": 0, "neck": NEUTRAL_NECK_DEG, **SIDE_LYING_ARMS},
            pelvis_pos_r=(0.0, 0.14, 0.02),
            pelvis_deg=(0.0, 0.0, -90.0),
            hand_pos_r_r=(0.30, 0.02, 0.26),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, pelvis_rot_w=42.0, stiff_joints=("hip_l", "knee_l", "hip_r", "knee_r", "hip_rot_r", "hip_add_r", "lumbar", "lumbar_lat", "lumbar_rot")),
            ),
        ),
    ),
    # 4. Side Lying Clam (Bodyweight): side-lying with both knees bent ~90 deg, feet together, opening top knee via hip abduction + external rotation
    MovementTemplate(
        ez_id="sideLyingClam",
        name="Side Lying Clam",
        stance="floor_side_lying_l",
        muscles=("Gluteus Medius",),
        form={"lumbar": (-6, 8), "lumbar_lat": (-8, 8), "lumbar_rot": (-6, 6), **NEUTRAL_NECK, "hip_l": (32, 58), "knee_l": (78, 102), "hip_r": (32, 58), "knee_r": (78, 102), "hip_add_r": (-38, 4), "hip_rot_r": (-42, 6)},
        reach={"start": {"hip_adduction_r": (-10, 4), "hip_rotation_r": (-10, 6)}, "end": {"hip_adduction_r": (-38, -20), "hip_rotation_r": (-40, -15)}},
        camera=(10.0, 32.0),
        start_pose=PoseIntent(
            joints={"hip_l": 45, "knee_l": 90, "ankle_l": 0, "hip_add_l": 0, "hip_r": 45, "knee_r": 90, "ankle_r": 0, "hip_add_r": -2, "hip_rot_r": 0, "neck": NEUTRAL_NECK_DEG, **SIDE_LYING_ARMS},
            pelvis_pos_r=(0.0, 0.14, 0.02),
            pelvis_deg=(0.0, 0.0, -90.0),
            hand_pos_r_r=(0.28, 0.02, 0.26),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 45, "knee_l": 90, "ankle_l": 0, "hip_add_l": 0, "hip_r": 45, "knee_r": 90, "ankle_r": 0, "hip_add_r": -34, "hip_rot_r": -28, "neck": NEUTRAL_NECK_DEG, **SIDE_LYING_ARMS},
            pelvis_pos_r=(0.0, 0.14, 0.02),
            pelvis_deg=(0.0, 0.0, -90.0),
            hand_pos_r_r=(0.28, 0.02, 0.26),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, pelvis_rot_w=42.0, stiff_joints=("hip_l", "knee_l", "hip_r", "knee_r", "hip_add_r", "hip_rot_r", "lumbar", "lumbar_lat", "lumbar_rot")),
            ),
        ),
    ),
    # 5. Side Hip Abductor (Leverage Machine): standing on left leg on platform, gripping front side handles, abducting right leg against outer thigh pad
    MovementTemplate(
        ez_id="sideHipAbductor",
        name="Side Hip Abductor",
        stance="standing_hip_abductor_l",
        muscles=("Gluteus Medius", "Tensor Fasciae Latae"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, "hip_l": (-5, 14), "knee_l": (0, 14), "hip_r": (-8, 12), "knee_r": (0, 14), "hip_rot_r": (-10, 10), "hip_add_l": (-8, 6), "hip_add_r": (-46, 0)},
        reach={"start": {"hip_adduction_r": (-12, 0)}, "end": {"hip_adduction_r": (-46, -28)}},
        camera=(-26.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip_l": 2, "knee_l": 6, "ankle_l": 2, "hip_r": 2, "hip_add_r": -6, "hip_rot_r": 0, "knee_r": 4, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, "elv": 68, "shoulder": 36, "elbow": 38, "pro_sup": 0},
            pelvis_pos_r=(0.06, 1.04, -0.02),
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            hand_pos_l_r=(0.24, 1.08, 0.24),
            hand_pos_r_r=(-0.24, 1.08, 0.24),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 2, "knee_l": 6, "ankle_l": 2, "hip_r": 2, "hip_add_r": -38, "hip_rot_r": 0, "knee_r": 4, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, "elv": 68, "shoulder": 36, "elbow": 38, "pro_sup": 0},
            pelvis_pos_r=(0.06, 1.04, -0.02),
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            hand_pos_l_r=(0.24, 1.08, 0.24),
            hand_pos_r_r=(-0.24, 1.08, 0.24),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="standing_hip_abductor", mass_kg=25.0, sides="right", grip="neutral", load_target="thighs_out"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, com_w=40.0, pelvis_rot_w=40.0, stiff_joints=("hip_l", "knee_l", "hip_r", "knee_r", "hip_add_r", "hip_rot_r", "lumbar", "lumbar_lat", "lumbar_rot", "shoulder", "elv", "elbow"), soft_joints=("ankle_l",)),
            ),
        ),
    ),
    # 6. Shrimp Squat (Bodyweight): stand left leg, trailing right foot held behind glute by right hand through entire squat
    MovementTemplate(
        ez_id="shrimpSquat",
        name="Shrimp Squat",
        stance="standing_shrimp_l",
        muscles=("Quadriceps", "Gluteus Maximus"),
        form={**NEUTRAL_SPINE_UNILATERAL, "lumbar_rot": (-18, 18), **NEUTRAL_NECK, "hip_rot_l": KNEES_OVER_TOES["hip_rot"], "hip_add_l": (-12, 6), "hip_r": (-28, -10), "hip_rot_r": (-12, 12), "knee_r": (100, 130)},
        reach={"start": {"hip_l": (-5, 22), "knee_l": (0, 22)}, "end": {"hip_l": (85, 125), "knee_l": (95, 130)}},
        camera=(62.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip_l": 6, "knee_l": 8, "ankle_l": 2, "hip_add_l": -4, "hip_r": -20, "hip_add_r": -6, "hip_rot_r": 0, "knee_r": 120, "ankle_r": -25, "lumbar": 4, "neck": NEUTRAL_NECK_DEG, "elv_l": 82, "shoulder_l": 82, "elbow_l": 10, "elv_r": -95, "shoulder_r": 36, "shoulder_rot_r": 36, "elbow_r": 16, "pro_sup_r": 0},
            pelvis_pos_r=(0.06, 0.92, -0.02),
            pelvis_deg=(4.0, 0.0, 0.0),
            hand_pos_r_r=(-0.02, 0.79, -0.30),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 100, "knee_l": 114, "ankle_l": 26, "hip_r": -22, "hip_add_r": -6, "hip_rot_r": 0, "knee_r": 120, "ankle_r": -25, "lumbar": 4, "neck": NEUTRAL_NECK_DEG, "elv_l": 82, "shoulder_l": 106, "elbow_l": 10, "elv_r": -95, "shoulder_r": 46, "shoulder_rot_r": 36, "elbow_r": 6, "pro_sup_r": 0},
            pelvis_pos_r=(0.04, 0.54, 0.00),
            pelvis_deg=(32.0, 0.0, 0.0),
            hand_pos_r_r=(-0.01, 0.68, -0.40),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.2, symmetric=False, track_pelvis_z=True, hand_track_w=28.0, com_w=220.0, pelvis_rot_w=90.0, stiff_joints=("hip_l", "knee_l", "hip_r", "hip_add_r", "hip_rot_r", "knee_r", "lumbar", "lumbar_lat", "lumbar_rot", "shoulder_l", "elv_l", "elbow_l", "shoulder_r", "elv_r", "elbow_r")),
            ),
        ),
    ),
    # 7. Safety Squat Bar Squat (Barbell): cambered padded yoke resting on upper traps, hands holding front handles
    MovementTemplate(
        ez_id="safetySquatBarSquat",
        name="Safety Squat Bar Squat",
        stance="standing_bilateral",
        muscles=("Quadriceps", "Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES, **NEUTRAL_WRIST},
        reach={"start": STANDING_LOCKOUT, "end": PARALLEL_DEPTH},
        camera=(50.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip": 2, "hip_add": -8, "hip_rot": -10, "knee": 8, "ankle": 0, "neck": NEUTRAL_NECK_DEG, **SSB_ARMS_START},
            pelvis_pos_r=(0.0, 0.93, -0.04),
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 1.40, -0.06),
            palm_dir_r=SSB_PALM,
        ),
        end_pose=PoseIntent(
            joints={"hip": 122, "hip_add": -18, "hip_rot": -15, "knee": 120, "ankle": 32, "neck": NEUTRAL_NECK_DEG, **SSB_ARMS_END},
            pelvis_pos_r=(0.0, 0.40, -0.22),
            pelvis_deg=(14.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.93, 0.37),
            bar_pos_r=(0.0, 0.80, -0.02),
            palm_dir_r=SSB_PALM,
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=70.0, grip="neutral", grip_offset=0.18, bar_mount="ssb_yoke"),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, com_w=72.0, pelvis_rot_w=14.0, stiff_joints=("knee", "hip", "lumbar", "shoulder", "elv", "elbow", "wrist_flex", "wrist_dev"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # --- hamstrings_extra ---
    # 1. Good Morning (Smith): bar on upper traps along vertical Smith guide rails
    MovementTemplate(
        ez_id="goodMorning",
        name="Good Morning",
        stance="standing_smith_goodmorning",
        muscles=("Hamstrings", "Gluteus Maximus", "Erector Spinae"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES, "knee": (0, 26)},
        reach={"start": HIPS_LOCKED, "end": {"hip": (82, 114)}},
        camera=(58.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 8, "hip_add": -8, "knee": 4, "ankle": 8, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, **BACK_RACK_ARMS},
            pelvis_pos_r=(0.0, 0.94, 0.06),
            pelvis_deg=(6.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.99, 0.14),
            bar_pos_r=(0.0, 1.42, 0.05),
            palm_dir_r=BACK_RACK_PALM,
        ),
        end_pose=PoseIntent(
            joints={"hip": 96, "hip_add": -8, "knee": 18, "ankle": -12, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, **BACK_RACK_ARMS},
            pelvis_pos_r=(0.0, 0.84, -0.34),
            pelvis_deg=(70.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.34, 0.94),
            bar_pos_r=(0.0, 1.12, 0.05),
            palm_dir_r=BACK_RACK_PALM,
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="smith", mass_kg=40.0, grip_offset=BACK_RACK_GRIP_M, bar_mount="back_shelf", plate_count=1),
                motion=MotionPlan(mode="joint_drive", com_w=48.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 2. Good Morning (Leverage Machine): seated low-pulley weight-stack hip hinge with straight arms
    MovementTemplate(
        ez_id="goodMorning",
        name="Good Morning",
        stance="seated_goodmorning_bench",
        muscles=("Hamstrings", "Gluteus Maximus", "Erector Spinae"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **NEUTRAL_WRIST, **STRAIGHT_ARMS, **KNEES_OVER_TOES, "knee": (15, 45)},
        reach={"start": {"hip": (105, 130)}, "end": {"hip": (55, 82)}},
        camera=(54.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 120, "knee": 28, "ankle": -6, "lumbar": 2, "elv": 78, "shoulder": 76, "shoulder_rot": 0, "elbow": 4, "pro_sup": 68},
            pelvis_deg=(44.0, 0.0, 0.0),
            hand_pos_l_r=(0.16, 0.42, 0.72),
            hand_pos_r_r=(-0.16, 0.42, 0.72),
            palm_dir_r=(0.0, -0.45, 0.89),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 68, "knee": 28, "ankle": -6, "lumbar": 0, "elv": 55, "shoulder": 28, "shoulder_rot": 0, "elbow": 4, "pro_sup": 68},
            pelvis_deg=(-2.0, 0.0, 0.0),
            hand_pos_l_r=(0.16, 0.56, 0.34),
            hand_pos_r_r=(-0.16, 0.56, 0.34),
            palm_dir_r=(0.0, -0.45, 0.89),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="seated_good_morning", mass_kg=18.0, grip="pronated", load_target="hands", load_dir_r=(0.0, -0.45, 0.89)),
                motion=MotionPlan(mode="joint_drive", hand_track_w=12.0, pelvis_rot_w=40.0, stiff_joints=("hip", "knee", "lumbar", "neck", "elbow")),
            ),
        ),
    ),
    # 3. Leg Curl (Leverage Machine): prone lying leg curl gripping front handles, curling heels toward glutes
    MovementTemplate(
        ez_id="legCurl",
        name="Leg Curl",
        stance="prone_machine",
        muscles=("Hamstrings",),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, "hip": (-5, 12)},
        reach={"start": {"knee": (0, 20)}, "end": {"knee": (95, 130)}},
        camera=(64.0, 18.0),
        start_pose=PoseIntent(
            joints={"hip": 10, "knee": 10, "ankle": -8, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 68, "shoulder": 108, "shoulder_rot": -60, "elbow": 105, "pro_sup": 0},
            pelvis_deg=(88.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 0.46, 0.72),
            hand_pos_r_r=(-0.24, 0.46, 0.72),
        ),
        end_pose=PoseIntent(
            joints={"hip": 10, "knee": 108, "ankle": -8, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 68, "shoulder": 108, "shoulder_rot": -60, "elbow": 105, "pro_sup": 0},
            pelvis_deg=(88.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 0.46, 0.72),
            hand_pos_r_r=(-0.24, 0.46, 0.72),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="lying_leg_curl", mass_kg=24.0, load_target="ankles", load_dir_r=(0.0, -0.82, -0.57)),
                motion=MotionPlan(mode="joint_drive", hand_track_w=20.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "lumbar", "shoulder", "shoulder_rot", "elv", "elbow")),
            ),
        ),
    ),
    # 4. Nordic Curl (Bodyweight): kneeling with anchored ankles, curling torso up from lowered forward lean
    MovementTemplate(
        ez_id="nordicCurl",
        name="Nordic Curl",
        stance="nordic_bench",
        muscles=("Hamstrings",),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, "hip": (-6, 14), "hip_add": (-12, 8), **KNEES_OVER_TOES},
        reach={"start": {"knee": (20, 45)}, "end": {"knee": (80, 100)}},
        camera=(58.0, 16.0),
        start_pose=PoseIntent(
            joints={"hip": 6, "hip_add": -2, "knee": 34, "ankle": -6, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 36, "shoulder": 34, "shoulder_rot": 26, "elbow": 124, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.642, 0.270),
            pelvis_deg=(50.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 6, "hip_add": -2, "knee": 90, "ankle": -6, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 36, "shoulder": 34, "shoulder_rot": 26, "elbow": 124, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.787, -0.04),
            pelvis_deg=(-6.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.2, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar", "elv", "shoulder", "shoulder_rot", "elbow")),
            ),
        ),
    ),
    # 4b. Glute Ham Raise (Bodyweight): GHD bench, extended start curling upright over the dome pad
    MovementTemplate(
        ez_id="gluteHamRaise",
        name="Glute Ham Raise",
        stance="ghd_bench",
        muscles=("Hamstrings", "Gluteus Maximus", "Erector Spinae"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, "hip": (-6, 18), "hip_add": (-12, 8), **KNEES_OVER_TOES},
        reach={"start": {"knee": (14, 36)}, "end": {"knee": (80, 100)}},
        camera=(58.0, 16.0),
        start_pose=PoseIntent(
            joints={"hip": 10, "hip_add": -2, "knee": 24, "ankle": -6, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 36, "shoulder": 34, "shoulder_rot": 26, "elbow": 124, "pro_sup": 0},
            pelvis_pos_r=(0.0, 1.101, 0.305),
            pelvis_deg=(56.0, 0.0, 0.0),
        ),
        mid_pose=PoseIntent(
            joints={"hip": 10, "hip_add": -2, "knee": 57, "ankle": -6, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 36, "shoulder": 34, "shoulder_rot": 26, "elbow": 124, "pro_sup": 0},
            pelvis_pos_r=(0.0, 1.249, 0.161),
            pelvis_deg=(28.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 10, "hip_add": -2, "knee": 90, "ankle": -6, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 36, "shoulder": 34, "shoulder_rot": 26, "elbow": 124, "pro_sup": 0},
            pelvis_pos_r=(0.0, 1.307, -0.04),
            pelvis_deg=(0.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.2, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar", "elv", "shoulder", "shoulder_rot", "elbow")),
            ),
        ),
    ),
    # 5. Straight Leg Deadlift (Barbell & Dumbbell): hip hinge with near-straight knees
    MovementTemplate(
        ez_id="straightLegDeadlift",
        name="Straight Leg Deadlift",
        stance="standing_bilateral",
        muscles=("Hamstrings", "Gluteus Maximus", "Erector Spinae"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **STRAIGHT_ARMS, **KNEES_OVER_TOES, "lumbar": (-2, 10), "knee": (0, 10)},
        reach={"start": HIPS_LOCKED, "end": {"hip": (80, 112)}},
        camera=(58.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 2, "knee": 4, "ankle": 2, "neck": NEUTRAL_NECK_DEG, "elv": 45, "shoulder": 8, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.93, -0.02),
            pelvis_deg=(0.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.74, 0.11),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 94, "knee": 4, "ankle": 4, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 52, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.87, -0.26),
            pelvis_deg=(76.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.25, 0.97),
            bar_pos_r=(0.0, 0.38, 0.04),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=60.0, grip_offset=0.28, plate_count=2),
                motion=MotionPlan(mode="joint_drive", com_w=58.0, pelvis_rot_w=18.0, bar_pos_w=(12.0, 16.0, 12.0), stiff_joints=("knee", "elbow", "lumbar", "hip_add"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=20.0, sides="both", grip="pronated"),
                motion=MotionPlan(mode="joint_drive", com_w=58.0, pelvis_rot_w=18.0, stiff_joints=("knee", "elbow", "lumbar", "hip"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # --- single_leg_bridges ---
    # 1. Single Leg Bridge (straight free leg held raised)
    MovementTemplate(
        ez_id="gluteBridge",
        name="Glute Bridge",
        modifiers=("unilateral",),
        stance="floor_bridge_unilateral_l",
        muscles=("Gluteus Maximus",),
        form={**BRIDGE_FORM, "knee_r": (0, 12), "hip_r": (50, 85)},
        reach={"start": {"hip_l": (35, 75)}, "end": {"hip_l": (-5, 16), "knee_l": (75, 105)}},
        lockout_hands_under="free",
        camera=(68.0, 16.0),
        start_pose=PoseIntent(
            joints={"hip_l": 52, "knee_l": 92, "ankle_l": 4, "hip_add_l": 4, "hip_rot_l": 0, "hip_r": 65, "knee_r": 4, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, **FLOOR_ARMS_START},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 4, "knee_l": 88, "ankle_l": 2, "hip_add_l": 4, "hip_rot_l": 0, "hip_r": 65, "knee_r": 4, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, **FLOOR_ARMS_END},
            pelvis_pos_r=(0.0, 0.34, 0.04),
            pelvis_deg=(-110.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, pelvis_rot_w=36.0, stiff_joints=BRIDGE_STIFF),
            ),
        ),
    ),
    # 2. Single Leg Glute Bridge Bent Knee
    MovementTemplate(
        ez_id="gluteBridge",
        name="Glute Bridge",
        modifiers=("bentknee", "unilateral"),
        stance="floor_bridge_unilateral_l",
        muscles=("Gluteus Maximus",),
        form={**BRIDGE_FORM, "hip_r": (65, 105), "knee_r": (75, 115)},
        reach={"start": {"hip_l": (35, 75)}, "end": {"hip_l": (-5, 16), "knee_l": (75, 105)}},
        lockout_hands_under="free",
        camera=(68.0, 16.0),
        start_pose=PoseIntent(
            joints={"hip_l": 52, "knee_l": 92, "ankle_l": 4, "hip_add_l": 4, "hip_rot_l": 0, "hip_r": 82, "knee_r": 95, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, **FLOOR_ARMS_START},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 4, "knee_l": 88, "ankle_l": 2, "hip_add_l": 4, "hip_rot_l": 0, "hip_r": 82, "knee_r": 95, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, **FLOOR_ARMS_END},
            pelvis_pos_r=(0.0, 0.34, 0.04),
            pelvis_deg=(-110.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, pelvis_rot_w=36.0, stiff_joints=BRIDGE_STIFF),
            ),
        ),
    ),
    # 3. Single Leg Glute Bridge Straight Leg (free thigh aligned parallel with working thigh at lockout)
    MovementTemplate(
        ez_id="gluteBridge",
        name="Glute Bridge",
        modifiers=("straight", "unilateral"),
        stance="floor_bridge_unilateral_l",
        muscles=("Gluteus Maximus",),
        form={**BRIDGE_FORM, "knee_r": (0, 12)},
        reach={"start": {"hip_l": (35, 75), "hip_r": (20, 48)}, "end": {"hip_l": (-5, 16), "hip_r": (-5, 18), "knee_l": (75, 105)}},
        lockout_hands_under="free",
        camera=(68.0, 16.0),
        start_pose=PoseIntent(
            joints={"hip_l": 52, "knee_l": 92, "ankle_l": 4, "hip_add_l": 4, "hip_rot_l": 0, "hip_r": 36, "knee_r": 4, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, **FLOOR_ARMS_START},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 4, "knee_l": 88, "ankle_l": 2, "hip_add_l": 4, "hip_rot_l": 0, "hip_r": 6, "knee_r": 4, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, **FLOOR_ARMS_END},
            pelvis_pos_r=(0.0, 0.34, 0.04),
            pelvis_deg=(-110.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.2, symmetric=False, track_pelvis_z=True, pelvis_rot_w=36.0, stiff_joints=BRIDGE_STIFF),
            ),
        ),
    ),
    # 4. Single Leg Glute Bridge On Bench (working heel elevated on bench)
    MovementTemplate(
        ez_id="gluteBridge",
        name="Glute Bridge",
        modifiers=("bench", "unilateral"),
        stance="floor_bridge_bench_l",
        muscles=("Gluteus Maximus",),
        form={**BRIDGE_FORM, "neck": (-20, 42), "hip_l": (-10, 95), "knee_r": (0, 16), "hip_r": (45, 90)},
        reach={"start": {"hip_l": (65, 95)}, "end": {"hip_l": (-5, 16), "knee_l": (65, 100)}},
        lockout_hands_under="free",
        camera=(68.0, 16.0),
        start_pose=PoseIntent(
            joints={"hip_l": 76, "knee_l": 78, "ankle_l": 5, "hip_add_l": 0, "hip_rot_l": 0, "hip_r": 65, "knee_r": 4, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, **BENCH_ARMS_START},
            pelvis_pos_r=(0.0, 0.25, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 4, "knee_l": 74, "ankle_l": 0, "hip_add_l": 0, "hip_rot_l": 0, "hip_r": 65, "knee_r": 4, "ankle_r": 0, "neck": 35, **BENCH_ARMS_END},
            pelvis_pos_r=(0.0, 0.46, -0.05),
            pelvis_deg=(-132.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, pelvis_rot_w=60.0, duration_s=1.8, stiff_joints=BRIDGE_STIFF),
            ),
        ),
    ),
    # 5-6. Single Leg Hip Thrust: Barbell, Bodyweight
    MovementTemplate(
        ez_id="hipThrust",
        name="Hip Thrust",
        modifiers=("unilateral",),
        stance="hip_thrust_bench_unilateral_l",
        muscles=("Gluteus Maximus",),
        form=HT_FORM,
        reach={"start": {"hip_l": (50, 78)}, "end": {"hip_l": (-5, 18), "knee_l": (80, 105)}},
        camera=(54.0, 16.0),
        start_pose=PoseIntent(
            joints={"hip_l": 66, "knee_l": 94, "ankle_l": 4, "hip_r": 82, "knee_r": 98, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, "elv": 45, "shoulder": 24, "elbow": 56, "pro_sup": 65},
            pelvis_pos_r=(0.0, 0.30, 0.26),
            pelvis_deg=(-50.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.40, 0.26),
            palm_dir_r=(0.0, -0.8, 0.6),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 4, "knee_l": 88, "ankle_l": 2, "hip_r": 82, "knee_r": 98, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, "elv": 30, "shoulder": 22, "elbow": 32, "pro_sup": 65},
            pelvis_pos_r=(0.0, 0.51, 0.26),
            pelvis_deg=(-88.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.58, 0.26),
            palm_dir_r=(0.0, -0.8, 0.6),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=35.0, grip_offset=0.30, bar_mount="hip_crease", plate_count=1),
                form={**HT_FORM, "hip_r": (65, 105), "knee_r": (75, 115)},
                camera=(44.0, 16.0),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, pelvis_rot_w=36.0, stiff_joints=("hip_l", "hip_r", "knee_r", "lumbar", "lumbar_lat", "lumbar_rot")),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                form={**HT_FORM, "hip_r": (-5, 65), "knee_r": (0, 20)},
                start_override=PoseIntent(joints={"hip_r": 46, "knee_r": 4, **HT_BW_ARMS}, palm_dir_r=(0.0, -1.0, 0.0)),
                end_override=PoseIntent(joints={"hip_r": 6, "knee_r": 4, **HT_BW_ARMS}, palm_dir_r=(0.0, -1.0, 0.0)),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, pelvis_rot_w=54.0, stiff_joints=("hip_l", "hip_r", "knee_r", "lumbar", "lumbar_lat", "lumbar_rot", "shoulder", "shoulder_rot", "elv", "elbow")),
            ),
        ),
    ),
    # 7. Single Leg Hip Thrust: Leverage Machine (free leg extended parallel under belt pad at lockout)
    MovementTemplate(
        ez_id="hipThrust",
        name="Hip Thrust",
        modifiers=("unilateral",),
        stance="hip_thrust_machine_unilateral_l",
        muscles=("Gluteus Maximus",),
        form={**HT_FORM, "hip_r": (8, 60), "knee_r": (0, 20)},
        reach={"start": {"hip_l": (50, 78)}, "end": {"hip_l": (-5, 18), "hip_r": (-5, 25), "knee_l": (80, 105)}},
        camera=(60.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip_l": 66, "knee_l": 94, "ankle_l": 4, "hip_add_l": 4, "hip_rot_l": 0, "hip_r": 48, "knee_r": 4, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, **HT_MACH_ARMS},
            pelvis_pos_r=(0.0, 0.30, 0.26),
            pelvis_deg=(-50.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 4, "knee_l": 88, "ankle_l": 2, "hip_add_l": 4, "hip_rot_l": 0, "hip_r": 16, "knee_r": 4, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, **HT_MACH_ARMS},
            pelvis_pos_r=(0.0, 0.51, 0.26),
            pelvis_deg=(-88.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="hip_thrust", mass_kg=35.0, load_target="hips"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, pelvis_rot_w=36.0, stiff_joints=("hip_l", "hip_r", "knee_r", "lumbar", "lumbar_lat", "lumbar_rot")),
            ),
        ),
    ),
    # --- hip_abduction ---
    MovementTemplate(
        ez_id="hipAbductor",
        name="Hip Abductor",
        stance="standing_unilateral_l",
        muscles=("Gluteus Maximus", "Gluteus Medius"),
        # A level pelvis and upright trunk: no hip hike, no lean, the working toes pointing forward, the knees straight
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, "hip_rot_r": (-10, 10), "knee_r": (0, 10), "hip_add_l": (-6, 6), "hip_add_r": (-50, 0)},
        # The leg rises to about 40 deg from the midline; the start has it hanging by the standing leg
        reach={"start": {"hip_adduction_r": (-12, 0)}, "end": {"hip_adduction_r": (-50, -30)}},
        camera=(8.0, 12.0),
        start_pose=PoseIntent(
            joints={"hip_l": 2, "knee_l": 6, "ankle_l": 2, "neck": NEUTRAL_NECK_DEG, "hip_r": 2, "hip_add_r": -8, "hip_rot_r": 0, "knee_r": 4, "ankle_r": 0, **_HIP_ABD_ARMS},
            pelvis_pos_r=(0.05, 0.92, -0.02),
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 2, "knee_l": 6, "ankle_l": 2, "neck": NEUTRAL_NECK_DEG, "hip_r": 2, "hip_add_r": -40, "hip_rot_r": 0, "knee_r": 4, "ankle_r": 0, **_HIP_ABD_ARMS},
            pelvis_pos_r=(0.05, 0.92, -0.02),
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, com_w=68.0, pelvis_rot_w=40.0, stiff_joints=("hip_l", "knee_l", "hip_r", "knee_r", "hip_rot_r", "lumbar", "lumbar_lat", "lumbar_rot"), soft_joints=("ankle_l",)),
            ),
            VariantSpec(
                # The cuff on the far ankle runs across the front of the standing leg to a low pulley on the tower beside it
                implement=ImplementSpec(kind="cable", mass_kg=6.0, sides="right", cable_anchor_r=(0.30, 0.12, 0.10), attachment="ankle_cuff"),
                camera=(-28.0, 12.0),
                start_override=PoseIntent(joints=TOWER_ARM),
                end_override=PoseIntent(joints=TOWER_ARM),
                motion=MotionPlan(mode="joint_drive", symmetric=False, com_w=68.0, pelvis_rot_w=40.0, stiff_joints=("hip_l", "knee_l", "hip_r", "knee_r", "hip_rot_r", "lumbar", "lumbar_lat", "lumbar_rot"), soft_joints=("ankle_l",)),
            ),
        ),
    ),
    # --- hip_thrust_machine ---
    MovementTemplate(
        ez_id="hipThrust",
        name="Hip Thrust",
        stance="hip_thrust_machine",
        muscles=("Gluteus Maximus",),
        # Chin tucked, ribs down: the lockout comes from the hips, so the lower back never arches past neutral and the hips finish in line with knees and shoulders
        form={"lumbar": (-2, 18), **SQUARE, "neck": (-20, 42), **KNEES_OVER_TOES, "hip": (-30, 80)},
        reach={"end": {"hip": (-30, -4), "knee": (66, 108)}},
        camera=(60.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 66, "knee": 94, "ankle": 4, "neck": NEUTRAL_NECK_DEG, **_HIP_THRUST_ARMS},
            pelvis_pos_r=(0.0, 0.30, 0.26),
            pelvis_deg=(-50.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": -24, "knee": 82, "ankle": 2, "lumbar": 4, "neck": 28, **_HIP_THRUST_ARMS},
            pelvis_pos_r=(0.0, 0.68, 0.28),
            pelvis_deg=(-112.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="hip_thrust", mass_kg=40.0, load_target="hips"),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, pelvis_rot_w=54.0, stiff_joints=("hip", "lumbar")),
            ),
        ),
    ),
    # --- reverse_hyperextension ---
    # 1. Reverse Hyperextension (Bodyweight): prone facing down a 30-deg incline bench, hips at high edge
    MovementTemplate(
        ez_id="reverseHyperextension",
        name="Reverse Hyperextension",
        stance="reverse_hyper_incline",
        muscles=("Gluteus Maximus",),
        form={"lumbar": (-8, 8), **SQUARE, **NEUTRAL_NECK, "knee": (0, 12), "hip": (-22, 95), "hip_add": (-12, 0)},
        reach={"start": {"hip": (55, 95)}, "end": {"hip": (-22, 2)}},
        camera=(62.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 74, "hip_add": -4, "hip_rot": 0, "knee": 2, "ankle": -14, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, **BENCH_ARMS},
            pelvis_deg=(120.0, 0.0, 0.0),
            hand_pos_l_r=(0.17, 0.47, 0.388),
            hand_pos_r_r=(-0.17, 0.47, 0.388),
        ),
        end_pose=PoseIntent(
            joints={"hip": -14, "hip_add": -4, "hip_rot": 0, "knee": 2, "ankle": -14, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, **BENCH_ARMS},
            pelvis_deg=(120.0, 0.0, 0.0),
            hand_pos_l_r=(0.17, 0.47, 0.388),
            hand_pos_r_r=(-0.17, 0.47, 0.388),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.6, hand_track_w=20.0, pelvis_rot_w=40.0, stiff_joints=("hip", "hip_add", "knee", "lumbar", "elv", "shoulder", "shoulder_rot", "elbow")),
            ),
        ),
    ),
    # 2. Reverse Hyperextension (Leverage Machine): prone on Westside machine gripping front handles, pendulum below
    MovementTemplate(
        ez_id="reverseHyperextension",
        name="Reverse Hyperextension",
        stance="reverse_hyper",
        muscles=("Gluteus Maximus",),
        form={"lumbar": (-8, 8), **SQUARE, **NEUTRAL_NECK, "knee": (0, 12), "hip": (-20, 95), "hip_add": (-12, 0)},
        reach={"start": {"hip": (75, 100)}, "end": {"hip": (-20, 5)}},
        camera=(58.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 88, "hip_add": -4, "hip_rot": 0, "knee": 4, "ankle": -10, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, **MACHINE_ARMS},
            pelvis_deg=(88.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 0.94, 0.92),
            hand_pos_r_r=(-0.24, 0.94, 0.92),
        ),
        end_pose=PoseIntent(
            joints={"hip": -8, "hip_add": -4, "hip_rot": 0, "knee": 4, "ankle": -10, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, **MACHINE_ARMS},
            pelvis_deg=(88.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 0.94, 0.92),
            hand_pos_r_r=(-0.24, 0.94, 0.92),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="reverse_hyper", mass_kg=20.0, load_target="ankles", load_dir_r=(0.0, -1.0, 0.0)),
                motion=MotionPlan(mode="joint_drive", duration_s=1.95, hand_track_w=20.0, pelvis_rot_w=40.0, stiff_joints=("hip_add", "knee", "lumbar", "elv", "shoulder", "shoulder_rot", "elbow")),
            ),
        ),
    ),
    # --- kettlebell_lower ---
    # 1. Kettlebell Deadlift (two hands on single bell between feet)
    MovementTemplate(
        ez_id="deadlift",
        name="Deadlift",
        stance="standing_squat",
        muscles=("Gluteus Maximus", "Hamstrings", "Erector Spinae"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **STRAIGHT_ARMS, **SHOULDERS_OVER_BAR, **KNEES_OVER_TOES},
        reach={"start": {"hip": (90, 130), "knee": (55, 98)}, "end": STANDING_LOCKOUT},
        camera=(54.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip": 116, "hip_add": -10, "hip_rot": -10, "knee": 78, "ankle": 14, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 52, "shoulder_rot": 0, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.62, -0.26),
            pelvis_deg=(50.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.67, 0.74),
            bar_pos_r=(0.0, KB_BELL_RADIUS, 0.04),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 4, "hip_add": -10, "hip_rot": -10, "knee": 4, "ankle": 2, "neck": NEUTRAL_NECK_DEG, "elv": 60, "shoulder": 14, "shoulder_rot": 0, "elbow": 4, "pro_sup": 75, "girdle_pro": 0},
            pelvis_pos_r=(0.0, 0.92, -0.02),
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
            bar_pos_r=(0.0, 0.56, 0.11),
            palm_dir_r=(0.0, -0.25, -0.97),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="kettlebell", mass_kg=24.0, sides="two_hand", grip="pronated", grip_offset=0.042),
                motion=MotionPlan(mode="deadlift_floor", duration_s=1.85, com_w=64.0, pelvis_rot_w=14.0, bar_pos_w=(14.0, 26.0, 14.0), stiff_joints=("elbow", "lumbar"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 2. Kettlebell Front Squat (double kettlebells in front rack)
    MovementTemplate(
        ez_id="frontSquat",
        name="Front Squat",
        stance="standing_squat",
        muscles=("Quadriceps", "Gluteus Maximus", "Abs"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES, "wrist_dev": (-12, 12)},
        reach={"start": STANDING_LOCKOUT, "end": PARALLEL_DEPTH},
        camera=(46.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip": 6, "hip_add": -10, "hip_rot": -10, "knee": 6, "neck": NEUTRAL_NECK_DEG, "elv": 50, "shoulder": 38, "shoulder_rot": 8, "elbow": 118, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.92, -0.02),
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, 0.08),
        ),
        end_pose=PoseIntent(
            joints={"hip": 104, "hip_add": -22, "hip_rot": -15, "knee": 110, "ankle": 26, "neck": NEUTRAL_NECK_DEG, "elv": 50, "shoulder": 42, "shoulder_rot": 8, "elbow": 118, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.54, -0.18),
            pelvis_deg=(16.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.93, 0.36),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="kettlebell", mass_kg=16.0, sides="both", grip="neutral", bar_mount="front_shelf"),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, com_w=58.0, pelvis_rot_w=10.0, stiff_joints=("knee", "hip", "shoulder", "shoulder_rot", "elv", "elbow", "pro_sup", "wrist_dev"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 3. Kettlebell Goblet Squat (single bell held by horns at chest)
    MovementTemplate(
        ez_id="gobletSquat",
        name="Goblet Squat",
        stance="standing_squat",
        muscles=("Quadriceps", "Gluteus Maximus", "Abs"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES, "wrist_dev": (-12, 12)},
        reach={"start": STANDING_LOCKOUT, "end": PARALLEL_DEPTH},
        camera=(44.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip": 6, "hip_add": -10, "hip_rot": -12, "knee": 5, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 14, "shoulder_rot": 0, "elbow": 124, "pro_sup": 0},
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, 0.09),
            hand_pos_l_r=(KB_HORN_MID_X, 1.25, 0.19),
            hand_pos_r_r=(-KB_HORN_MID_X, 1.25, 0.19),
        ),
        end_pose=PoseIntent(
            joints={"hip": 108, "hip_add": -26, "hip_rot": -20, "knee": 114, "ankle": 26, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 22, "shoulder_rot": 0, "elbow": 126, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.52, -0.18),
            pelvis_deg=(18.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.90, 0.44),
            hand_pos_l_r=(KB_HORN_MID_X, 0.80, 0.16),
            hand_pos_r_r=(-KB_HORN_MID_X, 0.80, 0.16),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="kettlebell", mass_kg=20.0, sides="goblet", grip="neutral"),
                motion=MotionPlan(track_pelvis_z=True, hand_track_w=16.0, com_w=56.0, pelvis_rot_w=10.0, stiff_joints=("knee", "hip"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 4. Kettlebell Swing (two hands on single bell, hinge backswing to chest-height float)
    MovementTemplate(
        ez_id="kettlebellSwing",
        name="Kettlebell Swing",
        stance="standing_squat",
        muscles=("Gluteus Maximus", "Hamstrings", "Anterior Deltoid"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES, **STRAIGHT_ARMS, "knee": (0, 50)},
        reach={"start": {"hip": (80, 115)}, "end": {**STANDING_LOCKOUT, "shoulder_elv": (65, 105)}},
        camera=(56.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 98, "hip_add": -10, "hip_rot": -10, "knee": 38, "ankle": 12, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 48, "shoulder_rot": 0, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.74, -0.18),
            pelvis_deg=(50.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.56, 0.83),
            bar_pos_r=(0.0, 0.34, 0.03),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 2, "hip_add": -10, "hip_rot": -10, "knee": 4, "neck": NEUTRAL_NECK_DEG, "elv": 80, "shoulder": 76, "shoulder_rot": 0, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.94, -0.08),
            pelvis_deg=(-4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, -0.09),
            bar_pos_r=(0.0, 1.12, 0.44),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="kettlebell", mass_kg=16.0, sides="two_hand", grip="pronated", grip_offset=0.042),
                motion=MotionPlan(mode="joint_drive", duration_s=2.0, com_w=72.0, pelvis_rot_w=16.0, stiff_joints=("elbow", "lumbar", "hip", "knee"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 5. Kettlebell Pistol Squat (single bell held goblet-style as counterbalance)
    MovementTemplate(
        ez_id="pistolSquat",
        name="Pistol Squat",
        stance="standing_pistol_l",
        muscles=("Gluteus Maximus", "Quadriceps"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES, "knee_r": (0, 12), "wrist_dev": (-12, 12)},
        reach={"start": {"hip_l": (-5, 20), "knee_l": (0, 20)}, "end": {"hip_l": (110, 135), "knee_l": (98, 125), "hip_r": (95, 130)}},
        camera=(78.0, 12.0),
        start_pose=PoseIntent(
            joints={"hip_l": 2, "knee_l": 4, "ankle_l": 0, "hip_r": 84, "knee_r": 4, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 36, "shoulder_rot": 0, "elbow": 90, "pro_sup": 0},
            pelvis_pos_r=(0.06, 0.94, -0.03),
            pelvis_deg=(-2.0, 0.0, 0.0),
            hand_pos_l_r=(0.06 + KB_HORN_MID_X, 1.31, 0.35),
            hand_pos_r_r=(0.06 - KB_HORN_MID_X, 1.31, 0.35),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 128, "knee_l": 122, "ankle_l": 30, "hip_r": 104, "knee_r": 4, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 66, "shoulder_rot": 0, "elbow": 86, "pro_sup": 0},
            pelvis_pos_r=(0.06, 0.30, -0.20),
            pelvis_deg=(48.0, 0.0, 0.0),
            hand_pos_l_r=(0.06 + KB_HORN_MID_X, 0.72, 0.36),
            hand_pos_r_r=(0.06 - KB_HORN_MID_X, 0.72, 0.36),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="kettlebell", mass_kg=10.0, sides="goblet", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.3, symmetric=False, track_pelvis_z=True, hand_track_w=16.0, com_w=300.0, pelvis_rot_w=32.0, stiff_joints=("hip_l", "knee_l", "ankle_l", "hip_r", "knee_r", "ankle_r", "lumbar", "lumbar_lat", "lumbar_rot", "shoulder", "elv", "elbow")),
            ),
        ),
    ),
    # 6. Kettlebell Reverse Lunge (goblet hold at chest)
    MovementTemplate(
        ez_id="reverseLunge",
        name="Reverse Lunge",
        stance="split_floor_l",
        muscles=("Quadriceps", "Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES},
        reach={"start": {"knee_l": (0, 35), "knee_r": (0, 35)}, "end": {"hip_l": (75, 118), "knee_l": (72, 118), "knee_r": (80, 118)}},
        camera=(56.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip_l": 26, "knee_l": 26, "hip_r": -16, "knee_r": 26, "ankle_r": 18, "mtp_angle_r": -22, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 18, "shoulder_rot": 0, "elbow": 134, "pro_sup": 0},
            pelvis_pos_r=(0.02, 0.81, 0.0),
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.996, 0.08),
            hand_pos_l_r=(KB_HORN_MID_X, 1.22, 0.18),
            hand_pos_r_r=(-KB_HORN_MID_X, 1.22, 0.18),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 102, "knee_l": 102, "ankle_l": 18, "hip_r": -6, "knee_r": 102, "ankle_r": 30, "mtp_angle_r": -30, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 22, "shoulder_rot": 0, "elbow": 132, "pro_sup": 0},
            pelvis_pos_r=(0.02, 0.47, 0.08),
            pelvis_deg=(8.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.99, 0.14),
            hand_pos_l_r=(KB_HORN_MID_X, 0.89, 0.26),
            hand_pos_r_r=(-KB_HORN_MID_X, 0.89, 0.26),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="kettlebell", mass_kg=16.0, sides="goblet", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, hand_track_w=16.0, com_w=54.0, pelvis_rot_w=32.0, stiff_joints=("knee_l", "hip_l", "knee_r", "hip_r", "lumbar"), soft_joints=("ankle_l", "ankle_r")),
            ),
        ),
    ),
    # 7. Kettlebell Split Squat (pair of kettlebells hanging at sides)
    MovementTemplate(
        ez_id="splitSquat",
        name="Split Squat",
        stance="split_floor_l",
        muscles=("Quadriceps", "Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES, **STRAIGHT_ARMS},
        reach={"start": {"knee_l": (0, 35), "knee_r": (0, 35)}, "end": {"hip_l": (75, 118), "knee_l": (80, 118), "knee_r": (80, 118)}},
        camera=(56.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip_l": 28, "knee_l": 26, "hip_r": -18, "knee_r": 28, "ankle_r": 20, "mtp_angle_r": -24, "hip_rot_r": 0, "neck": NEUTRAL_NECK_DEG, "elv": 30, "shoulder": 22, "shoulder_rot": 0, "elbow": 5, "pro_sup": 0},
            pelvis_pos_r=(0.02, 0.80, 0.0),
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, 0.09),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 102, "knee_l": 102, "ankle_l": 18, "hip_r": -6, "knee_r": 102, "ankle_r": 30, "mtp_angle_r": -30, "hip_rot_r": 0, "neck": NEUTRAL_NECK_DEG, "elv": 30, "shoulder": 22, "shoulder_rot": 0, "elbow": 5, "pro_sup": 0},
            pelvis_pos_r=(0.02, 0.47, 0.08),
            pelvis_deg=(8.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.99, 0.14),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="kettlebell", mass_kg=16.0, sides="both", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, com_w=48.0, pelvis_rot_w=16.0, stiff_joints=("knee_l", "hip_l", "knee_r", "hip_r", "shoulder", "shoulder_rot", "elv", "elbow"), soft_joints=("ankle_l", "ankle_r")),
            ),
        ),
    ),
    # 8. Kettlebell Straight Leg Deadlift (two hands on single bell in front of thighs/shins)
    MovementTemplate(
        ez_id="straightLegDeadlift",
        name="Straight Leg Deadlift",
        stance="standing_bilateral",
        muscles=("Hamstrings", "Gluteus Maximus", "Erector Spinae"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **STRAIGHT_ARMS, "lumbar": (-2, 10), "knee": (0, 14)},
        reach={"start": HIPS_LOCKED, "end": {"hip": (75, 110)}},
        camera=(58.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 8, "knee": 4, "ankle": 0, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 18, "shoulder_rot": 0, "elbow": 4, "pro_sup": 75, "girdle_pro": 0},
            pelvis_pos_r=(0.0, 0.92, -0.05),
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.996, 0.08),
            bar_pos_r=(0.0, 0.57, 0.16),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 92, "knee": 6, "ankle": 2, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 50, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.86, -0.27),
            pelvis_deg=(74.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.28, 0.96),
            bar_pos_r=(0.0, 0.34, 0.04),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="kettlebell", mass_kg=20.0, sides="two_hand", grip="pronated", grip_offset=0.042),
                motion=MotionPlan(mode="joint_drive", com_w=72.0, pelvis_rot_w=20.0, stiff_joints=("knee", "elbow", "lumbar"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # --- kettlebell_swing ---
    MovementTemplate(
        ez_id="kettlebellSwing",
        name="Kettlebell Swing",
        stance="standing_squat",
        muscles=("Gluteus Maximus", "Hamstrings", "Anterior Deltoid"),
        # A hinge, not a squat: shins near vertical, knees soft, the arms hooks
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES, **STRAIGHT_ARMS, "knee": (0, 50)},
        reach={"end": HIPS_LOCKED},
        camera=(56.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 98, "hip_add": -10, "hip_rot": -10, "knee": 42, "ankle": 12, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 50, "shoulder_rot": 0, "elbow": 4, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.74, -0.22),
            pelvis_deg=(50.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.56, 0.83),
            hand_pos_l_r=(0.07, 0.48, 0.0),
            hand_pos_r_r=(-0.07, 0.48, 0.0),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        # Standing plank, the bell floating at chest height on straight arms
        end_pose=PoseIntent(
            joints={"hip": 2, "hip_add": -10, "hip_rot": -10, "knee": 4, "neck": NEUTRAL_NECK_DEG, "elv": 80, "shoulder": 85, "shoulder_rot": 0, "elbow": 4, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.94, -0.08),
            pelvis_deg=(-4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, -0.09),
            hand_pos_l_r=(0.07, 1.30, 0.60),
            hand_pos_r_r=(-0.07, 1.30, 0.60),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=16.0, sides="goblet", grip="neutral", handle_line="arm_out"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.0, com_w=60.0, pelvis_rot_w=16.0, hand_track_w=16.0, stiff_joints=("elbow", "lumbar", "hip", "knee"), soft_joints=("ankle",)),
            ),
        ),
    ),
]
