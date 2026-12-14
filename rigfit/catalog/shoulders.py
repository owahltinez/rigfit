"""Overhead press, lateral/front/rear raise, shrug, and upper kettlebell/band MovementTemplates."""

from __future__ import annotations

from rigfit.catalog.form_rules import (
    BENCH_SPINE,
    DEAD_HANG,
    KNEES_OVER_TOES,
    LOCKED_ELBOWS,
    NEUTRAL_NECK,
    NEUTRAL_NECK_DEG,
    NEUTRAL_SPINE,
    NEUTRAL_SPINE_UNILATERAL,
    NEUTRAL_WRIST,
    NO_BODY_ENGLISH,
    OVERHEAD_BAR_PALM,
    PARALLEL_DEPTH,
    SEATED_SPINE,
    SHOULDERS_OVER_BAR,
    SOFT_ELBOWS,
    SQUARE,
    SQUARE_UNILATERAL,
    STANDING_LOCKOUT,
    STRAIGHT_ARMS,
)
from rigfit.equipment import KB_HORN_MID_X
from rigfit.recipes import (
    ImplementSpec,
    MotionPlan,
    MovementTemplate,
    PoseIntent,
    VariantSpec,
)

# Dip: a quarter squat, the torso upright; the lockout stands tall with the arms vertical
DIP = {"hip": 30, "hip_add": -6, "hip_rot": -8, "knee": 48, "ankle": 14}

STAND = {"hip": 2, "hip_add": -4, "hip_rot": -4, "knee": 4}

SHRUG_FORM = {
    **NEUTRAL_NECK,
    **NEUTRAL_WRIST,
    **NEUTRAL_SPINE,
    **NO_BODY_ENGLISH,
    **KNEES_OVER_TOES,
    **STRAIGHT_ARMS,
    "girdle_elv": (-3, 25),
    "shoulder": (0, 24),
}

SHRUG_REACH = {"start": {"girdle_elevation": (-3, 4)}, "end": {"girdle_elevation": (16, 26)}}

SHOULDER_TEMPLATES: list[MovementTemplate] = [
    # --- shoulders ---
    # 1. Lateral Raise: DB bilateral + Cable unilateral with slight athletic forward torso lean
    MovementTemplate(
        ez_id="lateralRaise",
        name="Lateral Raise",
        stance="standing_bilateral",
        muscles=("Lateral Deltoid",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, "hip": (6, 26), "knee": (4, 22), "shoulder": (0, 95)},
        # Shoulder height in the scapular plane, about 30 deg ahead of the frontal plane
        reach={"end": {"shoulder_elv": (80, 95), "elv_angle": (20, 40)}},
        camera=(32.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 16, "knee": 12, "elv": 24, "shoulder": 14, "shoulder_rot": 0, "elbow": 16, "pro_sup": 20, "wrist_flex": 0},
            pelvis_deg=(14.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.97, 0.24),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 16, "knee": 12, "elv": 30, "shoulder": 90, "shoulder_rot": 0, "elbow": 16, "pro_sup": 30, "wrist_flex": 0},
            pelvis_deg=(14.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.97, 0.24),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=8.0, sides="both", grip="pronated"),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "shoulder", "elbow", "lumbar"), soft_joints=("ankle",)),
                form=SOFT_ELBOWS,
            ),
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=7.0, sides="left", grip="neutral", cable_anchor_r=(-0.55, 0.25, 0.08), attachment="handle"),
                # The free hand holds the tower beside the lifter
                start_override=PoseIntent(
                    joints={"hip": 4, "knee": 6, "shoulder_l": 14, "elbow_l": 14, "elv_r": 0, "shoulder_r": 50, "shoulder_rot_r": -40, "elbow_r": 30, "pro_sup_r": 0},
                    pelvis_deg=(2.0, 0.0, 0.0),
                    torso_dir_r=(0.0, 0.998, 0.04),
                ),
                end_override=PoseIntent(
                    joints={"hip": 4, "knee": 6, "shoulder_l": 90, "elbow_l": 14, "elv_r": 0, "shoulder_r": 50, "shoulder_rot_r": -40, "elbow_r": 30, "pro_sup_r": 0},
                    pelvis_deg=(2.0, 0.0, 0.0),
                    torso_dir_r=(0.0, 0.998, 0.04),
                ),
                motion=MotionPlan(mode="joint_drive", symmetric=False, com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "shoulder_l", "elbow_l", "lumbar"), soft_joints=("ankle",)),
                form={**NO_BODY_ENGLISH, **SQUARE_UNILATERAL, "elbow_l": SOFT_ELBOWS["elbow"]},
            ),
        ),
    ),
    # 2. Front Raise: DB + BB
    MovementTemplate(
        ez_id="frontRaise",
        name="Front Raise",
        stance="standing_bilateral",
        muscles=("Anterior Deltoid",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, **SOFT_ELBOWS, "elv": (65, 100), "shoulder": (0, 100)},
        reach={"start": {"shoulder_elv": (0, 22)}, "end": {"shoulder_elv": (80, 100)}},
        camera=(54.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 6, "elv": 82, "shoulder": 10, "shoulder_rot": 0, "elbow": 12, "pro_sup": 70, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.77, 0.10),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 6, "elv": 84, "shoulder": 92, "shoulder_rot": 0, "elbow": 12, "pro_sup": 70, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.38, 0.48),
            palm_dir_r=(0.0, -0.95, -0.30),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=8.0, sides="both", grip="pronated"),
                start_override=PoseIntent(joints={"shoulder_rot": 30, "pro_sup": 80}),
                end_override=PoseIntent(joints={"shoulder_rot": 30, "pro_sup": 80}),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "shoulder", "shoulder_rot", "elbow", "pro_sup", "lumbar"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=16.0, grip_offset=0.22, plate_count=1),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, bar_pos_w=(12.0, 22.0, 16.0), stiff_joints=("knee", "hip", "elbow", "lumbar"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                # Facing away from the low pulley, the cable runs back between the legs
                implement=ImplementSpec(kind="cable", mass_kg=12.0, grip="pronated", grip_offset=0.22, cable_anchor_r=(0.0, 0.16, -0.62), attachment="straight_bar"),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, bar_pos_w=(12.0, 22.0, 16.0), stiff_joints=("knee", "hip", "elbow", "lumbar"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 3. Reverse Fly: DB chest-supported prone on incline bench + Leverage Machine seated
    MovementTemplate(
        ez_id="reverseFly",
        name="Reverse Fly",
        stance="prone_incline_bench",
        muscles=("Posterior Deltoid", "Trapezius"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **SOFT_ELBOWS},
        reach={"start": {"elv_angle": (48, 95)}, "end": {"elv_angle": (-25, 10), "shoulder_elv": (75, 98)}},
        camera=(44.0, 18.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -28, "knee": 25, "lumbar": 0, "elv": 56, "shoulder": 56, "shoulder_rot": 0, "elbow": 18, "pro_sup": 0},
            pelvis_deg=(56.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -28, "knee": 25, "lumbar": 0, "elv": -12, "shoulder": 86, "shoulder_rot": -28, "elbow": 18, "pro_sup": 0},
            pelvis_deg=(56.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=6.0, sides="both", grip="neutral"),
                start_override=PoseIntent(joints={"wrist_flex": 0, "wrist_dev": 0}),
                end_override=PoseIntent(joints={"wrist_flex": 0, "wrist_dev": 0}),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=26.0, stiff_joints=("hip_add", "lumbar", "shoulder", "shoulder_rot", "elv", "elbow", "pro_sup", "wrist_flex", "wrist_dev")),
            ),
            VariantSpec(
                stance="seated_chest_pad",
                implement=ImplementSpec(
                    kind="machine", machine_kind="reverse_fly", mass_kg=22.0, load_target="hands", load_dir_r=(0.0, 0.0, 1.0),
                    lever_pivot_r=(0.199, 1.86, 0.04), lever_axis_r=(0.0, 1.0, 0.0),
                ),
                camera=(64.0, 20.0),
                # Handles swing in the horizontal plane while staying vertical around the lever axis
                start_override=PoseIntent(
                    joints={"neck": NEUTRAL_NECK_DEG, "hip": 86, "hip_add": -14, "knee": 88, "ankle": 0, "lumbar": 0, "elv": 82, "shoulder": 86, "shoulder_rot": 0, "elbow": 18, "pro_sup": 0},
                    pelvis_pos_r=(0.0, 0.53, 0.0),
                    pelvis_deg=(4.0, 0.0, 0.0),
                    torso_dir_r=(0.0, 0.995, 0.07),
                ),
                end_override=PoseIntent(
                    joints={"neck": NEUTRAL_NECK_DEG, "hip": 86, "hip_add": -14, "knee": 88, "ankle": 0, "lumbar": 0, "elv": -16, "shoulder": 86, "shoulder_rot": -78, "elbow": 18, "pro_sup": 0},
                    pelvis_pos_r=(0.0, 0.53, 0.0),
                    pelvis_deg=(4.0, 0.0, 0.0),
                    torso_dir_r=(0.0, 0.995, 0.07),
                ),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=26.0, stiff_joints=("hip", "hip_add", "knee", "lumbar", "elbow", "shoulder", "shoulder_rot")),
                form={**KNEES_OVER_TOES, "hip": (76, 96)},
            ),
        ),
    ),
    # 4. Behind The Neck Press: BB standing + Smith seated, bar from the upper traps
    MovementTemplate(
        ez_id="behindTheNeckPress",
        name="Behind The Neck Press",
        stance="standing_bilateral",
        muscles=("Anterior Deltoid", "Lateral Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES},
        reach={"end": LOCKED_ELBOWS},
        camera=(52.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "elv": -4, "shoulder": 44, "shoulder_rot": -86, "elbow": 118, "pro_sup": 60, "wrist_flex": -22, "wrist_dev": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
            bar_pos_r=(0.0, 1.44, -0.14),
            palm_dir_r=(0.0, 0.72, 0.69),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "elv": 16, "shoulder": 170, "shoulder_rot": -52, "elbow": 5, "pro_sup": 65, "wrist_flex": -32, "wrist_dev": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
            bar_pos_r=(0.0, 2.08, -0.06),
            palm_dir_r=(0.0, 0.78, 0.62),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=30.0, grip_offset=0.40, plate_count=1, bar_mount="back_shelf", end_bar_mount="hands"),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, bar_pos_w=(14.0, 24.0, 18.0), stiff_joints=("knee", "hip", "lumbar", "neck", "elv", "shoulder", "shoulder_rot", "elbow", "wrist_dev"), soft_joints=("ankle",)),
                form=OVERHEAD_BAR_PALM,
            ),
            VariantSpec(
                stance="seated_btn",
                implement=ImplementSpec(kind="smith", mass_kg=40.0, grip_offset=0.44),
                start_override=PoseIntent(joints={"hip": 86, "knee": 88, "lumbar": 0, "elv": -16, "shoulder": 54, "shoulder_rot": -88, "elbow": 122, "pro_sup": 20, "wrist_dev": 0}, pelvis_deg=(0.0, 0.0, 0.0), torso_dir_r=(0.0, 1.0, 0.02), bar_pos_r=(0.0, 1.14, -0.07), palm_dir_r=(0.0, 0.45, 0.89)),
                end_override=PoseIntent(joints={"hip": 86, "knee": 88, "lumbar": 0, "elv": 14, "shoulder": 168, "shoulder_rot": -52, "elbow": 6, "pro_sup": 20, "wrist_dev": 0}, pelvis_deg=(0.0, 0.0, 0.0), torso_dir_r=(0.0, 1.0, 0.02), bar_pos_r=(0.0, 1.74, -0.07), palm_dir_r=(0.0, 0.45, 0.89)),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=28.0, bar_pos_w=(14.0, 28.0, 22.0), stiff_joints=("hip", "knee", "lumbar", "neck", "elv", "shoulder", "shoulder_rot", "elbow", "wrist_dev")),
                form={**OVERHEAD_BAR_PALM, "hip": (74, 102), "knee": (75, 105)},
            ),
        ),
    ),
    # 5. Around The World: DB on a flat bench, straight arms from the hips overhead
    MovementTemplate(
        ez_id="aroundTheWorld",
        name="Around The World",
        stance="supine_bench",
        muscles=("Anterior Deltoid", "Pectoralis Major"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, **SOFT_ELBOWS},
        reach={"start": {"shoulder_elv": (0, 45)}, "end": {"shoulder_elv": (130, 175)}},
        camera=(85.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": -30, "shoulder": 32, "shoulder_rot": -20, "elbow": 18, "pro_sup": -50},
            pelvis_pos_r=(0.0, 0.56, 0.24),
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.26, 0.52, 0.12),
            hand_pos_r_r=(-0.26, 0.52, 0.12),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": 88, "shoulder": 150, "shoulder_rot": -6, "elbow": 16, "pro_sup": 18},
            pelvis_pos_r=(0.0, 0.56, 0.24),
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.18, 0.62, -0.80),
            hand_pos_r_r=(-0.18, 0.62, -0.80),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=5.0, sides="both", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=18.0, stiff_joints=("elbow", "lumbar", "hip", "knee", "pro_sup")),
            ),
        ),
    ),
    # --- shoulder_press_variants ---
    # Smith press seated upright: bar from the collarbones, forearms vertical under it, to a lockout over the crown
    MovementTemplate(
        ez_id="shoulderPress",
        name="Shoulder Press",
        stance="seated_upright",
        muscles=("Anterior Deltoid", "Lateral Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_SPINE, **KNEES_OVER_TOES, **OVERHEAD_BAR_PALM},
        reach={"start": {"elbow": (130, 150)}, "end": LOCKED_ELBOWS},
        camera=(50.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 82, "knee": 88, "lumbar": 0, "elv": 60, "shoulder": 30, "shoulder_rot": -30, "elbow": 149, "pro_sup": 70},
            pelvis_deg=(-10.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.13, 0.23),
            palm_dir_r=(0.0, 0.60, 0.80),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 82, "knee": 88, "lumbar": 0, "elv": 50, "shoulder": 172, "shoulder_rot": -25, "elbow": 6, "pro_sup": 70},
            pelvis_deg=(-10.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.70, 0.07),
            palm_dir_r=(0.0, 0.60, 0.80),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="smith", mass_kg=40.0, grip_offset=0.29, plate_count=1),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=24.0, bar_pos_w=(14.0, 24.0, 18.0), stiff_joints=("hip", "knee", "lumbar", "elbow")),
            ),
        ),
    ),
    # Parallel grip: palms face each other, elbows a little forward of the frontal plane
    MovementTemplate(
        ez_id="shoulderPressParallelGrip",
        name="Shoulder Press Parallel Grip",
        stance="seated_upright",
        muscles=("Anterior Deltoid", "Lateral Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES},
        reach={"start": {"elbow": (95, 130), "shoulder_elv": (40, 78)}, "end": LOCKED_ELBOWS},
        camera=(36.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 82, "knee": 88, "lumbar": 0, "elv": 72, "shoulder": 48, "shoulder_rot": -10, "elbow": 118, "pro_sup": 0},
            pelvis_deg=(-10.0, 0.0, 0.0),
            forearms_vertical=True,
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 82, "knee": 88, "lumbar": 0, "elv": 54, "shoulder": 166, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0},
            pelvis_deg=(-10.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=16.0, sides="both", grip="neutral", handle_line="sagittal"),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=26.0, stiff_joints=("hip", "knee", "lumbar", "shoulder", "elbow", "pro_sup")),
            ),
        ),
    ),
    # Seated front raise: back on the pad, arms from the thighs to shoulder height, never past it
    MovementTemplate(
        ez_id="seatedFrontRaise",
        name="Seated Front Raise",
        stance="seated_upright",
        muscles=("Anterior Deltoid",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **SEATED_SPINE, **KNEES_OVER_TOES, **SOFT_ELBOWS, "shoulder": (0, 100)},
        reach={"start": {"shoulder_elv": (0, 26)}, "end": {"shoulder_elv": (80, 100)}},
        camera=(54.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 82, "knee": 88, "lumbar": 0, "elv": 68, "shoulder": 22, "shoulder_rot": 26, "elbow": 14, "pro_sup": 78, "wrist_flex": 0},
            pelvis_deg=(-10.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 82, "knee": 88, "lumbar": 0, "elv": 84, "shoulder": 92, "shoulder_rot": 30, "elbow": 14, "pro_sup": 80, "wrist_flex": 0},
            pelvis_deg=(-10.0, 0.0, 0.0),
            palm_dir_r=(0.0, -0.95, -0.30),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=8.0, sides="both", grip="pronated"),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=26.0, stiff_joints=("hip", "knee", "lumbar", "elv", "shoulder", "shoulder_rot", "elbow", "pro_sup")),
            ),
        ),
    ),
    # Standing cable press between two low pulleys: neutral handles from shoulder height to overhead
    MovementTemplate(
        ez_id="shoulderPress",
        name="Shoulder Press",
        stance="standing_bilateral",
        muscles=("Anterior Deltoid", "Lateral Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES},
        reach={"start": {"elbow": (90, 125)}, "end": LOCKED_ELBOWS},
        camera=(40.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "elv": 50, "shoulder": 60, "shoulder_rot": -30, "elbow": 106, "pro_sup": 10, "wrist_flex": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            forearms_vertical=True,
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "elv": 50, "shoulder": 170, "shoulder_rot": -20, "elbow": 8, "pro_sup": 10, "wrist_flex": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=8.0, grip="neutral", cable_anchor_r=(0.40, 0.15, -0.30), dual_pulley=True, attachment="handle"),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # Dumbbell snatch: from the hang at mid-shin to a one-armed lockout overhead, the free arm out for balance
    MovementTemplate(
        ez_id="snatch",
        name="Snatch",
        stance="standing_bilateral",
        muscles=("Anterior Deltoid", "Erector Spinae", "Gluteus Maximus", "Quadriceps"),
        form={**NEUTRAL_NECK, **NEUTRAL_SPINE_UNILATERAL, **KNEES_OVER_TOES, "wrist_flex_r": NEUTRAL_WRIST["wrist_flex"]},
        reach={"end": {"elbow_r": LOCKED_ELBOWS["elbow"], "shoulder_elv_r": (150, 180)}},
        camera=(48.0, 14.0),
        start_pose=PoseIntent(
            joints={
                "hip": 98, "knee": 54, "ankle": 14, "neck": NEUTRAL_NECK_DEG,
                "elv_r": 78, "shoulder_r": 48, "shoulder_rot_r": 0, "elbow_r": 4, "pro_sup_r": 0,
                "elv_l": 30, "shoulder_l": 35, "shoulder_rot_l": 0, "elbow_l": 15, "pro_sup_l": 0,
            },
            pelvis_pos_r=(0.0, 0.72, -0.22),
            pelvis_deg=(50.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.56, 0.83),
        ),
        end_pose=PoseIntent(
            joints={
                "hip": 2, "knee": 4, "neck": NEUTRAL_NECK_DEG,
                "elv_r": 50, "shoulder_r": 172, "shoulder_rot_r": -20, "elbow_r": 6, "pro_sup_r": 20,
                "elv_l": 0, "shoulder_l": 45, "shoulder_rot_l": 0, "elbow_l": 10, "pro_sup_l": 0,
            },
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=6.0, sides="right", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, duration_s=1.85, com_w=60.0, pelvis_rot_w=20.0, stiff_joints=("elbow_r", "lumbar", "hip", "knee"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # --- push_press ---
    MovementTemplate(
        ez_id="pushPress",
        name="Push Press",
        stance="standing_bilateral",
        muscles=("Anterior Deltoid", "Triceps Brachii", "Quadriceps"),
        form={**NEUTRAL_NECK, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "hip": (-5, 40), "knee": (0, 55)},
        reach={"start": {"knee": (35, 55), "hip": (20, 40)}, "end": LOCKED_ELBOWS},
        camera=(42.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, **DIP, "elv": 76, "shoulder": 44, "shoulder_rot": -10, "elbow": 118, "pro_sup": 70},
            pelvis_deg=(14.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.04),
            bar_pos_r=(0.0, 1.30, 0.115),
            palm_dir_r=(0.0, 0.60, 0.80),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, **STAND, "elv": 70, "shoulder": 166, "shoulder_rot": -18, "elbow": 6, "pro_sup": 70},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 2.06, -0.02),
            palm_dir_r=(0.0, 0.60, 0.80),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=45.0, grip_offset=0.29, plate_count=1),
                motion=MotionPlan(mode="ohp_clear_face", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("hip", "lumbar"), soft_joints=("ankle",)),
                form=OVERHEAD_BAR_PALM,
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=16.0, sides="both", grip="neutral", handle_line="sagittal"),
                start_override=PoseIntent(
                    joints={"elv": 74, "shoulder": 36, "shoulder_rot": -6, "elbow": 128, "pro_sup": 0, "wrist_flex": 0},
                    palm_dir_r=(-1.0, 0.0, 0.0),
                ),
                end_override=PoseIntent(
                    joints={"elv": 72, "shoulder": 170, "shoulder_rot": -10, "elbow": 6, "pro_sup": 0, "wrist_flex": 0},
                    palm_dir_r=(-1.0, 0.0, 0.0),
                ),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("hip", "lumbar", "elv", "shoulder", "shoulder_rot", "elbow", "pro_sup"), soft_joints=("ankle",)),
                form=NEUTRAL_WRIST,
            ),
        ),
    ),
    # Thruster: a front squat from the rack drives straight into an overhead press
    MovementTemplate(
        ez_id="thruster",
        name="Thruster",
        stance="standing_bilateral",
        muscles=("Anterior Deltoid", "Gluteus Maximus", "Quadriceps"),
        form={**NEUTRAL_NECK, **NEUTRAL_SPINE, **KNEES_OVER_TOES, **OVERHEAD_BAR_PALM},
        reach={"start": PARALLEL_DEPTH, "end": {**LOCKED_ELBOWS, **STANDING_LOCKOUT}},
        camera=(42.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 104, "hip_add": -18, "hip_rot": -15, "knee": 110, "ankle": 26, "elv": 80, "shoulder": 86, "shoulder_rot": -12, "elbow": 120, "pro_sup": 65},
            pelvis_pos_r=(0.0, 0.54, -0.18),
            pelvis_deg=(16.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.93, 0.36),
            bar_pos_r=(0.0, 0.96, 0.08),
            palm_dir_r=(0.0, 0.60, 0.80),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, **STAND, "elv": 70, "shoulder": 166, "shoulder_rot": -18, "elbow": 6, "pro_sup": 70},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 2.06, -0.02),
            palm_dir_r=(0.0, 0.60, 0.80),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=45.0, grip_offset=0.29, plate_count=1),
                motion=MotionPlan(mode="joint_drive", duration_s=2.4, com_w=58.0, pelvis_rot_w=10.0, bar_pos_w=(14.0, 24.0, 14.0), stiff_joints=("knee", "hip", "lumbar", "shoulder", "elbow"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # --- kettlebell_upper ---
    # 1. Kettlebell Arnold Press (standing, supinated front rack -> rotating to pronated overhead lockout)
    MovementTemplate(
        ez_id="arnoldPress",
        name="Arnold Press",
        stance="standing_bilateral",
        muscles=("Anterior Deltoid", "Lateral Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES},
        reach={"start": {"elbow": (95, 130), "elv_angle": (50, 85), "pro_sup": (-80, -45)}, "end": {**LOCKED_ELBOWS, **STANDING_LOCKOUT, "pro_sup": (35, 80)}},
        camera=(40.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 68, "shoulder": 48, "shoulder_rot": -6, "elbow": 114, "pro_sup": -68},
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 46, "shoulder": 170, "shoulder_rot": -18, "elbow": 8, "pro_sup": 52},
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
            palm_dir_r=(0.0, 0.15, 0.98),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="kettlebell", mass_kg=12.0, sides="both", grip="supinated", bar_mount="front_shelf"),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "lumbar", "shoulder", "elbow", "pro_sup"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 2. Kettlebell Bench Press (flat bench, neutral-angled grip at chest level -> overhead lockout)
    MovementTemplate(
        ez_id="benchPress",
        name="Bench Press",
        stance="supine_bench",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, "shoulder": (25, 95)},
        reach={"start": {"elbow": (110, 145), "shoulder_elv": (35, 75)}, "end": LOCKED_ELBOWS},
        camera=(44.0, 24.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": -12, "shoulder": 62, "shoulder_rot": -35, "elbow": 124, "pro_sup": 15, "wrist_flex": 0},
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.35, 0.74, -0.10),
            hand_pos_r_r=(-0.35, 0.74, -0.10),
            forearms_vertical=True,
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": 74, "shoulder": 92, "shoulder_rot": 15, "elbow": 6, "pro_sup": 15, "wrist_flex": 0},
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 1.20, -0.24),
            hand_pos_r_r=(-0.24, 1.20, -0.24),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="kettlebell", mass_kg=16.0, sides="both", grip="neutral", bar_mount="front_shelf"),
                motion=MotionPlan(mode="joint_drive", hand_track_w=20.0, pelvis_rot_w=14.0, soft_joints=("elv", "shoulder")),
            ),
        ),
    ),
    # 3. Kettlebell Hang Clean (hip hinge hang -> explosive stand to front rack)
    MovementTemplate(
        ez_id="hangClean",
        name="Hang Clean",
        stance="standing_squat",
        muscles=("Gluteus Maximus", "Hamstrings", "Biceps Brachii", "Brachialis"),
        form={**NEUTRAL_NECK, **NEUTRAL_SPINE, **NEUTRAL_WRIST, **KNEES_OVER_TOES},
        reach={"start": {"hip": (45, 90), "elbow": (0, 20)}, "end": {**STANDING_LOCKOUT, "elbow": (120, 148)}},
        camera=(46.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip": 66, "hip_add": -10, "hip_rot": -10, "knee": 28, "ankle": 10, "neck": NEUTRAL_NECK_DEG, "elv": 68, "shoulder": 38, "shoulder_rot": 0, "elbow": 6, "pro_sup": 45},
            pelvis_pos_r=(0.0, 0.80, -0.16),
            pelvis_deg=(40.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.72, 0.69),
        ),
        end_pose=PoseIntent(
            joints={"hip": 6, "hip_add": -10, "hip_rot": -10, "knee": 6, "neck": NEUTRAL_NECK_DEG, "elv": 50, "shoulder": 24, "shoulder_rot": 2, "elbow": 136, "pro_sup": 52},
            pelvis_pos_r=(0.0, 0.92, -0.02),
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, 0.08),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="kettlebell", mass_kg=16.0, sides="both", grip="neutral", bar_mount="front_shelf"),
                motion=MotionPlan(mode="joint_drive", duration_s=1.8, com_w=64.0, pelvis_rot_w=16.0, stiff_joints=("hip", "knee", "lumbar", "elv", "shoulder", "shoulder_rot", "elbow", "pro_sup"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 4. Kettlebell Lateral Raise (standing with slight forward torso lean, soft elbows raised to shoulder height)
    MovementTemplate(
        ez_id="lateralRaise",
        name="Lateral Raise",
        stance="standing_bilateral",
        muscles=("Lateral Deltoid",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **SOFT_ELBOWS, "hip": (6, 26), "knee": (4, 22), "shoulder": (0, 95)},
        reach={"start": {"shoulder_elv": (0, 22)}, "end": {"shoulder_elv": (80, 95), "elv_angle": (15, 40)}},
        camera=(32.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 16, "knee": 12, "elv": 24, "shoulder": 14, "shoulder_rot": 0, "elbow": 16, "pro_sup": 20, "wrist_flex": 0},
            pelvis_deg=(14.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.97, 0.24),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 16, "knee": 12, "elv": 30, "shoulder": 90, "shoulder_rot": 0, "elbow": 16, "pro_sup": 60, "wrist_flex": 0},
            pelvis_deg=(14.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.97, 0.24),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="kettlebell", mass_kg=8.0, sides="both", grip="pronated"),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "shoulder", "elbow", "lumbar"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 5. Kettlebell Push Press (quarter-squat dip in front rack -> explosive drive to overhead lockout)
    MovementTemplate(
        ez_id="pushPress",
        name="Push Press",
        stance="standing_bilateral",
        muscles=("Anterior Deltoid", "Triceps Brachii", "Quadriceps"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "hip": (-5, 40), "knee": (0, 55)},
        reach={"start": {"knee": (35, 55), "hip": (20, 40)}, "end": {**LOCKED_ELBOWS, **STANDING_LOCKOUT}},
        camera=(42.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 30, "hip_add": -6, "hip_rot": -8, "knee": 48, "ankle": 14, "elv": 40, "shoulder": 42, "shoulder_rot": -4, "elbow": 116, "pro_sup": 10},
            pelvis_deg=(14.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, 0.09),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "hip_add": -4, "hip_rot": -4, "knee": 4, "elv": 44, "shoulder": 172, "shoulder_rot": -20, "elbow": 6, "pro_sup": 50},
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="kettlebell", mass_kg=16.0, sides="both", grip="neutral", bar_mount="front_shelf"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.1, com_w=68.0, pelvis_rot_w=28.0, stiff_joints=("hip", "knee", "lumbar", "shoulder", "elbow"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 6. Kettlebell Sit-Up (supine bent knees, bell held at chest -> sit upright pressing overhead)
    MovementTemplate(
        ez_id="sitUp",
        name="Sit Up",
        stance="floor_situp",
        muscles=("Rectus Abdominis", "Anterior Deltoid"),
        form={**SQUARE, **NEUTRAL_WRIST, "lumbar": (-26, 8), "hip": (40, 125), "knee": (75, 122), "neck": (-20, 25)},
        reach={"start": {"hip": (40, 68)}, "end": {"hip": (80, 125), **LOCKED_ELBOWS}},
        camera=(62.0, 18.0),
        start_pose=PoseIntent(
            joints={"hip": 52, "knee": 96, "ankle": 6, "neck": NEUTRAL_NECK_DEG, "lumbar": 0, "elv": 78, "shoulder": 44, "shoulder_rot": 10, "elbow": 96, "pro_sup": 0, "wrist_flex": 0},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(KB_HORN_MID_X, 0.44, -0.34),
            hand_pos_r_r=(-KB_HORN_MID_X, 0.44, -0.34),
        ),
        end_pose=PoseIntent(
            joints={"hip": 112, "knee": 96, "ankle": 6, "neck": NEUTRAL_NECK_DEG, "lumbar": -12, "elv": 78, "shoulder": 144, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0, "wrist_flex": 0},
            pelvis_pos_r=(0.0, 0.20, 0.08),
            pelvis_deg=(-32.0, 0.0, 0.0),
            hand_pos_l_r=(KB_HORN_MID_X, 1.14, 0.04),
            hand_pos_r_r=(-KB_HORN_MID_X, 1.14, 0.04),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="kettlebell", mass_kg=12.0, sides="goblet", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.6, hand_track_w=16.0, pelvis_rot_w=38.0, stiff_joints=("hip", "knee", "lumbar", "neck", "shoulder", "elbow", "wrist_flex")),
            ),
        ),
    ),
    # --- band_arms_shoulders ---
    # 1. Lateral Raise (Band): standing underfoot with slight forward torso lean, raising arms in scapular plane
    MovementTemplate(
        ez_id="lateralRaise",
        name="Lateral Raise",
        stance="standing_bilateral",
        muscles=("Lateral Deltoid",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, **SOFT_ELBOWS, "hip": (6, 26), "knee": (4, 22), "shoulder": (0, 95)},
        reach={"start": {"shoulder_elv": (5, 25)}, "end": {"shoulder_elv": (80, 95), "elv_angle": (20, 40)}},
        camera=(32.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 16, "knee": 12, "elv": 24, "shoulder": 14, "shoulder_rot": 0, "elbow": 16, "pro_sup": 20, "wrist_flex": 0},
            pelvis_deg=(14.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.97, 0.24),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 16, "knee": 12, "elv": 30, "shoulder": 90, "shoulder_rot": 0, "elbow": 16, "pro_sup": 30, "wrist_flex": 0},
            pelvis_deg=(14.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.97, 0.24),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=6.0, sides="both", grip="pronated", band_mode="under_foot", cable_anchor_r=(0.19, 0.008, 0.02)),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "shoulder", "elbow", "lumbar"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 2. Reverse Fly (Band): standing facing shoulder-height front anchor, pulling horizontally outward
    MovementTemplate(
        ez_id="reverseFly",
        name="Reverse Fly",
        stance="standing_bilateral",
        muscles=("Posterior Deltoid", "Trapezius"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, **SOFT_ELBOWS, "shoulder": (70, 100)},
        reach={"start": {"elv_angle": (65, 95), "shoulder_elv": (75, 96)}, "end": {"elv_angle": (-25, 10), "shoulder_elv": (75, 98)}},
        camera=(56.0, 18.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 6, "elv": 82, "shoulder": 86, "shoulder_rot": 0, "elbow": 16, "pro_sup": 0, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 6, "elv": -12, "shoulder": 86, "shoulder_rot": -68, "elbow": 16, "pro_sup": 0, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=3.5, sides="both", grip="neutral", band_mode="anchor_post", cable_anchor_r=(0.20, 1.42, 0.85)),
                motion=MotionPlan(mode="joint_drive", com_w=68.0, pelvis_rot_w=36.0, stiff_joints=("knee", "hip", "lumbar", "shoulder", "elv", "elbow"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 3. Face Pull (Band): standing facing high front anchor, pulling to face with high elbows and external rotation
    MovementTemplate(
        ez_id="facePull",
        name="Face Pull",
        stance="standing_staggered",
        muscles=("Posterior Deltoid", "Rotator Cuff", "Trapezius"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE_UNILATERAL, "shoulder": (70, 100)},
        reach={"start": {**LOCKED_ELBOWS, "elv_angle": (65, 95)}, "end": {"elbow": (90, 130), "elv_angle": (-30, 10), "shoulder_elv": (72, 100)}},
        camera=(56.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 18, "knee_l": 14, "hip_r": -14, "knee_r": 14, "lumbar": 0, "elv": 82, "shoulder": 86, "shoulder_rot": 45, "elbow": 14, "pro_sup": 60},
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.996, 0.06),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 18, "knee_l": 14, "hip_r": -14, "knee_r": 14, "lumbar": 0, "elv": -16, "shoulder": 84, "shoulder_rot": -72, "elbow": 102, "pro_sup": 60},
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.02),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=3.5, sides="both", grip="pronated", band_mode="anchor_post", cable_anchor_r=(0.14, 1.48, 0.85)),
                motion=MotionPlan(mode="joint_drive", symmetric=False, com_w=68.0, pelvis_rot_w=54.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "elbow", "shoulder", "shoulder_rot", "elv", "pro_sup"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 4. Shoulder Pass Through (Band): straight wide arms sweeping taut band from hips overhead
    MovementTemplate(
        ez_id="shoulderPassThrough",
        name="Shoulder Pass Through",
        stance="standing_bilateral",
        muscles=("Anterior Deltoid", "Lateral Deltoid", "Pectoralis Major"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "elbow": (0, 16)},
        reach={"start": {"shoulder_elv": (15, 42)}, "end": {"shoulder_elv": (145, 178)}},
        camera=(44.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 6, "elv": 26, "shoulder": 32, "shoulder_rot": -10, "elbow": 6, "pro_sup": 68, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 6, "elv": 24, "shoulder": 162, "shoulder_rot": -20, "elbow": 6, "pro_sup": 68, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=3.0, sides="both", grip="pronated", band_mode="between_hands"),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "shoulder", "elbow"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 5. Upright Row (Band): standing underfoot, pulling handles close to torso with elbows leading
    MovementTemplate(
        ez_id="uprightRow",
        name="Upright Row",
        stance="standing_bilateral",
        muscles=("Lateral Deltoid", "Trapezius", "Biceps & Brachialis"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "shoulder": (0, 92)},
        reach={"start": LOCKED_ELBOWS, "end": {"shoulder_elv": (72, 92), "elbow": (85, 128)}},
        camera=(40.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 54, "shoulder": 14, "shoulder_rot": 15, "elbow": 6, "pro_sup": 70, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 22, "shoulder": 82, "shoulder_rot": 50, "elbow": 108, "pro_sup": 70, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=8.0, sides="both", grip="pronated", band_mode="under_foot", cable_anchor_r=(0.19, 0.008, 0.04)),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "shoulder_rot"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 6. Shrug (Band): standing underfoot, straight arms at sides, elevating shoulders straight up
    MovementTemplate(
        ez_id="shrug",
        name="Shrug",
        stance="standing_bilateral",
        muscles=("Trapezius",),
        form=SHRUG_FORM,
        reach=SHRUG_REACH,
        camera=(22.0, 8.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 24, "shoulder": 16, "elbow": 5, "pro_sup": 0, "girdle_elv": -2},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 24, "shoulder": 16, "elbow": 5, "pro_sup": 0, "girdle_elv": 25},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=12.0, sides="both", grip="neutral", band_mode="under_foot", cable_anchor_r=(0.19, 0.008, 0.02)),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "pro_sup", "girdle_elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 7. Bicep Curl (Band): standing underfoot, supinated grip, elbows pinned at sides
    MovementTemplate(
        ez_id="bicepCurl",
        name="Bicep Curl",
        stance="standing_bilateral",
        muscles=("Biceps & Brachialis", "Forearms"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "shoulder": (0, 15)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (105, 135)}},
        camera=(48.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 40, "shoulder": 8, "shoulder_rot": 0, "elbow": 8, "pro_sup": -70, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 40, "shoulder": 10, "shoulder_rot": 0, "elbow": 120, "pro_sup": -70, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=8.0, sides="both", grip="supinated", band_mode="under_foot", cable_anchor_r=(0.19, 0.008, 0.04)),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 8. Concentration Curl (Band): seated wide, left upper arm braced inside left thigh, band anchored under left foot
    MovementTemplate(
        ez_id="concentrationCurl",
        name="Concentration Curl",
        stance="seated_wide",
        muscles=("Biceps & Brachialis",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE_UNILATERAL, "shoulder_l": (35, 55)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (105, 135)}},
        camera=(36.0, 18.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 118, "hip_add": -22, "knee": 92, "elv_l": 110, "shoulder_l": 40, "elbow_l": 10, "pro_sup_l": -70, "wrist_flex_l": 0, "wrist_dev_l": 5, "lumbar_rot": 0, "elv_r": 65, "shoulder_r": 24, "elbow_r": 54, "pro_sup_r": 40},
            pelvis_deg=(40.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.766, 0.643),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 118, "hip_add": -22, "knee": 92, "elv_l": 110, "shoulder_l": 40, "elbow_l": 125, "pro_sup_l": -70, "wrist_flex_l": 0, "wrist_dev_l": 5, "lumbar_rot": 0, "elv_r": 65, "shoulder_r": 24, "elbow_r": 54, "pro_sup_r": 40},
            pelvis_deg=(40.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.766, 0.643),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=6.0, sides="left", grip="supinated", band_mode="under_foot", cable_anchor_r=(0.28, 0.008, 0.39)),
                motion=MotionPlan(mode="joint_drive", symmetric=False, pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "elbow_l", "shoulder_l")),
            ),
        ),
    ),
    # --- traps_extra ---
    # 1. Shrug (Cable): standing facing a low front pulley with a straight bar, arms hanging straight
    MovementTemplate(
        ez_id="shrug",
        name="Shrug",
        stance="standing_bilateral",
        muscles=("Trapezius Upper Fibers",),
        form=SHRUG_FORM,
        reach=SHRUG_REACH,
        camera=(52.0, 10.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 45, "shoulder": 14, "elbow": 5, "pro_sup": 70, "girdle_elv": -2},
            pelvis_deg=(2.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 0.74, 0.07),
            hand_pos_r_r=(-0.24, 0.74, 0.07),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 45, "shoulder": 14, "elbow": 5, "pro_sup": 70, "girdle_elv": 25},
            pelvis_deg=(2.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 0.81, 0.07),
            hand_pos_r_r=(-0.24, 0.81, 0.07),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=10.0, grip="pronated", cable_anchor_r=(0.0, 0.10, 0.62), attachment="straight_bar"),
                motion=MotionPlan(mode="joint_drive", hand_track_w=18.0, com_w=64.0, pelvis_rot_w=32.0, stiff_joints=("knee", "hip", "lumbar", "ankle", "elbow", "shoulder", "girdle_elv")),
            ),
        ),
    ),
    # 2. Shrug (Leverage Machine): standing between side levers hinged behind at hand height, neutral grip
    MovementTemplate(
        ez_id="shrug",
        name="Shrug",
        stance="standing_bilateral",
        muscles=("Trapezius Upper Fibers",),
        form=SHRUG_FORM,
        reach=SHRUG_REACH,
        camera=(38.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 14, "shoulder": 10, "elbow": 5, "pro_sup": 0, "girdle_elv": -2},
            pelvis_deg=(2.0, 0.0, 0.0),
            hand_pos_l_r=(0.25, 0.74, 0.02),
            hand_pos_r_r=(-0.25, 0.74, 0.02),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 14, "shoulder": 10, "elbow": 5, "pro_sup": 0, "girdle_elv": 25},
            pelvis_deg=(2.0, 0.0, 0.0),
            hand_pos_l_r=(0.25, 0.81, 0.02),
            hand_pos_r_r=(-0.25, 0.81, 0.02),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="deadlift_lever", mass_kg=45.0, grip="neutral", load_target="hands", lever_pivot_r=(0.26, 0.76, -0.78)),
                motion=MotionPlan(mode="joint_drive", hand_track_w=16.0, com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "girdle_elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 3. Shrug (Smith): standing upright inside Smith frame, pronated grip on straight vertical track
    MovementTemplate(
        ez_id="shrug",
        name="Shrug",
        stance="standing_bilateral",
        muscles=("Trapezius Upper Fibers",),
        form=SHRUG_FORM,
        reach=SHRUG_REACH,
        camera=(26.0, 8.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 45, "shoulder": 14, "elbow": 5, "pro_sup": 70, "girdle_elv": -2},
            pelvis_deg=(2.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.74, 0.09),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 45, "shoulder": 14, "elbow": 5, "pro_sup": 70, "girdle_elv": 25},
            pelvis_deg=(2.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.81, 0.09),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="smith", mass_kg=60.0, grip_offset=0.28, plate_count=2),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, bar_pos_w=(14.0, 26.0, 14.0), stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "girdle_elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 4. Chest-Supported Row (Barbell / Seal Row): prone flat on elevated bench, barbell hangs below chest and pulls to underside
    MovementTemplate(
        ez_id="chestSupportedRow",
        name="Chest-Supported Row",
        stance="seal_row_bench",
        muscles=("Trapezius Lower Fibers", "Trapezius Middle Fibers"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, "hip": (-5, 28), "knee": (0, 24)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (90, 135)}},
        camera=(66.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 16, "hip_add": -4, "knee": 12, "ankle": -35, "lumbar": 0, "elv": 78, "shoulder": 72, "shoulder_rot": 0, "elbow": 6, "pro_sup": 75, "girdle_pro": 14},
            pelvis_pos_r=(0.0, 0.99, 0.05),
            pelvis_deg=(84.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.34, 0.44),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 16, "hip_add": -4, "knee": 12, "ankle": -35, "lumbar": 0, "elv": -38, "shoulder": 50, "shoulder_rot": 0, "elbow": 116, "pro_sup": 75, "girdle_pro": 0},
            pelvis_pos_r=(0.0, 0.99, 0.05),
            pelvis_deg=(84.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.74, 0.44),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=50.0, grip_offset=0.31, plate_count=2),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=26.0, bar_pos_w=(14.0, 24.0, 14.0), stiff_joints=("hip", "hip_add", "knee", "ankle", "lumbar", "elbow", "shoulder"), soft_joints=()),
            ),
        ),
    ),
    # 5. Hang Snatch (Barbell): wide snatch-grip hang above the knees -> full overhead lockout
    MovementTemplate(
        ez_id="hangSnatch",
        name="Hang Snatch",
        stance="standing_bilateral",
        muscles=("Trapezius Lower Fibers", "Trapezius Middle Fibers", "Trapezius Upper Fibers", "Quadriceps", "Gluteus Maximus"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES, **SHOULDERS_OVER_BAR, "wrist_flex": (-60, 15)},
        reach={"start": {**LOCKED_ELBOWS, "flexion": (-15, 15), "hip": (45, 85), "knee": (20, 55)}, "end": {**STANDING_LOCKOUT, **LOCKED_ELBOWS, "flexion": (-60, -15), "shoulder_elv": (132, 165)}},
        camera=(44.0, 12.0),
        start_pose=PoseIntent(
            joints={"hip": 66, "knee": 38, "ankle": 12, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 44, "shoulder_rot": 0, "elbow": 5, "pro_sup": 75, "wrist_flex": 0},
            pelvis_pos_r=(0.0, 0.80, -0.18),
            pelvis_deg=(40.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.74, 0.67),
            bar_pos_r=(0.0, 0.49, 0.08),
            palm_dir_r=(0.0, 0.30, -0.95),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "hip_add": -4, "hip_rot": -4, "knee": 4, "elv": 68, "shoulder": 168, "shoulder_rot": -18, "elbow": 6, "pro_sup": 70},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 2.02, -0.02),
            palm_dir_r=(0.0, 0.60, 0.80),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=40.0, grip_offset=0.40, plate_count=1),
                motion=MotionPlan(mode="joint_drive", duration_s=2.8, com_w=64.0, pelvis_rot_w=24.0, bar_pos_w=(14.0, 24.0, 14.0), stiff_joints=("hip", "lumbar", "neck"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 6. Scapular Pull-Up (Bodyweight): straight-arm hanging scapular depression from elevated passive dead hang
    MovementTemplate(
        ez_id="scapularPullUp",
        name="Scapular Pull Up",
        stance="hanging_bar",
        muscles=("Trapezius Lower Fibers", "Trapezius Middle Fibers"),
        form={**DEAD_HANG, **NEUTRAL_WRIST, **NEUTRAL_NECK, "lumbar": (-4, 6), "hip": (-5, 12), "knee": (0, 12), "elbow": (0, 16), "girdle_elv": (-3, 25)},
        reach={"start": {**LOCKED_ELBOWS, "girdle_elevation": (14, 25)}, "end": {**LOCKED_ELBOWS, "girdle_elevation": (-3, 4)}},
        camera=(32.0, 10.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 36, "shoulder": 164, "shoulder_rot": -16, "elbow": 6, "pro_sup": 72, "girdle_elv": 22, "hip": 2, "hip_add": 0, "hip_rot": 0, "knee": 4, "ankle": -18},
            pelvis_pos_r=(0.0, 1.24, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, -0.02),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 36, "shoulder": 164, "shoulder_rot": -16, "elbow": 6, "pro_sup": 72, "girdle_elv": -3, "hip": 2, "hip_add": 0, "hip_rot": 0, "knee": 4, "ankle": -18},
            pelvis_pos_r=(0.0, 1.31, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, -0.02),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.33),
                motion=MotionPlan(mode="joint_drive", duration_s=1.8, com_w=32.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "elbow", "shoulder", "girdle_elv")),
            ),
        ),
    ),
]
