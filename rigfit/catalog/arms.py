"""Bicep curl, triceps extension, EZ-bar, and forearm MovementTemplates."""

from __future__ import annotations

from rigfit.catalog.form_rules import (
    BAR_IN_PALM_HEEL,
    BENCH_SPINE,
    KNEES_OVER_TOES,
    LOCKED_ELBOWS,
    NEUTRAL_NECK,
    NEUTRAL_NECK_DEG,
    NEUTRAL_SPINE,
    NEUTRAL_SPINE_UNILATERAL,
    NEUTRAL_WRIST,
    NO_BODY_ENGLISH,
    OVERHEAD_BAR_PALM,
    SEATED_SPINE,
    SHOULDERS_OVER_BAR,
    STRAIGHT_ARMS,
)
from rigfit.recipes import (
    ImplementSpec,
    MotionPlan,
    MovementTemplate,
    PoseIntent,
    VariantSpec,
)

_SEATED_ARMS = {"elv_r": 65, "shoulder_r": 24, "elbow_r": 54, "pro_sup_r": 40}

_SEATED_BASE = {"neck": NEUTRAL_NECK_DEG, "hip": 118, "hip_add": -22, "knee": 92, "elv_l": 110, "shoulder_l": 40, "wrist_flex_l": 0, "wrist_dev_l": 5, **_SEATED_ARMS}

_SEATED_FOREARM_JOINTS = {
    "neck": NEUTRAL_NECK_DEG,
    "hip": 124,
    "hip_add": -16,
    "knee": 90,
    "ankle": 0,
    "lumbar": 0,
    "elv": 78,
    "shoulder": 25,
    "shoulder_rot": 0,
    "elbow": 91,
}

_SEATED_FOREARM_FORM = {
    **NEUTRAL_NECK,
    **SEATED_SPINE,
    **KNEES_OVER_TOES,
    "hip": (95, 140),
    "knee": (78, 108),
    "shoulder": (12, 42),
    "elbow": (75, 112),
}

_SEATED_STIFF = ("neck", "hip", "hip_add", "knee", "lumbar", "elv", "shoulder", "shoulder_rot", "elbow", "pro_sup")

ARM_TEMPLATES: list[MovementTemplate] = [
    # --- pull_arms ---
    # 1. Shrug: BB + DB
    MovementTemplate(
        ez_id="shrug",
        name="Shrug",
        stance="standing_bilateral",
        muscles=("Trapezius",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, **STRAIGHT_ARMS, "girdle_elv": (-3, 25), "shoulder": (0, 22)},
        reach={"start": {"girdle_elevation": (-3, 4)}, "end": {"girdle_elevation": (16, 26)}},
        camera=(18.0, 6.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 45, "shoulder": 14, "elbow": 5, "pro_sup": 70, "girdle_elv": -2},
            pelvis_deg=(2.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.74, 0.05),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 45, "shoulder": 14, "elbow": 5, "pro_sup": 70, "girdle_elv": 25},
            pelvis_deg=(2.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.81, 0.05),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=60.0, grip_offset=0.28, plate_count=2),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, bar_pos_w=(14.0, 26.0, 14.0), stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "girdle_elv"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=24.0, sides="both", grip="neutral"),
                start_override=PoseIntent(joints={"elv": 24, "shoulder": 16, "elbow": 5, "pro_sup": 0, "girdle_elv": -2}),
                end_override=PoseIntent(joints={"elv": 24, "shoulder": 16, "elbow": 5, "pro_sup": 0, "girdle_elv": 25}),
                motion=MotionPlan(
                    mode="joint_drive",
                    com_w=64.0,
                    pelvis_rot_w=24.0,
                    stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "pro_sup", "girdle_elv"),
                    soft_joints=("ankle",),
                ),
            ),
        ),
    ),
    # 2. Bent Over Row: BB (55 kg) + DB (20 kg pair)
    MovementTemplate(
        ez_id="bentOverRow",
        name="Bent Over Row",
        stance="standing_bilateral",
        muscles=("Latissimus Dorsi", "Trapezius", "Posterior Deltoid", "Biceps & Brachialis"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "hip": (64, 88), "knee": (15, 35)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (95, 145)}},
        camera=(56.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 74, "knee": 24, "ankle": 8, "elv": 78, "shoulder": 58, "shoulder_rot": 0, "elbow": 6, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.82, -0.22),
            pelvis_deg=(58.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.54, 0.84),
            bar_pos_r=(0.0, 0.42, 0.14),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        # The bar rises almost straight up from the hang into the upper abdomen, the elbows driven back past the trunk
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 74, "knee": 24, "ankle": 8, "elv": -50, "shoulder": 66, "shoulder_rot": 0, "elbow": 134, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.82, -0.22),
            pelvis_deg=(58.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.54, 0.84),
            bar_pos_r=(0.0, 0.87, 0.08),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=55.0, grip_offset=0.30, plate_count=2),
                motion=MotionPlan(mode="joint_drive", com_w=58.0, pelvis_rot_w=20.0, bar_pos_w=(14.0, 22.0, 14.0), stiff_joints=("knee", "hip", "lumbar"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=20.0, sides="both", grip="neutral", handle_line="sagittal"),
                start_override=PoseIntent(joints={"elv": 68, "shoulder": 56, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0}),
                end_override=PoseIntent(joints={"elv": -34, "shoulder": 56, "shoulder_rot": 0, "elbow": 112, "pro_sup": 0}),
                motion=MotionPlan(mode="joint_drive", com_w=58.0, pelvis_rot_w=20.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 3. Bent Over One Arm Row: unilateral single-sided left DB!
    MovementTemplate(
        ez_id="bentOverRow",
        name="Bent Over Row",
        modifiers=("unilateral",),
        stance="standing_bilateral",
        muscles=("Latissimus Dorsi", "Trapezius", "Biceps & Brachialis"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE_UNILATERAL, **KNEES_OVER_TOES, "hip": (60, 85), "knee": (15, 35)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (85, 130)}},
        camera=(56.0, 15.0),
        start_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "hip": 70, "knee": 24, "ankle": 8, "lumbar": 0, "lumbar_lat": 0, "lumbar_rot": 0,
                "elv_l": 76, "shoulder_l": 56, "shoulder_rot_l": 0, "elbow_l": 6,
                "elv_r": 72, "shoulder_r": 44, "shoulder_rot_r": 0, "elbow_r": 22, "pro_sup": 0,
            },
            pelvis_pos_r=(0.0, 0.83, -0.20),
            pelvis_deg=(56.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.56, 0.83),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "hip": 70, "knee": 24, "ankle": 8, "lumbar": 0, "lumbar_lat": 0, "lumbar_rot": 0,
                "elv_l": -40, "shoulder_l": 44, "shoulder_rot_l": 0, "elbow_l": 104,
                "elv_r": 72, "shoulder_r": 44, "shoulder_rot_r": 0, "elbow_r": 22, "pro_sup": 0,
            },
            pelvis_pos_r=(0.0, 0.83, -0.20),
            pelvis_deg=(56.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.56, 0.83),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=15.0, sides="left", grip="neutral"),
                motion=MotionPlan(
                    mode="joint_drive",
                    symmetric=False,
                    com_w=64.0,
                    pelvis_rot_w=28.0,
                    stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "lumbar_rot", "shoulder_rot_l", "elbow_l", "shoulder_l", "elv_l"),
                    soft_joints=("ankle",),
                ),
            ),
        ),
    ),
    # 4. Chest-Supported Row: DB-only prone on standard 34-deg incline bench (barbell hits bench frame)
    MovementTemplate(
        ez_id="chestSupportedRow",
        name="Chest-Supported Row",
        stance="prone_incline_bench",
        muscles=("Latissimus Dorsi", "Trapezius", "Posterior Deltoid"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (85, 130)}},
        camera=(42.0, 18.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -28, "knee": 25, "lumbar": 0, "elv": 78, "shoulder": 58, "shoulder_rot": 0, "elbow": 10, "pro_sup": 0},
            pelvis_deg=(56.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -28, "knee": 25, "lumbar": 0, "elv": -34, "shoulder": 50, "shoulder_rot": 0, "elbow": 106, "pro_sup": 0},
            pelvis_deg=(56.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=18.0, sides="both", grip="neutral", handle_line="sagittal"),
                motion=MotionPlan(pelvis_rot_w=26.0, stiff_joints=("hip_add", "lumbar", "shoulder_rot", "elbow", "shoulder", "elv", "pro_sup")),
            ),
        ),
    ),
    # 5. Pendlay Row: BB-only horizontal back pulling from floor!
    MovementTemplate(
        ez_id="pendlayRow",
        name="Pendlay Row",
        stance="standing_bilateral",
        muscles=("Latissimus Dorsi", "Trapezius", "Erector Spinae"),
        # The torso holds parallel to the floor on bent knees: the hips neither rise nor sink into a squat
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **SHOULDERS_OVER_BAR, **KNEES_OVER_TOES, "hip": (88, 125), "knee": (25, 50)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (95, 145)}},
        camera=(56.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 118, "knee": 40, "ankle": 6, "elv": 82, "shoulder": 72, "elbow": 5, "pro_sup": 75, "wrist_dev": 0},
            pelvis_pos_r=(0.0, 0.72, -0.20),
            pelvis_deg=(86.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.04, 0.999),
            bar_pos_r=(0.0, 0.225, 0.08),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        # The bar comes straight up off the floor into the lower chest, shoulder blades pinched back, elbows past the trunk
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 114, "knee": 40, "ankle": 6, "elv": -36, "shoulder": 58, "elbow": 112, "pro_sup": 75, "wrist_dev": 0, "girdle_pro": 0},
            pelvis_pos_r=(0.0, 0.72, -0.20),
            pelvis_deg=(86.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.04, 0.999),
            bar_pos_r=(0.0, 0.74, 0.08),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=55.0, grip_offset=0.28, plate_count=2),
                motion=MotionPlan(mode="joint_drive", com_w=58.0, pelvis_rot_w=24.0, bar_pos_w=(14.0, 24.0, 14.0), stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "wrist_flex", "wrist_dev"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 6. Upright Row: BB + DB + Cable
    MovementTemplate(
        ez_id="uprightRow",
        name="Upright Row",
        stance="standing_bilateral",
        muscles=("Lateral Deltoid", "Trapezius", "Biceps & Brachialis"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "shoulder": (0, 124)},
        reach={"start": LOCKED_ELBOWS, "end": {"shoulder_elv": (72, 124), "elbow": (85, 134)}},
        camera=(40.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 45, "shoulder": 10, "elbow": 6, "pro_sup": 70, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.75, 0.09),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 18, "shoulder": 82, "shoulder_rot": 50, "elbow": 108, "pro_sup": 70, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.18, 0.16),
            palm_dir_r=(0.0, -0.78, -0.62),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=30.0, grip_offset=0.22, plate_count=1),
                start_override=PoseIntent(joints={"wrist_dev": 0}),
                end_override=PoseIntent(joints={"elv": 18, "shoulder": 110, "shoulder_rot": 40, "elbow": 120, "wrist_flex": 0}, bar_pos_r=(0.0, 1.38, 0.14)),
                form={"wrist_flex": (-20, 20), "wrist_dev": (-32, 15)},
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, bar_pos_w=(14.0, 26.0, 18.0), stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "shoulder_rot", "elv"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=12.0, sides="both", grip="pronated", handle_line="across"),
                start_override=PoseIntent(joints={"elv": 24, "shoulder": 10, "shoulder_rot": 0, "elbow": 8, "pro_sup": 55, "wrist_flex": 0}),
                end_override=PoseIntent(joints={"elv": 15, "shoulder": 104, "shoulder_rot": 18, "elbow": 96, "pro_sup": 0, "wrist_flex": 0}),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "shoulder", "elv", "elbow"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=12.0, grip="pronated", grip_offset=0.22, cable_anchor_r=(0.0, 0.16, 0.62), attachment="straight_bar"),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, bar_pos_w=(14.0, 24.0, 16.0), stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "shoulder_rot"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 7. Bicep Curl: BB + DB + Cable (low pulley straight bar!)
    MovementTemplate(
        ez_id="bicepCurl",
        name="Bicep Curl",
        stance="standing_bilateral",
        muscles=("Biceps & Brachialis", "Forearms"),
        # Elbows pinned at the sides: the upper arms hang still, never swinging forward to lift the weight
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "shoulder": (0, 15)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (105, 135)}},
        camera=(48.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 74, "shoulder": 5, "shoulder_rot": 0, "elbow": 8, "pro_sup": -70, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.76, 0.14),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 74, "shoulder": 10, "shoulder_rot": 0, "elbow": 120, "pro_sup": -70, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.30, 0.24),
            palm_dir_r=(0.0, 0.5, -0.86),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=30.0, grip_offset=0.25, grip="supinated", plate_count=1),
                start_override=PoseIntent(joints={"wrist_flex": 0}),
                end_override=PoseIntent(joints={"wrist_flex": 0}),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, bar_pos_w=(14.0, 22.0, 14.0), stiff_joints=("knee", "hip", "lumbar", "elbow"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=14.0, sides="both", grip="supinated"),
                start_override=PoseIntent(joints={"elv": 40, "shoulder": 8}),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=12.0, grip="supinated", cable_anchor_r=(0.0, 0.16, 0.62), attachment="straight_bar"),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # Reverse Curl: bicep curl with an overhand grip, wrists held neutral
    MovementTemplate(
        ez_id="reverseCurl",
        name="Reverse Curl",
        stance="standing_bilateral",
        muscles=("Brachioradialis", "Forearms"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "shoulder": (0, 15)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (105, 135)}},
        camera=(48.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 74, "shoulder": 5, "shoulder_rot": 0, "elbow": 8, "pro_sup": 70, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.76, 0.14),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 74, "shoulder": 10, "shoulder_rot": 0, "elbow": 120, "pro_sup": 70, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.30, 0.24),
            palm_dir_r=(0.0, -0.5, 0.86),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=25.0, grip_offset=0.25, grip="pronated", plate_count=1),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, bar_pos_w=(14.0, 22.0, 14.0), stiff_joints=("knee", "hip", "lumbar", "elbow"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=10.0, sides="both", grip="pronated", handle_line="across"),
                start_override=PoseIntent(joints={"elv": 32, "shoulder": 8, "shoulder_rot": 0, "pro_sup": 82}),
                end_override=PoseIntent(joints={"elv": 32, "shoulder": 10, "shoulder_rot": -10, "elbow": 116, "pro_sup": 82}),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "shoulder_rot", "elv", "elbow", "shoulder", "pro_sup"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=10.0, grip="pronated", cable_anchor_r=(0.0, 0.16, 0.62), attachment="straight_bar"),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 8. Hammer Curl: DB-only neutral grip!
    MovementTemplate(
        ez_id="hammerCurl",
        name="Hammer Curl",
        stance="standing_bilateral",
        muscles=("Biceps & Brachialis", "Forearms"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "shoulder": (0, 22)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (105, 135)}},
        camera=(50.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 46, "shoulder": 14, "shoulder_rot": -6, "elbow": 8, "pro_sup": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 68, "shoulder": 18, "shoulder_rot": -6, "elbow": 116, "pro_sup": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=14.0, sides="both", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "shoulder_rot", "elbow", "shoulder", "pro_sup"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=12.0, grip="neutral", cable_anchor_r=(0.0, 0.16, 0.62), attachment="rope"),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "shoulder_rot", "elbow", "shoulder", "pro_sup"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 9. Incline Curl: DB-only on 45-deg incline bench!
    MovementTemplate(
        ez_id="inclineCurl",
        name="Incline Curl",
        stance="incline_bench_45",
        muscles=("Biceps & Brachialis",),
        # The upper arms hang plumb behind the torso line and stay there: only the elbows move
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, "shoulder": (35, 55), "elv": (-80, -65)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (110, 135)}},
        camera=(70.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 45, "knee": 60, "lumbar": 0, "elv": -75, "shoulder": 45, "elbow": 8, "pro_sup": -70, "wrist_flex": 0, "wrist_dev": 5},
            pelvis_deg=(-45.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 45, "knee": 60, "lumbar": 0, "elv": -75, "shoulder": 45, "elbow": 125, "pro_sup": -70, "wrist_flex": 0, "wrist_dev": 5},
            pelvis_deg=(-45.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=12.0, sides="both", grip="supinated"),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=26.0, stiff_joints=("hip", "knee", "lumbar", "elbow", "shoulder", "wrist_flex", "wrist_dev")),
            ),
        ),
    ),
    # 10. Preacher Curl: BB + DB + Leverage Machine on angled preacher bench with triceps resting flush on pad
    MovementTemplate(
        ez_id="preacherCurl",
        name="Preacher Curl",
        stance="seated_preacher",
        muscles=("Biceps & Brachialis",),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "neck": (-42, -5), "shoulder": (60, 92)},
        reach={"start": {"elbow": (5, 32)}, "end": {"elbow": (92, 132)}},
        camera=(54.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 106, "knee": 84, "lumbar": 0, "girdle_pro": 16, "elv": 84, "shoulder": 78, "shoulder_rot": 0, "elbow": 18, "pro_sup": -65},
            pelvis_pos_r=(0.0, 0.53, -0.02),
            pelvis_deg=(24.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.914, 0.407),
            bar_pos_r=(0.0, 0.86, 0.68),
            palm_dir_r=(0.0, 0.7, 0.7),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 106, "knee": 84, "lumbar": 0, "girdle_pro": 16, "elv": 84, "shoulder": 78, "shoulder_rot": 0, "elbow": 114, "pro_sup": -65},
            pelvis_pos_r=(0.0, 0.53, -0.02),
            pelvis_deg=(24.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.914, 0.407),
            bar_pos_r=(0.0, 1.20, 0.52),
            palm_dir_r=(0.0, 0.4, -0.9),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=25.0, grip_offset=0.22, grip="supinated", plate_count=1),
                start_override=PoseIntent(joints={"wrist_flex": 0}),
                end_override=PoseIntent(joints={"wrist_flex": 0}),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=120.0, bar_pos_w=(14.0, 22.0, 16.0), stiff_joints=("neck", "hip", "knee", "lumbar", "girdle_pro", "shoulder_rot", "elbow", "shoulder", "elv")),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=12.0, sides="both", grip="supinated"),
                start_override=PoseIntent(joints={"wrist_flex": 4, "wrist_dev": 5}),
                end_override=PoseIntent(joints={"wrist_flex": 4, "wrist_dev": 5}),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=120.0, stiff_joints=("neck", "hip", "knee", "lumbar", "girdle_pro", "shoulder_rot", "elbow", "shoulder", "elv", "wrist_flex")),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="preacher_curl", mass_kg=14.0, load_target="hands", load_dir_r=(0.0, -0.75, 0.66)),
                end_override=PoseIntent(joints={"shoulder": 78, "elbow": 116}),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=120.0, stiff_joints=("neck", "hip", "knee", "lumbar", "girdle_pro", "shoulder_rot", "elbow", "shoulder", "elv")),
            ),
        ),
    ),
    # 11. Concentration Curl: unilateral single-sided left DB seated!
    MovementTemplate(
        ez_id="concentrationCurl",
        name="Concentration Curl",
        stance="seated_wide",
        muscles=("Biceps & Brachialis",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE_UNILATERAL, "shoulder_l": (35, 55)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (105, 135)}},
        camera=(36.0, 18.0),
        # Torso leant 40 deg from the hips, upper arm hanging plumb inside the left thigh: the bell curls to the front of the shoulder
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
                implement=ImplementSpec(kind="dumbbell", mass_kg=12.0, sides="left", grip="supinated"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "elbow_l", "shoulder_l")),
            ),
        ),
    ),
    # 12. Skullcrusher: BB + DB supine on bench!
    MovementTemplate(
        ez_id="skullcrusher",
        name="Skullcrusher",
        stance="supine_bench",
        muscles=("Triceps Brachii",),
        form={**NEUTRAL_WRIST, **BENCH_SPINE, **NEUTRAL_NECK, "shoulder": (85, 115)},
        reach={"end": LOCKED_ELBOWS},
        camera=(54.0, 20.0),
        start_pose=PoseIntent(
            joints={"hip": 20, "hip_add": -18, "knee": 90, "elv": 84, "shoulder": 98, "shoulder_rot": 0, "elbow": 112, "pro_sup": 70},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.72, -0.46),
            palm_dir_r=(0.0, -0.5, 0.86),
        ),
        end_pose=PoseIntent(
            joints={"hip": 20, "hip_add": -18, "knee": 90, "elv": 84, "shoulder": 94, "shoulder_rot": 0, "elbow": 8, "pro_sup": 70},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.15, -0.30),
            palm_dir_r=(0.0, 0.1, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=28.0, grip_offset=0.20, plate_count=1),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=16.0, bar_pos_w=(14.0, 22.0, 16.0), stiff_joints=("elbow", "shoulder")),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=12.0, sides="both", grip="neutral"),
                start_override=PoseIntent(joints={"pro_sup": 0}),
                end_override=PoseIntent(joints={"pro_sup": 0}),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=16.0, stiff_joints=("elbow", "shoulder")),
            ),
        ),
    ),
    # 13. Overhead Triceps Extension: DB (single cupped overhead DB!)
    MovementTemplate(
        ez_id="tricepsExtension",
        name="Triceps Extension",
        stance="seated_free",
        muscles=("Triceps Brachii",),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, "shoulder": (150, 180)},
        reach={"end": LOCKED_ELBOWS},
        camera=(54.0, 16.0),
        start_pose=PoseIntent(
            joints={"hip": 86, "knee": 88, "elv": 78, "shoulder": 162, "shoulder_rot": -10, "elbow": 108, "pro_sup": 0},
            pelvis_deg=(-2.0, 0.0, 0.0),
            hand_pos_l_r=(0.05, 1.44, -0.22),
            hand_pos_r_r=(-0.05, 1.44, -0.22),
        ),
        end_pose=PoseIntent(
            joints={"hip": 86, "knee": 88, "elv": 78, "shoulder": 166, "shoulder_rot": -10, "elbow": 10, "pro_sup": 0},
            pelvis_deg=(-2.0, 0.0, 0.0),
            # At arm's length overhead; a lower target would hold the elbows bent
            hand_pos_l_r=(0.05, 1.86, -0.04),
            hand_pos_r_r=(-0.05, 1.86, -0.04),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=18.0, sides="goblet", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", hand_track_w=16.0, pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "elbow", "shoulder")),
            ),
        ),
    ),
    # --- ez_bar ---
    MovementTemplate(
        ez_id="benchPressCloseGrip",
        name="Bench Press Close Grip",
        stance="supine_bench",
        muscles=("Triceps Brachii", "Pectoralis Major"),
        form={**NEUTRAL_NECK, **BAR_IN_PALM_HEEL, **BENCH_SPINE, **KNEES_OVER_TOES, "shoulder": (15, 95)},
        reach={"start": {"elbow": (115, 148), "shoulder_elv": (20, 55)}, "end": LOCKED_ELBOWS},
        camera=(44.0, 24.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 24, "hip_add": -18, "knee": 90, "elv": -62, "shoulder": 46, "shoulder_rot": -8, "elbow": 98, "pro_sup": 50},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.65, -0.15),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 24, "hip_add": -18, "knee": 90, "elv": 78, "shoulder": 92, "shoulder_rot": 12, "elbow": 5, "pro_sup": 50},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.20, -0.25),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="ez_bar", mass_kg=45.0, grip="pronated", grip_offset=0.20, plate_count=1),
                motion=MotionPlan(mode="bench_touch", pelvis_rot_w=14.0, touch_footward_m=0.10),
            ),
        ),
    ),
    MovementTemplate(
        ez_id="bicepCurl",
        name="Bicep Curl",
        stance="standing_bilateral",
        muscles=("Biceps & Brachialis", "Forearms"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "shoulder": (0, 18)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (105, 135)}},
        camera=(48.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 74, "shoulder": 5, "shoulder_rot": 0, "elbow": 8, "pro_sup": -50, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.76, 0.15),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 74, "shoulder": 10, "shoulder_rot": 0, "elbow": 120, "pro_sup": -50, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.30, 0.24),
            palm_dir_r=(0.0, 0.5, -0.86),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="ez_bar", mass_kg=25.0, grip="supinated", grip_offset=0.20, plate_count=1),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, bar_pos_w=(14.0, 22.0, 14.0), stiff_joints=("knee", "hip", "lumbar", "elbow"), soft_joints=("ankle",)),
            ),
        ),
    ),
    MovementTemplate(
        ez_id="overheadPress",
        name="Overhead Press",
        stance="standing_bilateral",
        muscles=("Anterior Deltoid", "Lateral Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **OVERHEAD_BAR_PALM, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES},
        reach={"start": {"elbow": (95, 135), "shoulder_elv": (35, 80)}, "end": LOCKED_ELBOWS},
        camera=(52.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "elv": 76, "shoulder": 48, "shoulder_rot": -10, "elbow": 118, "pro_sup": 50},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 1.40, 0.12),
            palm_dir_r=(0.0, 0.60, 0.80),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "elv": 70, "shoulder": 166, "shoulder_rot": -18, "elbow": 6, "pro_sup": 50},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 2.06, -0.02),
            palm_dir_r=(0.0, 0.60, 0.80),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="ez_bar", mass_kg=35.0, grip="pronated", grip_offset=0.22, plate_count=1),
                motion=MotionPlan(mode="ohp_clear_face", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar"), soft_joints=("ankle",)),
            ),
        ),
    ),
    MovementTemplate(
        ez_id="preacherCurl",
        name="Preacher Curl",
        stance="seated_preacher",
        muscles=("Biceps & Brachialis",),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "neck": (-36, -8), "shoulder": (60, 92)},
        reach={"start": {"elbow": (5, 32)}, "end": {"elbow": (92, 132)}},
        camera=(54.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 106, "knee": 84, "lumbar": 0, "girdle_pro": 16, "elv": 84, "shoulder": 78, "shoulder_rot": 0, "elbow": 18, "pro_sup": -50, "wrist_flex": 0, "wrist_dev": 0},
            pelvis_pos_r=(0.0, 0.53, -0.02),
            pelvis_deg=(24.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.914, 0.407),
            bar_pos_r=(0.0, 0.86, 0.68),
            palm_dir_r=(0.0, 0.7, 0.7),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 106, "knee": 84, "lumbar": 0, "girdle_pro": 16, "elv": 84, "shoulder": 78, "shoulder_rot": 0, "elbow": 114, "pro_sup": -50, "wrist_flex": 0},
            pelvis_pos_r=(0.0, 0.53, -0.02),
            pelvis_deg=(24.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.914, 0.407),
            bar_pos_r=(0.0, 1.20, 0.52),
            palm_dir_r=(0.0, 0.4, -0.9),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="ez_bar", mass_kg=25.0, grip="supinated", grip_offset=0.20, plate_count=1),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=120.0, bar_pos_w=(14.0, 22.0, 16.0), stiff_joints=("neck", "hip", "knee", "lumbar", "girdle_pro", "shoulder_rot", "elbow", "shoulder", "elv", "wrist_dev")),
            ),
        ),
    ),
    MovementTemplate(
        ez_id="skullcrusher",
        name="Skullcrusher",
        stance="supine_bench",
        muscles=("Triceps Brachii",),
        form={**NEUTRAL_WRIST, **BENCH_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES, "shoulder": (85, 115)},
        reach={"start": {"elbow": (95, 130)}, "end": LOCKED_ELBOWS},
        camera=(54.0, 20.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": 84, "shoulder": 98, "shoulder_rot": 0, "elbow": 112, "pro_sup": 50},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.72, -0.46),
            palm_dir_r=(0.0, -0.5, 0.86),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": 84, "shoulder": 94, "shoulder_rot": 0, "elbow": 8, "pro_sup": 50},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.15, -0.30),
            palm_dir_r=(0.0, 0.1, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="ez_bar", mass_kg=25.0, grip="pronated", grip_offset=0.20, plate_count=1),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=16.0, bar_pos_w=(14.0, 22.0, 16.0), stiff_joints=("elbow", "shoulder")),
            ),
        ),
    ),
    MovementTemplate(
        ez_id="wristCurl",
        name="Wrist Curl",
        stance="standing_bilateral",
        muscles=("Wrist Flexors",),
        form={**NEUTRAL_NECK, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "shoulder": (0, 20), "elbow": (12, 30), "wrist_flex": (-55, 45)},
        reach={"start": {"flexion": (-50, -25)}, "end": {"flexion": (30, 45)}},
        camera=(48.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 74, "shoulder": 12, "shoulder_rot": 0, "elbow": 22, "pro_sup": -50, "wrist_flex": -40},
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 0.76, 0.14),
            palm_dir_r=(0.0, -0.1, 0.99),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 74, "shoulder": 12, "shoulder_rot": 0, "elbow": 22, "pro_sup": -50, "wrist_flex": 42},
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 0.81, 0.15),
            palm_dir_r=(0.0, 0.94, 0.34),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="ez_bar", mass_kg=15.0, grip="supinated", grip_offset=0.21, plate_count=1),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, bar_pos_w=(12.0, 20.0, 12.0), stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "wrist_flex"), soft_joints=("ankle",)),
            ),
        ),
    ),
    MovementTemplate(
        ez_id="reverseWristCurl",
        name="Reverse Wrist Curl",
        stance="standing_bilateral",
        muscles=("Wrist Extensors",),
        form={**NEUTRAL_NECK, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "shoulder": (0, 20), "elbow": (12, 30), "wrist_flex": (-75, 45)},
        reach={"start": {"flexion": (20, 45)}, "end": {"flexion": (-70, -35)}},
        camera=(48.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 74, "shoulder": 12, "shoulder_rot": 0, "elbow": 22, "pro_sup": 50, "wrist_flex": 36},
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 0.78, 0.14),
            palm_dir_r=(0.0, 0.4, -0.92),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 74, "shoulder": 12, "shoulder_rot": 0, "elbow": 22, "pro_sup": 50, "wrist_flex": -58},
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 0.79, 0.16),
            palm_dir_r=(0.0, -0.95, 0.30),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="ez_bar", mass_kg=12.0, grip="pronated", grip_offset=0.21, plate_count=1),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, bar_pos_w=(12.0, 20.0, 12.0), stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "wrist_flex"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # --- supported_curls ---
    # Lying Bicep Curl, dumbbells: supine, upper arms angled ~30 deg from torso beside the bench
    MovementTemplate(
        ez_id="lyingBicepCurl",
        name="Lying Bicep Curl",
        stance="supine_bench",
        muscles=("Biceps & Brachialis",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, "shoulder": (20, 40), "elv": (-55, -20)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (105, 135)}},
        camera=(54.0, 20.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": -38, "shoulder": 30, "shoulder_rot": 0, "elbow": 8, "pro_sup": -70, "wrist_flex": 0, "wrist_dev": 5},
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": -38, "shoulder": 30, "shoulder_rot": 0, "elbow": 125, "pro_sup": -70, "wrist_flex": 0, "wrist_dev": 5},
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=12.0, sides="both", grip="supinated"),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=16.0, stiff_joints=("hip", "knee", "lumbar", "elbow", "shoulder", "elv")),
            ),
        ),
    ),
    # Lying Bicep Curl, cable: on the floor, legs out, the low pulley at the feet
    MovementTemplate(
        ez_id="lyingBicepCurl",
        name="Lying Bicep Curl",
        stance="floor_supine_long",
        muscles=("Biceps & Brachialis",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, "knee": (0, 12), "shoulder": (80, 105)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (105, 135)}},
        camera=(54.0, 20.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 0, "knee": 4, "ankle": 0, "elv": 84, "shoulder": 95, "shoulder_rot": 0, "elbow": 8, "pro_sup": -70, "wrist_flex": 0},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.70, -0.40),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 0, "knee": 4, "ankle": 0, "elv": 84, "shoulder": 95, "shoulder_rot": 0, "elbow": 125, "pro_sup": -70, "wrist_flex": 0},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.50, -0.55),
            palm_dir_r=(0.0, 0.5, -0.86),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=12.0, grip="supinated", grip_offset=0.20, cable_anchor_r=(0.0, 0.36, 1.30), attachment="straight_bar"),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=16.0, bar_pos_w=(14.0, 22.0, 16.0), stiff_joints=("hip", "knee", "lumbar", "elbow", "shoulder")),
            ),
        ),
    ),
    # Bicep Curl machine: seated, upper arms resting flush down the angled pad, handles curl to the shoulders
    MovementTemplate(
        ez_id="bicepCurl",
        name="Bicep Curl",
        stance="seated_preacher",
        muscles=("Biceps & Brachialis", "Forearms"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "neck": (-36, -8), "shoulder": (60, 92)},
        reach={"start": {"elbow": (5, 32)}, "end": {"elbow": (92, 132)}},
        camera=(54.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 106, "knee": 84, "lumbar": 0, "girdle_pro": 16, "elv": 84, "shoulder": 78, "shoulder_rot": 0, "elbow": 18, "pro_sup": -65},
            pelvis_pos_r=(0.0, 0.53, -0.02),
            pelvis_deg=(24.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.914, 0.407),
            bar_pos_r=(0.0, 0.86, 0.68),
            palm_dir_r=(0.0, 0.7, 0.7),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 106, "knee": 84, "lumbar": 0, "girdle_pro": 16, "elv": 84, "shoulder": 78, "shoulder_rot": 0, "elbow": 116, "pro_sup": -65},
            pelvis_pos_r=(0.0, 0.53, -0.02),
            pelvis_deg=(24.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.914, 0.407),
            bar_pos_r=(0.0, 1.20, 0.52),
            palm_dir_r=(0.0, 0.4, -0.9),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="preacher_curl", mass_kg=14.0, load_target="hands", load_dir_r=(0.0, -0.75, 0.66)),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=120.0, stiff_joints=("neck", "hip", "knee", "lumbar", "girdle_pro", "shoulder_rot", "elbow", "shoulder", "elv")),
            ),
        ),
    ),
    # --- concentration_curls ---
    # Reverse grip concentration curl: the seated concentration curl with the palm down, elbow on the inner thigh
    MovementTemplate(
        ez_id="reverseGripConcentrationCurl",
        name="Reverse Grip Concentration Curl",
        stance="seated_wide",
        muscles=("Brachialis", "Brachioradialis"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE_UNILATERAL, "shoulder_l": (35, 55)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (105, 135)}},
        camera=(36.0, 18.0),
        start_pose=PoseIntent(
            joints={**_SEATED_BASE, "elbow_l": 10, "pro_sup_l": 70, "shoulder_rot_l": 0},
            pelvis_deg=(40.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.766, 0.643),
        ),
        end_pose=PoseIntent(
            joints={**_SEATED_BASE, "elbow_l": 125, "pro_sup_l": 70, "shoulder_rot_l": 0},
            pelvis_deg=(40.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.766, 0.643),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=8.0, sides="left", grip="pronated"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "elbow_l", "shoulder_l", "shoulder_rot_l", "pro_sup_l")),
            ),
        ),
    ),
    # Barbell concentration curl: hinged forward, the upper arms hang plumb and only the elbows move
    MovementTemplate(
        ez_id="concentrationCurl",
        name="Concentration Curl",
        stance="standing_bilateral",
        muscles=("Biceps & Brachialis",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "hip": (64, 88), "knee": (15, 35), "shoulder": (50, 66)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (105, 145)}},
        camera=(56.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 74, "knee": 24, "ankle": 8, "elv": 78, "shoulder": 58, "shoulder_rot": 0, "elbow": 6, "pro_sup": -70, "wrist_flex": 0},
            pelvis_pos_r=(0.0, 0.82, -0.22),
            pelvis_deg=(58.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.54, 0.84),
            bar_pos_r=(0.0, 0.42, 0.14),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 74, "knee": 24, "ankle": 8, "elv": 78, "shoulder": 58, "shoulder_rot": 0, "elbow": 135, "pro_sup": -70, "wrist_flex": 0},
            pelvis_pos_r=(0.0, 0.82, -0.22),
            pelvis_deg=(58.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.54, 0.84),
            palm_dir_r=(0.0, 0.5, -0.86),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=20.0, grip_offset=0.12, grip="supinated", plate_count=1),
                motion=MotionPlan(mode="joint_drive", com_w=58.0, pelvis_rot_w=20.0, bar_pos_w=(14.0, 22.0, 14.0), stiff_joints=("knee", "hip", "lumbar", "elv", "shoulder"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # --- triceps_extra ---
    # 1. Close-Grip Bench Press (Smith): supine on flat bench, narrow pronated grip over lower sternum along vertical Smith rails
    MovementTemplate(
        ez_id="benchPressCloseGrip",
        name="Bench Press Close Grip",
        stance="supine_bench",
        muscles=("Triceps Brachii", "Pectoralis Major"),
        form={**NEUTRAL_NECK, **BAR_IN_PALM_HEEL, **BENCH_SPINE, **KNEES_OVER_TOES, "shoulder": (15, 95)},
        reach={"start": {"elbow": (110, 150), "shoulder_elv": (20, 55)}, "end": LOCKED_ELBOWS},
        camera=(44.0, 24.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 24, "hip_add": -18, "knee": 90, "elv": -62, "shoulder": 46, "shoulder_rot": -8, "elbow": 98, "pro_sup": 70},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.67, -0.20),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 24, "hip_add": -18, "knee": 90, "elv": 78, "shoulder": 92, "shoulder_rot": 12, "elbow": 5, "pro_sup": 70},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.14, -0.20),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="smith", mass_kg=60.0, grip_offset=0.21),
                motion=MotionPlan(mode="bench_touch", pelvis_rot_w=14.0, touch_footward_m=0.08, stiff_joints=("elbow",)),
            ),
        ),
    ),
    # 2. Cable Skullcrusher: supine on flat bench facing away from low rear pulley, straight bar lowered behind forehead then locked out
    MovementTemplate(
        ez_id="skullcrusher",
        name="Skullcrusher",
        stance="supine_bench",
        muscles=("Triceps Brachii",),
        form={**NEUTRAL_WRIST, **BENCH_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES, "shoulder": (85, 125)},
        reach={"start": {"elbow": (95, 130)}, "end": LOCKED_ELBOWS},
        camera=(54.0, 20.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": 84, "shoulder": 106, "shoulder_rot": 0, "elbow": 112, "pro_sup": 70},
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.20, 0.72, -0.46),
            hand_pos_r_r=(-0.20, 0.72, -0.46),
            palm_dir_r=(0.0, -0.5, 0.86),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": 84, "shoulder": 102, "shoulder_rot": 0, "elbow": 8, "pro_sup": 70},
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.20, 1.13, -0.36),
            hand_pos_r_r=(-0.20, 1.13, -0.36),
            palm_dir_r=(0.0, 0.1, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=18.0, grip="pronated", cable_anchor_r=(0.0, 0.56, -1.05), attachment="straight_bar"),
                motion=MotionPlan(mode="joint_drive", hand_track_w=18.0, pelvis_rot_w=16.0, stiff_joints=("elbow", "shoulder")),
            ),
        ),
    ),
    # 3. Overhead Barbell Triceps Extension: standing tall, upper arms vertical beside ears behind head to overhead lockout
    MovementTemplate(
        ez_id="tricepsExtension",
        name="Triceps Extension",
        stance="standing_bilateral",
        muscles=("Triceps Brachii",),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **OVERHEAD_BAR_PALM, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "shoulder": (158, 180)},
        reach={"start": {"elbow": (110, 145)}, "end": LOCKED_ELBOWS},
        camera=(54.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "lumbar": 0, "elv": 84, "shoulder": 174, "shoulder_rot": 10, "elbow": 134, "pro_sup": 72},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 1.56, -0.22),
            palm_dir_r=(0.0, 0.60, 0.80),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "lumbar": 0, "elv": 84, "shoulder": 172, "shoulder_rot": 12, "elbow": 8, "pro_sup": 72},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 2.08, -0.04),
            palm_dir_r=(0.0, 0.60, 0.80),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=22.0, grip_offset=0.19, plate_count=1),
                motion=MotionPlan(mode="joint_drive", com_w=68.0, pelvis_rot_w=34.0, bar_pos_w=(14.0, 22.0, 16.0), stiff_joints=("knee", "hip", "lumbar", "elv", "shoulder", "shoulder_rot", "elbow"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 4. Overhead Cable Triceps Extension: standing facing away from low rear pulley with split rope and athletic forward lean
    MovementTemplate(
        ez_id="tricepsExtension",
        name="Triceps Extension",
        stance="standing_bilateral",
        muscles=("Triceps Brachii",),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES, "hip": (-5, 32), "knee": (0, 24), "shoulder": (125, 180)},
        reach={"start": {"elbow": (95, 135)}, "end": LOCKED_ELBOWS},
        camera=(58.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 22, "knee": 14, "elv": 80, "shoulder": 148, "shoulder_rot": -10, "elbow": 115, "pro_sup": 0},
            pelvis_deg=(22.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.93, 0.37),
            hand_pos_l_r=(0.08, 1.50, 0.08),
            hand_pos_r_r=(-0.08, 1.50, 0.08),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 22, "knee": 14, "elv": 80, "shoulder": 148, "shoulder_rot": -10, "elbow": 8, "pro_sup": 0},
            pelvis_deg=(22.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.93, 0.37),
            hand_pos_l_r=(0.08, 1.90, 0.44),
            hand_pos_r_r=(-0.08, 1.90, 0.44),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=9.0, grip="neutral", cable_anchor_r=(0.0, 0.45, -0.78), attachment="rope"),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, hand_track_w=16.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 5. Cable Triceps Kickback: bent-over facing low pulley, working upper arm tucked parallel to floor, extending elbow straight back
    MovementTemplate(
        ez_id="cableKickback",
        name="Cable Kickback",
        stance="standing_bilateral",
        muscles=("Triceps Brachii",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE_UNILATERAL, **KNEES_OVER_TOES, "hip": (55, 88), "knee": (12, 36), "shoulder_r": (35, 70)},
        reach={"start": {"elbow": (80, 125)}, "end": LOCKED_ELBOWS},
        camera=(-72.0, 14.0),
        start_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "hip": 70, "knee": 24, "ankle": 8, "lumbar": 0, "lumbar_lat": 0, "lumbar_rot": 0,
                "elv_r": -56, "shoulder_r": 48, "shoulder_rot_r": 0, "elbow_r": 106, "pro_sup": 0,
                "elv_l": 70, "shoulder_l": 35, "shoulder_rot_l": 0, "elbow_l": 25,
            },
            pelvis_pos_r=(0.0, 0.83, -0.20),
            pelvis_deg=(58.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.53, 0.85),
            palm_dir_r=(1.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "hip": 70, "knee": 24, "ankle": 8, "lumbar": 0, "lumbar_lat": 0, "lumbar_rot": 0,
                "elv_r": -64, "shoulder_r": 56, "shoulder_rot_r": 0, "elbow_r": 6, "pro_sup": 0,
                "elv_l": 70, "shoulder_l": 35, "shoulder_rot_l": 0, "elbow_l": 25,
            },
            pelvis_pos_r=(0.0, 0.83, -0.20),
            pelvis_deg=(58.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.53, 0.85),
            palm_dir_r=(1.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=6.0, sides="right", grip="neutral", cable_anchor_r=(-0.32, 0.45, 0.82), attachment="handle"),
                motion=MotionPlan(
                    mode="joint_drive",
                    symmetric=False,
                    com_w=64.0,
                    pelvis_rot_w=28.0,
                    stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "lumbar_rot", "shoulder_rot_r", "elbow_r", "shoulder_r", "elv_r", "elv_l", "shoulder_l", "elbow_l"),
                    soft_joints=("ankle",),
                ),
            ),
        ),
    ),
    # 6. Bench Dip (Bodyweight): palms on sideways bench behind hips, heels on floor in front, torso upright close to bench
    MovementTemplate(
        ez_id="benchDip",
        name="Bench Dip",
        stance="bench_dip",
        muscles=("Triceps Brachii", "Anterior Deltoid"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, "knee": (0, 12), "shoulder": (5, 85), "wrist_flex": (-85, -35)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (75, 115)}},
        lockout_hands_under="free",
        camera=(62.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 67, "knee": 4, "ankle": -5, "lumbar": 0, "elv": -86, "shoulder": 49, "shoulder_rot": 0, "elbow": 12, "pro_sup": 82, "wrist_flex": -65},
            pelvis_pos_r=(0.0, 0.44, -0.05),
            pelvis_deg=(6.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 0.44, -0.23),
            hand_pos_r_r=(-0.24, 0.44, -0.23),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 84, "knee": 4, "ankle": -17, "lumbar": 0, "elv": -87, "shoulder": 81, "shoulder_rot": 0, "elbow": 90, "pro_sup": 84, "wrist_flex": -65},
            pelvis_pos_r=(0.0, 0.24, -0.06),
            pelvis_deg=(6.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 0.44, -0.23),
            hand_pos_r_r=(-0.24, 0.44, -0.23),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.15, track_pelvis_z=True, hand_track_w=16.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "neck", "pro_sup", "elbow")),
            ),
        ),
    ),
    # 7. Machine-Assisted Triceps Dip: kneeling upright on assistance knee pad, gripping parallel dip bars
    MovementTemplate(
        ez_id="tricepsDip",
        name="Triceps Dip",
        stance="assisted_dip",
        muscles=("Triceps Brachii", "Anterior Deltoid"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **NEUTRAL_WRIST, "hip": (0, 25), "knee": (80, 115), "elbow": (0, 110)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (70, 105)}},
        camera=(-46.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 10, "shoulder": 12, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0, "hip": 6, "hip_add": -4, "hip_rot": 0, "knee": 96, "ankle": -18},
            pelvis_pos_r=(0.0, 1.24, -0.01),
            pelvis_deg=(3.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.05),
            hand_pos_l_r=(0.28, 1.24, 0.0),
            hand_pos_r_r=(-0.28, 1.24, 0.0),
            palm_dir_r=(1.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": -46, "shoulder": 48, "shoulder_rot": -6, "elbow": 92, "pro_sup": 0, "hip": 10, "hip_add": -4, "hip_rot": 0, "knee": 96, "ankle": -18},
            pelvis_pos_r=(0.0, 1.00, -0.02),
            pelvis_deg=(5.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.996, 0.09),
            hand_pos_l_r=(0.28, 1.24, 0.0),
            hand_pos_r_r=(-0.28, 1.24, 0.0),
            palm_dir_r=(1.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="assisted_dip", mass_kg=25.0, grip="neutral", load_target="knees", load_dir_r=(0.0, 1.0, 0.0)),
                motion=MotionPlan(duration_s=2.15, com_w=64.0, pelvis_rot_w=32.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar", "elbow", "shoulder", "elv", "pro_sup", "wrist_flex", "wrist_dev")),
            ),
        ),
    ),
    # --- forearms ---
    # 1. Seated Palms Up Wrist Curl (Dumbbell): forearms supported on thighs, supinated wrist extension -> flexion
    MovementTemplate(
        ez_id="seatedPalmsUpWristCurl",
        name="Seated Palms Up Wrist Curl",
        stance="seated_free",
        muscles=("Wrist Flexors",),
        form={**_SEATED_FOREARM_FORM, "pro_sup": (-89, -55), "wrist_flex": (-65, 45)},
        reach={"start": {"flexion": (-62, -18)}, "end": {"flexion": (20, 45)}},
        camera=(52.0, 18.0),
        start_pose=PoseIntent(
            joints={**_SEATED_FOREARM_JOINTS, "pro_sup": -85, "wrist_flex": -45},
            pelvis_deg=(45.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.707, 0.707),
        ),
        end_pose=PoseIntent(
            joints={**_SEATED_FOREARM_JOINTS, "pro_sup": -85, "wrist_flex": 38},
            pelvis_deg=(45.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.707, 0.707),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=6.0, sides="both", grip="supinated"),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=28.0, stiff_joints=_SEATED_STIFF),
            ),
        ),
    ),
    # 2. Wrist Curl (Barbell + Dumbbell): seated with forearms supported on thighs, supinated wrist extension -> flexion
    MovementTemplate(
        ez_id="wristCurl",
        name="Wrist Curl",
        stance="seated_free",
        muscles=("Wrist Flexors",),
        form={**_SEATED_FOREARM_FORM, "pro_sup": (-89, -55), "wrist_flex": (-65, 45)},
        reach={"start": {"flexion": (-62, -18)}, "end": {"flexion": (20, 45)}},
        camera=(44.0, 20.0),
        start_pose=PoseIntent(
            joints={**_SEATED_FOREARM_JOINTS, "pro_sup": -85, "wrist_flex": -45},
            pelvis_deg=(45.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.707, 0.707),
            bar_pos_r=(0.0, 0.495, 0.645),
            palm_dir_r=(0.0, 0.54, 0.84),
        ),
        end_pose=PoseIntent(
            joints={**_SEATED_FOREARM_JOINTS, "pro_sup": -85, "wrist_flex": 38},
            pelvis_deg=(45.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.707, 0.707),
            bar_pos_r=(0.0, 0.558, 0.625),
            palm_dir_r=(0.0, 0.93, -0.37),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=12.0, grip_offset=0.23, grip="supinated", plate_count=1),
                motion=MotionPlan(
                    mode="joint_drive",
                    pelvis_rot_w=32.0,
                    bar_pos_w=(10.0, 14.0, 10.0),
                    stiff_joints=(*_SEATED_STIFF, "wrist_flex"),
                ),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=6.0, sides="both", grip="supinated"),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=28.0, stiff_joints=_SEATED_STIFF),
            ),
        ),
    ),
    # 3. Reverse Wrist Curl (Barbell + Dumbbell): seated with forearms on thighs, pronated wrist flexion -> extension
    MovementTemplate(
        ez_id="reverseWristCurl",
        name="Reverse Wrist Curl",
        stance="seated_free",
        muscles=("Wrist Extensors",),
        form={**_SEATED_FOREARM_FORM, "pro_sup": (55, 89), "wrist_flex": (-78, 45)},
        reach={"start": {"flexion": (12, 45)}, "end": {"flexion": (-78, -32)}},
        camera=(52.0, 18.0),
        start_pose=PoseIntent(
            joints={**_SEATED_FOREARM_JOINTS, "pro_sup": 85, "wrist_flex": 36},
            pelvis_deg=(45.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.707, 0.707),
            bar_pos_r=(0.0, 0.469, 0.589),
            palm_dir_r=(0.0, -0.69, -0.72),
        ),
        end_pose=PoseIntent(
            joints={**_SEATED_FOREARM_JOINTS, "pro_sup": 85, "wrist_flex": -55},
            pelvis_deg=(45.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.707, 0.707),
            bar_pos_r=(0.0, 0.569, 0.633),
            palm_dir_r=(0.0, -0.81, 0.58),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=8.0, grip_offset=0.18, grip="pronated", plate_count=1),
                motion=MotionPlan(
                    mode="joint_drive",
                    pelvis_rot_w=32.0,
                    bar_pos_w=(10.0, 14.0, 10.0),
                    stiff_joints=(*_SEATED_STIFF, "wrist_flex"),
                ),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=4.0, sides="both", grip="pronated"),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=28.0, stiff_joints=_SEATED_STIFF),
            ),
        ),
    ),
    # 4. Wrist Roller (Bodyweight): standing tall, arms extended forward at shoulder height, alternating wrist rotation winding plate up
    MovementTemplate(
        ez_id="wristRoller",
        name="Wrist Roller",
        stance="standing_bilateral",
        muscles=("Wrist Extensors", "Wrist Flexors"),
        form={**NEUTRAL_NECK, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "shoulder": (72, 95), "elbow": (2, 22), "pro_sup": (55, 89), "wrist_flex": (-72, 45)},
        reach={"start": {"flexion_l": (12, 45), "flexion_r": (-72, -25)}, "end": {"flexion_l": (-72, -25), "flexion_r": (12, 45)}},
        camera=(54.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 86, "shoulder": 84, "shoulder_rot": 0, "elbow": 8, "pro_sup": 72, "wrist_flex_l": 32, "wrist_flex_r": -52},
            pelvis_deg=(2.0, 0.0, 0.0),
            hand_pos_l_r=(0.16, 1.39, 0.61),
            hand_pos_r_r=(-0.16, 1.39, 0.61),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 4, "elv": 86, "shoulder": 84, "shoulder_rot": 0, "elbow": 8, "pro_sup": 72, "wrist_flex_l": -52, "wrist_flex_r": 32},
            pelvis_deg=(2.0, 0.0, 0.0),
            hand_pos_l_r=(0.16, 1.39, 0.61),
            hand_pos_r_r=(-0.16, 1.39, 0.61),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", mass_kg=5.0, grip="pronated", grip_offset=0.16, wrist_roller=True),
                motion=MotionPlan(
                    mode="joint_drive",
                    symmetric=False,
                    com_w=64.0,
                    hand_track_w=20.0,
                    pelvis_rot_w=24.0,
                    stiff_joints=("neck", "knee", "hip", "lumbar", "lumbar_lat", "lumbar_rot", "shoulder", "elv", "shoulder_rot", "elbow", "pro_sup", "wrist_flex"),
                    soft_joints=("ankle",),
                ),
            ),
        ),
    ),
]
