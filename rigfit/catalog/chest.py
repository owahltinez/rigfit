"""Bench press, push-up, dip, chest fly, and band pressing MovementTemplates."""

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
    SOFT_ELBOWS,
    SQUARE,
    SQUARE_UNILATERAL,
)
from rigfit.recipes import (
    ImplementSpec,
    MotionPlan,
    MovementTemplate,
    PoseIntent,
    VariantSpec,
)

CHEST_TEMPLATES: list[MovementTemplate] = [
    # --- push_upper ---
    # 1. Bench Press: BB (real chest contact) + DB + Smith
    MovementTemplate(
        ez_id="benchPress",
        name="Bench Press",
        stance="supine_bench",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, "shoulder": (25, 95)},
        reach={"start": {"elbow": (115, 145), "shoulder_elv": (35, 75)}, "end": LOCKED_ELBOWS},
        camera=(44.0, 24.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": -45, "shoulder": 68, "shoulder_rot": -35, "elbow": 94, "pro_sup": 70},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.67, -0.15),
            hand_pos_l_r=(0.34, 0.68, -0.15),
            hand_pos_r_r=(-0.34, 0.68, -0.15),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": 74, "shoulder": 92, "shoulder_rot": 20, "elbow": 5, "pro_sup": 70},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.20, -0.25),
            # At arm's length over the shoulders; a lower target would hold the elbows bent
            hand_pos_l_r=(0.24, 1.20, -0.24),
            hand_pos_r_r=(-0.24, 1.20, -0.24),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        variants=(
            VariantSpec(
                # About 1.5x shoulder width
                implement=ImplementSpec(kind="barbell", mass_kg=80.0, grip_offset=0.34),
                motion=MotionPlan(mode="bench_touch", pelvis_rot_w=14.0),
                form=BAR_IN_PALM_HEEL,
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=28.0, sides="both", grip="pronated", handle_line="upper_arm"),
                # The dumbbells start beside the chest at the nipple line on vertical forearms, elbows about 55 deg out from the trunk
                start_override=PoseIntent(
                    joints={"elv": -10, "shoulder": 65, "elbow": 125, "wrist_flex": -10},
                    hand_pos_l_r=(0.35, 0.73, -0.10),
                    hand_pos_r_r=(-0.35, 0.73, -0.10),
                    palm_dir_r=(0.0, 0.8, 0.6),
                    forearms_vertical=True,
                ),
                motion=MotionPlan(mode="joint_drive", hand_track_w=20.0, pelvis_rot_w=14.0, soft_joints=("elv", "shoulder")),
            ),
            VariantSpec(
                # The barbell's grip, the rails set where the bar touches the chest at the nipple line
                implement=ImplementSpec(kind="smith", mass_kg=70.0, grip_offset=0.34),
                start_override=PoseIntent(bar_pos_r=(0.0, 0.69, -0.20)),
                end_override=PoseIntent(bar_pos_r=(0.0, 1.14, -0.20)),
                motion=MotionPlan(mode="bench_touch", pelvis_rot_w=14.0, stiff_joints=("elbow",)),
                form=BAR_IN_PALM_HEEL,
            ),
        ),
    ),
    # 2. Close-Grip Bench Press: BB-only!
    MovementTemplate(
        ez_id="benchPressCloseGrip",
        name="Bench Press Close Grip",
        stance="supine_bench",
        muscles=("Triceps Brachii", "Pectoralis Major"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, "shoulder": (15, 95)},
        reach={"start": {"elbow": (120, 150), "shoulder_elv": (20, 55)}, "end": LOCKED_ELBOWS},
        camera=(44.0, 24.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 24, "hip_add": -18, "knee": 90, "elv": -45, "shoulder": 62, "shoulder_rot": -32, "elbow": 128, "pro_sup": 70, "wrist_flex": -18},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.65, -0.15),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 24, "hip_add": -18, "knee": 90, "elv": 78, "shoulder": 92, "shoulder_rot": 12, "elbow": 5, "pro_sup": 70, "wrist_flex": -18},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.20, -0.25),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=60.0, grip_offset=0.28),
                # Shoulder-width grip keeps wrists straight while touching the lower chest cleanly
                motion=MotionPlan(mode="bench_touch", pelvis_rot_w=14.0, touch_footward_m=0.0),
                form=BAR_IN_PALM_HEEL,
            ),
        ),
    ),
    # 3. Incline Bench Press: BB + DB + Smith
    MovementTemplate(
        ez_id="inclineBenchPress",
        name="Incline Bench Press",
        stance="incline_bench_32",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES},
        reach={"start": {"elbow": (110, 145), "shoulder_elv": (35, 75)}, "end": LOCKED_ELBOWS},
        camera=(70.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 48, "hip_add": -16, "knee": 88, "lumbar": 0, "elv": -30, "shoulder": 56, "shoulder_rot": -38, "elbow": 115, "pro_sup": 70},
            pelvis_deg=(-56.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.98, -0.18),
            hand_pos_l_r=(0.34, 0.98, -0.18),
            hand_pos_r_r=(-0.34, 0.98, -0.18),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 48, "hip_add": -16, "knee": 88, "lumbar": 0, "elv": 72, "shoulder": 118, "shoulder_rot": 10, "elbow": 6, "pro_sup": 70},
            pelvis_deg=(-56.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.48, -0.27),
            hand_pos_l_r=(0.24, 1.50, -0.26),
            hand_pos_r_r=(-0.24, 1.50, -0.26),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=65.0, grip_offset=0.35),
                start_override=PoseIntent(joints={"elv": -12}, forearms_vertical=True),
                end_override=PoseIntent(joints={"elv": 48, "shoulder_rot": 0}),
                motion=MotionPlan(mode="bench_touch", pelvis_rot_w=24.0, touch_footward_m=-0.03, stiff_joints=("lumbar", "elbow")),
                form={**BAR_IN_PALM_HEEL, "shoulder": (25, 125)},
                camera=(38.0, 16.0),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=24.0, sides="both", grip="pronated", handle_line="upper_arm"),
                # The handles come down level with the upper chest, beside it, on vertical forearms
                start_override=PoseIntent(
                    joints={"neck": NEUTRAL_NECK_DEG, "elv": -40, "shoulder": 48, "shoulder_rot": -49, "elbow": 141, "wrist_flex": 0},
                    hand_pos_l_r=(0.34, 0.963, -0.162),
                    hand_pos_r_r=(-0.34, 0.963, -0.162),
                    forearms_vertical=True,
                ),
                # Locked out straight over the shoulders
                end_override=PoseIntent(
                    joints={"neck": NEUTRAL_NECK_DEG, "elv": 80, "shoulder": 138, "wrist_flex": -10},
                    hand_pos_l_r=(0.21, 1.46, -0.28),
                    hand_pos_r_r=(-0.21, 1.46, -0.28),
                ),
                motion=MotionPlan(mode="joint_drive", hand_track_w=20.0, pelvis_rot_w=24.0, stiff_joints=("lumbar",), soft_joints=("elv", "shoulder")),
                form=NEUTRAL_NECK,
            ),
            VariantSpec(
                implement=ImplementSpec(kind="smith", mass_kg=65.0, grip_offset=0.35),
                start_override=PoseIntent(bar_pos_r=(0.0, 0.99, -0.18), forearms_vertical=True),
                end_override=PoseIntent(bar_pos_r=(0.0, 1.48, -0.18), joints={"shoulder": 105}),
                motion=MotionPlan(mode="bench_touch", pelvis_rot_w=24.0, touch_footward_m=-0.03, stiff_joints=("lumbar", "elbow")),
                form={**BAR_IN_PALM_HEEL, "shoulder": (25, 125)},
                camera=(38.0, 16.0),
            ),
        ),
    ),
    # 4. Decline Bench Press: DB
    MovementTemplate(
        ez_id="declineBenchPress",
        name="Decline Bench Press",
        stance="decline_bench",
        muscles=("Pectoralis Major", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, "shoulder": (35, 95)},
        reach={"start": {"elbow": (115, 145), "shoulder_elv": (40, 80)}, "end": LOCKED_ELBOWS},
        camera=(44.0, 22.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "lumbar": 8, "hip": -24, "hip_add": -20, "knee": 68, "ankle": -2, "elv": -45, "shoulder": 64, "shoulder_rot": -32, "elbow": 98, "pro_sup": 70},
            pelvis_deg=(-94.0, 0.0, 0.0),
            hand_pos_l_r=(0.34, 0.60, -0.14),
            hand_pos_r_r=(-0.34, 0.60, -0.14),
            palm_dir_r=(0.0, 0.80, 0.60),
            forearms_vertical=True,
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "lumbar": 8, "hip": -24, "hip_add": -20, "knee": 68, "ankle": -2, "elv": 74, "shoulder": 78, "shoulder_rot": 18, "elbow": 5, "pro_sup": 70},
            pelvis_deg=(-94.0, 0.0, 0.0),
            hand_pos_l_r=(0.22, 1.12, -0.16),
            hand_pos_r_r=(-0.22, 1.12, -0.16),
            palm_dir_r=(0.0, 0.96, 0.28),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=24.0, sides="both", grip="pronated", handle_line="upper_arm"),
                motion=MotionPlan(mode="joint_drive", hand_track_w=20.0, pelvis_rot_w=18.0, soft_joints=("elv", "shoulder")),
            ),
        ),
    ),
    # 5. Chest Fly: DB on flat bench
    MovementTemplate(
        ez_id="chestFly",
        name="Chest Fly",
        stance="supine_bench",
        muscles=("Pectoralis Major", "Anterior Deltoid"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, **SOFT_ELBOWS},
        reach={"start": {"elv_angle": (-25, 0), "shoulder_elv": (75, 95)}, "end": {"elv_angle": (75, 105), "shoulder_elv": (65, 90)}},
        camera=(40.0, 26.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": -16, "shoulder": 86, "shoulder_rot": -40, "elbow": 18, "pro_sup": -50},
            pelvis_pos_r=(0.0, 0.56, 0.24),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": 88, "shoulder": 72, "shoulder_rot": -6, "elbow": 16, "pro_sup": 18},
            pelvis_pos_r=(0.0, 0.56, 0.24),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=14.0, sides="both", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=18.0, stiff_joints=("elbow", "lumbar", "hip", "knee", "pro_sup")),
            ),
        ),
    ),
    # 6. Incline Chest Fly: DB on 32-deg incline bench
    MovementTemplate(
        ez_id="inclineChestFly",
        name="Incline Chest Fly",
        stance="incline_bench_32",
        muscles=("Pectoralis Major", "Anterior Deltoid"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, **SOFT_ELBOWS},
        reach={"start": {"elv_angle": (-22, 5), "shoulder_elv": (75, 95)}, "end": {"elv_angle": (75, 108), "shoulder_elv": (85, 115)}},
        camera=(42.0, 22.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 48, "hip_add": -16, "knee": 88, "lumbar": 0, "elv": -12, "shoulder": 84, "shoulder_rot": -38, "elbow": 21, "pro_sup": -45},
            pelvis_deg=(-56.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 48, "hip_add": -16, "knee": 88, "lumbar": 0, "elv": 94, "shoulder": 94, "shoulder_rot": -4, "elbow": 21, "pro_sup": 18},
            pelvis_deg=(-56.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=12.0, sides="both", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=24.0, stiff_joints=("lumbar", "neck", "elbow", "pro_sup")),
            ),
        ),
    ),
    # 7. Overhead Press: BB (clear-face path + balanced midfoot lockout!) + DB standing
    MovementTemplate(
        ez_id="overheadPress",
        name="Overhead Press",
        stance="standing_bilateral",
        muscles=("Anterior Deltoid", "Lateral Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES},
        reach={"start": {"elbow": (95, 135), "shoulder_elv": (35, 80)}, "end": LOCKED_ELBOWS},
        camera=(52.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "elv": 76, "shoulder": 44, "shoulder_rot": -10, "elbow": 118, "pro_sup": 70},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 1.38, 0.115),
            palm_dir_r=(0.0, 0.60, 0.80),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "elv": 70, "shoulder": 166, "shoulder_rot": -18, "elbow": 6, "pro_sup": 70},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 2.06, -0.02),
            # A loaded bar rests on the palms over the forearms, so the palms tilt forward and up under it
            palm_dir_r=(0.0, 0.60, 0.80),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=45.0, grip_offset=0.29, plate_count=1),
                motion=MotionPlan(mode="ohp_clear_face", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar"), soft_joints=("ankle",)),
                form=OVERHEAD_BAR_PALM,
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=16.0, sides="both", grip="pronated", handle_line="across"),
                start_override=PoseIntent(
                    joints={"elv": 36, "shoulder": 64, "shoulder_rot": -56, "elbow": 110, "pro_sup": 64, "wrist_flex": 0},
                    palm_dir_r=(0.0, 0.08, 0.997),
                    forearms_vertical=True,
                ),
                end_override=PoseIntent(
                    joints={"elv": 44, "shoulder": 172, "shoulder_rot": -24, "elbow": 8, "pro_sup": 64, "wrist_flex": 0},
                    palm_dir_r=(0.0, 0.15, 0.98),
                ),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "shoulder", "elbow"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 8. Seated Overhead Press: BB-only on upright bench
    MovementTemplate(
        ez_id="seatedOverheadPress",
        name="Seated Overhead Press",
        stance="seated_upright",
        muscles=("Anterior Deltoid", "Lateral Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE},
        # The bar starts low under the chin on vertical forearms, so the elbows are deeply bent
        reach={"start": {"elbow": (130, 150)}, "end": LOCKED_ELBOWS},
        camera=(50.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 82, "knee": 88, "lumbar": 0, "elv": 60, "shoulder": 30, "shoulder_rot": -30, "elbow": 149, "pro_sup": 70},
            pelvis_deg=(-10.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.13, 0.23),
            palm_dir_r=(0.0, 0.60, 0.80),
        ),
        # Locked out over the head, as far back as the shoulders reach with the back on the pad
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 82, "knee": 88, "lumbar": 0, "elv": 50, "shoulder": 172, "shoulder_rot": -25, "elbow": 6, "pro_sup": 70},
            pelvis_deg=(-10.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.70, 0.07),
            palm_dir_r=(0.0, 0.60, 0.80),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=40.0, grip_offset=0.29, plate_count=1),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=24.0, bar_pos_w=(14.0, 24.0, 18.0), stiff_joints=("hip", "knee", "lumbar", "elbow")),
                form=OVERHEAD_BAR_PALM,
            ),
        ),
    ),
    # 9. Shoulder Press: DB seated + Leverage Machine
    MovementTemplate(
        ez_id="shoulderPress",
        name="Shoulder Press",
        stance="seated_upright",
        muscles=("Anterior Deltoid", "Lateral Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES},
        reach={"start": {"elbow": (90, 125), "shoulder_elv": (55, 85)}, "end": LOCKED_ELBOWS},
        camera=(44.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 82, "knee": 88, "lumbar": 0, "elv": 34, "shoulder": 68, "shoulder_rot": -58, "elbow": 106, "pro_sup": 65},
            pelvis_deg=(-10.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.15, 0.98),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 82, "knee": 88, "lumbar": 0, "elv": 46, "shoulder": 164, "shoulder_rot": -24, "elbow": 8, "pro_sup": 68},
            pelvis_deg=(-10.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.15, 0.98),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=16.0, sides="both", grip="pronated", handle_line="across"),
                start_override=PoseIntent(forearms_vertical=True),
                end_override=PoseIntent(joints={"elv": 44, "shoulder": 172}),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=26.0, stiff_joints=("hip", "knee", "lumbar", "shoulder", "elbow")),
            ),
            VariantSpec(
                stance="seated_machine_feet",
                # The levers pivot low behind the seat back and swing the handles up over the head
                implement=ImplementSpec(
                    kind="machine", machine_kind="shoulder_press", mass_kg=35.0, load_target="hands", load_dir_r=(0.0, -1.0, 0.0),
                    lever_pivot_r=(0.411, 1.19, -0.591), lever_axis_r=(0.96, 0.223, -0.171),
                ),
                start_override=PoseIntent(joints={"hip": 78}, pelvis_deg=(-7.0, 0.0, 0.0)),
                end_override=PoseIntent(joints={"hip": 78}, pelvis_deg=(-7.0, 0.0, 0.0)),
                motion=MotionPlan(mode="joint_drive", hand_track_w=40.0, pelvis_rot_w=26.0, stiff_joints=("hip", "knee", "lumbar", "shoulder", "elbow")),
            ),
        ),
    ),
    # 10. Arnold Press: DB-only! Rotating supinated front chest -> pronated overhead
    MovementTemplate(
        ez_id="arnoldPress",
        name="Arnold Press",
        stance="seated_upright",
        muscles=("Anterior Deltoid", "Lateral Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES},
        reach={"start": {"elbow": (95, 130), "elv_angle": (50, 85), "pro_sup": (-80, -45)}, "end": {**LOCKED_ELBOWS, "pro_sup": (40, 80)}},
        camera=(40.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 82, "knee": 88, "lumbar": 0, "elv": 68, "shoulder": 46, "shoulder_rot": -6, "elbow": 114, "pro_sup": -68},
            pelvis_deg=(-10.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 82, "knee": 88, "lumbar": 0, "elv": 44, "shoulder": 172, "shoulder_rot": -18, "elbow": 8, "pro_sup": 52},
            pelvis_deg=(-10.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.15, 0.98),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=14.0, sides="both", grip="supinated"),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=26.0, stiff_joints=("hip", "knee", "lumbar", "shoulder", "elbow", "pro_sup")),
            ),
        ),
    ),
    # --- push_bodyweight ---
    # Pseudo Planche Push Up: hands by the lower ribs, fingers back, shoulders leaning past the hands
    MovementTemplate(
        ez_id="pseudoPlanchePushup",
        name="Pseudo Planche Push Up",
        stance="floor_prone_hands",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={"lumbar": (-6, 6), **SQUARE, **NEUTRAL_NECK, "hip": (-5, 10), "hip_add": (-8, 6), "hip_rot": (-10, 10), "knee": (0, 8)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (95, 140)}},
        lockout_hands_under="free",
        camera=(88.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 2, "ankle": 20, "lumbar": 0, "elv": 60, "shoulder": 112, "shoulder_rot": 14, "elbow": 6, "pro_sup": 75, "wrist_flex": -60},
            pelvis_pos_r=(0.0, 0.34, 0.0),
            pelvis_deg=(70.0, 0.0, 0.0),
            hand_pos_l_r=(0.20, 0.0, 0.14),
            hand_pos_r_r=(-0.20, 0.0, 0.14),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 2, "ankle": 22, "lumbar": 0, "elv": 40, "shoulder": 85, "shoulder_rot": 0, "elbow": 128, "pro_sup": 75, "wrist_flex": -60},
            pelvis_pos_r=(0.0, 0.14, 0.0),
            pelvis_deg=(84.0, 0.0, 0.0),
            hand_pos_l_r=(0.20, 0.0, 0.14),
            hand_pos_r_r=(-0.20, 0.0, 0.14),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", hand_turn_deg=-60.0),
                motion=MotionPlan(mode="joint_drive", duration_s=1.95, track_pelvis_z=True, hand_track_w=16.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "elbow")),
            ),
        ),
    ),
    # Incline Push Up: hands on a bench, the body one straight line from heels to head, the chest lowered to the bench
    MovementTemplate(
        ez_id="inclinePushup",
        name="Incline Push Up",
        stance="floor_prone_hands_bench",
        muscles=("Pectoralis Major", "Triceps Brachii", "Anterior Deltoid"),
        form={"lumbar": (-6, 6), **SQUARE, **NEUTRAL_NECK, "hip": (-5, 10), "hip_add": (-8, 6), "hip_rot": (-10, 10), "knee": (0, 8)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (95, 140)}},
        camera=(54.0, 20.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 2, "ankle": 20, "lumbar": 0, "elv": 74, "shoulder": 63, "shoulder_rot": 14, "elbow": 6, "pro_sup": 75, "wrist_flex": -52},
            pelvis_pos_r=(0.0, 0.62, -0.18),
            pelvis_deg=(57.0, 0.0, 0.0),
            hand_pos_l_r=(0.28, 0.45, 0.17),
            hand_pos_r_r=(-0.28, 0.45, 0.17),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 2, "ankle": 22, "lumbar": 0, "elv": 30, "shoulder": 70, "shoulder_rot": 0, "elbow": 125, "pro_sup": 75, "wrist_flex": -45},
            pelvis_pos_r=(0.0, 0.52, -0.04),
            pelvis_deg=(73.0, 0.0, 0.0),
            hand_pos_l_r=(0.28, 0.45, 0.17),
            hand_pos_r_r=(-0.28, 0.45, 0.17),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(mode="joint_drive", duration_s=1.95, track_pelvis_z=True, hand_track_w=16.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "elbow")),
            ),
        ),
    ),
    # Knee Push Up: the push-up hinged at the knees, shins raised behind, the body one line from knees to head
    MovementTemplate(
        ez_id="kneePushup",
        name="Knee Push Up",
        stance="floor_prone_hands_knees",
        muscles=("Pectoralis Major", "Triceps Brachii", "Anterior Deltoid"),
        form={"lumbar": (-6, 6), **SQUARE, **NEUTRAL_NECK, "hip": (-5, 10), "hip_add": (-8, 6), "hip_rot": (-10, 10), "knee": (80, 125)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (95, 140)}},
        camera=(54.0, 20.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 100, "ankle": 0, "lumbar": 0, "elv": 74, "shoulder": 70, "shoulder_rot": 14, "elbow": 6, "pro_sup": 75, "wrist_flex": -52},
            pelvis_pos_r=(0.0, 0.30, -0.01),
            pelvis_deg=(64.0, 0.0, 0.0),
            hand_pos_l_r=(0.28, 0.0, 0.41),
            hand_pos_r_r=(-0.28, 0.0, 0.41),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 100, "ankle": 0, "lumbar": 0, "elv": 30, "shoulder": 60, "shoulder_rot": 0, "elbow": 128, "pro_sup": 75, "wrist_flex": -45},
            pelvis_pos_r=(0.0, 0.12, 0.05),
            pelvis_deg=(86.0, 0.0, 0.0),
            hand_pos_l_r=(0.28, 0.0, 0.41),
            hand_pos_r_r=(-0.28, 0.0, 0.41),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(mode="joint_drive", duration_s=1.95, track_pelvis_z=True, hand_track_w=16.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "elbow")),
            ),
        ),
    ),
    # Negative Dip: the lowering half of a dip, from a locked top to the deep position, knees bent behind
    MovementTemplate(
        ez_id="negativeDip",
        name="Negative Dip",
        stance="dip_bars",
        muscles=("Pectoralis Major", "Triceps Brachii", "Anterior Deltoid"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, "hip": (0, 25), "elbow": (0, 110)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (84, 110)}},
        camera=(38.0, 14.0),
        start_pose=PoseIntent(
            joints={"elv": 10, "shoulder": 14, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0, "hip": 8, "hip_add": -4, "hip_rot": 0, "knee": 48, "ankle": -20},
            pelvis_pos_r=(0.0, 1.24, -0.02),
            pelvis_deg=(18.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.94, 0.34),
        ),
        end_pose=PoseIntent(
            joints={"elv": -52, "shoulder": 58, "shoulder_rot": -10, "elbow": 94, "pro_sup": 0, "hip": 16, "hip_add": -4, "hip_rot": 0, "knee": 52, "ankle": -20},
            pelvis_pos_r=(0.0, 0.98, -0.04),
            pelvis_deg=(24.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.90, 0.43),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="neutral"),
                motion=MotionPlan(duration_s=2.15, com_w=64.0, pelvis_rot_w=32.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar", "elbow", "shoulder", "elv")),
            ),
        ),
    ),
    # Ring Dip: rings clear of shoulders turned out at top, elbows tracking back along the ribs to shoulder at/below elbow, legs tucked slightly behind
    MovementTemplate(
        ez_id="ringDip",
        name="Ring Dip",
        stance="rings",
        muscles=("Pectoralis Major", "Triceps Brachii", "Anterior Deltoid"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, "hip": (0, 30), "elbow": (0, 125)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (94, 125), "shoulder_elv": (56, 88)}},
        camera=(32.0, 14.0),
        start_pose=PoseIntent(
            joints={"elv": 10, "shoulder": 16, "shoulder_rot": 0, "elbow": 5, "pro_sup": 0, "hip": 8, "hip_add": -4, "hip_rot": 0, "knee": 40, "ankle": -18},
            pelvis_pos_r=(0.0, 1.38, 0.01),
            pelvis_deg=(10.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"elv": -54, "shoulder": 70, "shoulder_rot": -6, "elbow": 106, "pro_sup": 0, "hip": 12, "hip_add": -4, "hip_rot": 0, "knee": 42, "ankle": -18},
            pelvis_pos_r=(0.0, 1.00, 0.02),
            pelvis_deg=(20.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.15, com_w=64.0, pelvis_rot_w=48.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar", "elbow", "shoulder", "elv")),
            ),
        ),
    ),
    # --- chest_press_variants ---
    # Legs Up Bench Press: feet floating, knees bent over the hips; the bar touches the chest then locks out over the shoulders
    MovementTemplate(
        ez_id="legsUpBenchPress",
        name="Legs Up Bench Press",
        stance="supine_bench_legs_up",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, "shoulder": (25, 95), "hip": (80, 125), "knee": (80, 125)},
        reach={"start": {"elbow": (115, 145), "shoulder_elv": (35, 75)}, "end": LOCKED_ELBOWS},
        camera=(44.0, 24.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 100, "hip_add": -6, "knee": 100, "ankle": 10, "elv": -45, "shoulder": 68, "shoulder_rot": -35, "elbow": 94, "pro_sup": 70},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.67, -0.15),
            hand_pos_l_r=(0.34, 0.68, -0.15),
            hand_pos_r_r=(-0.34, 0.68, -0.15),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 100, "hip_add": -6, "knee": 100, "ankle": 10, "elv": 74, "shoulder": 92, "shoulder_rot": 20, "elbow": 5, "pro_sup": 70},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.20, -0.25),
            hand_pos_l_r=(0.24, 1.20, -0.24),
            hand_pos_r_r=(-0.24, 1.20, -0.24),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=80.0, grip_offset=0.34),
                motion=MotionPlan(mode="bench_touch", pelvis_rot_w=14.0),
                form=BAR_IN_PALM_HEEL,
            ),
        ),
    ),
    # Iso-Lateral Chest Press: one dumbbell pressed at a time, the free arm resting at the side, the torso held square
    MovementTemplate(
        ez_id="benchPress",
        name="Bench Press",
        modifiers=("unilateral",),
        stance="supine_bench",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, "lumbar": (-10, 14), **SQUARE_UNILATERAL, **KNEES_OVER_TOES, "shoulder": (25, 95)},
        reach={"end": LOCKED_ELBOWS},
        camera=(44.0, 24.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": -10, "shoulder": 65, "shoulder_rot": -35, "elbow": 125, "pro_sup": 70, "wrist_flex": -10, "elv_r": 0, "shoulder_r": 26, "shoulder_rot_r": 0, "elbow_r": 15},
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.35, 0.73, -0.10),
            palm_dir_r=(0.0, 0.8, 0.6),
            forearms_vertical=True,
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": 74, "shoulder": 92, "shoulder_rot": 20, "elbow": 5, "pro_sup": 70, "elv_r": 0, "shoulder_r": 26, "shoulder_rot_r": 0, "elbow_r": 15},
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 1.20, -0.24),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=20.0, sides="left", grip="pronated", handle_line="upper_arm"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, hand_track_w=20.0, pelvis_rot_w=14.0, soft_joints=("elv", "shoulder"), stiff_joints=("elv_r", "shoulder_r", "shoulder_rot_r", "elbow_r")),
            ),
        ),
    ),
    # --- chest_press_extra ---
    # 1. Cable Bench Press: flat bench centered between dual low pulleys, hands converging over the mid-chest
    MovementTemplate(
        ez_id="benchPress",
        name="Bench Press",
        stance="supine_bench",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, "shoulder": (25, 95)},
        reach={"start": {"elbow": (105, 145), "shoulder_elv": (35, 78)}, "end": {**LOCKED_ELBOWS, "elv_angle": (65, 105)}},
        camera=(36.0, 22.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": -16, "shoulder": 66, "shoulder_rot": -35, "elbow": 116, "pro_sup": 70, "wrist_flex": 0},
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.38, 0.72, -0.10),
            hand_pos_r_r=(-0.38, 0.72, -0.10),
            palm_dir_r=(0.0, 0.8, 0.6),
            forearms_vertical=True,
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": 78, "shoulder": 90, "shoulder_rot": 24, "elbow": 6, "pro_sup": 50, "wrist_flex": 0},
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.16, 1.18, -0.17),
            hand_pos_r_r=(-0.16, 1.18, -0.17),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="cable", mass_kg=16.0, grip="pronated",
                    cable_anchor_r=(0.95, 0.48, -0.15), dual_pulley=True, attachment="handle",
                ),
                motion=MotionPlan(mode="joint_drive", hand_track_w=20.0, pelvis_rot_w=16.0, soft_joints=("elv", "shoulder")),
            ),
        ),
    ),
    # 2. Wide-Grip Bench Press: BB (chest touch) + Smith (~81 cm / 1.7-2x biacromial grip)
    MovementTemplate(
        ez_id="benchPressWideGrip",
        name="Bench Press Wide Grip",
        stance="supine_bench",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **BAR_IN_PALM_HEEL, **BENCH_SPINE, **KNEES_OVER_TOES, "shoulder": (25, 95)},
        reach={"start": {"elbow": (88, 125), "shoulder_elv": (45, 85)}, "end": LOCKED_ELBOWS},
        camera=(44.0, 24.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": -35, "shoulder": 72, "shoulder_rot": -35, "elbow": 100, "pro_sup": 70},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.67, -0.15),
            hand_pos_l_r=(0.405, 0.68, -0.15),
            hand_pos_r_r=(-0.405, 0.68, -0.15),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": 74, "shoulder": 90, "shoulder_rot": 20, "elbow": 5, "pro_sup": 70},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.18, -0.25),
            hand_pos_l_r=(0.36, 1.18, -0.24),
            hand_pos_r_r=(-0.36, 1.18, -0.24),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=80.0, grip_offset=0.405),
                motion=MotionPlan(mode="bench_touch", pelvis_rot_w=14.0),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="smith", mass_kg=70.0, grip_offset=0.405),
                start_override=PoseIntent(bar_pos_r=(0.0, 0.69, -0.20)),
                end_override=PoseIntent(bar_pos_r=(0.0, 1.14, -0.20)),
                motion=MotionPlan(mode="bench_touch", pelvis_rot_w=14.0, stiff_joints=("elbow",)),
            ),
        ),
    ),
    # 3. Decline Bench Press (Smith): 12 deg decline bench, bar touches lower sternum along vertical Smith rails
    MovementTemplate(
        ez_id="declineBenchPress",
        name="Decline Bench Press",
        stance="decline_bench",
        muscles=("Pectoralis Major", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **BAR_IN_PALM_HEEL, **BENCH_SPINE, **KNEES_OVER_TOES, "shoulder": (30, 95)},
        reach={"start": {"elbow": (100, 145), "shoulder_elv": (40, 80)}, "end": LOCKED_ELBOWS},
        camera=(44.0, 22.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "lumbar": 8, "hip": -24, "hip_add": -20, "knee": 68, "ankle": -2, "elv": -45, "shoulder": 64, "shoulder_rot": -32, "elbow": 98, "pro_sup": 70},
            pelvis_deg=(-94.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.59, -0.14),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "lumbar": 8, "hip": -24, "hip_add": -20, "knee": 68, "ankle": -2, "elv": 74, "shoulder": 78, "shoulder_rot": 18, "elbow": 5, "pro_sup": 70},
            pelvis_deg=(-94.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.10, -0.14),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="smith", mass_kg=70.0, grip_offset=0.34),
                motion=MotionPlan(mode="bench_touch", pelvis_rot_w=18.0, stiff_joints=("elbow",)),
            ),
        ),
    ),
    # 4. Incline Cable Bench Press: 32 deg incline bench between dual low pulleys, converging over upper chest
    MovementTemplate(
        ez_id="inclineBenchPress",
        name="Incline Bench Press",
        stance="incline_bench_32",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, "shoulder": (25, 135)},
        reach={"start": {"elbow": (110, 145), "shoulder_elv": (35, 75)}, "end": {**LOCKED_ELBOWS, "elv_angle": (65, 105), "shoulder_elv": (95, 130)}},
        camera=(36.0, 18.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 48, "hip_add": -16, "knee": 88, "lumbar": 0, "elv": -28, "shoulder": 56, "shoulder_rot": -42, "elbow": 118, "pro_sup": 70, "wrist_flex": 0},
            pelvis_deg=(-56.0, 0.0, 0.0),
            hand_pos_l_r=(0.38, 0.95, -0.11),
            hand_pos_r_r=(-0.38, 0.95, -0.11),
            palm_dir_r=(0.0, 0.34, 0.94),
            forearms_vertical=True,
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 48, "hip_add": -16, "knee": 88, "lumbar": 0, "elv": 82, "shoulder": 118, "shoulder_rot": 20, "elbow": 5, "pro_sup": 50, "wrist_flex": 0},
            pelvis_deg=(-56.0, 0.0, 0.0),
            hand_pos_l_r=(0.16, 1.48, -0.15),
            hand_pos_r_r=(-0.16, 1.48, -0.15),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="cable", mass_kg=14.0, grip="pronated",
                    cable_anchor_r=(0.95, 0.42, -0.24), dual_pulley=True, attachment="handle",
                ),
                motion=MotionPlan(mode="joint_drive", hand_track_w=20.0, pelvis_rot_w=24.0, stiff_joints=("lumbar",), soft_joints=("elv", "shoulder")),
            ),
        ),
    ),
    # 5. Wide-Grip Incline Barbell Bench Press: 32 deg incline bench, ~81 cm wide grip touching upper chest
    MovementTemplate(
        ez_id="inclineBenchPressWideGrip",
        name="Incline Bench Press Wide Grip",
        stance="incline_bench_32",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **BAR_IN_PALM_HEEL, **BENCH_SPINE, **KNEES_OVER_TOES, "shoulder": (25, 125)},
        reach={"start": {"elbow": (90, 130), "shoulder_elv": (40, 80)}, "end": {**LOCKED_ELBOWS, "shoulder_elv": (90, 125)}},
        camera=(38.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 48, "hip_add": -16, "knee": 88, "lumbar": 0, "elv": -25, "shoulder": 62, "shoulder_rot": -38, "elbow": 108, "pro_sup": 70},
            pelvis_deg=(-56.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.98, -0.18),
            hand_pos_l_r=(0.405, 0.98, -0.18),
            hand_pos_r_r=(-0.405, 0.98, -0.18),
            palm_dir_r=(0.0, 0.34, 0.94),
            forearms_vertical=True,
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 48, "hip_add": -16, "knee": 88, "lumbar": 0, "elv": 72, "shoulder": 114, "shoulder_rot": 10, "elbow": 6, "pro_sup": 70},
            pelvis_deg=(-56.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.46, -0.27),
            hand_pos_l_r=(0.36, 1.48, -0.26),
            hand_pos_r_r=(-0.36, 1.48, -0.26),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=65.0, grip_offset=0.405),
                motion=MotionPlan(mode="bench_touch", pelvis_rot_w=24.0, touch_footward_m=-0.03, stiff_joints=("lumbar",)),
            ),
        ),
    ),
    # 6. Sling Shot Bench Press: flat bench overload press with elastic band across upper arms & chest
    MovementTemplate(
        ez_id="slingShotBenchPress",
        name="Sling Shot Bench Press",
        stance="supine_bench",
        muscles=("Pectoralis Major", "Triceps Brachii", "Anterior Deltoid"),
        form={**NEUTRAL_NECK, **BAR_IN_PALM_HEEL, **BENCH_SPINE, **KNEES_OVER_TOES, "shoulder": (25, 95)},
        reach={"start": {"elbow": (110, 145), "shoulder_elv": (35, 70)}, "end": LOCKED_ELBOWS},
        camera=(44.0, 24.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": -45, "shoulder": 65, "shoulder_rot": -35, "elbow": 96, "pro_sup": 70},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.67, -0.15),
            hand_pos_l_r=(0.34, 0.68, -0.15),
            hand_pos_r_r=(-0.34, 0.68, -0.15),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": 74, "shoulder": 92, "shoulder_rot": 20, "elbow": 5, "pro_sup": 70},
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.20, -0.25),
            hand_pos_l_r=(0.24, 1.20, -0.24),
            hand_pos_r_r=(-0.24, 1.20, -0.24),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=90.0, grip_offset=0.34, plate_count=3, slingshot=True),
                motion=MotionPlan(mode="bench_touch", pelvis_rot_w=14.0, touch_footward_m=0.055),
            ),
        ),
    ),
    # --- chest_fly_extra ---
    # 1. Flat Bench Cable Chest Fly: dual low pulleys beside flat bench, soft-elbow hugging arc over mid-chest
    MovementTemplate(
        ez_id="chestFly",
        name="Chest Fly",
        stance="supine_bench",
        muscles=("Pectoralis Major", "Anterior Deltoid"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, **SOFT_ELBOWS},
        reach={"start": {"elv_angle": (-25, 0), "shoulder_elv": (75, 95)}, "end": {"elv_angle": (75, 105), "shoulder_elv": (65, 90)}},
        camera=(36.0, 22.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": -16, "shoulder": 86, "shoulder_rot": -40, "elbow": 18, "pro_sup": -30},
            pelvis_pos_r=(0.0, 0.56, 0.24),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": 88, "shoulder": 72, "shoulder_rot": -6, "elbow": 16, "pro_sup": 18},
            pelvis_pos_r=(0.0, 0.56, 0.24),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="cable", mass_kg=12.0, grip="neutral",
                    cable_anchor_r=(0.95, 0.44, -0.18), dual_pulley=True, attachment="handle",
                ),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=18.0, stiff_joints=("elbow", "lumbar", "hip", "knee", "pro_sup")),
            ),
        ),
    ),
    # 2. Leverage Machine Chest Fly (Pec Deck): seated horizontal adduction on vertical-axis swing arms
    MovementTemplate(
        ez_id="chestFly",
        name="Chest Fly",
        stance="seated_machine_feet",
        muscles=("Pectoralis Major", "Anterior Deltoid"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **SEATED_SPINE, **KNEES_OVER_TOES, **SOFT_ELBOWS},
        reach={"start": {"elv_angle": (-25, 5), "shoulder_elv": (72, 95)}, "end": {"elv_angle": (70, 95), "shoulder_elv": (55, 80)}},
        camera=(38.0, 18.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 78, "knee": 88, "ankle": 0, "elv": -12, "shoulder": 84, "shoulder_rot": -42, "elbow": 18, "pro_sup": 0},
            pelvis_deg=(-8.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 78, "knee": 88, "ankle": 0, "elv": 82, "shoulder": 63, "shoulder_rot": 18, "elbow": 18, "pro_sup": 0},
            pelvis_deg=(-8.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="machine", machine_kind="pec_deck", mass_kg=40.0, load_target="hands", load_dir_r=(0.0, 0.0, -1.0),
                    lever_pivot_r=(0.191, 1.86, -0.089), lever_axis_r=(0.0, 1.0, 0.0),
                ),
                motion=MotionPlan(mode="joint_drive", hand_track_w=40.0, pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "lumbar", "elbow", "shoulder")),
            ),
        ),
    ),
    # 3. Incline Cable Chest Fly: 32-deg incline bench between dual low pulleys, upward hugging arc over upper chest
    MovementTemplate(
        ez_id="inclineChestFly",
        name="Incline Chest Fly",
        stance="incline_bench_32",
        muscles=("Pectoralis Major", "Anterior Deltoid"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, **SOFT_ELBOWS},
        reach={"start": {"elv_angle": (-22, 5), "shoulder_elv": (75, 95)}, "end": {"elv_angle": (75, 108), "shoulder_elv": (85, 115)}},
        camera=(36.0, 18.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 48, "hip_add": -16, "knee": 88, "lumbar": 0, "elv": -12, "shoulder": 84, "shoulder_rot": -38, "elbow": 18, "pro_sup": -30},
            pelvis_deg=(-56.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 48, "hip_add": -16, "knee": 88, "lumbar": 0, "elv": 88, "shoulder": 98, "shoulder_rot": -6, "elbow": 16, "pro_sup": 18},
            pelvis_deg=(-56.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="cable", mass_kg=10.0, grip="neutral",
                    cable_anchor_r=(0.95, 0.42, -0.24), dual_pulley=True, attachment="handle",
                ),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=24.0, stiff_joints=("lumbar", "neck", "elbow", "pro_sup")),
            ),
        ),
    ),
    # 4. Incline Chest Press (Dumbbell): 45-deg incline bench, dumbbells pressed from upper chest to lockout
    MovementTemplate(
        ez_id="inclineChestPress",
        name="Incline Chest Press",
        stance="incline_bench_45",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, "shoulder": (25, 145)},
        reach={"start": {"elbow": (105, 145), "shoulder_elv": (35, 78)}, "end": {**LOCKED_ELBOWS, "shoulder_elv": (100, 140)}},
        camera=(44.0, 18.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 46, "hip_add": -16, "knee": 68, "lumbar": 0, "elv": -40, "shoulder": 52, "shoulder_rot": -48, "elbow": 136, "pro_sup": 70, "wrist_flex": 0},
            pelvis_deg=(-45.0, 0.0, 0.0),
            hand_pos_l_r=(0.36, 1.05, -0.15),
            hand_pos_r_r=(-0.36, 1.05, -0.15),
            palm_dir_r=(0.0, 0.34, 0.94),
            forearms_vertical=True,
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 46, "hip_add": -16, "knee": 68, "lumbar": 0, "elv": 80, "shoulder": 132, "shoulder_rot": 15, "elbow": 6, "pro_sup": 70, "wrist_flex": -10},
            pelvis_deg=(-45.0, 0.0, 0.0),
            hand_pos_l_r=(0.21, 1.61, -0.19),
            hand_pos_r_r=(-0.21, 1.61, -0.19),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=22.0, sides="both", grip="pronated", handle_line="upper_arm"),
                motion=MotionPlan(mode="joint_drive", hand_track_w=20.0, pelvis_rot_w=24.0, stiff_joints=("lumbar",), soft_joints=("elv", "shoulder")),
            ),
        ),
    ),
    # 5. Support Hold (Bodyweight): parallel dip bars, from soft shrugged entry to locked-out shoulders-depressed top hold
    MovementTemplate(
        ez_id="supportHold",
        name="Support Hold",
        stance="dip_bars",
        muscles=("Pectoralis Major", "Triceps Brachii", "Anterior Deltoid"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, "hip": (0, 25), "knee": (45, 95), "elbow": (0, 50), "girdle_elv": (-3, 25)},
        reach={"start": {"elbow": (25, 48), "girdle_elevation": (10, 25)}, "end": {"elbow": (0, 12), "girdle_elevation": (-3, 4)}},
        camera=(48.0, 14.0),
        start_pose=PoseIntent(
            joints={"elv": -15, "shoulder": 30, "shoulder_rot": 0, "elbow": 38, "pro_sup": 0, "girdle_elv": 20, "hip": 10, "hip_add": -4, "hip_rot": 0, "knee": 68, "ankle": -20},
            pelvis_pos_r=(0.0, 1.15, -0.02),
            pelvis_deg=(6.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, 0.10),
        ),
        end_pose=PoseIntent(
            joints={"elv": 10, "shoulder": 12, "shoulder_rot": 0, "elbow": 5, "pro_sup": 0, "girdle_elv": -3, "hip": 6, "hip_add": -4, "hip_rot": 0, "knee": 76, "ankle": -20},
            pelvis_pos_r=(0.0, 1.24, -0.01),
            pelvis_deg=(3.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.999, 0.05),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="neutral"),
                motion=MotionPlan(duration_s=1.85, com_w=64.0, pelvis_rot_w=32.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar")),
            ),
        ),
    ),
    # 6. Wall Push Up (Bodyweight): standing leaning into a vertical wall, feet planted on floor, elbows bent ~45 deg from trunk
    MovementTemplate(
        ez_id="wallPushup",
        name="Wall Push Up",
        stance="standing_wall",
        muscles=("Pectoralis Major", "Triceps Brachii", "Anterior Deltoid"),
        form={"lumbar": (-6, 6), **SQUARE, **NEUTRAL_NECK, "hip": (-5, 12), "hip_add": (-8, 6), "hip_rot": (-10, 10), "knee": (0, 10)},
        reach={"start": {**LOCKED_ELBOWS, "shoulder_elv": (70, 95)}, "end": {"elbow": (85, 130), "elv_angle": (25, 60)}},
        lockout_hands_under="free",
        camera=(122.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 2, "ankle": 14, "lumbar": 0, "elv": 74, "shoulder": 72, "shoulder_rot": 10, "elbow": 6, "pro_sup": 75, "wrist_flex": -45},
            pelvis_pos_r=(0.0, 0.90, 0.20),
            pelvis_deg=(16.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 1.32, 0.82),
            hand_pos_r_r=(-0.24, 1.32, 0.82),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 2, "ankle": 24, "lumbar": 0, "elv": 36, "shoulder": 52, "shoulder_rot": 0, "elbow": 108, "pro_sup": 75, "wrist_flex": -45},
            pelvis_pos_r=(0.0, 0.84, 0.34),
            pelvis_deg=(26.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 1.32, 0.82),
            hand_pos_r_r=(-0.24, 1.32, 0.82),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(mode="joint_drive", duration_s=1.85, track_pelvis_z=True, hand_track_w=16.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "elbow")),
            ),
        ),
    ),
    # 7. Barbell Chest Fly (Prone Dual Floor-Rolling Barbells): straight plank top to wide chest-fly bottom
    MovementTemplate(
        ez_id="chestFly",
        name="Chest Fly",
        stance="floor_prone_roll",
        muscles=("Pectoralis Major", "Anterior Deltoid"),
        form={"lumbar": (-6, 6), **SQUARE, **NEUTRAL_NECK, **NEUTRAL_WRIST, "hip": (-5, 10), "hip_add": (-8, 6), "hip_rot": (-10, 10), "knee": (0, 8)},
        reach={"start": {**LOCKED_ELBOWS, "shoulder_elv": (55, 95)}, "end": {"elv_angle": (-15, 38), "shoulder_elv": (65, 105), "elbow": (35, 80)}},
        camera=(38.0, 20.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 2, "ankle": 20, "lumbar": 0, "elv": 82, "shoulder": 66, "shoulder_rot": 8, "elbow": 6, "pro_sup": 0, "wrist_flex": 0},
            pelvis_pos_r=(0.0, 0.45, -0.04),
            pelvis_deg=(62.0, 0.0, 0.0),
            hand_pos_l_r=(0.19, 0.140, 0.40),
            hand_pos_r_r=(-0.19, 0.140, 0.40),
            palm_dir_r=(-0.85, -0.52, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 2, "ankle": 20, "lumbar": 0, "elv": 4, "shoulder": 96, "shoulder_rot": 25, "elbow": 62, "pro_sup": 30, "wrist_flex": 0},
            pelvis_pos_r=(0.0, 0.14, -0.04),
            pelvis_deg=(85.0, 0.0, 0.0),
            hand_pos_l_r=(0.56, 0.140, 0.40),
            hand_pos_r_r=(-0.56, 0.140, 0.40),
            palm_dir_r=(-0.60, -0.80, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=30.0, bar_mount="floor_roll", grip="neutral", plate_count=1),
                motion=MotionPlan(mode="joint_drive", duration_s=1.95, track_pelvis_z=True, hand_track_w=24.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "elbow", "wrist_dev")),
            ),
        ),
    ),
    # --- band_push ---
    # 1. Bench Press (Band): supine flat bench, band wrapped under the bench rail to handles
    MovementTemplate(
        ez_id="benchPress",
        name="Bench Press",
        stance="supine_bench",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, "shoulder": (25, 95)},
        reach={"start": {"elbow": (110, 145), "shoulder_elv": (35, 75)}, "end": LOCKED_ELBOWS},
        camera=(44.0, 24.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": -10, "shoulder": 65, "shoulder_rot": -35, "elbow": 125, "pro_sup": 70, "wrist_flex": -10},
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.34, 0.72, -0.15),
            hand_pos_r_r=(-0.34, 0.72, -0.15),
            palm_dir_r=(0.0, 0.34, 0.94),
            forearms_vertical=True,
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "elv": 74, "shoulder": 92, "shoulder_rot": 20, "elbow": 6, "pro_sup": 70},
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 1.20, -0.22),
            hand_pos_r_r=(-0.24, 1.20, -0.22),
            palm_dir_r=(0.0, 0.34, 0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="band", mass_kg=22.0, sides="both", grip="pronated",
                    band_mode="bench_wrap", cable_anchor_r=(0.165, 0.41, -0.15),
                ),
                motion=MotionPlan(mode="joint_drive", hand_track_w=20.0, pelvis_rot_w=14.0, soft_joints=("elv", "shoulder")),
            ),
        ),
    ),
    # 2. Chest Press (Band): standing split stance facing away from chest-height rear anchor
    MovementTemplate(
        ez_id="chestPress",
        name="Chest Press",
        stance="standing_split_press",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE_UNILATERAL},
        reach={"start": {"elbow": (85, 125)}, "end": LOCKED_ELBOWS},
        camera=(52.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 16, "knee_l": 14, "hip_r": -14, "knee_r": 14, "lumbar": 0, "elv": -12, "shoulder": 68, "shoulder_rot": -36, "elbow": 106, "pro_sup": 70},
            pelvis_deg=(5.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.996, 0.08),
            hand_pos_l_r=(0.36, 1.22, 0.22),
            hand_pos_r_r=(-0.36, 1.22, 0.22),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 16, "knee_l": 14, "hip_r": -14, "knee_r": 14, "lumbar": 0, "elv": 74, "shoulder": 88, "shoulder_rot": 18, "elbow": 10, "pro_sup": 70},
            pelvis_deg=(5.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.996, 0.08),
            hand_pos_l_r=(0.20, 1.22, 0.58),
            hand_pos_r_r=(-0.20, 1.22, 0.58),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="band", mass_kg=4.5, sides="both", grip="pronated",
                    band_mode="anchor_post", cable_anchor_r=(0.42, 1.20, -0.72),
                ),
                motion=MotionPlan(mode="joint_drive", symmetric=False, hand_track_w=14.0, com_w=68.0, pelvis_rot_w=36.0, stiff_joints=("lumbar", "lumbar_lat", "elbow", "shoulder", "elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 3. Incline Chest Press (Band): standing split stance pressing ~45 deg up from low rear anchor
    MovementTemplate(
        ez_id="inclineChestPress",
        name="Incline Chest Press",
        stance="standing_split_press",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE_UNILATERAL},
        reach={"start": {"elbow": (90, 130)}, "end": {**LOCKED_ELBOWS, "shoulder_elv": (110, 145)}},
        camera=(52.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 16, "knee_l": 14, "hip_r": -14, "knee_r": 14, "lumbar": 0, "elv": -12, "shoulder": 66, "shoulder_rot": -36, "elbow": 106, "pro_sup": 70},
            pelvis_deg=(5.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.996, 0.08),
            hand_pos_l_r=(0.34, 1.24, 0.22),
            hand_pos_r_r=(-0.34, 1.24, 0.22),
            palm_dir_r=(0.0, 0.55, 0.83),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 16, "knee_l": 14, "hip_r": -14, "knee_r": 14, "lumbar": 0, "elv": 74, "shoulder": 128, "shoulder_rot": 8, "elbow": 10, "pro_sup": 70},
            pelvis_deg=(5.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.996, 0.08),
            hand_pos_l_r=(0.20, 1.66, 0.48),
            hand_pos_r_r=(-0.20, 1.66, 0.48),
            palm_dir_r=(0.0, 0.55, 0.83),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="band", mass_kg=5.0, sides="both", grip="pronated",
                    band_mode="anchor_post", cable_anchor_r=(0.40, 0.24, -0.70),
                ),
                motion=MotionPlan(mode="joint_drive", symmetric=False, hand_track_w=14.0, com_w=68.0, pelvis_rot_w=36.0, stiff_joints=("lumbar", "lumbar_lat", "elbow", "shoulder", "elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 4. Push Up (Band): band across upper back pinned under both palms on the floor
    MovementTemplate(
        ez_id="pushUp",
        name="Push Up",
        stance="floor_prone_hands",
        muscles=("Pectoralis Major", "Triceps Brachii", "Anterior Deltoid"),
        form={"lumbar": (-6, 6), **SQUARE, **NEUTRAL_NECK, "hip": (-5, 10), "hip_add": (-8, 6), "hip_rot": (-10, 10), "knee": (0, 8)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (95, 140)}},
        camera=(54.0, 20.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 2, "ankle": 20, "lumbar": 0, "elv": 74, "shoulder": 82, "shoulder_rot": 14, "elbow": 6, "pro_sup": 75, "wrist_flex": -52},
            pelvis_pos_r=(0.0, 0.30, -0.04),
            pelvis_deg=(76.0, 0.0, 0.0),
            hand_pos_l_r=(0.28, 0.0, 0.41),
            hand_pos_r_r=(-0.28, 0.0, 0.41),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 2, "ankle": 22, "lumbar": 0, "elv": 30, "shoulder": 60, "shoulder_rot": 0, "elbow": 128, "pro_sup": 75, "wrist_flex": -45},
            pelvis_pos_r=(0.0, 0.08, -0.01),
            pelvis_deg=(88.0, 0.0, 0.0),
            hand_pos_l_r=(0.28, 0.0, 0.41),
            hand_pos_r_r=(-0.28, 0.0, 0.41),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=12.0, grip="pronated", band_mode="upper_back"),
                motion=MotionPlan(mode="joint_drive", duration_s=1.95, track_pelvis_z=True, hand_track_w=16.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "elbow")),
            ),
        ),
    ),
    # 5. Behind The Neck Press (Band): standing underfoot behind heels -> vertical press behind head
    MovementTemplate(
        ez_id="behindTheNeckPress",
        name="Behind The Neck Press",
        stance="standing_bilateral",
        muscles=("Anterior Deltoid", "Lateral Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES},
        reach={"start": {"elbow": (75, 115), "shoulder_elv": (75, 115)}, "end": {**LOCKED_ELBOWS, "shoulder_elv": (150, 180)}},
        camera=(156.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "elv": 4, "shoulder": 86, "shoulder_rot": -80, "elbow": 92, "pro_sup": 25, "wrist_flex": 0, "wrist_dev": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "elv": 20, "shoulder": 168, "shoulder_rot": -50, "elbow": 6, "pro_sup": 25, "wrist_flex": 0, "wrist_dev": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="band", mass_kg=10.0, grip="pronated",
                    band_mode="under_foot", cable_anchor_r=(0.19, 0.008, -0.08),
                ),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "shoulder", "shoulder_rot", "elbow", "pro_sup", "wrist_flex", "wrist_dev"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 6. Shoulder Press (Band): standing underfoot -> vertical overhead press
    MovementTemplate(
        ez_id="shoulderPress",
        name="Shoulder Press",
        stance="standing_bilateral",
        muscles=("Anterior Deltoid", "Lateral Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES},
        reach={"start": {"elbow": (90, 130), "shoulder_elv": (45, 85)}, "end": {**LOCKED_ELBOWS, "shoulder_elv": (155, 180)}},
        camera=(42.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "elv": 36, "shoulder": 64, "shoulder_rot": -56, "elbow": 110, "pro_sup": 64, "wrist_flex": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            palm_dir_r=(0.0, 0.08, 0.997),
            forearms_vertical=True,
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "elv": 44, "shoulder": 172, "shoulder_rot": -24, "elbow": 8, "pro_sup": 64, "wrist_flex": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            palm_dir_r=(0.0, 0.15, 0.98),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="band", mass_kg=12.0, grip="pronated",
                    band_mode="under_foot", cable_anchor_r=(0.19, 0.008, -0.02),
                ),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "shoulder", "elbow"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 7. Front Raise (Band): standing underfoot -> straight/soft-elbow arms raised to shoulder height
    MovementTemplate(
        ez_id="frontRaise",
        name="Front Raise",
        stance="standing_bilateral",
        muscles=("Anterior Deltoid",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, **SOFT_ELBOWS, "elv": (65, 100), "shoulder": (0, 100)},
        reach={"start": {"shoulder_elv": (0, 22)}, "end": {"shoulder_elv": (80, 100)}},
        camera=(50.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 6, "elv": 82, "shoulder": 10, "shoulder_rot": 0, "elbow": 12, "pro_sup": 70, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 6, "elv": 84, "shoulder": 92, "shoulder_rot": 0, "elbow": 12, "pro_sup": 70, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            palm_dir_r=(0.0, -0.95, -0.30),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="band", mass_kg=8.0, grip="pronated",
                    band_mode="under_foot", cable_anchor_r=(0.19, 0.008, 0.02),
                ),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "shoulder", "elbow", "lumbar"), soft_joints=("ankle",)),
            ),
        ),
    ),
]
