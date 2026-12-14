"""Row, pullover, pull-up, chin-up, inverted row, and band pulling MovementTemplates."""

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
    PARALLEL_DEPTH,
    PULLDOWN_SEAT,
    SQUARE,
    STANDING_LOCKOUT,
)
from rigfit.recipes import (
    ImplementSpec,
    MotionPlan,
    MovementTemplate,
    PoseIntent,
    VariantSpec,
)

INVERTED_ROW_FORM = {
    **NEUTRAL_NECK,
    **NEUTRAL_WRIST,
    **NEUTRAL_SPINE,
    "hip": (-5, 16),
    "hip_add": (-10, 4),
    "knee": (0, 12),
}

BACK_TEMPLATES: list[MovementTemplate] = [
    # --- rows_extra ---
    # 1. Bent-Over Row (Cable): staggered stance facing low front pulley, free hand braced on front thigh
    MovementTemplate(
        ez_id="bentOverRow",
        name="Bent Over Row",
        stance="standing_staggered",
        muscles=("Latissimus Dorsi", "Trapezius Lower Fibers", "Trapezius Middle Fibers"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE_UNILATERAL, **KNEES_OVER_TOES, "hip_l": (35, 78), "hip_r": (-5, 45), "knee_l": (25, 65), "knee_r": (5, 45)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (85, 130)}},
        camera=(-64.0, 15.0),
        start_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "lumbar": 0, "lumbar_lat": 0, "lumbar_rot": 0,
                "hip_l": 64, "knee_l": 46, "ankle_l": 14,
                "hip_r": 24, "knee_r": 18, "ankle_r": 6,
                "elv_r": 82, "shoulder_r": 82, "shoulder_rot_r": 0, "elbow_r": 8,
                "elv_l": 64, "shoulder_l": 36, "shoulder_rot_l": 0, "elbow_l": 32, "pro_sup": 0,
            },
            pelvis_pos_r=(0.07, 0.80, -0.22),
            pelvis_deg=(48.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.66, 0.75),
            hand_pos_r_r=(-0.10, 0.52, 0.28),
            hand_pos_l_r=(0.14, 0.52, 0.14),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "lumbar": 0, "lumbar_lat": 0, "lumbar_rot": 0,
                "hip_l": 64, "knee_l": 46, "ankle_l": 14,
                "hip_r": 24, "knee_r": 18, "ankle_r": 6,
                "elv_r": -48, "shoulder_r": 54, "shoulder_rot_r": 0, "elbow_r": 116,
                "elv_l": 64, "shoulder_l": 36, "shoulder_rot_l": 0, "elbow_l": 32, "pro_sup": 0,
            },
            pelvis_pos_r=(0.07, 0.80, -0.22),
            pelvis_deg=(48.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.66, 0.75),
            hand_pos_r_r=(-0.14, 0.90, -0.18),
            hand_pos_l_r=(0.14, 0.52, 0.14),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=2.5, sides="right", grip="neutral", cable_anchor_r=(0.04, 0.24, 0.68), attachment="handle"),
                motion=MotionPlan(
                    mode="joint_drive",
                    symmetric=False,
                    hand_track_w=16.0,
                    com_w=64.0,
                    pelvis_rot_w=32.0,
                    stiff_joints=("knee_l", "knee_r", "hip_l", "hip_r", "lumbar", "lumbar_lat", "lumbar_rot", "elbow_l", "shoulder_l", "elv_l", "elbow_r"),
                    soft_joints=("ankle_l", "ankle_r"),
                ),
            ),
        ),
    ),
    # 2. Bent-Over Row (Leverage Machine): standing hinged forward facing front-pivoted plate-loaded lever arms
    MovementTemplate(
        ez_id="bentOverRow",
        name="Bent Over Row",
        stance="standing_bilateral",
        muscles=("Latissimus Dorsi", "Trapezius Lower Fibers", "Trapezius Middle Fibers"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "hip": (60, 88), "knee": (15, 38)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (90, 135)}},
        camera=(66.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 74, "knee": 24, "ankle": 8, "elv": 78, "shoulder": 58, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.82, -0.22),
            pelvis_deg=(58.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.54, 0.84),
            hand_pos_l_r=(0.28, 0.48, 0.18),
            hand_pos_r_r=(-0.28, 0.48, 0.18),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 74, "knee": 24, "ankle": 8, "elv": -36, "shoulder": 56, "shoulder_rot": 0, "elbow": 112, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.82, -0.22),
            pelvis_deg=(58.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.54, 0.84),
            hand_pos_l_r=(0.28, 0.85, 0.23),
            hand_pos_r_r=(-0.28, 0.85, 0.23),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="machine", machine_kind="deadlift_lever", mass_kg=24.0, grip="neutral", load_target="hands",
                    lever_pivot_r=(0.30, 0.56, 0.94),
                ),
                motion=MotionPlan(mode="joint_drive", hand_track_w=16.0, com_w=64.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 3. Bent-Over Row (Smith Machine): standing hinged inside Smith frame, pulling bar vertically along rails
    MovementTemplate(
        ez_id="bentOverRow",
        name="Bent Over Row",
        stance="standing_bilateral",
        muscles=("Latissimus Dorsi", "Trapezius Lower Fibers", "Trapezius Middle Fibers"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "hip": (55, 88), "knee": (15, 38)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (95, 140)}},
        camera=(56.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 74, "knee": 24, "ankle": 8, "elv": 78, "shoulder": 58, "shoulder_rot": 0, "elbow": 8, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.82, -0.22),
            pelvis_deg=(58.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.54, 0.84),
            bar_pos_r=(0.0, 0.44, 0.14),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 74, "knee": 24, "ankle": 8, "elv": -48, "shoulder": 62, "shoulder_rot": 0, "elbow": 128, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.82, -0.22),
            pelvis_deg=(58.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.54, 0.84),
            bar_pos_r=(0.0, 0.86, 0.14),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="smith", mass_kg=55.0, grip_offset=0.30, plate_count=2),
                motion=MotionPlan(mode="joint_drive", com_w=58.0, pelvis_rot_w=20.0, bar_pos_w=(14.0, 24.0, 14.0), stiff_joints=("knee", "hip", "lumbar"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 4. High Row (Cable): seated under thigh pads pulling overhead V-bar diagonally down to upper chest
    MovementTemplate(
        ez_id="highRow",
        name="High Row",
        stance="seated_lat_pulldown",
        muscles=("Latissimus Dorsi", "Trapezius Lower Fibers", "Trapezius Middle Fibers"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **PULLDOWN_SEAT},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (95, 135)}},
        camera=(46.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 78, "knee": 88, "ankle": 0, "lumbar": 0, "elv": 80, "shoulder": 148, "shoulder_rot": 0, "elbow": 12, "pro_sup": 0},
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.10, 1.60, 0.18),
            hand_pos_r_r=(-0.10, 1.60, 0.18),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 78, "knee": 88, "ankle": 0, "lumbar": 0, "elv": -20, "shoulder": 42, "shoulder_rot": 0, "elbow": 108, "pro_sup": 0},
            pelvis_deg=(-12.0, 0.0, 0.0),
            hand_pos_l_r=(0.12, 1.12, 0.20),
            hand_pos_r_r=(-0.12, 1.12, 0.20),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=45.0, grip="neutral", cable_anchor_r=(0.0, 2.18, 0.24), attachment="v_bar"),
                motion=MotionPlan(mode="joint_drive", hand_track_w=18.0, pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "lumbar")),
            ),
        ),
    ),
    # 5. Incline Row (Barbell): prone on 34-deg incline bench with open underside clearance, barbell rowed vertically
    MovementTemplate(
        ez_id="inclineRow",
        name="Incline Row",
        stance="prone_incline_barbell",
        muscles=("Latissimus Dorsi", "Trapezius Lower Fibers", "Trapezius Middle Fibers"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (85, 130)}},
        camera=(54.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -28, "knee": 25, "lumbar": 0, "elv": 78, "shoulder": 58, "shoulder_rot": 0, "elbow": 8, "pro_sup": 75},
            pelvis_deg=(56.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.36, 0.46),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -28, "knee": 25, "lumbar": 0, "elv": -40, "shoulder": 48, "shoulder_rot": 0, "elbow": 106, "pro_sup": 75},
            pelvis_deg=(56.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.74, 0.46),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=45.0, grip_offset=0.31, plate_count=2),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=26.0, bar_pos_w=(14.0, 24.0, 14.0), stiff_joints=("hip_add", "lumbar", "elbow", "shoulder")),
            ),
        ),
    ),
    # 6. Incline Row (Bodyweight): incline inverted row on waist-height rack bar with heels planted in front
    MovementTemplate(
        ez_id="inclineRow",
        name="Incline Row",
        stance="incline_inverted_bar",
        muscles=("Latissimus Dorsi", "Trapezius Lower Fibers", "Trapezius Middle Fibers"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, "hip": (-5, 16), "hip_add": (-10, 4), "knee": (0, 12)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (90, 138)}},
        camera=(40.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "hip_add": -4, "knee": 2, "ankle": -4, "lumbar": 0, "elv": 68, "shoulder": 76, "shoulder_rot": 0, "elbow": 8, "pro_sup": 72},
            pelvis_pos_r=(0.0, 0.49, 0.01),
            pelvis_deg=(-63.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.46, -0.89),
            palm_dir_r=(0.0, -0.45, 0.89),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "hip_add": -4, "knee": 2, "ankle": -4, "lumbar": 0, "elv": -24, "shoulder": 54, "shoulder_rot": 0, "elbow": 128, "pro_sup": 72},
            pelvis_pos_r=(0.0, 0.72, 0.12),
            pelvis_deg=(-45.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.71, -0.71),
            palm_dir_r=(0.0, -0.45, 0.89),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.32),
                motion=MotionPlan(mode="joint_drive", duration_s=1.85, com_w=0.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "hip_add", "lumbar", "elbow")),
            ),
        ),
    ),
    # 7. Incline Row (Dumbbell): prone on 34-deg incline bench, dumbbells hanging vertically and rowed to ribs
    MovementTemplate(
        ez_id="inclineRow",
        name="Incline Row",
        stance="prone_incline_bench",
        muscles=("Latissimus Dorsi", "Trapezius Lower Fibers", "Trapezius Middle Fibers"),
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
    # 8. Iso-Lateral Row (Dumbbell): 3-point bench-supported single-arm row (right knee + palm on bench, left foot on floor)
    MovementTemplate(
        ez_id="bentOverRow",
        name="Bent Over Row",
        modifiers=("bench", "unilateral"),
        stance="bench_three_point_r",
        muscles=("Latissimus Dorsi", "Trapezius Lower Fibers", "Trapezius Middle Fibers"),
        form={**NEUTRAL_NECK, "wrist_flex_l": (-15, 15), **NEUTRAL_SPINE_UNILATERAL, "hip_r": (75, 108), "knee_r": (75, 110)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (85, 130)}},
        camera=(56.0, 18.0),
        start_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "lumbar": 0, "lumbar_lat": 0, "lumbar_rot": 0,
                "hip_r": 90, "knee_r": 92, "ankle_r": -10,
                "hip_l": 70, "hip_add_l": -12, "knee_l": 16, "ankle_l": 6,
                "elv_r": 80, "shoulder_r": 86, "shoulder_rot_r": 0, "elbow_r": 8, "wrist_flex_r": -58,
                "elv_l": 80, "shoulder_l": 82, "shoulder_rot_l": 0, "elbow_l": 8, "pro_sup": 0,
            },
            pelvis_pos_r=(0.0, 0.86, -0.22),
            pelvis_deg=(84.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.10, 0.995),
            hand_pos_r_r=(-0.16, 0.44, 0.34),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "lumbar": 0, "lumbar_lat": 0, "lumbar_rot": 0,
                "hip_r": 90, "knee_r": 92, "ankle_r": -10,
                "hip_l": 70, "hip_add_l": -12, "knee_l": 16, "ankle_l": 6,
                "elv_r": 80, "shoulder_r": 86, "shoulder_rot_r": 0, "elbow_r": 8, "wrist_flex_r": -58,
                "elv_l": -40, "shoulder_l": 46, "shoulder_rot_l": 0, "elbow_l": 106, "pro_sup": 0,
            },
            pelvis_pos_r=(0.0, 0.86, -0.22),
            pelvis_deg=(84.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.10, 0.995),
            hand_pos_r_r=(-0.16, 0.44, 0.34),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=20.0, sides="left", grip="neutral"),
                motion=MotionPlan(
                    mode="joint_drive",
                    symmetric=False,
                    hand_track_w=16.0,
                    com_w=48.0,
                    pelvis_rot_w=28.0,
                    stiff_joints=("hip_r", "knee_r", "hip_l", "knee_l", "lumbar", "lumbar_lat", "lumbar_rot", "elbow_r", "shoulder_r"),
                    soft_joints=("ankle_l",),
                ),
            ),
        ),
    ),
    # --- standing_rows_pullovers ---
    # 1. Standing Row (Cable): athletic squat-hinge stance facing dual chest-height pulleys, neutral grip
    MovementTemplate(
        ez_id="standingRow",
        name="Standing Row",
        stance="standing_cable_row",
        muscles=("Latissimus Dorsi", "Trapezius Lower Fibers", "Trapezius Middle Fibers"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "hip": (10, 38), "knee": (12, 38)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (85, 130)}},
        camera=(64.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 24, "hip_add": -12, "hip_rot": -6, "knee": 22, "ankle": 6, "lumbar": 0, "elv": 78, "shoulder": 66, "shoulder_rot": 0, "elbow": 10, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.88, -0.07),
            pelvis_deg=(10.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 24, "hip_add": -12, "hip_rot": -6, "knee": 22, "ankle": 6, "lumbar": 0, "elv": -24, "shoulder": 42, "shoulder_rot": 0, "elbow": 110, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.88, -0.07),
            pelvis_deg=(10.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=3.0, grip="neutral", cable_anchor_r=(0.24, 1.06, 0.92), dual_pulley=True, attachment="handle"),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=32.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "lumbar_rot", "elbow", "shoulder", "elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 2. Standing Row Close Grip (Cable): athletic stance facing mid-low pulley, narrow pronated straight bar pulled to lower chest
    MovementTemplate(
        ez_id="standingRowCloseGrip",
        name="Standing Row Close Grip",
        stance="standing_bilateral",
        muscles=("Latissimus Dorsi", "Trapezius Upper Fibers", "Trapezius Middle Fibers"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "hip": (10, 38), "knee": (10, 35)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (88, 132)}},
        camera=(54.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 24, "knee": 22, "ankle": 6, "lumbar": 0, "elv": 78, "shoulder": 74, "shoulder_rot": 0, "elbow": 10, "pro_sup": 70},
            pelvis_pos_r=(0.0, 0.88, -0.07),
            pelvis_deg=(10.0, 0.0, 0.0),
            hand_pos_l_r=(0.11, 1.02, 0.50),
            hand_pos_r_r=(-0.11, 1.02, 0.50),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 24, "knee": 22, "ankle": 6, "lumbar": 0, "elv": -34, "shoulder": 48, "shoulder_rot": 0, "elbow": 112, "pro_sup": 70},
            pelvis_pos_r=(0.0, 0.88, -0.07),
            pelvis_deg=(10.0, 0.0, 0.0),
            hand_pos_l_r=(0.12, 1.00, 0.12),
            hand_pos_r_r=(-0.12, 1.00, 0.12),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=3.5, grip="pronated", cable_anchor_r=(0.0, 1.00, 0.92), attachment="straight_bar"),
                motion=MotionPlan(mode="joint_drive", hand_track_w=16.0, com_w=64.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 3. Standing Row V-Bar (Cable): tall standing stance facing mid-chest pulley, close neutral V-bar pulled to lower sternum
    MovementTemplate(
        ez_id="standingRowVBar",
        name="Standing Row V-Bar",
        stance="standing_bilateral",
        muscles=("Latissimus Dorsi", "Trapezius Lower Fibers", "Trapezius Middle Fibers"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "hip": (-4, 24), "knee": (0, 24)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (88, 132)}},
        camera=(54.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 10, "knee": 12, "ankle": 6, "lumbar": 0, "elv": 80, "shoulder": 76, "shoulder_rot": 0, "elbow": 10, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.91, -0.04),
            pelvis_deg=(2.0, 0.0, 0.0),
            hand_pos_l_r=(0.075, 1.12, 0.54),
            hand_pos_r_r=(-0.075, 1.12, 0.54),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 10, "knee": 12, "ankle": 6, "lumbar": 0, "elv": -38, "shoulder": 46, "shoulder_rot": 0, "elbow": 112, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.91, -0.04),
            pelvis_deg=(2.0, 0.0, 0.0),
            hand_pos_l_r=(0.08, 1.06, 0.14),
            hand_pos_r_r=(-0.08, 1.06, 0.14),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=5.0, grip="neutral", cable_anchor_r=(0.0, 1.08, 0.92), attachment="v_bar"),
                motion=MotionPlan(mode="joint_drive", hand_track_w=28.0, com_w=64.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 4. Pullover (Barbell): supine along flat bench, soft-bent elbows sweeping barbell from over chest behind head
    MovementTemplate(
        ez_id="pullover",
        name="Pullover",
        stance="supine_bench",
        muscles=("Latissimus Dorsi", "Pectoralis Major"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, "elbow": (10, 32)},
        reach={"start": {"shoulder_elv": (72, 102)}, "end": {"shoulder_elv": (138, 175)}},
        camera=(54.0, 20.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "lumbar": 0, "elv": 84, "shoulder": 86, "shoulder_rot": 0, "elbow": 18, "pro_sup": 70},
            pelvis_pos_r=(0.0, 0.56, 0.24),
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.08, -0.22),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 20, "hip_add": -18, "knee": 90, "lumbar": 0, "elv": 84, "shoulder": 156, "shoulder_rot": 0, "elbow": 20, "pro_sup": 70},
            pelvis_pos_r=(0.0, 0.56, 0.24),
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.56, -0.82),
            palm_dir_r=(0.0, -0.94, 0.34),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=24.0, grip_offset=0.24, grip="pronated", plate_count=1),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=18.0, bar_pos_w=(14.0, 22.0, 16.0), stiff_joints=("hip", "knee", "lumbar", "elbow", "shoulder")),
            ),
        ),
    ),
    # 5. Pullover (Dumbbell): upper back across flat bench, diamond/goblet grip on single dumbbell arcing over chest to behind head
    MovementTemplate(
        ez_id="pullover",
        name="Pullover",
        stance="supine_bench_across",
        muscles=("Latissimus Dorsi", "Pectoralis Major"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **KNEES_OVER_TOES, "elbow": (10, 28), "hip": (0, 38)},
        reach={"start": {"shoulder_elv": (72, 102)}, "end": {"shoulder_elv": (138, 175)}},
        camera=(54.0, 20.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 18, "hip_add": -14, "knee": 88, "lumbar": 0, "elv": 82, "shoulder": 86, "shoulder_rot": 0, "elbow": 18, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.46, 0.24),
            pelvis_deg=(-88.0, 0.0, 0.0),
            hand_pos_l_r=(0.07, 1.06, -0.22),
            hand_pos_r_r=(-0.07, 1.06, -0.22),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 18, "hip_add": -14, "knee": 88, "lumbar": 0, "elv": 82, "shoulder": 156, "shoulder_rot": 0, "elbow": 18, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.46, 0.24),
            pelvis_deg=(-88.0, 0.0, 0.0),
            hand_pos_l_r=(0.07, 0.68, -0.84),
            hand_pos_r_r=(-0.07, 0.68, -0.84),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=16.0, sides="goblet", grip="neutral", handle_line="arm_axis"),
                motion=MotionPlan(mode="joint_drive", hand_track_w=0.0, pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "lumbar", "elbow", "shoulder")),
            ),
        ),
    ),
    # 6. Renegade Row (Dumbbell): wide-foot high plank on two floor dumbbells, right hand planted while left hand rows to ribcage
    MovementTemplate(
        ez_id="renegadeRow",
        name="Renegade Row",
        stance="floor_prone_dumbbells",
        muscles=("Latissimus Dorsi", "Obliques"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, "lumbar": (-6, 6), "lumbar_lat": (-6, 6), "lumbar_rot": (-8, 8), "hip": (-5, 16), "knee": (0, 12), "elbow_r": (0, 20)},
        reach={"start": {"elbow_l": (0, 20), "elbow_r": (0, 20)}, "end": {"elbow_l": (85, 130), "elbow_r": (0, 20)}},
        camera=(56.0, 20.0),
        start_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "hip": 4, "hip_add": -12, "knee": 4, "ankle": 20,
                "lumbar": 0, "lumbar_lat": 0, "lumbar_rot": 0,
                "elv": 82, "shoulder": 76, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0, "wrist_flex": 0,
            },
            pelvis_pos_r=(-0.12, 0.36, -0.05),
            pelvis_deg=(76.0, 0.0, 0.0),
            hand_pos_l_r=(0.10, 0.072, 0.41),
            hand_pos_r_r=(-0.12, 0.072, 0.41),
            palm_dir_r=(-1.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "hip": 4, "hip_add": -12, "knee": 4, "ankle": 20,
                "lumbar": 0, "lumbar_lat": 0, "lumbar_rot": 0,
                "elv_r": 82, "shoulder_r": 76, "shoulder_rot_r": 0, "elbow_r": 6,
                "elv_l": -40, "shoulder_l": 46, "shoulder_rot_l": 0, "elbow_l": 106, "pro_sup": 0, "wrist_flex": 0,
            },
            pelvis_pos_r=(-0.12, 0.36, -0.05),
            pelvis_deg=(76.0, 0.0, 0.0),
            hand_pos_r_r=(-0.12, 0.072, 0.41),
            palm_dir_r=(-1.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=8.0, sides="both", grip="neutral"),
                motion=MotionPlan(
                    mode="joint_drive",
                    symmetric=False,
                    duration_s=1.85,
                    com_w=68.0,
                    pelvis_rot_w=48.0,
                    stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "lumbar_rot", "elbow_r", "shoulder_r", "elv_r", "elbow_l", "shoulder_l", "elv_l"),
                ),
            ),
        ),
    ),
    # --- bodyweight_rows ---
    # 1. Inverted Row (Bodyweight): low rack bar (~0.88 m), straight body plank from heels to head
    MovementTemplate(
        ez_id="invertedRow",
        name="Inverted Row",
        stance="inverted_bar",
        muscles=("Latissimus Dorsi", "Trapezius Lower Fibers", "Trapezius Middle Fibers"),
        form=INVERTED_ROW_FORM,
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (95, 138)}},
        camera=(56.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "hip_add": -4, "knee": 2, "ankle": -4, "lumbar": 0, "elv": 68, "shoulder": 82, "shoulder_rot": 0, "elbow": 8, "pro_sup": 72},
            pelvis_pos_r=(0.0, 0.31, 0.12),
            pelvis_deg=(-72.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.31, -0.95),
            palm_dir_r=(0.0, -0.45, 0.89),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "hip_add": -4, "knee": 2, "ankle": -4, "lumbar": 0, "elv": -28, "shoulder": 52, "shoulder_rot": 0, "elbow": 122, "pro_sup": 72},
            pelvis_pos_r=(0.0, 0.58, 0.27),
            pelvis_deg=(-52.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.62, -0.79),
            palm_dir_r=(0.0, -0.45, 0.89),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.33),
                motion=MotionPlan(mode="joint_drive", duration_s=1.85, com_w=0.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "hip_add", "lumbar", "elbow", "neck")),
            ),
        ),
    ),
    # 2. Ring Row (Bodyweight): gymnastic rings with heels elevated on flat bench for near-horizontal pull
    MovementTemplate(
        ez_id="ringRow",
        name="Ring Row",
        stance="ring_row_bench",
        muscles=("Latissimus Dorsi", "Trapezius Lower Fibers", "Trapezius Middle Fibers"),
        form=INVERTED_ROW_FORM,
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (95, 138)}},
        camera=(58.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": -10.5, "hip": 4, "hip_add": -2, "knee": 4, "ankle": -14, "lumbar": 0, "elv": 70, "shoulder": 84, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.51, 0.18),
            pelvis_deg=(-88.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.03, -0.999),
        ),
        end_pose=PoseIntent(
            joints={"neck": -10.5, "hip": 4, "hip_add": -2, "knee": 4, "ankle": -14, "lumbar": 0, "elv": -28, "shoulder": 50, "shoulder_rot": 0, "elbow": 116, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.70, 0.24),
            pelvis_deg=(-70.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.34, -0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.15, com_w=0.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "hip_add", "lumbar", "elbow", "neck", "ankle")),
            ),
        ),
    ),
    # 3. Vertical Row (Bodyweight): near-upright doorway/frame row with neutral grip on vertical handles
    MovementTemplate(
        ez_id="verticalRow",
        name="Vertical Row",
        stance="vertical_row",
        muscles=("Latissimus Dorsi", "Trapezius Lower Fibers", "Trapezius Middle Fibers"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "hip": (-5, 16), "knee": (0, 14)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (85, 130)}},
        camera=(70.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "hip_add": -4, "knee": 4, "ankle": 10, "lumbar": 0, "elv": 70, "shoulder": 74, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.88, -0.26),
            pelvis_deg=(-20.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.94, -0.34),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "hip_add": -4, "knee": 4, "ankle": 4, "lumbar": 0, "elv": -36, "shoulder": 42, "shoulder_rot": 0, "elbow": 108, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.93, -0.04),
            pelvis_deg=(-4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, -0.07),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="neutral", grip_offset=0.29),
                motion=MotionPlan(mode="joint_drive", duration_s=1.75, com_w=0.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "hip_add", "lumbar", "elbow", "neck")),
            ),
        ),
    ),
    # 4. Wide Row (Bodyweight): wide overhand inverted row with elbows flared to emphasize upper back and rear delts
    MovementTemplate(
        ez_id="wideRow",
        name="Wide Row",
        stance="inverted_bar",
        muscles=("Latissimus Dorsi", "Trapezius Middle Fibers"),
        form=INVERTED_ROW_FORM,
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (85, 130)}},
        camera=(36.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "hip_add": -4, "knee": 2, "ankle": -4, "lumbar": 0, "elv": 46, "shoulder": 82, "shoulder_rot": 0, "elbow": 6, "pro_sup": 72},
            pelvis_pos_r=(0.0, 0.30, 0.14),
            pelvis_deg=(-70.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.34, -0.94),
            palm_dir_r=(0.0, -0.45, 0.89),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "hip_add": -4, "knee": 2, "ankle": -4, "lumbar": 0, "elv": -6, "shoulder": 70, "shoulder_rot": 0, "elbow": 114, "pro_sup": 72},
            pelvis_pos_r=(0.0, 0.58, 0.27),
            pelvis_deg=(-52.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.62, -0.79),
            palm_dir_r=(0.0, -0.45, 0.89),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.40),
                motion=MotionPlan(mode="joint_drive", duration_s=1.85, com_w=0.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "hip_add", "lumbar", "elbow", "neck", "wrist_dev")),
            ),
        ),
    ),
    # 5. Front Lever Row (Bodyweight): full horizontal straight-body front lever pulled up to bar
    MovementTemplate(
        ez_id="frontLeverRow",
        name="Front Lever Row",
        stance="hanging_bar",
        muscles=("Latissimus Dorsi",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, "hip": (-5, 18), "hip_add": (-8, 6), "knee": (0, 14)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (80, 125)}},
        camera=(70.0, 2.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "hip_add": -2, "hip_rot": 0, "knee": 4, "ankle": -12, "lumbar": 0, "elv": 82, "shoulder": 44, "shoulder_rot": 0, "elbow": 8, "pro_sup": 72},
            pelvis_pos_r=(0.0, 1.94, 0.04),
            pelvis_deg=(-90.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.0, -1.0),
            palm_dir_r=(0.0, -0.65, 0.76),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "hip_add": -2, "hip_rot": 0, "knee": 4, "ankle": -12, "lumbar": 0, "elv": 20, "shoulder": 14, "shoulder_rot": 0, "elbow": 92, "pro_sup": 72},
            pelvis_pos_r=(0.0, 2.00, 0.04),
            pelvis_deg=(-90.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.0, -1.0),
            palm_dir_r=(0.0, -0.35, 0.94),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.32),
                motion=MotionPlan(mode="joint_drive", duration_s=2.05, com_w=32.0, pelvis_rot_w=32.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar", "elbow", "neck")),
            ),
        ),
    ),
    # 6. Tuck Front Lever Row (Bodyweight): horizontal tucked front lever pulled up between gymnastic rings
    MovementTemplate(
        ez_id="tuckFrontLeverRow",
        name="Tuck Front Lever Row",
        stance="hanging_rings",
        muscles=("Latissimus Dorsi",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **SQUARE, "lumbar": (-15, 10), "hip": (95, 130), "hip_add": (-8, 6), "knee": (95, 125)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (85, 130)}},
        camera=(56.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": -13.0, "hip": 122, "hip_add": -4, "hip_rot": 0, "knee": 115, "ankle": -12, "lumbar": -6, "elv": 80, "shoulder": 62, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0},
            pelvis_pos_r=(0.0, 1.26, 0.16),
            pelvis_deg=(-90.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": -13.0, "hip": 122, "hip_add": -4, "hip_rot": 0, "knee": 115, "ankle": -12, "lumbar": -6, "elv": -40, "shoulder": 36, "shoulder_rot": 0, "elbow": 112, "pro_sup": 0},
            pelvis_pos_r=(0.0, 1.56, 0.14),
            pelvis_deg=(-90.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.05, com_w=32.0, pelvis_rot_w=32.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar", "elbow", "neck")),
            ),
        ),
    ),
    # --- pullup_variants ---
    # 1. Arch Hang (Bodyweight): straight-arm scapular depression + thoracic arch chest-to-bar
    MovementTemplate(
        ez_id="archHang",
        name="Arch Hang",
        stance="hanging_bar",
        muscles=("Latissimus Dorsi",),
        form={**NEUTRAL_WRIST, **SQUARE, "lumbar": (-4, 22), "neck": (-26, -8), "hip": (-15, 18), "elbow": (0, 22), "girdle_elv": (-3, 25)},
        reach={"start": {**LOCKED_ELBOWS, "girdle_elevation": (10, 25)}, "end": {**LOCKED_ELBOWS, "girdle_elevation": (-3, 4), "shoulder_elv": (105, 148)}},
        camera=(54.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 36, "shoulder": 164, "shoulder_rot": -16, "elbow": 6, "pro_sup": 72, "girdle_elv": 20, "lumbar": 0, "hip": 4, "hip_add": 0, "hip_rot": 0, "knee": 12, "ankle": -18},
            pelvis_pos_r=(0.0, 1.24, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, -0.02),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        end_pose=PoseIntent(
            joints={"neck": -20.0, "elv": 34, "shoulder": 128, "shoulder_rot": -16, "elbow": 8, "pro_sup": 72, "girdle_elv": -3, "lumbar": 14, "hip": -4, "hip_add": 0, "hip_rot": 0, "knee": 88, "ankle": -24},
            pelvis_pos_r=(0.0, 1.38, -0.24),
            pelvis_deg=(-26.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.88, -0.47),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.33),
                motion=MotionPlan(mode="joint_drive", duration_s=1.9, com_w=0.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar", "elbow", "shoulder", "girdle_elv")),
            ),
        ),
    ),
    # 2. Archer Pull Up (Bodyweight): wide pronated dead hang -> unilateral pull to left hand with right arm straight
    MovementTemplate(
        ez_id="archerPullUp",
        name="Archer Pull Up",
        stance="hanging_bar",
        muscles=("Latissimus Dorsi",),
        form={"wrist_flex_l": (-15, 15), "wrist_flex_r": (-35, 35), "lumbar": (-6, 14), "lumbar_lat": (-14, 14), "lumbar_rot": (-12, 12), "neck": (-22, -10), "hip": (-5, 25), "hip_add": (-8, 6), "knee": (0, 30), "elbow_r": (0, 20)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow_l": (105, 150), "elbow_r": (0, 20)}},
        camera=(156.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 10, "shoulder": 152, "shoulder_rot": -24, "elbow": 6, "pro_sup": 72, "hip": 4, "hip_add": 0, "hip_rot": 0, "knee": 12, "ankle": -18},
            pelvis_pos_r=(0.0, 1.20, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, -0.02),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "hip": 8, "hip_add": 0, "hip_rot": 0, "knee": 14, "ankle": -20,
                "elv_l": 12, "shoulder_l": 26, "shoulder_rot_l": -34, "elbow_l": 136, "pro_sup_l": 72,
                "elv_r": 0, "shoulder_r": 112, "shoulder_rot_r": -18, "elbow_r": 8, "pro_sup_r": 72,
            },
            pelvis_pos_r=(0.24, 1.72, -0.02),
            pelvis_deg=(-4.0, 0.0, -8.0),
            torso_dir_r=(0.18, 0.98, 0.0),
            chin_y_r=2.28,
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.42),
                motion=MotionPlan(mode="pullup_chin", symmetric=False, duration_s=2.1, com_w=0.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar", "elbow")),
            ),
        ),
    ),
    # 3. Chin Up (Leverage Machine): kneeling on assistance pad, narrow supinated grip -> chin clears overhead bar
    MovementTemplate(
        ez_id="chinUp",
        name="Chin Up",
        stance="assisted_pullup",
        muscles=("Latissimus Dorsi", "Biceps & Brachialis"),
        form={**NEUTRAL_WRIST, **NEUTRAL_NECK, **SQUARE, "lumbar": (-4, 14), "hip": (-5, 20), "knee": (80, 115)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (100, 150)}},
        camera=(140.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 68, "shoulder": 162, "shoulder_rot": 10, "elbow": 10, "pro_sup": -70, "hip": 4, "hip_add": -2, "hip_rot": 0, "knee": 96, "ankle": -18},
            pelvis_pos_r=(0.0, 1.32, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            hand_pos_l_r=(0.25, 2.28, 0.0),
            hand_pos_r_r=(-0.25, 2.28, 0.0),
            palm_dir_r=(0.0, 0.10, -0.99),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 45, "shoulder": 44, "shoulder_rot": 10, "elbow": 120, "pro_sup": -70, "hip": 10, "hip_add": -2, "hip_rot": 0, "knee": 96, "ankle": -20},
            pelvis_pos_r=(0.0, 1.74, -0.02),
            pelvis_deg=(-10.0, 0.0, 0.0),
            hand_pos_l_r=(0.25, 2.28, 0.0),
            hand_pos_r_r=(-0.25, 2.28, 0.0),
            chin_y_r=2.36,
            palm_dir_r=(0.0, 0.10, -0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="assisted_pullup", mass_kg=25.0, grip="supinated", load_target="knees", load_dir_r=(0.0, 1.0, 0.0)),
                motion=MotionPlan(mode="pullup_chin", duration_s=1.95, com_w=32.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot")),
            ),
        ),
    ),
    # 4. Dead Hang (Bodyweight): entry grip -> full passive relaxed hang with elevated shoulders and straight arms/legs
    MovementTemplate(
        ez_id="deadHang",
        name="Dead Hang",
        stance="hanging_bar",
        muscles=("Latissimus Dorsi", "Wrist Flexors"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **NEUTRAL_WRIST, "hip": (-5, 15), "hip_add": (-6, 4), "knee": (0, 28), "elbow": (0, 36), "girdle_elv": (-3, 25)},
        reach={"start": {"elbow": (14, 36), "girdle_elevation": (-3, 8)}, "end": {"elbow": (0, 12), "girdle_elevation": (14, 25)}},
        camera=(36.0, 10.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 36, "shoulder": 156, "shoulder_rot": -16, "elbow": 26, "pro_sup": 72, "girdle_elv": 0, "hip": 6, "hip_add": -2, "hip_rot": 0, "knee": 20, "ankle": -18},
            pelvis_pos_r=(0.0, 1.32, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, -0.02),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 36, "shoulder": 164, "shoulder_rot": -16, "elbow": 6, "pro_sup": 72, "girdle_elv": 22, "hip": 2, "hip_add": -2, "hip_rot": 0, "knee": 4, "ankle": -18},
            pelvis_pos_r=(0.0, 1.24, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, -0.02),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.33),
                motion=MotionPlan(mode="joint_drive", duration_s=1.8, com_w=0.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "elbow", "shoulder", "girdle_elv")),
            ),
        ),
    ),
    # 5. Kipping Pull Up (Bodyweight): arched kip swing -> explosive hip drive & pull to chin over bar
    MovementTemplate(
        ez_id="kippingPullUp",
        name="Kipping Pull Up",
        stance="hanging_bar",
        muscles=("Latissimus Dorsi", "Brachialis", "Biceps Brachii", "Trapezius Lower Fibers", "Trapezius Middle Fibers"),
        form={**NEUTRAL_WRIST, **NEUTRAL_NECK, **SQUARE, "lumbar": (-12, 18), "hip": (-20, 40), "hip_add": (-6, 4), "knee": (0, 35)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (110, 150)}},
        camera=(62.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 46, "shoulder": 160, "shoulder_rot": -12, "elbow": 8, "pro_sup": 72, "lumbar": 10, "hip": -12, "hip_add": -2, "hip_rot": 0, "knee": 18, "ankle": -18},
            pelvis_pos_r=(0.0, 1.32, -0.14),
            pelvis_deg=(16.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.96, 0.28),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 10, "shoulder": 30, "shoulder_rot": -36, "elbow": 138, "pro_sup": 72, "lumbar": -6, "hip": 24, "hip_add": -2, "hip_rot": 0, "knee": 10, "ankle": -20},
            pelvis_pos_r=(0.0, 1.75, 0.06),
            pelvis_deg=(-8.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.99, -0.14),
            chin_y_r=2.38,
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.35),
                motion=MotionPlan(mode="pullup_chin", duration_s=2.0, com_w=0.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar")),
            ),
        ),
    ),
    # 6. Negative Pull Up (Bodyweight): start chin over bar -> controlled eccentric descent to dead hang
    MovementTemplate(
        ez_id="negativePullup",
        name="Negative Pull Up",
        stance="hanging_bar",
        muscles=("Latissimus Dorsi",),
        form={**DEAD_HANG, **NEUTRAL_WRIST, **NEUTRAL_NECK, "lumbar": (-4, 12), "hip": (-5, 15), "knee": (0, 20)},
        reach={"start": {"elbow": (115, 150)}, "end": LOCKED_ELBOWS},
        camera=(140.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 5, "shoulder": 28, "shoulder_rot": -38, "elbow": 140, "pro_sup": 72, "hip": 6, "hip_add": 0, "hip_rot": 0, "knee": 8, "ankle": -20},
            pelvis_pos_r=(0.0, 1.74, -0.02),
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            chin_y_r=2.38,
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 36, "shoulder": 162, "shoulder_rot": -16, "elbow": 8, "pro_sup": 72, "hip": 2, "hip_add": 0, "hip_rot": 0, "knee": 6, "ankle": -18},
            pelvis_pos_r=(0.0, 1.32, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, -0.02),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.33),
                motion=MotionPlan(mode="joint_drive", duration_s=2.2, track_pelvis_z=True, com_w=0.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "elbow")),
            ),
        ),
    ),
    # 7. Pull Up (Leverage Machine): kneeling on assistance pad, pronated grip -> chin clears overhead bar
    MovementTemplate(
        ez_id="pullUp",
        name="Pull Up",
        stance="assisted_pullup",
        muscles=("Latissimus Dorsi",),
        form={**NEUTRAL_WRIST, **NEUTRAL_NECK, **SQUARE, "lumbar": (-4, 12), "hip": (-5, 20), "knee": (80, 115)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (115, 150)}},
        camera=(140.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 32, "shoulder": 162, "shoulder_rot": -16, "elbow": 10, "pro_sup": 72, "wrist_dev": 0, "hip": 4, "hip_add": -2, "hip_rot": 0, "knee": 96, "ankle": -18},
            pelvis_pos_r=(0.0, 1.32, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, -0.02),
            hand_pos_l_r=(0.32, 2.28, 0.0),
            hand_pos_r_r=(-0.32, 2.28, 0.0),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 14, "shoulder": 28, "shoulder_rot": -32, "elbow": 140, "pro_sup": 72, "wrist_dev": 0, "hip": 8, "hip_add": -2, "hip_rot": 0, "knee": 96, "ankle": -20},
            pelvis_pos_r=(0.0, 1.74, -0.02),
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            hand_pos_l_r=(0.32, 2.28, 0.0),
            hand_pos_r_r=(-0.32, 2.28, 0.0),
            chin_y_r=2.38,
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="assisted_pullup", mass_kg=25.0, grip="pronated", load_target="knees", load_dir_r=(0.0, 1.0, 0.0)),
                motion=MotionPlan(mode="pullup_chin", duration_s=2.1, com_w=32.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar", "elbow", "shoulder", "shoulder_rot", "wrist_dev", "wrist_flex")),
            ),
        ),
    ),
    # 8. Skin the Cat (Bodyweight): inverted hang on rings -> backward shoulder-extension German hang
    MovementTemplate(
        ez_id="skinTheCat",
        name="Skin the Cat",
        stance="hanging_rings",
        muscles=("Latissimus Dorsi",),
        form={"wrist_flex": (-20, 20), **SQUARE, "lumbar": (-22, 14), "hip_add": (-8, 6), "elbow": (0, 18)},
        reach={"start": {**LOCKED_ELBOWS, "hip": (35, 115)}, "end": {**LOCKED_ELBOWS, "elv_angle": (-95, -55), "shoulder_elv": (55, 110)}},
        camera=(58.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": -12.0, "elv": -85, "shoulder": 14, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0, "lumbar": -4, "hip": 68, "hip_add": -2, "hip_rot": 0, "knee": 115, "ankle": -14},
            pelvis_pos_r=(0.0, 1.48, 0.0),
            pelvis_deg=(176.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": -12.0, "elv": -90, "shoulder": 76, "shoulder_rot": 0, "elbow": 6, "pro_sup": -20, "lumbar": 4, "hip": 62, "hip_add": -2, "hip_rot": 0, "knee": 16, "ankle": -14},
            pelvis_pos_r=(0.0, 1.16, 0.0),
            pelvis_deg=(118.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", duration_s=4.4, com_w=32.0, pelvis_rot_w=20.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar", "elbow", "shoulder", "elv")),
            ),
        ),
    ),
    # --- band_pull_arms ---
    # 1. Hammer Curl (Band): standing underfoot, neutral palms-in grip, elbows pinned at sides
    MovementTemplate(
        ez_id="hammerCurl",
        name="Hammer Curl",
        stance="standing_bilateral",
        muscles=("Biceps & Brachialis", "Forearms"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "shoulder": (0, 22)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (105, 135)}},
        camera=(50.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 46, "shoulder": 14, "shoulder_rot": -6, "elbow": 8, "pro_sup": 0, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 68, "shoulder": 18, "shoulder_rot": -6, "elbow": 116, "pro_sup": 0, "wrist_flex": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=8.0, sides="both", grip="neutral", band_mode="under_foot", cable_anchor_r=(0.19, 0.008, 0.02)),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "shoulder_rot", "elbow", "shoulder", "pro_sup"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 2. Reverse Curl (Band): standing underfoot, pronated grip, wrists neutral, elbows pinned
    MovementTemplate(
        ez_id="reverseCurl",
        name="Reverse Curl",
        stance="standing_bilateral",
        muscles=("Brachioradialis", "Forearms"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "shoulder": (0, 15)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (115, 142)}},
        camera=(44.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 78, "shoulder": 8, "shoulder_rot": 0, "elbow": 8, "pro_sup": 75, "wrist_flex": 0, "wrist_dev": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            hand_pos_l_r=(0.22, 0.72, 0.06),
            hand_pos_r_r=(-0.22, 0.72, 0.06),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 5, "elv": 78, "shoulder": 14, "shoulder_rot": 0, "elbow": 132, "pro_sup": 75, "wrist_flex": 0, "wrist_dev": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            hand_pos_l_r=(0.21, 1.30, 0.22),
            hand_pos_r_r=(-0.21, 1.30, 0.22),
            palm_dir_r=(0.0, -0.55, 0.84),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=6.0, sides="both", grip="pronated", band_mode="under_foot", cable_anchor_r=(0.19, 0.008, 0.04)),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "shoulder_rot", "elbow", "shoulder", "pro_sup", "wrist_flex", "wrist_dev"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 3. Triceps Extension (Band): split stance facing away from low rear anchor, extending overhead to lockout
    MovementTemplate(
        ez_id="tricepsExtension",
        name="Triceps Extension",
        stance="standing_split_press",
        muscles=("Triceps Brachii",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE_UNILATERAL, "shoulder": (125, 180)},
        reach={"start": {"elbow": (95, 135)}, "end": LOCKED_ELBOWS},
        camera=(66.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 16, "knee_l": 14, "hip_r": -14, "knee_r": 14, "lumbar": 0, "elv": 78, "shoulder": 152, "shoulder_rot": -8, "elbow": 114, "pro_sup": 0},
            pelvis_deg=(6.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.994, 0.10),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 16, "knee_l": 14, "hip_r": -14, "knee_r": 14, "lumbar": 0, "elv": 78, "shoulder": 152, "shoulder_rot": -8, "elbow": 8, "pro_sup": 0},
            pelvis_deg=(6.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.994, 0.10),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=4.5, sides="both", grip="neutral", band_mode="anchor_post", cable_anchor_r=(0.20, 0.14, -0.78)),
                motion=MotionPlan(mode="joint_drive", symmetric=False, com_w=68.0, pelvis_rot_w=36.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "elbow", "shoulder", "elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 4. Bent Over Row (Band): standing underfoot, hinged ~55 deg, driving elbows back past trunk
    MovementTemplate(
        ez_id="bentOverRow",
        name="Bent Over Row",
        stance="standing_bilateral",
        muscles=("Latissimus Dorsi", "Trapezius", "Posterior Deltoid", "Biceps & Brachialis"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "hip": (60, 88), "knee": (15, 35)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (90, 140)}},
        camera=(56.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 74, "knee": 24, "ankle": 8, "elv": 78, "shoulder": 58, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.82, -0.22),
            pelvis_deg=(58.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.54, 0.84),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 74, "knee": 24, "ankle": 8, "elv": -48, "shoulder": 60, "shoulder_rot": 0, "elbow": 124, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.82, -0.22),
            pelvis_deg=(58.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.54, 0.84),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=14.0, sides="both", grip="neutral", band_mode="under_foot", cable_anchor_r=(0.19, 0.008, 0.04)),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 5. Kneeling Pulldown (Band): half-kneeling facing high front anchor, driving elbows down and back
    MovementTemplate(
        ez_id="kneelingPulldown",
        name="Kneeling Pulldown",
        stance="half_kneeling_l",
        muscles=("Latissimus Dorsi", "Biceps & Brachialis", "Trapezius"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE_UNILATERAL, "hip_l": (75, 125), "hip_r": (-15, 35), "knee_l": (75, 115), "knee_r": (75, 115)},
        reach={"start": {**LOCKED_ELBOWS, "shoulder_elv": (110, 155)}, "end": {"elbow": (85, 135), "shoulder_elv": (25, 72)}},
        camera=(50.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 108, "knee_l": 96, "ankle_l": 6, "hip_r": 12, "knee_r": 86, "ankle_r": -14, "lumbar": 0, "lumbar_lat": 0, "lumbar_rot": 0, "elv": 68, "shoulder": 134, "shoulder_rot": -10, "elbow": 10, "pro_sup": 45},
            pelvis_pos_r=(0.02, 0.42, -0.02),
            pelvis_deg=(30.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.86, 0.51),
            hand_pos_l_r=(0.26, 1.48, 0.58),
            hand_pos_r_r=(-0.26, 1.48, 0.58),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 108, "knee_l": 96, "ankle_l": 6, "hip_r": 12, "knee_r": 86, "ankle_r": -14, "lumbar": 0, "lumbar_lat": 0, "lumbar_rot": 0, "elv": 26, "shoulder": 48, "shoulder_rot": -28, "elbow": 114, "pro_sup": 45},
            pelvis_pos_r=(0.02, 0.42, -0.02),
            pelvis_deg=(30.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.86, 0.51),
            hand_pos_l_r=(0.28, 1.04, 0.30),
            hand_pos_r_r=(-0.28, 1.04, 0.30),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=4.0, sides="both", grip="pronated", band_mode="anchor_post", cable_anchor_r=(0.24, 1.90, 0.98)),
                motion=MotionPlan(mode="joint_drive", symmetric=False, hand_track_w=12.0, com_w=76.0, pelvis_rot_w=54.0, stiff_joints=("knee_l", "knee_r", "hip_l", "hip_r", "lumbar", "lumbar_lat", "lumbar_rot", "elbow", "shoulder", "elv"), soft_joints=("ankle_l", "ankle_r")),
            ),
        ),
    ),
    # 6. Pull Up (Band): pronated hang from 2.28 m bar with band looped from bar around bent knees
    MovementTemplate(
        ez_id="pullUp",
        name="Pull Up",
        stance="hanging_bar",
        muscles=("Latissimus Dorsi", "Biceps & Brachialis", "Forearms"),
        form={**DEAD_HANG, **NEUTRAL_WRIST, "lumbar": (-4, 6), "hip": (-5, 25), "knee": (25, 65), "neck": (-16, -12)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (115, 150)}},
        camera=(44.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 36, "shoulder": 162, "shoulder_rot": -16, "elbow": 10, "pro_sup": 72, "hip": 10, "hip_add": 0, "hip_rot": 0, "knee": 42, "ankle": -18},
            pelvis_pos_r=(0.0, 1.32, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, -0.02),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 5, "shoulder": 28, "shoulder_rot": -38, "elbow": 140, "pro_sup": 72, "hip": 14, "hip_add": 0, "hip_rot": 0, "knee": 44, "ankle": -20},
            pelvis_pos_r=(0.0, 1.74, -0.02),
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            chin_y_r=2.38,
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=18.0, sides="both", grip="pronated", grip_offset=0.33, band_mode="bar_assist", cable_anchor_r=(0.16, 2.28, 0.0)),
                motion=MotionPlan(mode="pullup_chin", duration_s=2.1, com_w=32.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "elbow")),
            ),
        ),
    ),
    # 7. Seated Row (Band): seated on floor with legs extended, band wrapped around feet, rowing to lower ribs
    MovementTemplate(
        ez_id="seatedRow",
        name="Seated Row",
        stance="seated_floor_band",
        muscles=("Latissimus Dorsi", "Trapezius", "Biceps & Brachialis"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, "hip": (68, 108), "knee": (0, 24)},
        reach={"start": {**LOCKED_ELBOWS, "shoulder_elv": (55, 95)}, "end": {"elbow": (85, 130)}},
        camera=(54.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 96, "knee": 8, "ankle": -8, "lumbar": 0, "elv": 82, "shoulder": 76, "shoulder_rot": 0, "elbow": 10, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(16.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.96, 0.28),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 76, "knee": 8, "ankle": -8, "lumbar": 4, "elv": -38, "shoulder": 44, "shoulder_rot": 0, "elbow": 106, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.999, -0.02),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=12.0, sides="both", grip="neutral", band_mode="under_foot", cable_anchor_r=(0.12, 0.14, 0.86)),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "lumbar", "elbow", "shoulder", "elv")),
            ),
        ),
    ),
    # 8. Squat Row (Band): bottom squat facing front anchor -> stand tall while rowing handles to lower ribs
    MovementTemplate(
        ez_id="squatRow",
        name="Squat Row",
        stance="standing_squat",
        muscles=("Quadriceps", "Gluteus Maximus", "Latissimus Dorsi", "Trapezius"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES},
        reach={"start": {**PARALLEL_DEPTH, **LOCKED_ELBOWS}, "end": {**STANDING_LOCKOUT, "elbow": (85, 130)}},
        camera=(54.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 92, "hip_add": -16, "hip_rot": -14, "knee": 99, "ankle": 25, "elv": 80, "shoulder": 78, "shoulder_rot": 0, "elbow": 10, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.56, -0.18),
            pelvis_deg=(28.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.88, 0.48),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 8, "hip_add": -6, "hip_rot": -8, "knee": 8, "ankle": 4, "elv": -40, "shoulder": 44, "shoulder_rot": 0, "elbow": 106, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.92, -0.02),
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=2.5, sides="both", grip="neutral", band_mode="anchor_post", cable_anchor_r=(0.20, 0.88, 1.05)),
                motion=MotionPlan(mode="joint_drive", duration_s=2.0, com_w=72.0, pelvis_rot_w=34.0, stiff_joints=("knee", "hip", "ankle", "lumbar", "elbow", "shoulder", "elv")),
            ),
        ),
    ),
]
