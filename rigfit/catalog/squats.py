"""Squat, lunge, split squat, step-up, calf, and leg-drive MovementTemplates."""

from __future__ import annotations

from rigfit.catalog.form_rules import (
    BACK_RACK_ARMS,
    BACK_RACK_GRIP_M,
    BACK_RACK_PALM,
    CALF_YOKE_ARMS,
    FRONT_RACK,
    FRONT_RACK_ARMS,
    FRONT_RACK_PALM,
    HIPS_LOCKED,
    KNEES_OVER_TOES,
    LEG_PRESS_LOCKOUT,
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
    STANDING_LOCKOUT,
    STRAIGHT_ARMS,
)
from rigfit.recipes import (
    ImplementSpec,
    MotionPlan,
    MovementTemplate,
    PoseIntent,
    VariantSpec,
)

CABLE_HIP_ARMS = {"elv": 10, "shoulder": 12, "elbow": 30, "pro_sup": 0}

# Zercher arms: elbows bent ~86 deg cradling the bar in the open elbow pocket, forearms angled inward so fists meet at chest
ZERCHER_ARMS = {"elv": 68, "shoulder": 42, "shoulder_rot": 30, "elbow": 122, "pro_sup": -25}

# Arms reach out in front at shoulder height as the counterweight
_PISTOL_ARMS = {"elv": 82, "shoulder": 88, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0}

ROWING_STIFF = ("lumbar", "lumbar_lat", "lumbar_rot", "neck", "hip", "hip_add", "hip_rot", "knee", "ankle", "elbow")

SQUAT_TEMPLATES: list[MovementTemplate] = [
    # --- lower_body ---
    # 1. Squat: BB + DB + BW + Smith
    MovementTemplate(
        ez_id="squat",
        name="Squat",
        stance="standing_bilateral",
        muscles=("Quadriceps", "Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES},
        reach={"start": STANDING_LOCKOUT, "end": PARALLEL_DEPTH},
        camera=(50.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip": 4, "hip_add": -8, "hip_rot": -10, "knee": 6, "neck": NEUTRAL_NECK_DEG, "elv": -15, "shoulder": 72, "shoulder_rot": -65, "elbow": 115, "pro_sup": 60},
            pelvis_deg=(8.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.99, 0.14),
            bar_pos_r=(0.0, 1.40, -0.06),
            palm_dir_r=(0.0, 0.55, 0.83),
        ),
        end_pose=PoseIntent(
            joints={"hip": 102, "hip_add": -18, "hip_rot": -15, "knee": 108, "ankle": 24, "neck": NEUTRAL_NECK_DEG, "elv": -15, "shoulder": 72, "shoulder_rot": -65, "elbow": 110, "pro_sup": 60},
            pelvis_pos_r=(0.0, 0.56, -0.22),
            pelvis_deg=(24.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.86, 0.50),
            bar_pos_r=(0.0, 0.98, -0.06),
            palm_dir_r=(0.0, 0.55, 0.83),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=80.0, grip_offset=BACK_RACK_GRIP_M, bar_mount="back_shelf"),
                start_override=PoseIntent(joints=BACK_RACK_ARMS, palm_dir_r=BACK_RACK_PALM),
                end_override=PoseIntent(joints=BACK_RACK_ARMS, palm_dir_r=BACK_RACK_PALM),
                # The trunk stays braced under the loaded bar, the lower back no more arched at the bottom than at the top
                motion=MotionPlan(mode="joint_drive", com_w=56.0, pelvis_rot_w=8.0, stiff_joints=("knee", "hip", "lumbar"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=20.0, sides="both", grip="neutral", handle_line="sagittal"),
                start_override=PoseIntent(joints={"elv": 14, "shoulder": 16, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0}),
                end_override=PoseIntent(joints={"elv": 52, "shoulder": 32, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0}),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, com_w=58.0, pelvis_rot_w=10.0, stiff_joints=("knee", "hip"), soft_joints=("ankle",)),
                form=NEUTRAL_WRIST,
            ),
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                start_override=PoseIntent(joints={"elv": 82, "shoulder": 14, "shoulder_rot": 0, "elbow": 12, "pro_sup": 0}),
                end_override=PoseIntent(joints={"elv": 82, "shoulder": 86, "shoulder_rot": 0, "elbow": 10, "pro_sup": 0}),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, com_w=58.0, pelvis_rot_w=10.0, stiff_joints=("knee", "hip"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="smith", mass_kg=80.0, grip_offset=BACK_RACK_GRIP_M, bar_mount="back_shelf"),
                start_override=PoseIntent(joints=BACK_RACK_ARMS, palm_dir_r=BACK_RACK_PALM),
                end_override=PoseIntent(joints=BACK_RACK_ARMS, palm_dir_r=BACK_RACK_PALM),
                motion=MotionPlan(mode="joint_drive", com_w=56.0, pelvis_rot_w=8.0, stiff_joints=("knee", "hip"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 2. Front Squat: BB (anterior deltoid shelf) + DB (shoulder-racked neutral DBs)
    MovementTemplate(
        ez_id="frontSquat",
        name="Front Squat",
        stance="standing_bilateral",
        muscles=("Quadriceps", "Gluteus Maximus", "Abs"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES},
        reach={"start": STANDING_LOCKOUT, "end": PARALLEL_DEPTH},
        camera=(48.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip": 8, "hip_add": -10, "hip_rot": -10, "knee": 6, "elv": 80, "shoulder": 82, "shoulder_rot": -12, "elbow": 120, "pro_sup": 65},
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, 0.08),
            bar_pos_r=(0.0, 1.37, 0.07),
            palm_dir_r=(0.0, 0.95, -0.30),
        ),
        end_pose=PoseIntent(
            joints={"hip": 104, "hip_add": -18, "hip_rot": -15, "knee": 110, "ankle": 26, "elv": 80, "shoulder": 86, "shoulder_rot": -12, "elbow": 120, "pro_sup": 65},
            pelvis_pos_r=(0.0, 0.54, -0.18),
            pelvis_deg=(16.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.93, 0.36),
            bar_pos_r=(0.0, 0.96, 0.08),
            palm_dir_r=(0.0, 0.95, -0.30),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=60.0, grip_offset=0.28, bar_mount="front_shelf"),
                # The head stays up through the rep, the throat back off the bar
                motion=MotionPlan(mode="joint_drive", com_w=58.0, pelvis_rot_w=10.0, stiff_joints=("knee", "hip", "shoulder", "girdle_pro", "neck"), soft_joints=("ankle",)),
                start_override=PoseIntent(joints={**FRONT_RACK_ARMS, "neck": -15}, palm_dir_r=FRONT_RACK_PALM),
                end_override=PoseIntent(joints={**FRONT_RACK_ARMS, "neck": -15}, palm_dir_r=FRONT_RACK_PALM),
                form=FRONT_RACK,
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=18.0, sides="both", grip="neutral"),
                start_override=PoseIntent(joints={"elv": 72, "shoulder": 48, "shoulder_rot": 10, "elbow": 118, "pro_sup": 0}),
                end_override=PoseIntent(joints={"elv": 72, "shoulder": 54, "shoulder_rot": 10, "elbow": 118, "pro_sup": 0}),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, com_w=58.0, pelvis_rot_w=10.0, stiff_joints=("knee", "hip"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 3. Goblet Squat: DB-only!
    MovementTemplate(
        ez_id="gobletSquat",
        name="Goblet Squat",
        # Feet shoulder-width, so the knees open outside the tucked elbows at the bottom
        stance="standing_squat",
        muscles=("Quadriceps", "Gluteus Maximus", "Abs"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES},
        reach={"start": STANDING_LOCKOUT, "end": PARALLEL_DEPTH},
        camera=(44.0, 15.0),
        # The bell hangs vertically against the chest, its top head under the chin, elbows down by the ribs
        start_pose=PoseIntent(
            joints={"hip": 6, "hip_add": -10, "hip_rot": -12, "knee": 5, "elv": 80, "shoulder": 10, "shoulder_rot": 0, "elbow": 140, "pro_sup": 28},
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, 0.09),
            hand_pos_l_r=(0.075, 1.33, 0.155),
            hand_pos_r_r=(-0.075, 1.33, 0.155),
            palm_dir_r=(0.0, 0.85, -0.52),
        ),
        end_pose=PoseIntent(
            joints={"hip": 108, "hip_add": -26, "hip_rot": -20, "knee": 114, "ankle": 26, "elv": 80, "shoulder": 20, "shoulder_rot": 0, "elbow": 136, "pro_sup": 28},
            pelvis_pos_r=(0.0, 0.52, -0.18),
            pelvis_deg=(18.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.90, 0.44),
            hand_pos_l_r=(0.075, 0.84, 0.125),
            hand_pos_r_r=(-0.075, 0.84, 0.125),
            palm_dir_r=(0.0, 0.85, -0.52),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=24.0, sides="goblet", grip="neutral"),
                motion=MotionPlan(track_pelvis_z=True, hand_track_w=16.0, com_w=56.0, pelvis_rot_w=10.0, stiff_joints=("knee", "hip"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 4. Bulgarian Split Squat: DB + BW
    MovementTemplate(
        ez_id="bulgarianSplitSquat",
        name="Bulgarian Split Squat",
        stance="split_bench_r",
        muscles=("Quadriceps", "Gluteus Maximus", "Hamstrings"),
        # The front knee tracks over its toes; the rear hip stays near neutral, neither turning nor swinging the knee out or in
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, "hip_rot_l": KNEES_OVER_TOES["hip_rot"], "hip_rot_r": (-10, 10), "hip_add_r": (-10, 10)},
        # Front leg stands tall at the top and sits to a right angle or deeper at the bottom
        reach={"start": {"hip_l": (-5, 25), "knee_l": (0, 20)}, "end": {"hip_l": (85, 125), "knee_l": (90, 125)}},
        camera=(56.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip_l": 12, "hip_add_l": -4, "hip_rot_l": 0, "knee_l": 10, "ankle_l": 2, "hip_r": -18, "hip_add_r": -6, "hip_rot_r": 0, "knee_r": 54, "ankle_r": -24, "neck": NEUTRAL_NECK_DEG, "elv": 26, "shoulder": 15, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.04, 0.90, 0.36),
            pelvis_deg=(6.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.99, 0.14),
        ),
        # Front thigh near parallel, the rear knee as low as its full flexion lets it drop toward the floor
        end_pose=PoseIntent(
            joints={"hip_l": 108, "hip_add_l": -4, "hip_rot_l": 0, "knee_l": 118, "ankle_l": 30, "hip_r": -5, "hip_add_r": 0, "hip_rot_r": 0, "knee_r": 120, "ankle_r": -26, "neck": NEUTRAL_NECK_DEG, "elv": 26, "shoulder": 16, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.04, 0.58, 0.28),
            pelvis_deg=(24.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.96, 0.26),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=16.0, sides="both", grip="neutral"),
                motion=MotionPlan(duration_s=1.85, symmetric=False, track_pelvis_z=True, com_w=72.0, pelvis_rot_w=24.0, stiff_joints=("knee_l", "hip_l", "hip_add_l", "hip_rot_l", "ankle_l", "subtalar_angle_l", "hip_add_r", "hip_rot_r", "lumbar", "lumbar_lat", "lumbar_rot", "shoulder", "shoulder_rot", "elv", "elbow"), soft_joints=("ankle_r",)),
                form=NEUTRAL_WRIST,
            ),
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(duration_s=1.85, symmetric=False, track_pelvis_z=True, com_w=68.0, pelvis_rot_w=22.0, stiff_joints=("knee_l", "hip_l", "hip_add_l", "hip_rot_l", "ankle_l", "subtalar_angle_l", "hip_add_r", "hip_rot_r", "lumbar", "lumbar_lat", "lumbar_rot", "shoulder", "shoulder_rot", "elv", "elbow"), soft_joints=("ankle_r",)),
            ),
        ),
    ),
    # 5. Lunge: BB + DB + BW
    MovementTemplate(
        ez_id="lunge",
        name="Lunge",
        stance="split_floor_l",
        muscles=("Quadriceps", "Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, **KNEES_OVER_TOES},
        # Front and rear knees drop to full lunge depth (~95-100 deg) with rear knee hovering just above the floor
        reach={"start": {"knee_l": (0, 35), "knee_r": (0, 35)}, "end": {"hip_l": (75, 118), "knee_l": (80, 118), "knee_r": (80, 118)}},
        camera=(56.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip_l": 28, "knee_l": 26, "hip_r": -18, "knee_r": 28, "ankle_r": 20, "mtp_angle_r": -24, "hip_rot_r": 0, "neck": NEUTRAL_NECK_DEG, "elv": 24, "shoulder": 16, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.02, 0.80, 0.0),
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, 0.09),
            bar_pos_r=(0.0, 1.38, 0.04),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 102, "knee_l": 102, "ankle_l": 18, "hip_r": -6, "knee_r": 102, "ankle_r": 30, "mtp_angle_r": -30, "hip_rot_r": 0, "neck": NEUTRAL_NECK_DEG, "elv": 24, "shoulder": 18, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.02, 0.47, 0.08),
            pelvis_deg=(8.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.99, 0.14),
            bar_pos_r=(0.0, 0.97, 0.08),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=50.0, grip_offset=BACK_RACK_GRIP_M, bar_mount="back_shelf"),
                start_override=PoseIntent(joints=BACK_RACK_ARMS, bar_pos_r=(0.0, 1.38, 0.04), palm_dir_r=BACK_RACK_PALM),
                end_override=PoseIntent(joints=BACK_RACK_ARMS, bar_pos_r=(0.0, 0.97, 0.08), palm_dir_r=BACK_RACK_PALM),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, com_w=48.0, pelvis_rot_w=14.0, stiff_joints=("knee_l", "hip_l", "knee_r", "hip_r"), soft_joints=("ankle_l", "ankle_r")),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=16.0, sides="both", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, com_w=48.0, pelvis_rot_w=16.0, stiff_joints=("knee_l", "hip_l", "knee_r", "hip_r", "shoulder", "shoulder_rot", "elv", "elbow"), soft_joints=("ankle_l", "ankle_r")),
                form=NEUTRAL_WRIST,
            ),
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, com_w=48.0, pelvis_rot_w=16.0, stiff_joints=("knee_l", "hip_l", "knee_r", "hip_r", "shoulder", "shoulder_rot", "elv", "elbow"), soft_joints=("ankle_l", "ankle_r")),
            ),
        ),
    ),
    # 6. Reverse Lunge: BB + DB
    MovementTemplate(
        ez_id="reverseLunge",
        name="Reverse Lunge",
        stance="split_floor_l",
        muscles=("Quadriceps", "Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, **KNEES_OVER_TOES},
        reach={"start": {"knee_l": (0, 35), "knee_r": (0, 35)}, "end": {"hip_l": (75, 118), "knee_l": (80, 118), "knee_r": (80, 118)}},
        camera=(56.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip_l": 28, "knee_l": 26, "hip_r": -18, "knee_r": 28, "ankle_r": 20, "mtp_angle_r": -24, "neck": NEUTRAL_NECK_DEG, "elv": 24, "shoulder": 20, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.02, 0.80, 0.0),
            pelvis_deg=(6.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.38, 0.04),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 102, "knee_l": 102, "ankle_l": 18, "hip_r": -6, "knee_r": 102, "ankle_r": 30, "mtp_angle_r": -30, "neck": NEUTRAL_NECK_DEG, "elv": 24, "shoulder": 22, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.02, 0.47, 0.08),
            pelvis_deg=(10.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.97, 0.08),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=50.0, grip_offset=BACK_RACK_GRIP_M, bar_mount="back_shelf"),
                start_override=PoseIntent(joints=BACK_RACK_ARMS, palm_dir_r=BACK_RACK_PALM),
                end_override=PoseIntent(joints=BACK_RACK_ARMS, palm_dir_r=BACK_RACK_PALM),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, com_w=48.0, pelvis_rot_w=14.0, stiff_joints=("knee_l", "hip_l", "knee_r", "hip_r"), soft_joints=("ankle_l", "ankle_r")),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=16.0, sides="both", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, com_w=48.0, pelvis_rot_w=16.0, stiff_joints=("knee_l", "hip_l", "knee_r", "hip_r", "shoulder", "shoulder_rot", "elv", "elbow"), soft_joints=("ankle_l", "ankle_r")),
                form=NEUTRAL_WRIST,
            ),
        ),
    ),
    # 7. Step Up: DB + BB onto 20 cm plyo box (left foot planted flat -> full step up onto box)
    MovementTemplate(
        ez_id="stepUp",
        name="Step Up",
        stance="step_box_l",
        muscles=("Quadriceps", "Gluteus Maximus"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, **KNEES_OVER_TOES},
        # Working leg starts with thigh near parallel on the box and stands fully tall at the top
        reach={"start": {"hip_l": (45, 100), "knee_l": (55, 110)}, "end": {"hip_l": (-5, 25), "knee_l": (0, 20)}},
        camera=(54.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip_l": 56, "knee_l": 58, "ankle_l": 16, "hip_r": -8, "hip_rot_r": 0, "knee_r": 12, "ankle_r": -12, "neck": NEUTRAL_NECK_DEG, "elv": 26, "shoulder": 16, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.04, 0.94, 0.14),
            pelvis_deg=(10.0, 0.0, 0.0),
            bar_pos_r=(0.04, 1.40, 0.10),
        ),
        end_pose=PoseIntent(
            joints={"hip": 6, "knee": 10, "ankle": 4, "neck": NEUTRAL_NECK_DEG, "elv": 26, "shoulder": 16, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.0, 1.13, 0.18),
            pelvis_deg=(4.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.59, 0.14),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=10.0, sides="both", grip="neutral"),
                # The bells hang at arm's length just clear of the thighs, so the trailing thigh swings up past them
                start_override=PoseIntent(joints={"elv": 30, "shoulder": 20}, pelvis_deg=(12.0, 0.0, 0.0)),
                end_override=PoseIntent(joints={"elv": 30, "shoulder": 20}, pelvis_deg=(2.0, 0.0, 0.0)),
                motion=MotionPlan(duration_s=1.80, symmetric=False, track_pelvis_z=True, com_w=160.0, pelvis_rot_w=32.0, stiff_joints=("lumbar", "lumbar_lat", "lumbar_rot", "hip_l", "knee_l", "ankle_l", "subtalar_angle_l", "shoulder", "elv", "elbow")),
                form=NEUTRAL_WRIST,
            ),
            VariantSpec(
                # The bar sits racked across the upper back, hands steadying it out on the bar; the trunk leans over the lead knee from the hips
                implement=ImplementSpec(kind="barbell", mass_kg=20.0, grip_offset=BACK_RACK_GRIP_M, bar_mount="back_shelf", plate_count=1),
                start_override=PoseIntent(joints=BACK_RACK_ARMS, pelvis_deg=(16.0, 0.0, 0.0), palm_dir_r=BACK_RACK_PALM),
                end_override=PoseIntent(joints=BACK_RACK_ARMS, pelvis_deg=(2.0, 0.0, 0.0), palm_dir_r=BACK_RACK_PALM),
                motion=MotionPlan(duration_s=1.80, symmetric=False, track_pelvis_z=True, com_w=300.0, pelvis_rot_w=32.0, stiff_joints=("lumbar", "lumbar_lat", "lumbar_rot", "hip_l", "knee_l", "ankle_l", "subtalar_angle_l")),
            ),
        ),
    ),
    # 8. Deadlift: BB (90 kg from floor) + DB (30 kg pair)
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
            # Over the midfoot, against the shins
            bar_pos_r=(0.0, 0.225, 0.02),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        # Shoulder blades set back, the arms reaching forward from the shoulder joints to the bar on the upper thighs
        end_pose=PoseIntent(
            joints={"hip": 4, "knee": 4, "ankle": 2, "neck": NEUTRAL_NECK_DEG, "elv": 60, "shoulder": 16, "shoulder_rot": 0, "elbow": 4, "pro_sup": 75, "girdle_pro": 0},
            pelvis_pos_r=(0.0, 0.93, -0.02),
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
            bar_pos_r=(0.0, 0.73, 0.04),
            # The arms angle ~15 deg forward to the bar resting on the thighs, so the palms face back and down
            palm_dir_r=(0.0, -0.34, -0.94),
        ),
        variants=(
            VariantSpec(
                # Hands just outside the shins: the narrowest grip clear of the legs has the shortest reach to the floor
                implement=ImplementSpec(kind="barbell", mass_kg=90.0, grip_offset=0.225, plate_count=2),
                form=SHOULDERS_OVER_BAR,
                motion=MotionPlan(mode="deadlift_floor", duration_s=1.85, com_w=64.0, pelvis_rot_w=14.0, bar_pos_w=(14.0, 26.0, 14.0), stiff_joints=("elbow", "lumbar"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=24.0, sides="both", grip="neutral"),
                # The bells hang from the hands at mid-shin, not from the floor, so the hips stay higher than for the bar
                start_override=PoseIntent(joints={"hip": 98, "knee": 54, "ankle": 14, "pro_sup": 0, "shoulder": 48}, pelvis_pos_r=(0.0, 0.72, -0.22), torso_dir_r=(0.0, 0.56, 0.83)),
                end_override=PoseIntent(joints={"hip": 0, "knee": 2, "pro_sup": 0, "shoulder": 8}),
                motion=MotionPlan(mode="joint_drive", duration_s=1.85, com_w=54.0, pelvis_rot_w=16.0, stiff_joints=("elbow", "lumbar", "hip", "knee"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 9. Sumo Deadlift: BB-only wide stance!
    MovementTemplate(
        ez_id="sumoDeadlift",
        name="Sumo Deadlift",
        stance="standing_wide",
        muscles=("Gluteus Maximus", "Adductors", "Hamstrings", "Erector Spinae"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **STRAIGHT_ARMS, **SHOULDERS_OVER_BAR},
        reach={"end": STANDING_LOCKOUT},
        camera=(36.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip": 128, "hip_add": -28, "hip_rot": -22, "knee": 88, "neck": NEUTRAL_NECK_DEG, "ankle": 10, "elv": 78, "shoulder": 47, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.50, -0.27),
            pelvis_deg=(44.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.79, 0.61),
            bar_pos_r=(0.0, 0.225, 0.02),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        # Shoulder blades set back, the arms reaching forward from the shoulder joints to the bar on the upper thighs
        end_pose=PoseIntent(
            joints={"hip": 4, "hip_add": -20, "hip_rot": -16, "knee": 4, "neck": NEUTRAL_NECK_DEG, "ankle": 2, "elv": 60, "shoulder": 16, "elbow": 4, "pro_sup": 75, "girdle_pro": 0},
            pelvis_pos_r=(0.0, 0.88, -0.02),
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
            bar_pos_r=(0.0, 0.70, 0.04),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=90.0, grip_offset=0.22, plate_count=2),
                motion=MotionPlan(mode="deadlift_floor", duration_s=1.85, com_w=64.0, pelvis_rot_w=14.0, bar_pos_w=(14.0, 26.0, 14.0), stiff_joints=("elbow", "lumbar", "hip_add"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 10. Romanian Deadlift: BB + DB (top-down hip hinge with soft knees!)
    MovementTemplate(
        ez_id="romanianDeadlift",
        name="Romanian Deadlift",
        stance="standing_bilateral",
        muscles=("Hamstrings", "Gluteus Maximus", "Erector Spinae"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **STRAIGHT_ARMS, "lumbar": (-2, 10), "knee": (5, 25)},
        reach={"start": HIPS_LOCKED, "end": {"hip": (70, 100)}},
        camera=(58.0, 14.0),
        # Standing tall: the pelvis level over the soft knees, hips through
        start_pose=PoseIntent(
            joints={"hip": 4, "knee": 10, "ankle": 2, "neck": NEUTRAL_NECK_DEG, "elv": 45, "shoulder": 8, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.93, -0.02),
            pelvis_deg=(3.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.999, 0.04),
            bar_pos_r=(0.0, 0.74, 0.11),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 90, "knee": 16, "ankle": 4, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 52, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.83, -0.23),
            pelvis_deg=(74.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.28, 0.96),
            bar_pos_r=(0.0, 0.43, 0.02),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=60.0, grip_offset=0.28, plate_count=2),
                motion=MotionPlan(mode="joint_drive", com_w=58.0, pelvis_rot_w=18.0, bar_pos_w=(12.0, 16.0, 12.0), stiff_joints=("knee", "elbow", "lumbar"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=20.0, sides="both", grip="pronated"),
                motion=MotionPlan(mode="joint_drive", com_w=58.0, pelvis_rot_w=18.0, stiff_joints=("knee", "elbow", "lumbar", "hip"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 11. Single Leg Deadlift: DB unilateral (stand left leg, contralateral right-hand DB!)
    MovementTemplate(
        ez_id="deadlift",
        name="Deadlift",
        modifiers=("unilateral",),
        stance="standing_unilateral_l",
        muscles=("Hamstrings", "Gluteus Maximus"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, **STRAIGHT_ARMS, "knee_l": (5, 25)},
        # Stands tall at the top, hinges the standing hip well forward at the bottom
        reach={"start": {"hip_l": (-5, 20)}, "end": {"hip_l": (45, 110)}},
        camera=(60.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 6, "knee_l": 10, "ankle_l": 2, "hip_r": -4, "knee_r": 14, "shoulder": 8, "elbow": 5, "pro_sup": 0},
            pelvis_pos_r=(0.06, 0.92, -0.02),
            pelvis_deg=(4.0, 0.0, 0.0),
        ),
        # The free leg reaches back in line with the trunk, not kicked up past it
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 58, "knee_l": 16, "ankle_l": 6, "hip_r": -8, "knee_r": 10, "lumbar": 0, "elv_r": 78, "shoulder_r": 54, "shoulder_l": 20, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.06, 0.88, -0.05),
            pelvis_deg=(48.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.66, 0.75),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=10.0, sides="right", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", duration_s=1.95, symmetric=False, com_w=68.0, pelvis_rot_w=24.0, stiff_joints=("knee_l", "hip_l", "hip_r", "knee_r", "lumbar"), soft_joints=("ankle_l",)),
            ),
        ),
    ),
    # 12. Good Morning: BB-only hip hinge with bar on upper traps!
    MovementTemplate(
        ez_id="goodMorning",
        name="Good Morning",
        stance="standing_bilateral",
        muscles=("Hamstrings", "Gluteus Maximus", "Erector Spinae"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, "knee": (0, 25)},
        reach={"start": HIPS_LOCKED, "end": {"hip": (80, 108)}},
        camera=(58.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 10, "hip_add": -8, "knee": 6, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, **BACK_RACK_ARMS},
            pelvis_deg=(6.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.99, 0.14),
            bar_pos_r=(0.0, 1.40, -0.06),
            palm_dir_r=BACK_RACK_PALM,
        ),
        end_pose=PoseIntent(
            joints={"hip": 94, "hip_add": -8, "knee": 20, "ankle": 6, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, **BACK_RACK_ARMS},
            pelvis_pos_r=(0.0, 0.84, -0.34),
            pelvis_deg=(74.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.27, 0.96),
            bar_pos_r=(0.0, 1.00, 0.08),
            palm_dir_r=BACK_RACK_PALM,
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=40.0, grip_offset=BACK_RACK_GRIP_M, bar_mount="back_shelf", plate_count=1),
                motion=MotionPlan(mode="joint_drive", com_w=62.0, pelvis_rot_w=20.0, stiff_joints=("knee", "hip", "lumbar"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 13. Hip Thrust: BB (hip_crease bar!) + BW, exaggerated glute thrust rising past the shoulder-knee line
    MovementTemplate(
        ez_id="hipThrust",
        name="Hip Thrust",
        stance="hip_thrust_bench",
        muscles=("Gluteus Maximus", "Hamstrings"),
        form={"lumbar": (-2, 18), **SQUARE, "neck": (-20, 42), "hip": (-30, 80)},
        reach={"end": {"hip": (-30, -4), "knee": (66, 108)}},
        camera=(58.0, 16.0),
        start_pose=PoseIntent(
            joints={"hip": 66, "knee": 94, "ankle": 4, "neck": NEUTRAL_NECK_DEG, "elv": 45, "shoulder": 24, "elbow": 56, "pro_sup": 65},
            pelvis_pos_r=(0.0, 0.30, 0.26),
            pelvis_deg=(-50.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.40, 0.26),
            palm_dir_r=(0.0, -0.8, 0.6),
        ),
        end_pose=PoseIntent(
            joints={"hip": -24, "knee": 82, "ankle": 2, "lumbar": 4, "neck": 28, "elv": 30, "shoulder": 22, "elbow": 32, "pro_sup": 65},
            pelvis_pos_r=(0.0, 0.68, 0.28),
            pelvis_deg=(-112.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.77, 0.28),
            palm_dir_r=(0.0, -0.8, 0.6),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=45.0, grip_offset=0.30, bar_mount="hip_crease", plate_count=1),
                camera=(44.0, 16.0),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, pelvis_rot_w=54.0, stiff_joints=("hip", "lumbar")),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                start_override=PoseIntent(joints={"elv": 78, "shoulder": 18, "shoulder_rot": 58, "elbow": 112, "pro_sup": 45}, palm_dir_r=(0.0, -1.0, 0.0)),
                end_override=PoseIntent(joints={"elv": 78, "shoulder": 18, "shoulder_rot": 58, "elbow": 112, "pro_sup": 45}, palm_dir_r=(0.0, -1.0, 0.0)),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, pelvis_rot_w=68.0, stiff_joints=("hip", "lumbar", "shoulder", "shoulder_rot", "elv", "elbow")),
            ),
        ),
    ),
    # 14. Glute Bridge: BB + DB on floor supine, exaggerated top thrust rising past the shoulder-knee line
    MovementTemplate(
        ez_id="gluteBridge",
        name="Glute Bridge",
        stance="floor_bridge_thrust",
        muscles=("Gluteus Maximus", "Hamstrings"),
        form={"lumbar": (-16, 12), **SQUARE, "neck": (-20, 42), "hip": (-30, 80)},
        # Hip extension runs a little short on the heavier preset bodies
        reach={"end": {"hip": (-30, 12), "knee": (66, 114)}},
        camera=(58.0, 18.0),
        start_pose=PoseIntent(
            joints={"hip": 52, "knee": 98, "ankle": 6, "neck": 10, "elv": 40, "shoulder": 22, "elbow": 46, "pro_sup": 65},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.23, 0.02),
            palm_dir_r=(0.0, -0.8, 0.6),
        ),
        end_pose=PoseIntent(
            joints={"hip": -24, "knee": 88, "ankle": 2, "lumbar": -4, "neck": 32, "elv": 35, "shoulder": 22, "elbow": 30, "pro_sup": 65},
            pelvis_pos_r=(0.0, 0.52, -0.02),
            pelvis_deg=(-132.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.61, -0.02),
            palm_dir_r=(0.0, -0.8, 0.6),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=35.0, grip_offset=0.30, bar_mount="hip_crease", plate_count=1),
                camera=(44.0, 16.0),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, pelvis_rot_w=72.0, stiff_joints=("hip", "lumbar", "neck")),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=20.0, sides="goblet", grip="neutral"),
                stance="floor_bridge_thrust",
                start_override=PoseIntent(joints={"elv": 55, "shoulder": 26, "elbow": 56, "pro_sup": 40}, hand_pos_l_r=(0.14, 0.29, 0.02), hand_pos_r_r=(-0.14, 0.29, 0.02), palm_dir_r=(0.0, -0.9, 0.4)),
                end_override=PoseIntent(joints={"hip": -24, "knee": 88, "lumbar": -4, "neck": 32, "elv": 55, "shoulder": 26, "elbow": 40, "pro_sup": 40}, hand_pos_l_r=(0.14, 0.56, -0.02), hand_pos_r_r=(-0.14, 0.56, -0.02), palm_dir_r=(0.0, -0.9, 0.4)),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, hand_track_w=16.0, pelvis_rot_w=72.0, stiff_joints=("hip", "lumbar", "neck")),
            ),
        ),
    ),
    # 15. Standing Calf Raise: BB + DB + BW + Leverage Machine
    MovementTemplate(
        ez_id="standingCalfRaise",
        name="Standing Calf Raise",
        stance="standing_calf_block",
        muscles=("Gastrocnemius", "Soleus"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **NO_BODY_ENGLISH, "knee": (0, 12), "hip_rot": (-10, 10)},
        # Full stretch at the bottom, plantarflexed up on the toes at the top
        reach={"start": {"ankle": (5, 30)}, "end": {"ankle": (-45, -10)}},
        camera=(54.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 2, "knee": 4, "ankle": 12, "neck": NEUTRAL_NECK_DEG, "shoulder": 10, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.99, 0.03),
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 1.46, -0.02),
        ),
        end_pose=PoseIntent(
            joints={"hip": 0, "knee": 3, "ankle": -26, "neck": NEUTRAL_NECK_DEG, "shoulder": 10, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.0, 1.07, 0.04),
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 1.54, -0.01),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=30.0, grip_offset=BACK_RACK_GRIP_M, bar_mount="back_shelf", plate_count=1),
                start_override=PoseIntent(joints={"ankle": 22, **BACK_RACK_ARMS}, pelvis_pos_r=(0.0, 0.96, 0.02), pelvis_deg=(5.0, 0.0, 0.0), bar_pos_r=(0.0, 1.43, 0.0), palm_dir_r=BACK_RACK_PALM),
                end_override=PoseIntent(joints={"ankle": -30, **BACK_RACK_ARMS}, pelvis_pos_r=(0.0, 1.07, 0.04), pelvis_deg=(4.0, 0.0, 0.0), bar_pos_r=(0.0, 1.54, 0.01), palm_dir_r=BACK_RACK_PALM),
                motion=MotionPlan(mode="calf_raise", track_pelvis_z=True, com_w=72.0, pelvis_rot_w=28.0, stiff_joints=("hip", "knee", "ankle", "lumbar"), soft_joints=("mtp_angle_l", "mtp_angle_r")),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=20.0, sides="both", grip="neutral"),
                start_override=PoseIntent(joints={"elv": 26, "shoulder": 15, "shoulder_rot": 0}),
                end_override=PoseIntent(joints={"elv": 26, "shoulder": 15, "shoulder_rot": 0}),
                motion=MotionPlan(mode="calf_raise", track_pelvis_z=True, com_w=64.0, pelvis_rot_w=26.0, stiff_joints=("hip", "knee", "ankle", "lumbar", "shoulder", "shoulder_rot"), soft_joints=("mtp_angle_l", "mtp_angle_r")),
                form=NEUTRAL_WRIST,
            ),
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="calf_raise", track_pelvis_z=True, com_w=64.0, pelvis_rot_w=26.0, stiff_joints=("hip", "knee", "ankle", "lumbar"), soft_joints=("mtp_angle_l", "mtp_angle_r")),
            ),
            VariantSpec(
                # The pads rest on the shoulders; the fists hold the yoke's handles just ahead of them at shoulder height, elbows down
                implement=ImplementSpec(kind="machine", machine_kind="standing_calf", mass_kg=55.0, grip="neutral", load_target="shoulders"),
                start_override=PoseIntent(joints=CALF_YOKE_ARMS),
                end_override=PoseIntent(joints=CALF_YOKE_ARMS),
                motion=MotionPlan(mode="calf_raise", track_pelvis_z=True, com_w=64.0, pelvis_rot_w=26.0, stiff_joints=("hip", "knee", "ankle", "lumbar"), soft_joints=("mtp_angle_l", "mtp_angle_r")),
            ),
            VariantSpec(
                # One low-pulley handle held in both hands at the hips, the stack ahead
                implement=ImplementSpec(kind="cable", mass_kg=10.0, grip="neutral", cable_anchor_r=(0.0, 0.10, 0.28), attachment="handle"),
                start_override=PoseIntent(joints=CABLE_HIP_ARMS),
                end_override=PoseIntent(joints=CABLE_HIP_ARMS),
                motion=MotionPlan(mode="calf_raise", track_pelvis_z=True, com_w=64.0, pelvis_rot_w=26.0, stiff_joints=("hip", "knee", "ankle", "lumbar", "shoulder", "elbow"), soft_joints=("mtp_angle_l", "mtp_angle_r")),
                form=NEUTRAL_WRIST,
            ),
        ),
    ),
    # 16. Single Leg Calf Raise: single-sided left DB + BW + BB
    MovementTemplate(
        ez_id="standingCalfRaise",
        name="Standing Calf Raise",
        modifiers=("unilateral",),
        stance="standing_unilateral_calf_l",
        muscles=("Gastrocnemius", "Soleus"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, "hip_l": (-5, 10), "knee_l": (0, 12)},
        # Full stretch at the bottom, plantarflexed up on the toes at the top, working leg only
        reach={"start": {"ankle_l": (10, 45)}, "end": {"ankle_l": (-50, -15)}},
        camera=(54.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip_l": 2, "knee_l": 4, "ankle_l": 20, "neck": NEUTRAL_NECK_DEG, "hip_r": 12, "hip_add_r": 0, "hip_rot_r": 0, "knee_r": 78, "ankle_r": -20, "shoulder_l": 8, "shoulder_r": 16, "elbow": 5, "pro_sup": 0},
            pelvis_pos_r=(0.05, 0.97, 0.03),
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.05, 1.45, -0.01),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 0, "knee_l": 3, "ankle_l": -30, "neck": NEUTRAL_NECK_DEG, "hip_r": 12, "hip_add_r": 0, "hip_rot_r": 0, "knee_r": 78, "ankle_r": -20, "shoulder_l": 8, "shoulder_r": 16, "elbow": 5, "pro_sup": 0},
            pelvis_pos_r=(0.05, 1.07, 0.05),
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.05, 1.55, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=20.0, sides="left", grip="neutral"),
                # The heel sinks below the step's edge, then rises to full plantarflexion; the free palm rests on the box, its elbow opening as the body rises
                stance="step_edge_calf_l",
                start_override=PoseIntent(
                    joints={"ankle_l": 29, "elv_l": 26, "shoulder_l": 15, "shoulder_rot": 0, "elv_r": 30, "shoulder_r": 15, "elbow_r": 70},
                    # Set 5 mm into the box top: the pad guard rests the palm's skin on it
                    hand_pos_r_r=(-0.38, 0.975, 0.10),
                    palm_dir_r=(0.0, -1.0, 0.0),
                ),
                end_override=PoseIntent(
                    joints={"ankle_l": -36, "elv_l": 26, "shoulder_l": 15, "shoulder_rot": 0, "elv_r": 30, "shoulder_r": 20, "elbow_r": 35},
                    hand_pos_r_r=(-0.38, 0.975, 0.10),
                    palm_dir_r=(0.0, -1.0, 0.0),
                ),
                motion=MotionPlan(mode="calf_raise", symmetric=False, track_pelvis_z=True, com_w=64.0, pelvis_rot_w=28.0, stiff_joints=("hip_l", "knee_l", "knee_r", "elbow", "ankle_l", "lumbar", "shoulder_l", "shoulder_rot"), soft_joints=("mtp_angle_l",)),
                form=NEUTRAL_WRIST,
            ),
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="calf_raise", symmetric=False, track_pelvis_z=True, com_w=72.0, pelvis_rot_w=28.0, stiff_joints=("hip_l", "knee_l", "knee_r", "elbow", "ankle_l", "lumbar"), soft_joints=("mtp_angle_l",)),
            ),
            VariantSpec(
                # The handle hangs vertically from a low pulley right beside the working foot
                implement=ImplementSpec(kind="cable", mass_kg=10.0, sides="left", grip="neutral", cable_anchor_r=(0.30, 0.06, 0.04), attachment="handle"),
                camera=(-54.0, 14.0),
                start_override=PoseIntent(joints={"ankle_l": 24, "elv_l": 0, "shoulder_l": 14, "shoulder_rot": 0, "shoulder_r": 22, "elbow_r": 12}, pelvis_pos_r=(0.05, 0.96, 0.02), pelvis_deg=(2.0, 0.0, 0.0)),
                end_override=PoseIntent(joints={"ankle_l": -32, "elv_l": 0, "shoulder_l": 14, "shoulder_rot": 0, "shoulder_r": 22, "elbow_r": 12}, pelvis_pos_r=(0.05, 1.05, 0.03), pelvis_deg=(2.0, 0.0, 0.0)),
                motion=MotionPlan(mode="calf_raise", symmetric=False, track_pelvis_z=True, com_w=80.0, pelvis_rot_w=54.0, stiff_joints=("hip_l", "knee_l", "knee_r", "elbow", "ankle_l", "lumbar", "lumbar_lat", "lumbar_rot", "shoulder_l", "elv_l", "shoulder_rot", "shoulder_r"), soft_joints=("mtp_angle_l",)),
                form=NEUTRAL_WRIST,
            ),
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=20.0, grip_offset=0.28, bar_mount="hands", plate_count=1),
                start_override=PoseIntent(joints={"ankle_l": 24, "elv": 45, "shoulder": 8, "elbow": 5, "pro_sup": 72}, bar_pos_r=(0.05, 0.74, 0.06), palm_dir_r=(0.0, 0.0, -1.0)),
                end_override=PoseIntent(joints={"ankle_l": -30, "elv": 45, "shoulder": 8, "elbow": 5, "pro_sup": 72}, bar_pos_r=(0.05, 0.86, 0.06), palm_dir_r=(0.0, 0.0, -1.0)),
                motion=MotionPlan(mode="calf_raise", duration_s=2.10, symmetric=False, track_pelvis_z=True, com_w=96.0, pelvis_rot_w=48.0, bar_pos_w=(0.0, 0.0, 0.0), stiff_joints=("hip_l", "hip_r", "hip_add", "hip_rot", "knee_l", "knee_r", "elbow", "ankle_l", "lumbar", "lumbar_lat", "lumbar_rot"), soft_joints=("mtp_angle_l",)),
                form=NEUTRAL_WRIST,
            ),
        ),
    ),
    # --- squat_extra ---
    # 1. Front Squat (Cable): dual low-pulley D-handles held at front-shoulder height
    MovementTemplate(
        ez_id="frontSquat",
        name="Front Squat",
        stance="standing_squat",
        muscles=("Quadriceps", "Gluteus Maximus", "Abs"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES},
        reach={"start": STANDING_LOCKOUT, "end": PARALLEL_DEPTH},
        camera=(44.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip": 6, "hip_add": -10, "hip_rot": -10, "knee": 6, "neck": NEUTRAL_NECK_DEG, "elv": 74, "shoulder": 52, "shoulder_rot": 10, "elbow": 116, "pro_sup": 0},
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, 0.08),
        ),
        end_pose=PoseIntent(
            joints={"hip": 104, "hip_add": -18, "hip_rot": -15, "knee": 112, "ankle": 26, "neck": NEUTRAL_NECK_DEG, "elv": 74, "shoulder": 58, "shoulder_rot": 10, "elbow": 116, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.54, -0.18),
            pelvis_deg=(16.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.93, 0.36),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=16.0, grip="neutral", cable_anchor_r=(0.82, 0.16, 0.02), dual_pulley=True, attachment="handle"),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, com_w=58.0, pelvis_rot_w=12.0, stiff_joints=("knee", "hip", "shoulder", "elv", "elbow", "lumbar"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 2. Front Squat (Smith): anterior deltoid shelf along vertical Smith guide rails
    MovementTemplate(
        ez_id="frontSquat",
        name="Front Squat",
        stance="standing_bilateral",
        muscles=("Quadriceps", "Gluteus Maximus", "Abs"),
        form={**NEUTRAL_SPINE, **KNEES_OVER_TOES, **FRONT_RACK},
        reach={"start": STANDING_LOCKOUT, "end": PARALLEL_DEPTH},
        camera=(48.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip": 6, "hip_add": -10, "hip_rot": -10, "knee": 6, **FRONT_RACK_ARMS, "neck": NEUTRAL_NECK_DEG},
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, 0.08),
            bar_pos_r=(0.0, 1.37, 0.07),
            palm_dir_r=FRONT_RACK_PALM,
        ),
        end_pose=PoseIntent(
            joints={"hip": 104, "hip_add": -18, "hip_rot": -15, "knee": 112, "ankle": 26, **FRONT_RACK_ARMS, "neck": NEUTRAL_NECK_DEG},
            pelvis_pos_r=(0.0, 0.54, -0.18),
            pelvis_deg=(16.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.93, 0.36),
            bar_pos_r=(0.0, 0.96, 0.07),
            palm_dir_r=FRONT_RACK_PALM,
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="smith", mass_kg=60.0, grip_offset=0.28, bar_mount="front_shelf"),
                motion=MotionPlan(mode="joint_drive", com_w=58.0, pelvis_rot_w=10.0, stiff_joints=("knee", "hip", "shoulder", "girdle_pro", "neck"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 3. Overhead Squat (Barbell & Dumbbell): locked arms overhead, deep upright squat
    MovementTemplate(
        ez_id="overheadSquat",
        name="Overhead Squat",
        stance="standing_squat",
        muscles=("Quadriceps", "Gluteus Maximus", "Deltoids"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES, **LOCKED_ELBOWS, "shoulder": (135, 180)},
        reach={"start": {**STANDING_LOCKOUT, **LOCKED_ELBOWS}, "end": {**PARALLEL_DEPTH, **LOCKED_ELBOWS}},
        camera=(44.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 4, "hip_add": -10, "hip_rot": -12, "knee": 6, "neck": NEUTRAL_NECK_DEG, "elv": 66, "shoulder": 166, "shoulder_rot": -18, "elbow": 6, "pro_sup": 70, "wrist_flex": -32},
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
            bar_pos_r=(0.0, 1.98, -0.02),
            palm_dir_r=(0.0, 0.78, 0.62),
        ),
        end_pose=PoseIntent(
            joints={"hip": 102, "hip_add": -22, "hip_rot": -15, "knee": 112, "ankle": 28, "neck": NEUTRAL_NECK_DEG, "elv": 68, "shoulder": 172, "shoulder_rot": -16, "elbow": 6, "pro_sup": 70, "wrist_flex": -35},
            pelvis_pos_r=(0.0, 0.54, -0.18),
            pelvis_deg=(16.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.93, 0.36),
            bar_pos_r=(0.0, 1.62, -0.03),
            palm_dir_r=(0.0, 0.78, 0.62),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=40.0, grip_offset=0.45, plate_count=1),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, com_w=64.0, pelvis_rot_w=14.0, bar_pos_w=(14.0, 18.0, 18.0), stiff_joints=("knee", "hip", "lumbar", "elbow"), soft_joints=("ankle",)),
                form=OVERHEAD_BAR_PALM,
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=12.0, sides="both", grip="pronated", handle_line="across"),
                start_override=PoseIntent(
                    joints={"elv": 28, "shoulder": 166, "shoulder_rot": -24, "elbow": 6, "pro_sup": 64, "wrist_flex": 0},
                    palm_dir_r=(0.0, 0.15, 0.98),
                ),
                end_override=PoseIntent(
                    joints={"elv": 32, "shoulder": 172, "shoulder_rot": -20, "elbow": 6, "pro_sup": 64, "wrist_flex": 0},
                    torso_dir_r=(0.0, 0.95, 0.31),
                    palm_dir_r=(0.0, 0.15, 0.98),
                ),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, com_w=64.0, pelvis_rot_w=14.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "elv"), soft_joints=("ankle",)),
                form=NEUTRAL_WRIST,
            ),
        ),
    ),
    # 4. Zercher Squat (Barbell): bar cradled in the elbow crooks, upright torso
    MovementTemplate(
        ez_id="zercherSquat",
        name="Zercher Squat",
        stance="standing_squat",
        muscles=("Quadriceps", "Gluteus Maximus", "Abs"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES, "elbow": (108, 138)},
        reach={"start": STANDING_LOCKOUT, "end": PARALLEL_DEPTH},
        camera=(44.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip": 4, "hip_add": -10, "hip_rot": -10, "knee": 6, "neck": NEUTRAL_NECK_DEG, **ZERCHER_ARMS},
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
            bar_pos_r=(0.0, 1.16, 0.22),
        ),
        end_pose=PoseIntent(
            joints={"hip": 104, "hip_add": -22, "hip_rot": -15, "knee": 112, "ankle": 26, "neck": NEUTRAL_NECK_DEG, **ZERCHER_ARMS, "shoulder": 46},
            pelvis_pos_r=(0.0, 0.54, -0.18),
            pelvis_deg=(14.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.94, 0.34),
            bar_pos_r=(0.0, 0.74, 0.22),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=50.0, grip_offset=0.21, bar_mount="zercher", plate_count=1),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, com_w=64.0, pelvis_rot_w=14.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "shoulder_rot", "elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 5. Sissy Squat (Bodyweight): heels elevated on slant block, knees driven forward, hips extended leaning back
    MovementTemplate(
        ez_id="sissySquat",
        name="Sissy Squat",
        stance="standing_sissy",
        muscles=("Quadriceps",),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES, "hip": (-10, 24)},
        reach={"start": {"knee": (0, 20), "hip": (-10, 20)}, "end": {"knee": (85, 115)}},
        camera=(68.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 2, "hip_add": -8, "knee": 4, "ankle": -26, "mtp_angle": 24, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 48, "elbow": 22, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.98, 0.0),
            pelvis_deg=(0.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 12, "hip_add": -8, "knee": 94, "ankle": 18, "mtp_angle": 24, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 72, "elbow": 14, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.72, 0.06),
            pelvis_deg=(-24.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.2, track_pelvis_z=True, com_w=120.0, pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "lumbar", "shoulder", "elv", "elbow")),
            ),
        ),
    ),
    # 6. Assisted Squat (Bodyweight): bilateral squat holding stationary front support rail
    MovementTemplate(
        ez_id="assistedSquat",
        name="Assisted Squat",
        stance="standing_assisted_squat",
        muscles=("Quadriceps", "Gluteus Maximus"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES},
        reach={"start": STANDING_LOCKOUT, "end": {**PARALLEL_DEPTH, "elbow": (0, 45)}},
        camera=(54.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip": 6, "hip_add": -10, "hip_rot": -10, "knee": 6, "neck": NEUTRAL_NECK_DEG, "elv": 76, "shoulder": 44, "shoulder_rot": 0, "elbow": 62, "pro_sup": 70},
            pelvis_deg=(4.0, 0.0, 0.0),
            hand_pos_l_r=(0.20, 1.00, 0.44),
            hand_pos_r_r=(-0.20, 1.00, 0.44),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 104, "hip_add": -18, "hip_rot": -15, "knee": 112, "ankle": 26, "neck": NEUTRAL_NECK_DEG, "elv": 76, "shoulder": 92, "shoulder_rot": 0, "elbow": 12, "pro_sup": 70},
            pelvis_pos_r=(0.0, 0.54, -0.22),
            pelvis_deg=(16.0, 0.0, 0.0),
            hand_pos_l_r=(0.20, 1.00, 0.44),
            hand_pos_r_r=(-0.20, 1.00, 0.44),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, hand_track_w=18.0, com_w=54.0, pelvis_rot_w=14.0, stiff_joints=("knee", "hip", "lumbar"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 7. Squat (Leverage Machine): standing on raised platform under rear-pivoted shoulder pads + front handles
    MovementTemplate(
        ez_id="squat",
        name="Squat",
        stance="standing_leverage_squat",
        muscles=("Quadriceps", "Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES},
        reach={"start": {"hip": (-5, 15), "knee": (0, 20)}, "end": PARALLEL_DEPTH},
        camera=(52.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip": 4, "hip_add": -10, "hip_rot": -10, "knee": 6, "ankle": 2, "neck": NEUTRAL_NECK_DEG, **CALF_YOKE_ARMS},
            pelvis_pos_r=(0.0, 1.06, -0.02),
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, 0.08),
        ),
        end_pose=PoseIntent(
            joints={"hip": 106, "hip_add": -18, "hip_rot": -15, "knee": 118, "ankle": 28, "neck": NEUTRAL_NECK_DEG, **CALF_YOKE_ARMS},
            pelvis_pos_r=(0.0, 0.65, -0.20),
            pelvis_deg=(18.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.92, 0.39),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="leverage_squat", mass_kg=60.0, grip="neutral", load_target="shoulders"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.0, track_pelvis_z=True, com_w=100.0, pelvis_rot_w=12.0, stiff_joints=("knee", "hip", "lumbar", "elv", "shoulder", "shoulder_rot", "elbow"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # --- split_lunge_extra ---
    # 1. Split Squat: Barbell, Dumbbell, Bodyweight (stationary staggered split stance)
    MovementTemplate(
        ez_id="splitSquat",
        name="Split Squat",
        stance="split_floor_l",
        muscles=("Quadriceps", "Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, **KNEES_OVER_TOES},
        reach={"start": {"knee_l": (0, 28), "knee_r": (0, 32)}, "end": {"hip_l": (70, 110), "knee_l": (70, 110), "knee_r": (65, 110)}},
        camera=(56.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip_l": 26, "knee_l": 24, "hip_r": -16, "knee_r": 26, "ankle_r": 18, "mtp_angle_r": -22, "hip_rot_r": 0, "neck": NEUTRAL_NECK_DEG, "elv": 24, "shoulder": 16, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.02, 0.82, 0.02),
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, 0.09),
            bar_pos_r=(0.0, 1.42, 0.04),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 102, "knee_l": 102, "ankle_l": 18, "hip_r": -6, "knee_r": 102, "ankle_r": 30, "mtp_angle_r": -30, "hip_rot_r": 0, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 24, "shoulder": 16, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.02, 0.47, 0.08),
            pelvis_deg=(8.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.99, 0.14),
            bar_pos_r=(0.0, 0.98, 0.08),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=50.0, grip_offset=BACK_RACK_GRIP_M, bar_mount="back_shelf"),
                start_override=PoseIntent(joints=BACK_RACK_ARMS, bar_pos_r=(0.0, 1.42, 0.04), palm_dir_r=BACK_RACK_PALM),
                end_override=PoseIntent(joints=BACK_RACK_ARMS, bar_pos_r=(0.0, 0.98, 0.08), palm_dir_r=BACK_RACK_PALM),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, com_w=48.0, pelvis_rot_w=20.0, stiff_joints=("knee_l", "hip_l", "knee_r", "hip_r", "lumbar"), soft_joints=("ankle_l", "ankle_r")),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=16.0, sides="both", grip="neutral"),
                start_override=PoseIntent(joints={"wrist_flex": 0, "wrist_dev": 0}),
                end_override=PoseIntent(joints={"wrist_flex": 0, "wrist_dev": 0}),
                motion=MotionPlan(mode="joint_drive", duration_s=1.80, symmetric=False, track_pelvis_z=True, com_w=48.0, pelvis_rot_w=22.0, stiff_joints=("knee_l", "hip_l", "knee_r", "hip_r", "lumbar", "shoulder", "shoulder_rot", "elv", "elbow", "pro_sup", "wrist_flex", "wrist_dev"), soft_joints=("ankle_l", "ankle_r")),
                form=NEUTRAL_WRIST,
            ),
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, com_w=48.0, pelvis_rot_w=22.0, stiff_joints=("knee_l", "hip_l", "knee_r", "hip_r", "lumbar", "shoulder", "shoulder_rot", "elv", "elbow"), soft_joints=("ankle_l", "ankle_r")),
            ),
        ),
    ),
    # 2. Lunge (Cable): facing low pulley, holding handle with both hands in front of hips
    MovementTemplate(
        ez_id="lunge",
        name="Lunge",
        stance="split_floor_l",
        muscles=("Quadriceps", "Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, **NEUTRAL_WRIST, **STRAIGHT_ARMS, **KNEES_OVER_TOES},
        reach={"start": {"knee_l": (0, 35), "knee_r": (0, 35)}, "end": {"hip_l": (75, 118), "knee_l": (72, 118), "knee_r": (80, 118)}},
        camera=(44.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip_l": 28, "knee_l": 26, "hip_r": -18, "knee_r": 28, "ankle_r": 20, "mtp_angle_r": -24, "hip_rot_r": 0, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 36, "shoulder_rot": 6, "elbow": 5, "pro_sup": 70},
            pelvis_pos_r=(0.02, 0.80, 0.0),
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, 0.09),
            hand_pos_l_r=(0.09, 0.84, 0.36),
            hand_pos_r_r=(-0.09, 0.84, 0.36),
            palm_dir_r=(0.0, -0.8, -0.6),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 102, "knee_l": 102, "ankle_l": 18, "hip_r": -6, "knee_r": 102, "ankle_r": 30, "mtp_angle_r": -30, "hip_rot_r": 0, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 48, "shoulder_rot": 6, "elbow": 5, "pro_sup": 70},
            pelvis_pos_r=(0.02, 0.47, 0.08),
            pelvis_deg=(8.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.99, 0.12),
            hand_pos_l_r=(0.09, 0.58, 0.42),
            hand_pos_r_r=(-0.09, 0.58, 0.42),
            palm_dir_r=(0.0, -0.8, -0.6),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=6.0, grip="pronated", cable_anchor_r=(0.0, 0.72, 1.25), attachment="straight_bar"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, hand_track_w=10.0, com_w=48.0, pelvis_rot_w=20.0, stiff_joints=("knee_l", "hip_l", "knee_r", "hip_r", "elbow", "shoulder", "elv", "lumbar"), soft_joints=("ankle_l", "ankle_r")),
            ),
        ),
    ),
    # 3. Reverse Lunge (Bodyweight): stationary split-stance representation matching reverselunge_barbell/dumbbell
    MovementTemplate(
        ez_id="reverseLunge",
        name="Reverse Lunge",
        stance="split_floor_l",
        muscles=("Quadriceps", "Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, **KNEES_OVER_TOES},
        reach={"start": {"knee_l": (0, 35), "knee_r": (0, 35)}, "end": {"hip_l": (75, 118), "knee_l": (80, 118), "knee_r": (80, 118)}},
        camera=(56.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip_l": 28, "knee_l": 26, "hip_r": -18, "knee_r": 28, "ankle_r": 20, "mtp_angle_r": -24, "hip_rot_r": 0, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 24, "shoulder": 16, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.02, 0.80, 0.0),
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.995, 0.09),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 102, "knee_l": 102, "ankle_l": 18, "hip_r": -6, "knee_r": 102, "ankle_r": 30, "mtp_angle_r": -30, "hip_rot_r": 0, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 24, "shoulder": 18, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.02, 0.47, 0.08),
            pelvis_deg=(8.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.99, 0.14),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, track_pelvis_z=True, com_w=48.0, pelvis_rot_w=20.0, stiff_joints=("knee_l", "hip_l", "knee_r", "hip_r", "lumbar", "shoulder", "shoulder_rot", "elv", "elbow"), soft_joints=("ankle_l", "ankle_r")),
            ),
        ),
    ),
    # 4. Step Up (Bodyweight): left foot planted flat on 20 cm plyo box -> full step up onto box
    MovementTemplate(
        ez_id="stepUp",
        name="Step Up",
        stance="step_box_l",
        muscles=("Quadriceps", "Gluteus Maximus"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, **KNEES_OVER_TOES},
        reach={"start": {"hip_l": (45, 100), "knee_l": (55, 110)}, "end": {"hip_l": (-5, 25), "knee_l": (0, 20)}},
        camera=(54.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip_l": 56, "knee_l": 58, "ankle_l": 16, "hip_r": -8, "hip_rot_r": 0, "knee_r": 12, "ankle_r": -12, "neck": NEUTRAL_NECK_DEG, "elv": 28, "shoulder": 18, "shoulder_rot": 0, "elbow": 10, "pro_sup": 0},
            pelvis_pos_r=(0.04, 0.94, 0.14),
            pelvis_deg=(12.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 6, "knee": 10, "ankle": 4, "neck": NEUTRAL_NECK_DEG, "elv": 26, "shoulder": 16, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.0, 1.13, 0.18),
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(duration_s=1.80, symmetric=False, track_pelvis_z=True, com_w=160.0, pelvis_rot_w=32.0, stiff_joints=("lumbar", "lumbar_lat", "lumbar_rot", "hip_l", "knee_l", "ankle_l", "subtalar_angle_l", "shoulder", "elv", "elbow")),
            ),
        ),
    ),
    # 5. Leg Press (Smith): supine on floor under vertical Smith bar, feet pressing straight up
    MovementTemplate(
        ez_id="legPress",
        name="Leg Press",
        stance="floor_supine_legpress",
        muscles=("Quadriceps", "Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_NECK, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "knee": (5, 120)},
        reach={"start": {"knee": (80, 110)}, "end": LEG_PRESS_LOCKOUT},
        lockout_hands_under="free",
        camera=(112.0, 18.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 128, "hip_add": -6, "hip_rot": -6, "knee": 94, "ankle": 26, "lumbar": 0, "elv": 10, "shoulder": 14, "shoulder_rot": 0, "elbow": 8, "pro_sup": 70},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.65, 0.02),
            hand_pos_l_r=(0.26, 0.02, -0.02),
            hand_pos_r_r=(-0.26, 0.02, -0.02),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 90, "hip_add": -6, "hip_rot": -6, "knee": 16, "ankle": 4, "lumbar": 0, "elv": 10, "shoulder": 14, "shoulder_rot": 0, "elbow": 8, "pro_sup": 70},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.96, 0.02),
            hand_pos_l_r=(0.26, 0.02, -0.02),
            hand_pos_r_r=(-0.26, 0.02, -0.02),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="smith", mass_kg=45.0, bar_mount="feet", plate_count=1),
                motion=MotionPlan(mode="joint_drive", duration_s=1.80, pelvis_rot_w=32.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "ankle", "lumbar", "lumbar_lat", "lumbar_rot", "neck", "shoulder", "elv", "elbow")),
            ),
        ),
    ),
    # --- box_squat ---
    MovementTemplate(
        ez_id="boxSquat",
        name="Box Squat",
        stance="box_squat",
        muscles=("Gluteus Maximus", "Hamstrings", "Quadriceps"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES},
        reach={"start": STANDING_LOCKOUT, "end": {"hip": (80, 125), "knee": (75, 120)}},
        camera=(50.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip": 4, "hip_add": -12, "hip_rot": -10, "knee": 6, "neck": NEUTRAL_NECK_DEG, "elv": -15, "shoulder": 72, "shoulder_rot": -65, "elbow": 115, "pro_sup": 60},
            pelvis_deg=(8.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.99, 0.14),
            bar_pos_r=(0.0, 1.40, -0.06),
            palm_dir_r=(0.0, 0.55, 0.83),
        ),
        end_pose=PoseIntent(
            joints={"hip": 100, "hip_add": -20, "hip_rot": -15, "knee": 98, "ankle": 14, "neck": NEUTRAL_NECK_DEG, "elv": -15, "shoulder": 72, "shoulder_rot": -65, "elbow": 110, "pro_sup": 60},
            pelvis_pos_r=(0.0, 0.56, -0.30),
            pelvis_deg=(30.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.82, 0.57),
            bar_pos_r=(0.0, 0.86, -0.10),
            palm_dir_r=(0.0, 0.55, 0.83),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=80.0, grip_offset=BACK_RACK_GRIP_M, bar_mount="back_shelf"),
                start_override=PoseIntent(joints=BACK_RACK_ARMS, palm_dir_r=BACK_RACK_PALM),
                end_override=PoseIntent(joints=BACK_RACK_ARMS, palm_dir_r=BACK_RACK_PALM),
                motion=MotionPlan(mode="joint_drive", com_w=56.0, pelvis_rot_w=8.0, stiff_joints=("knee", "hip", "lumbar"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=20.0, sides="both", grip="neutral"),
                start_override=PoseIntent(joints={"elv": 20, "shoulder": 10, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0}),
                end_override=PoseIntent(joints={"elv": 35, "shoulder": 22, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0}),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, com_w=58.0, pelvis_rot_w=10.0, stiff_joints=("knee", "hip"), soft_joints=("ankle",)),
                form=NEUTRAL_WRIST,
            ),
        ),
    ),
    # --- hack_squat ---
    MovementTemplate(
        ez_id="hackSquat",
        name="Hack Squat",
        stance="standing_bilateral",
        muscles=("Quadriceps", "Gluteus Maximus"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **STRAIGHT_ARMS, **KNEES_OVER_TOES},
        reach={"start": STANDING_LOCKOUT, "end": PARALLEL_DEPTH},
        camera=(62.0, 12.0),
        start_pose=PoseIntent(
            joints={"hip": 4, "knee": 4, "ankle": 2, "neck": NEUTRAL_NECK_DEG, "elv": -60, "shoulder": 10, "shoulder_rot": 0, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.93, -0.02),
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
            bar_pos_r=(0.0, 0.76, -0.30),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 100, "hip_add": -18, "hip_rot": -15, "knee": 112, "ankle": 26, "neck": NEUTRAL_NECK_DEG, "elv": -85, "shoulder": 45, "shoulder_rot": 0, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.55, -0.20),
            pelvis_deg=(22.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.90, 0.44),
            bar_pos_r=(0.0, 0.36, -0.30),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=20.0, grip_offset=0.25, plate_count=2),
                # A free bar hangs close behind the heels and the trunk leans over the feet to balance it
                start_override=PoseIntent(joints={"wrist_dev": 0}, bar_pos_r=(0.0, 0.76, -0.30)),
                end_override=PoseIntent(joints={"hip": 104, "knee": 114, "wrist_dev": 0}, bar_pos_r=(0.0, 0.41, -0.30)),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, com_w=115.0, pelvis_rot_w=10.0, stiff_joints=("knee", "hip"), soft_joints=("ankle",)),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="smith", mass_kg=70.0, grip_offset=0.25),
                motion=MotionPlan(mode="joint_drive", com_w=58.0, pelvis_rot_w=10.0, stiff_joints=("elbow", "lumbar"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # --- pistol_squat ---
    MovementTemplate(
        ez_id="pistolSquat",
        name="Pistol Squat",
        stance="standing_pistol_l",
        muscles=("Gluteus Maximus", "Quadriceps"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES, "knee_r": (0, 12)},
        # Stands tall on one leg, then sits to near thigh-parallel depth (hip and ankle limits stop it ~10 deg short) with the free leg held out in front, level or higher
        reach={"start": {"hip_l": (-5, 20), "knee_l": (0, 20)}, "end": {"hip_l": (110, 135), "knee_l": (98, 125), "hip_r": (95, 130)}},
        camera=(82.0, 12.0),
        start_pose=PoseIntent(
            joints={"hip_l": 6, "knee_l": 8, "ankle_l": 2, "hip_r": 84, "knee_r": 4, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, **_PISTOL_ARMS},
            pelvis_pos_r=(0.06, 0.92, -0.02),
            pelvis_deg=(4.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 128, "knee_l": 122, "ankle_l": 30, "hip_r": 104, "knee_r": 4, "ankle_r": 0, "neck": NEUTRAL_NECK_DEG, **_PISTOL_ARMS, "shoulder": 135},
            pelvis_pos_r=(0.06, 0.30, -0.20),
            pelvis_deg=(50.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.1, symmetric=False, track_pelvis_z=True, com_w=300.0, pelvis_rot_w=24.0, stiff_joints=("hip_r", "knee_r", "lumbar", "lumbar_lat", "lumbar_rot", "shoulder", "elv", "elbow")),
            ),
        ),
    ),
    # --- cardio_quads ---
    # 1. Stationary Bike Cycling: upright saddle posture, soft elbows on handlebars, 180-deg crank stroke
    MovementTemplate(
        ez_id="cycling",
        name="Cycling",
        stance="seated_bike",
        muscles=("Quadriceps", "Hamstrings", "Gluteus Maximus", "Gastrocnemius", "Soleus", "Tibialis Anterior"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **SEATED_SPINE, **KNEES_OVER_TOES, **SOFT_ELBOWS, "knee": (20, 120), "hip": (30, 115)},
        reach={
            "start": {"knee_r": (20, 48), "knee_l": (85, 118)},
            "end": {"knee_l": (20, 48), "knee_r": (85, 118)},
        },
        camera=(84.0, 14.0),
        start_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "lumbar": 2,
                "hip_r": 46, "knee_r": 34, "ankle_r": 2, "hip_add_r": -4, "hip_rot_r": -6,
                "hip_l": 94, "knee_l": 102, "ankle_l": 12, "hip_add_l": -4, "hip_rot_l": -6,
                "elv": 74, "shoulder": 62, "shoulder_rot": 0, "elbow": 18, "pro_sup": 70, "wrist_flex": 0,
            },
            pelvis_pos_r=(0.0, 0.915, -0.15),
            pelvis_deg=(18.0, 0.0, 0.0),
            hand_pos_l_r=(0.20, 0.97, 0.34),
            hand_pos_r_r=(-0.20, 0.97, 0.34),
            palm_dir_r=(0.0, -0.7, 0.7),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "lumbar": 2,
                "hip_l": 46, "knee_l": 34, "ankle_l": 2, "hip_add_l": -4, "hip_rot_l": -6,
                "hip_r": 94, "knee_r": 102, "ankle_r": 12, "hip_add_r": -4, "hip_rot_r": -6,
                "elv": 74, "shoulder": 62, "shoulder_rot": 0, "elbow": 18, "pro_sup": 70, "wrist_flex": 0,
            },
            pelvis_pos_r=(0.0, 0.915, -0.15),
            pelvis_deg=(18.0, 0.0, 0.0),
            hand_pos_l_r=(0.20, 0.97, 0.34),
            hand_pos_r_r=(-0.20, 0.97, 0.34),
            palm_dir_r=(0.0, -0.7, 0.7),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="stationary_bike", mass_kg=0.0, grip="pronated"),
                motion=MotionPlan(
                    mode="joint_drive",
                    duration_s=2.40,
                    symmetric=False,
                    hand_track_w=34.0,
                    pelvis_rot_w=38.0,
                    stiff_joints=("lumbar", "lumbar_lat", "lumbar_rot", "hip_add_l", "hip_add_r", "hip_rot_l", "hip_rot_r", "elbow"),
                ),
            ),
        ),
    ),
    # 2-3. Indoor Rowing (Bodyweight Ergometer & Cable Rower): catch -> leg drive + torso swing + handle pull to lower ribs
    MovementTemplate(
        ez_id="rowing",
        name="Rowing",
        stance="seated_rowing",
        muscles=("Quadriceps", "Latissimus Dorsi", "Erector Spinae"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "knee": (0, 120), "hip": (40, 120)},
        reach={
            "start": {"knee": (85, 118), "hip": (88, 120), **LOCKED_ELBOWS},
            "end": {"knee": (0, 22), "elbow": (75, 125)},
        },
        camera=(82.0, 14.0),
        start_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "lumbar": 0,
                "hip": 108, "hip_add": -2, "hip_rot": -6, "knee": 94, "ankle": 22,
                "elv": 84, "shoulder": 76, "shoulder_rot": 0, "elbow": 10, "pro_sup": 68, "wrist_flex": 0,
            },
            pelvis_pos_r=(0.0, 0.49, 0.24),
            pelvis_deg=(15.0, 0.0, 0.0),
            hand_pos_l_r=(0.14, 0.60, 0.90),
            hand_pos_r_r=(-0.14, 0.60, 0.90),
            palm_dir_r=(0.0, -0.7, 0.7),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "lumbar": 0,
                "hip": 68, "hip_add": -2, "hip_rot": -6, "knee": 16, "ankle": -16,
                "elv": -32, "shoulder": 42, "shoulder_rot": -10, "elbow": 96, "pro_sup": 68, "wrist_flex": 0,
            },
            pelvis_pos_r=(0.0, 0.49, -0.02),
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.16, 0.70, 0.14),
            hand_pos_r_r=(-0.16, 0.70, 0.14),
            palm_dir_r=(0.0, -0.7, 0.7),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="rowing_erg", mass_kg=10.0, grip="pronated", load_target="hands", load_dir_r=(0.0, -0.2, 0.98)),
                motion=MotionPlan(mode="joint_drive", duration_s=2.15, hand_track_w=18.0, pelvis_rot_w=50.0, stiff_joints=ROWING_STIFF),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="rowing_cable", mass_kg=10.0, grip="pronated", load_target="hands", load_dir_r=(0.0, -0.2, 0.98)),
                motion=MotionPlan(mode="joint_drive", duration_s=2.15, hand_track_w=18.0, pelvis_rot_w=50.0, stiff_joints=ROWING_STIFF),
            ),
        ),
    ),
    # --- olympic_calves_extra ---
    # 1. Seated Calf Raise: Barbell across lower thighs, Dumbbell upright on lower thighs
    MovementTemplate(
        ez_id="seatedCalfRaise",
        name="Seated Calf Raise",
        stance="seated_bench_calf",
        muscles=("Soleus",),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES, "hip": (75, 112), "knee": (80, 108)},
        reach={"start": {"ankle": (5, 30)}, "end": {"ankle": (-45, -10)}},
        camera=(54.0, 16.0),
        start_pose=PoseIntent(
            joints={"hip": 96, "hip_add": -10, "hip_rot": -6, "knee": 88, "ankle": 12, "neck": NEUTRAL_NECK_DEG, "elv": 68, "shoulder": 36, "shoulder_rot": 0, "elbow": 22, "pro_sup": 70},
            pelvis_deg=(16.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 0.565, 0.34),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 106, "hip_add": -10, "hip_rot": -6, "knee": 88, "ankle": -28, "neck": NEUTRAL_NECK_DEG, "elv": 68, "shoulder": 42, "shoulder_rot": 0, "elbow": 30, "pro_sup": 70},
            pelvis_deg=(16.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            bar_pos_r=(0.0, 0.625, 0.34),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=30.0, grip_offset=0.28, plate_count=1),
                form=NEUTRAL_WRIST,
                motion=MotionPlan(mode="calf_raise", pelvis_rot_w=26.0, bar_pos_w=(12.0, 22.0, 16.0), stiff_joints=("ankle", "hip", "hip_add", "hip_rot", "knee", "lumbar"), soft_joints=("mtp_angle_l", "mtp_angle_r")),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=16.0, sides="both", grip="neutral"),
                # Upright dumbbells resting squarely over the distal thighs with knees tracking straight over toes
                start_override=PoseIntent(
                    joints={"elv": 72, "shoulder": 36, "shoulder_rot": 6, "elbow": 70, "pro_sup": -25},
                    hand_pos_l_r=(0.17, 0.65, 0.40),
                    hand_pos_r_r=(-0.17, 0.65, 0.40),
                    palm_dir_r=(-1.0, 0.0, 0.0),
                ),
                end_override=PoseIntent(
                    joints={"elv": 72, "shoulder": 44, "shoulder_rot": 6, "elbow": 74, "pro_sup": -25},
                    hand_pos_l_r=(0.17, 0.71, 0.41),
                    hand_pos_r_r=(-0.17, 0.71, 0.41),
                    palm_dir_r=(-1.0, 0.0, 0.0),
                ),
                form=NEUTRAL_WRIST,
                motion=MotionPlan(mode="calf_raise", pelvis_rot_w=26.0, hand_track_w=4.0, stiff_joints=("ankle", "hip", "hip_add", "hip_rot", "knee", "lumbar", "pro_sup"), soft_joints=("mtp_angle_l", "mtp_angle_r")),
            ),
        ),
    ),
    # 2. Power Snatch: snatch-width floor pull to above-parallel overhead catch
    MovementTemplate(
        ez_id="powerSnatch",
        name="Power Snatch",
        stance="standing_wide",
        muscles=("Quadriceps", "Gluteus Maximus", "Anterior Deltoid", "Lateral Deltoid", "Posterior Deltoid"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **KNEES_OVER_TOES, **SHOULDERS_OVER_BAR, "wrist_flex": (-60, 15)},
        reach={"start": {"elbow": (0, 15)}, "end": {"hip": (20, 65), "knee": (30, 75), **LOCKED_ELBOWS}},
        camera=(44.0, 12.0),
        start_pose=PoseIntent(
            joints={"hip": 124, "hip_add": -28, "hip_rot": -18, "knee": 106, "ankle": 30, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 58, "shoulder_rot": 0, "elbow": 4, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.43, -0.25),
            pelvis_deg=(50.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.70, 0.71),
            bar_pos_r=(0.0, 0.225, 0.05),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 40, "hip_add": -20, "hip_rot": -16, "knee": 52, "ankle": 14, "elv": 68, "shoulder": 170, "shoulder_rot": -16, "elbow": 6, "pro_sup": 70, "wrist_flex": -34},
            pelvis_pos_r=(0.0, 0.80, -0.08),
            pelvis_deg=(12.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.96, 0.26),
            bar_pos_r=(0.0, 1.88, -0.02),
            palm_dir_r=(0.0, 0.78, 0.62),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=40.0, grip_offset=0.38, plate_count=2),
                motion=MotionPlan(mode="joint_drive", duration_s=3.0, com_w=64.0, pelvis_rot_w=24.0, bar_pos_w=(14.0, 24.0, 14.0), stiff_joints=("hip", "lumbar", "elbow", "knee"), soft_joints=("ankle",)),
            ),
        ),
    ),
]
