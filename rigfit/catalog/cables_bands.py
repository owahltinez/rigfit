"""Cable stack and resistance-band lower/core MovementTemplates."""

from __future__ import annotations

from rigfit.catalog.form_rules import (
    HIPS_LOCKED,
    KNEES_OVER_TOES,
    LOCKED_ELBOWS,
    NEUTRAL_NECK,
    NEUTRAL_NECK_DEG,
    NEUTRAL_SPINE,
    NEUTRAL_SPINE_UNILATERAL,
    NEUTRAL_WRIST,
    PULLDOWN_SEAT,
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

# Hands resting on the hips, elbows angled out (used in standing kickback & abduction)
HIP_ARMS = {
    "elv_l": -14, "shoulder_l": 28, "shoulder_rot_l": 46, "elbow_l": 88,
    "elv_r": -14, "shoulder_r": 28, "shoulder_rot_r": 46, "elbow_r": 88,
}

CABLE_BAND_TEMPLATES: list[MovementTemplate] = [
    # --- cables ---
    # 1. Lat Pulldown (Cable): wide pronated lat bar on thigh-pad station (no backrest!)
    MovementTemplate(
        ez_id="latPulldown",
        name="Lat Pulldown",
        stance="seated_lat_pulldown",
        muscles=("Latissimus Dorsi", "Biceps & Brachialis", "Rotator Cuff"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **PULLDOWN_SEAT},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (90, 135)}},
        camera=(46.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 84, "knee": 88, "ankle": 0, "lumbar": 0, "elv": 55, "shoulder": 154, "shoulder_rot": -18, "elbow": 14, "pro_sup": 68},
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.36, 1.62, 0.10),
            hand_pos_r_r=(-0.36, 1.62, 0.10),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 84, "knee": 88, "ankle": 0, "lumbar": 0, "elv": -12, "shoulder": 48, "shoulder_rot": -35, "elbow": 114, "pro_sup": 68},
            pelvis_deg=(-12.0, 0.0, 0.0),
            hand_pos_l_r=(0.36, 1.06, 0.10),
            hand_pos_r_r=(-0.36, 1.06, 0.10),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=55.0, grip="pronated", cable_anchor_r=(0.0, 2.18, 0.14), attachment="lat_bar"),
                motion=MotionPlan(mode="joint_drive", hand_track_w=18.0, pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "lumbar")),
            ),
        ),
    ),
    # 2. Reverse Lat Pulldown (Cable): supinated underhand close grip
    MovementTemplate(
        ez_id="reverseLatPulldown",
        name="Reverse Lat Pulldown",
        stance="seated_lat_pulldown",
        muscles=("Latissimus Dorsi", "Biceps & Brachialis"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **PULLDOWN_SEAT},
        # Bar pulled past the chin to the upper chest, elbows driven down by the ribs
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (95, 130)}},
        camera=(46.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 84, "knee": 88, "ankle": 0, "lumbar": 0, "elv": 72, "shoulder": 156, "shoulder_rot": 10, "elbow": 12, "pro_sup": -68},
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.22, 1.56, 0.12),
            hand_pos_r_r=(-0.22, 1.56, 0.12),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 84, "knee": 88, "ankle": 0, "lumbar": 0, "elv": 45, "shoulder": 42, "shoulder_rot": 8, "elbow": 118, "pro_sup": -68},
            pelvis_deg=(-12.0, 0.0, 0.0),
            hand_pos_l_r=(0.22, 1.04, 0.16),
            hand_pos_r_r=(-0.22, 1.04, 0.16),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=50.0, grip="supinated", cable_anchor_r=(0.0, 2.18, 0.14), attachment="straight_bar"),
                motion=MotionPlan(mode="joint_drive", hand_track_w=18.0, pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "lumbar")),
            ),
        ),
    ),
    # 3. Seated Row: low cable bench with footplates + chest-supported leverage row machine!
    MovementTemplate(
        ez_id="seatedRow",
        name="Seated Row",
        stance="seated_cable_row",
        muscles=("Latissimus Dorsi", "Trapezius", "Biceps & Brachialis"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, "hip": (70, 95)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (85, 135)}},
        camera=(54.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 72, "knee": 28, "ankle": -6, "lumbar": -2, "elv": 82, "shoulder": 78, "shoulder_rot": 0, "elbow": 10, "pro_sup": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            hand_pos_l_r=(0.12, 0.76, 0.60),
            hand_pos_r_r=(-0.12, 0.76, 0.60),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 72, "knee": 28, "ankle": -6, "lumbar": 9, "elv": -38, "shoulder": 44, "shoulder_rot": 0, "elbow": 106, "pro_sup": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            hand_pos_l_r=(0.18, 0.78, 0.12),
            hand_pos_r_r=(-0.18, 0.78, 0.12),
            palm_dir_r=(0.0, 0.0, -1.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=50.0, grip="neutral", cable_anchor_r=(0.0, 0.76, 1.05), attachment="v_bar"),
                motion=MotionPlan(mode="joint_drive", hand_track_w=18.0, pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "lumbar")),
                # Hips set where the reach leans the torso slightly forward and the finish sits it up tall: no rocking back on them
                form={"hip": (66, 80)},
            ),
            VariantSpec(
                stance="seated_chest_pad",
                # Neutral handles hang from a lever pivoted overhead in front, so they sweep back level past the chest pad
                implement=ImplementSpec(
                    kind="machine", machine_kind="seated_row", mass_kg=50.0, grip="neutral", load_target="hands", load_dir_r=(0.0, 0.0, 1.0),
                    lever_pivot_r=(0.21, 1.54, 0.346), lever_axis_r=(0.997, -0.015, -0.07),
                ),
                start_override=PoseIntent(
                    joints={"neck": NEUTRAL_NECK_DEG, "hip": 86, "hip_add": -14, "knee": 88, "ankle": 0, "lumbar": 0, "elv": 80, "shoulder": 80, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0},
                    pelvis_pos_r=(0.0, 0.53, 0.0),
                    pelvis_deg=(10.0, 0.0, 0.0),
                    hand_pos_l_r=(0.21, 0.88, 0.69),
                    hand_pos_r_r=(-0.21, 0.88, 0.69),
                ),
                end_override=PoseIntent(
                    joints={"neck": NEUTRAL_NECK_DEG, "hip": 86, "hip_add": -14, "knee": 88, "ankle": 0, "lumbar": 0, "elv": -40, "shoulder": 44, "shoulder_rot": 0, "elbow": 100, "pro_sup": 0},
                    pelvis_pos_r=(0.0, 0.53, 0.0),
                    pelvis_deg=(10.0, 0.0, 0.0),
                    hand_pos_l_r=(0.21, 0.82, 0.33),
                    hand_pos_r_r=(-0.21, 0.82, 0.33),
                ),
                motion=MotionPlan(mode="joint_drive", hand_track_w=40.0, pelvis_rot_w=26.0, stiff_joints=("hip", "hip_add", "knee", "lumbar")),
            ),
        ),
    ),
    # 4. Seated Wide Grip Row (Cable): pronated wide bar on low row bench
    MovementTemplate(
        ez_id="seatedWideGripRow",
        name="Seated Wide Grip Row",
        stance="seated_cable_row",
        muscles=("Trapezius", "Posterior Deltoid", "Latissimus Dorsi"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, "hip": (70, 95)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (85, 135)}},
        camera=(50.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 76, "knee": 28, "ankle": -6, "lumbar": 0, "elv": 74, "shoulder": 84, "shoulder_rot": 0, "elbow": 10, "pro_sup": 70},
            pelvis_deg=(6.0, 0.0, 0.0),
            hand_pos_l_r=(0.34, 0.86, 0.57),
            hand_pos_r_r=(-0.34, 0.86, 0.57),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 84, "knee": 28, "ankle": -6, "lumbar": 0, "elv": -24, "shoulder": 72, "shoulder_rot": -28, "elbow": 104, "pro_sup": 70},
            pelvis_deg=(-4.0, 0.0, 0.0),
            hand_pos_l_r=(0.34, 0.80, 0.17),
            hand_pos_r_r=(-0.34, 0.80, 0.17),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=45.0, grip="pronated", cable_anchor_r=(0.0, 0.88, 1.05), attachment="lat_bar"),
                motion=MotionPlan(mode="joint_drive", hand_track_w=18.0, pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "lumbar")),
            ),
        ),
    ),
    # 5. Standing Rear Delt Rope Row / Face Pull (Cable)
    MovementTemplate(
        ez_id="standingRowRearDeltWithRope",
        name="Standing Row Rear Delt With Rope",
        stance="standing_staggered",
        muscles=("Posterior Deltoid", "Rotator Cuff", "Trapezius"),
        # Elbows ride at shoulder height from reach to finish
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE_UNILATERAL, "shoulder": (66, 100)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (90, 130)}},
        camera=(52.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 18, "knee_l": 14, "hip_r": -14, "knee_r": 14, "lumbar": 0, "elv": 82, "shoulder": 86, "shoulder_rot": 0, "elbow": 14, "pro_sup": 0, "wrist_flex": 0, "wrist_dev": 0},
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.996, 0.06),
            hand_pos_l_r=(0.12, 1.44, 0.56),
            hand_pos_r_r=(-0.12, 1.44, 0.56),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 18, "knee_l": 14, "hip_r": -14, "knee_r": 14, "lumbar": 0, "elv": -12, "shoulder": 80, "shoulder_rot": -54, "elbow": 108, "pro_sup": 0, "wrist_flex": 0, "wrist_dev": 0},
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.02),
            hand_pos_l_r=(0.30, 1.44, 0.24),
            hand_pos_r_r=(-0.30, 1.44, 0.24),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=2.5, grip="neutral", cable_anchor_r=(0.0, 1.56, 0.96), attachment="rope"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, hand_track_w=14.0, com_w=68.0, pelvis_rot_w=54.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "elbow", "shoulder", "elv", "wrist_flex", "wrist_dev"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 5b. Standing Row Rear Delt, Horizontal, With Rope: upper arms parallel to the floor, rope pulled to the upper chest
    MovementTemplate(
        ez_id="standingRowRearHorizontalDeltWithRope",
        name="Standing Row Rear Delt, Horizontal, With Rope",
        stance="standing_staggered",
        muscles=("Posterior Deltoid", "Rhomboids", "Trapezius"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE_UNILATERAL, "shoulder": (75, 100)},
        reach={"start": LOCKED_ELBOWS},
        camera=(52.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 18, "knee_l": 14, "hip_r": -14, "knee_r": 14, "lumbar": 0, "elv": 82, "shoulder": 86, "shoulder_rot": 10, "elbow": 14, "pro_sup": 20},
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.996, 0.06),
            hand_pos_l_r=(0.14, 1.38, 0.54),
            hand_pos_r_r=(-0.14, 1.38, 0.54),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip_l": 18, "knee_l": 14, "hip_r": -14, "knee_r": 14, "lumbar": 0, "elv": -20, "shoulder": 84, "shoulder_rot": -30, "elbow": 110, "pro_sup": 20},
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.02),
            hand_pos_l_r=(0.24, 1.42, 0.16),
            hand_pos_r_r=(-0.24, 1.42, 0.16),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=2.5, grip="neutral", cable_anchor_r=(0.0, 1.46, 0.92), attachment="rope"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, hand_track_w=14.0, com_w=68.0, pelvis_rot_w=54.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "elbow", "shoulder", "elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 6. Triceps Pushdown (Cable): standing high pulley split rope
    MovementTemplate(
        ez_id="tricepsPushdown",
        name="Triceps Pushdown",
        stance="standing_bilateral",
        muscles=("Triceps Brachii",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, "hip": (-5, 15), "knee": (0, 12), "shoulder": (0, 25)},
        reach={"end": LOCKED_ELBOWS},
        camera=(56.0, 15.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 8, "knee": 6, "elv": 78, "shoulder": 14, "shoulder_rot": 8, "elbow": 116, "pro_sup": 15},
            pelvis_deg=(6.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.99, 0.10),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 8, "knee": 6, "elv": 78, "shoulder": 14, "shoulder_rot": -6, "elbow": 8, "pro_sup": 15},
            pelvis_deg=(6.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.99, 0.10),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=18.0, grip="neutral", cable_anchor_r=(0.0, 2.08, 0.42), attachment="rope"),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "elbow", "shoulder"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 7. Cable Crossover: dual high pulley symmetric chest fly!
    MovementTemplate(
        ez_id="cableCrossover",
        name="Cable Crossover",
        stance="standing_bilateral",
        muscles=("Pectoralis Major", "Anterior Deltoid"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **SOFT_ELBOWS, "hip": (0, 25)},
        camera=(34.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 10, "knee": 12, "elv": -10, "shoulder": 84, "shoulder_rot": -30, "elbow": 18, "pro_sup": 20},
            pelvis_deg=(12.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 10, "knee": 12, "elv": 80, "shoulder": 52, "shoulder_rot": 28, "elbow": 18, "pro_sup": 20},
            pelvis_deg=(12.0, 0.0, 0.0),
            hand_pos_l_r=(0.06, 1.0, 0.40),
            hand_pos_r_r=(-0.06, 1.0, 0.40),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=8.0, grip="neutral", cable_anchor_r=(0.95, 1.82, -0.02), dual_pulley=True, attachment="handle"),
                motion=MotionPlan(mode="joint_drive", com_w=68.0, pelvis_rot_w=32.0, stiff_joints=("knee", "hip", "lumbar", "elbow", "shoulder", "elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 8. Cable Pull Through: symmetric bilateral glute hinge facing away from low rear pulley!
    MovementTemplate(
        ez_id="cablePullThrough",
        name="Cable Pull Through",
        stance="standing_squat",
        muscles=("Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **STRAIGHT_ARMS, "knee": (0, 32)},
        # Hips folded deep with hands reaching back between wide thighs, locking out upright
        reach={"start": {"hip": (68, 108)}, "end": {"hip": (-5, 18)}},
        camera=(46.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip": 88, "hip_add": -16, "hip_rot": -10, "neck": NEUTRAL_NECK_DEG, "knee": 24, "ankle": 8, "elv": 78, "shoulder": 36, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.78, -0.18),
            pelvis_deg=(68.0, 0.0, 0.0),
            hand_pos_l_r=(0.06, 0.44, -0.14),
            hand_pos_r_r=(-0.06, 0.44, -0.14),
        ),
        end_pose=PoseIntent(
            joints={"hip": 4, "hip_add": -14, "hip_rot": -10, "knee": 6, "ankle": 2, "neck": NEUTRAL_NECK_DEG, "elv": 70, "shoulder": 14, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.92, 0.02),
            pelvis_deg=(6.0, 0.0, 0.0),
            hand_pos_l_r=(0.07, 0.68, 0.14),
            hand_pos_r_r=(-0.07, 0.68, 0.14),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=5.0, grip="neutral", cable_anchor_r=(0.0, 0.25, -0.82), attachment="rope"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.6, com_w=72.0, pelvis_rot_w=32.0, stiff_joints=("knee", "hip", "elbow", "shoulder", "lumbar"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 9. Glute Kickback (Cable): unilateral standing left leg + ankle cuff right leg hip extension!
    MovementTemplate(
        ez_id="gluteKickback",
        name="Glute Kickback",
        stance="standing_unilateral_l",
        muscles=("Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, "knee_l": (0, 20)},
        reach={"end": {"hip_r": (-45, -15)}},
        camera=(62.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip_l": 10, "knee_l": 10, "ankle_l": 4, "neck": NEUTRAL_NECK_DEG, "hip_r": 20, "hip_add_r": -8, "knee_r": 24, "ankle_r": -10, "elv": 74, "shoulder": 22, "elbow": 14},
            pelvis_pos_r=(0.06, 0.91, -0.02),
            pelvis_deg=(8.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 10, "knee_l": 10, "ankle_l": 4, "neck": NEUTRAL_NECK_DEG, "hip_r": -26, "hip_add_r": -8, "knee_r": 12, "ankle_r": -14, "elv": 74, "shoulder": 22, "elbow": 14},
            pelvis_pos_r=(0.06, 0.91, -0.02),
            pelvis_deg=(12.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=6.0, sides="right", cable_anchor_r=(-0.14, 0.22, 0.72), attachment="ankle_cuff"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, com_w=68.0, pelvis_rot_w=28.0, stiff_joints=("hip_l", "knee_l", "hip_r", "hip_add_r", "knee_r", "lumbar"), soft_joints=("ankle_l",)),
            ),
        ),
    ),
    # --- band_glutes_hinge ---
    # 1. Deadlift (Band): standing underfoot, neutral handle grip outside thighs, hinge to standing lockout
    MovementTemplate(
        ez_id="deadlift",
        name="Deadlift",
        stance="standing_bilateral",
        muscles=("Gluteus Maximus", "Hamstrings", "Erector Spinae"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **STRAIGHT_ARMS, **KNEES_OVER_TOES},
        reach={"start": {"hip": (80, 115), "knee": (45, 75)}, "end": STANDING_LOCKOUT},
        camera=(56.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 98, "knee": 56, "ankle": 14, "elv": 74, "shoulder": 48, "shoulder_rot": 0, "elbow": 4, "pro_sup": 10},
            pelvis_pos_r=(0.0, 0.70, -0.22),
            pelvis_deg=(48.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.64, 0.77),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "ankle": 2, "elv": 48, "shoulder": 10, "shoulder_rot": 0, "elbow": 4, "pro_sup": 10},
            pelvis_pos_r=(0.0, 0.93, -0.02),
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=18.0, sides="both", grip="neutral", band_mode="under_foot", cable_anchor_r=(0.18, 0.008, 0.02)),
                motion=MotionPlan(mode="joint_drive", duration_s=1.85, com_w=64.0, pelvis_rot_w=24.0, stiff_joints=("elbow", "lumbar", "hip", "knee"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 2. Stiff Leg Deadlift (Band): standing underfoot, slight fixed knee bend, hip hinge to lockout
    MovementTemplate(
        ez_id="stiffLegDeadlift",
        name="Stiff Leg Deadlift",
        stance="standing_bilateral",
        muscles=("Hamstrings", "Gluteus Maximus", "Erector Spinae"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **STRAIGHT_ARMS, **KNEES_OVER_TOES, "lumbar": (-2, 10), "knee": (8, 24)},
        reach={"start": {"hip": (78, 108)}, "end": HIPS_LOCKED},
        camera=(58.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 90, "knee": 16, "ankle": 6, "elv": 76, "shoulder": 52, "shoulder_rot": 0, "elbow": 4, "pro_sup": 20},
            pelvis_pos_r=(0.0, 0.84, -0.26),
            pelvis_deg=(70.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.34, 0.94),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 14, "ankle": 4, "elv": 46, "shoulder": 10, "shoulder_rot": 0, "elbow": 4, "pro_sup": 20},
            pelvis_pos_r=(0.0, 0.93, -0.02),
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=16.0, sides="both", grip="neutral", band_mode="under_foot", cable_anchor_r=(0.18, 0.008, 0.02)),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=22.0, stiff_joints=("knee", "elbow", "lumbar", "hip"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 3. Straight Leg Deadlift (Band): standing underfoot, knees near-straight, deep hip hinge to lockout
    MovementTemplate(
        ez_id="straightLegDeadlift",
        name="Straight Leg Deadlift",
        stance="standing_bilateral",
        muscles=("Hamstrings", "Gluteus Maximus", "Erector Spinae"),
        form={**NEUTRAL_WRIST, **NEUTRAL_SPINE, **NEUTRAL_NECK, **STRAIGHT_ARMS, **KNEES_OVER_TOES, "lumbar": (-2, 10), "knee": (0, 8)},
        reach={"start": {"hip": (78, 108)}, "end": HIPS_LOCKED},
        camera=(58.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 90, "knee": 3, "ankle": 1, "elv": 80, "shoulder": 56, "shoulder_rot": 0, "elbow": 4, "pro_sup": 62},
            pelvis_pos_r=(0.0, 0.86, -0.27),
            pelvis_deg=(74.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.28, 0.96),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 3, "ankle": 1, "elv": 46, "shoulder": 10, "shoulder_rot": 0, "elbow": 4, "pro_sup": 62},
            pelvis_pos_r=(0.0, 0.93, -0.02),
            pelvis_deg=(2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, 0.04),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=16.0, sides="both", grip="pronated", band_mode="under_foot", cable_anchor_r=(0.18, 0.008, 0.02)),
                motion=MotionPlan(mode="joint_drive", com_w=64.0, pelvis_rot_w=22.0, stiff_joints=("knee", "elbow", "lumbar", "hip"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 4. Glute Bridge (Band): supine on floor with mini-band looped above knees, exaggerated top thrust
    MovementTemplate(
        ez_id="gluteBridge",
        name="Glute Bridge",
        stance="floor_bridge_thrust",
        muscles=("Gluteus Maximus", "Hamstrings"),
        form={"lumbar": (-16, 12), **SQUARE, "neck": (-20, 42), "hip": (-30, 80), "hip_add": (-24, -4)},
        reach={"start": {"hip": (42, 68)}, "end": {"hip": (-30, -4), "knee": (66, 114)}},
        camera=(56.0, 18.0),
        start_pose=PoseIntent(
            joints={"hip": 52, "hip_add": -14, "knee": 98, "ankle": 6, "neck": 10, "elv": 22, "shoulder": 14, "elbow": 18, "pro_sup": 70},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": -24, "hip_add": -16, "knee": 88, "ankle": 2, "lumbar": -4, "neck": 32, "elv": 22, "shoulder": 14, "elbow": 18, "pro_sup": 70},
            pelvis_pos_r=(0.0, 0.52, -0.02),
            pelvis_deg=(-132.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=10.0, sides="both", band_mode="thigh_loop"),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, pelvis_rot_w=72.0, stiff_joints=("hip", "hip_add", "lumbar", "neck", "shoulder", "elbow")),
            ),
        ),
    ),
    # 5. Glute Kickback (Band): standing unilateral with mini-band around both ankles, extending working leg back
    MovementTemplate(
        ez_id="gluteKickback",
        name="Glute Kickback",
        stance="standing_unilateral_l",
        muscles=("Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, "knee_l": (0, 20), "knee_r": (2, 26), "hip_rot_r": (-12, 12)},
        reach={"start": {"hip_r": (-2, 22)}, "end": {"hip_r": (-42, -16)}},
        camera=(62.0, 14.0),
        start_pose=PoseIntent(
            joints={"hip_l": 8, "knee_l": 10, "ankle_l": 4, "neck": NEUTRAL_NECK_DEG, "hip_r": 8, "hip_add_r": -6, "hip_rot_r": 0, "knee_r": 14, "ankle_r": -6, **HIP_ARMS},
            pelvis_pos_r=(0.06, 0.91, -0.02),
            pelvis_deg=(8.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 20, "knee_l": 10, "ankle_l": 4, "neck": NEUTRAL_NECK_DEG, "hip_r": -30, "hip_add_r": -6, "hip_rot_r": 0, "knee_r": 10, "ankle_r": -14, **HIP_ARMS},
            pelvis_pos_r=(0.06, 0.90, 0.00),
            pelvis_deg=(20.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=6.0, sides="right", band_mode="ankle_loop"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, com_w=68.0, pelvis_rot_w=32.0, stiff_joints=("hip_l", "knee_l", "hip_r", "hip_add_r", "knee_r", "lumbar", "lumbar_lat", "lumbar_rot"), soft_joints=("ankle_l",)),
            ),
        ),
    ),
    # 6. Hip Abductor (Band): standing unilateral with ankle-cuff band running across to low lateral anchor post
    MovementTemplate(
        ez_id="hipAbductor",
        name="Hip Abductor",
        stance="standing_unilateral_l",
        muscles=("Gluteus Maximus", "Gluteus Medius"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, "hip_rot_r": (-10, 10), "knee_r": (0, 12), "hip_add_l": (-8, 8), "hip_add_r": (-50, 0)},
        reach={"start": {"hip_adduction_r": (-14, 2)}, "end": {"hip_adduction_r": (-50, -28)}},
        camera=(-24.0, 12.0),
        start_pose=PoseIntent(
            joints={"hip_l": 2, "knee_l": 6, "ankle_l": 2, "neck": NEUTRAL_NECK_DEG, "hip_r": 2, "hip_add_r": -8, "hip_rot_r": 0, "knee_r": 4, "ankle_r": 0, "elv_l": 12, "shoulder_l": 42, "shoulder_rot_l": 0, "elbow_l": 18, "elv_r": -14, "shoulder_r": 28, "shoulder_rot_r": 46, "elbow_r": 88},
            pelvis_pos_r=(0.05, 0.92, -0.02),
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 2, "knee_l": 6, "ankle_l": 2, "neck": NEUTRAL_NECK_DEG, "hip_r": 2, "hip_add_r": -40, "hip_rot_r": 0, "knee_r": 4, "ankle_r": 0, "elv_l": 12, "shoulder_l": 42, "shoulder_rot_l": 0, "elbow_l": 18, "elv_r": -14, "shoulder_r": 28, "shoulder_rot_r": 46, "elbow_r": 88},
            pelvis_pos_r=(0.05, 0.92, -0.02),
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=5.0, sides="right", band_mode="anchor_post", attachment="ankle_cuff", cable_anchor_r=(0.45, 0.14, 0.16)),
                motion=MotionPlan(mode="joint_drive", symmetric=False, com_w=68.0, pelvis_rot_w=40.0, stiff_joints=("hip_l", "knee_l", "hip_r", "knee_r", "hip_rot_r", "lumbar", "lumbar_lat", "lumbar_rot"), soft_joints=("ankle_l",)),
            ),
        ),
    ),
    # 7. Hip Thrust (Band): shoulders on bench, band looped over hip crease, exaggerated top thrust
    MovementTemplate(
        ez_id="hipThrust",
        name="Hip Thrust",
        stance="hip_thrust_bench",
        muscles=("Gluteus Maximus", "Hamstrings"),
        form={"lumbar": (-2, 18), **SQUARE, "neck": (-20, 42), "hip": (-30, 80)},
        reach={"start": {"hip": (52, 74)}, "end": {"hip": (-30, -4), "knee": (66, 108)}},
        camera=(56.0, 16.0),
        start_pose=PoseIntent(
            joints={"hip": 64, "knee": 94, "ankle": 4, "neck": NEUTRAL_NECK_DEG, "elv": 78, "shoulder": 18, "shoulder_rot": 58, "elbow": 112, "pro_sup": 45},
            pelvis_pos_r=(0.0, 0.30, 0.26),
            pelvis_deg=(-50.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": -24, "knee": 82, "ankle": 2, "lumbar": 4, "neck": 28, "elv": 78, "shoulder": 18, "shoulder_rot": 58, "elbow": 112, "pro_sup": 45},
            pelvis_pos_r=(0.0, 0.68, 0.28),
            pelvis_deg=(-112.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=16.0, sides="both", band_mode="hip_loop", cable_anchor_r=(0.38, 0.03, 0.25)),
                motion=MotionPlan(mode="joint_drive", track_pelvis_z=True, pelvis_rot_w=54.0, stiff_joints=("hip", "lumbar", "shoulder", "shoulder_rot", "elv", "elbow")),
            ),
        ),
    ),
    # 8. Reverse Hyperextension (Band): prone on standard flat bench gripping sides, bent-knee frog reverse hyper with thigh mini-band
    MovementTemplate(
        ez_id="reverseHyperextension",
        name="Reverse Hyperextension",
        stance="reverse_hyper_bench",
        muscles=("Gluteus Maximus",),
        form={"lumbar": (-8, 8), **SQUARE, **NEUTRAL_NECK, "knee": (70, 110), "hip": (-22, 42), "hip_add": (-24, -4)},
        reach={"start": {"hip": (16, 42)}, "end": {"hip": (-22, -4)}},
        camera=(58.0, 18.0),
        start_pose=PoseIntent(
            joints={"hip": 28, "hip_add": -14, "hip_rot": 0, "knee": 92, "ankle": -10, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 68, "shoulder": 102, "shoulder_rot": -58, "elbow": 105, "pro_sup": 0},
            pelvis_deg=(88.0, 0.0, 0.0),
            hand_pos_l_r=(0.18, 0.42, 0.56),
            hand_pos_r_r=(-0.18, 0.42, 0.56),
        ),
        end_pose=PoseIntent(
            joints={"hip": -14, "hip_add": -16, "hip_rot": 0, "knee": 92, "ankle": -10, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 68, "shoulder": 102, "shoulder_rot": -58, "elbow": 105, "pro_sup": 0},
            pelvis_deg=(88.0, 0.0, 0.0),
            hand_pos_l_r=(0.18, 0.42, 0.56),
            hand_pos_r_r=(-0.18, 0.42, 0.56),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=8.0, sides="both", band_mode="thigh_loop"),
                motion=MotionPlan(mode="joint_drive", duration_s=1.95, hand_track_w=20.0, pelvis_rot_w=40.0, stiff_joints=("hip", "hip_add", "knee", "lumbar", "elv", "shoulder", "shoulder_rot", "elbow")),
            ),
        ),
    ),
    # 9. Lying Leg Curl (Band): prone on low hip pad, forearms on floor, curling ankles from low rear anchor
    MovementTemplate(
        ez_id="lyingLegCurl",
        name="Lying Leg Curl",
        stance="floor_prone_curl",
        muscles=("Hamstrings",),
        form={**NEUTRAL_SPINE, "hip": (-5, 16)},
        reach={"start": {"knee": (4, 24)}, "end": {"knee": (92, 125)}},
        camera=(64.0, 16.0),
        start_pose=PoseIntent(
            joints={"hip": 8, "knee": 12, "ankle": -18, "lumbar": 0, "neck": -12, "elv": 46, "shoulder": 72, "shoulder_rot": 18, "elbow": 106, "pro_sup": 60},
            pelvis_pos_r=(0.0, 0.20, 0.0),
            pelvis_deg=(88.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 8, "knee": 106, "ankle": -14, "lumbar": 0, "neck": -12, "elv": 46, "shoulder": 72, "shoulder_rot": 18, "elbow": 106, "pro_sup": 60},
            pelvis_pos_r=(0.0, 0.20, 0.0),
            pelvis_deg=(88.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=6.0, sides="both", band_mode="anchor_post", attachment="ankle_cuff", cable_anchor_r=(0.14, 0.14, -1.35)),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "shoulder", "shoulder_rot", "elv", "elbow")),
            ),
        ),
    ),
    # --- band_quads_core ---
    # 1. Leg Extension (Band): standing unilateral with ankle cuff to low rear anchor, extending knee forward
    MovementTemplate(
        ez_id="legExtension",
        name="Leg Extension",
        stance="standing_unilateral_l",
        muscles=("Quadriceps",),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, "knee_l": (0, 20), "hip_r": (38, 68), "hip_rot_r": (-12, 12)},
        reach={"start": {"knee_r": (75, 115)}, "end": {"knee_r": (0, 20)}},
        camera=(-56.0, 14.0),
        start_pose=PoseIntent(
            joints={
                "hip_l": 4, "knee_l": 6, "ankle_l": 2, "neck": NEUTRAL_NECK_DEG,
                "hip_r": 52, "hip_add_r": -6, "hip_rot_r": 0, "knee_r": 96, "ankle_r": 12,
                "elv_l": 12, "shoulder_l": 32, "shoulder_rot_l": 0, "elbow_l": 24,
                "elv_r": -14, "shoulder_r": 28, "shoulder_rot_r": 46, "elbow_r": 88,
            },
            pelvis_pos_r=(0.05, 0.92, -0.02),
            pelvis_deg=(0.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "hip_l": 4, "knee_l": 6, "ankle_l": 2, "neck": NEUTRAL_NECK_DEG,
                "hip_r": 52, "hip_add_r": -6, "hip_rot_r": 0, "knee_r": 8, "ankle_r": 12,
                "elv_l": 12, "shoulder_l": 32, "shoulder_rot_l": 0, "elbow_l": 24,
                "elv_r": -14, "shoulder_r": 28, "shoulder_rot_r": 46, "elbow_r": 88,
            },
            pelvis_pos_r=(0.05, 0.92, -0.02),
            pelvis_deg=(-2.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=2.5, sides="right", band_mode="anchor_post", attachment="ankle_cuff", cable_anchor_r=(-0.14, 0.14, -0.78)),
                motion=MotionPlan(mode="joint_drive", duration_s=1.8, symmetric=False, com_w=68.0, pelvis_rot_w=32.0, stiff_joints=("hip_l", "knee_l", "hip_r", "hip_add_r", "hip_rot_r", "knee_r", "ankle_r", "lumbar", "lumbar_lat", "lumbar_rot"), soft_joints=("ankle_l",)),
            ),
        ),
    ),
    # 2. Nordic Curl (Band): kneeling with ankles anchored under roller, lowering straight body with rear high band assist
    MovementTemplate(
        ez_id="nordicCurl",
        name="Nordic Curl",
        stance="kneeling_nordic",
        muscles=("Hamstrings",),
        form={**SQUARE, **NEUTRAL_NECK, "lumbar": (-8, 10), "hip": (-8, 28)},
        reach={"start": {"knee": (78, 105)}, "end": {"knee": (15, 42)}},
        camera=(-68.0, 16.0),
        start_pose=PoseIntent(
            joints={"hip": 4, "hip_add": -4, "knee": 90, "ankle": -40, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 16, "shoulder": 108, "shoulder_rot": -55, "elbow": 115, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.60, 0.0),
            pelvis_deg=(0.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 10, "hip_add": -4, "knee": 28, "ankle": -40, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 16, "shoulder": 108, "shoulder_rot": -55, "elbow": 115, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.34, 0.38),
            pelvis_deg=(60.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=6.0, sides="both", grip="neutral", band_mode="anchor_post", cable_anchor_r=(0.16, 1.32, -0.72)),
                motion=MotionPlan(mode="joint_drive", duration_s=2.0, track_pelvis_z=True, pelvis_rot_w=36.0, stiff_joints=("hip", "hip_add", "lumbar", "knee", "ankle", "shoulder", "elbow")),
            ),
        ),
    ),
    # 3. Split Squat (Band): band looped under lead foot, handles held racked at shoulder height
    MovementTemplate(
        ez_id="splitSquat",
        name="Split Squat",
        stance="split_floor_l",
        muscles=("Quadriceps", "Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES},
        reach={"start": {"knee_l": (0, 35), "knee_r": (0, 35)}, "end": {"hip_l": (65, 110), "knee_l": (65, 110), "knee_r": (65, 110)}},
        camera=(56.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip_l": 28, "knee_l": 28, "hip_r": -16, "knee_r": 30, "ankle_r": 20, "mtp_angle_r": -24, "hip_rot_r": 0, "neck": NEUTRAL_NECK_DEG, "elv": 46, "shoulder": 38, "shoulder_rot": -16, "elbow": 116, "pro_sup": 15},
            pelvis_pos_r=(0.02, 0.80, 0.0),
            pelvis_deg=(4.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 102, "knee_l": 102, "ankle_l": 18, "hip_r": -6, "knee_r": 102, "ankle_r": 30, "mtp_angle_r": -30, "hip_rot_r": 0, "neck": NEUTRAL_NECK_DEG, "elv": 46, "shoulder": 38, "shoulder_rot": -16, "elbow": 116, "pro_sup": 15},
            pelvis_pos_r=(0.02, 0.47, 0.08),
            pelvis_deg=(8.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=4.5, sides="both", grip="neutral", band_mode="under_lead_foot", cable_anchor_r=(0.14, 0.008, 0.34)),
                motion=MotionPlan(mode="joint_drive", duration_s=2.0, symmetric=False, track_pelvis_z=True, com_w=62.0, pelvis_rot_w=24.0, stiff_joints=("knee_l", "hip_l", "lumbar", "lumbar_lat", "shoulder", "shoulder_rot", "elv", "elbow"), soft_joints=("ankle_l", "ankle_r")),
            ),
        ),
    ),
    # 4. Step Up (Band): band looped under lead foot on 20 cm box, handles held at shoulder height
    MovementTemplate(
        ez_id="stepUp",
        name="Step Up",
        stance="step_box_l",
        muscles=("Quadriceps", "Gluteus Maximus"),
        form={**NEUTRAL_SPINE_UNILATERAL, **NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES},
        reach={"start": {"hip_l": (45, 100), "knee_l": (55, 110)}, "end": {"hip_l": (-5, 25), "knee_l": (0, 20)}},
        camera=(54.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip_l": 56, "knee_l": 58, "ankle_l": 16, "hip_r": -8, "hip_rot_r": 0, "knee_r": 12, "ankle_r": -12, "neck": NEUTRAL_NECK_DEG, "elv": 32, "shoulder": 54, "shoulder_rot": -40, "elbow": 118, "pro_sup": 15},
            pelvis_pos_r=(0.04, 0.94, 0.14),
            pelvis_deg=(10.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 6, "knee": 10, "ankle": 4, "neck": NEUTRAL_NECK_DEG, "elv": 32, "shoulder": 54, "shoulder_rot": -40, "elbow": 118, "pro_sup": 15},
            pelvis_pos_r=(0.0, 1.13, 0.18),
            pelvis_deg=(4.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=6.0, sides="both", grip="neutral", band_mode="under_lead_foot", cable_anchor_r=(0.12, 0.206, 0.20)),
                motion=MotionPlan(duration_s=1.80, symmetric=False, track_pelvis_z=True, com_w=160.0, pelvis_rot_w=32.0, stiff_joints=("lumbar", "lumbar_lat", "lumbar_rot", "hip_l", "knee_l", "ankle_l", "subtalar_angle_l", "shoulder", "elv", "elbow")),
            ),
        ),
    ),
    # 5. Cable Twist (Band): standing wide stance sideways to chest-height anchor, rotating torso across body
    MovementTemplate(
        ez_id="cableTwist",
        name="Cable Twist",
        stance="standing_squat",
        muscles=("Obliques",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES, "lumbar": (-4, 10), "lumbar_lat": (-6, 6), "lumbar_rot": (-40, 42), "hip": (5, 35), "knee": (5, 35), **SOFT_ELBOWS},
        reach={"start": {"lumbar_rot": (-42, -12)}, "end": {"lumbar_rot": (16, 44)}},
        camera=(-32.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 18, "hip_add": -8, "hip_rot": -8, "knee": 22, "ankle": 8, "lumbar": 0, "lumbar_rot": -34, "elv": 76, "shoulder": 84, "shoulder_rot": 0, "elbow": 16, "pro_sup": 0},
            pelvis_deg=(4.0, -4.0, 0.0),
            hand_pos_l_r=(-0.34, 1.24, 0.48),
            hand_pos_r_r=(-0.40, 1.24, 0.44),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 18, "hip_add": -8, "hip_rot": -8, "knee": 22, "ankle": 8, "lumbar": 0, "lumbar_rot": 34, "elv": 76, "shoulder": 84, "shoulder_rot": 0, "elbow": 16, "pro_sup": 0},
            pelvis_deg=(4.0, 4.0, 0.0),
            hand_pos_l_r=(0.40, 1.24, 0.44),
            hand_pos_r_r=(0.34, 1.24, 0.48),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=3.0, sides="two_hand", grip="neutral", band_mode="anchor_post", cable_anchor_r=(-0.88, 1.24, 0.22)),
                motion=MotionPlan(mode="joint_drive", duration_s=1.90, symmetric=False, com_w=72.0, pelvis_rot_w=34.0, hand_track_w=8.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "lumbar_rot", "elbow", "shoulder"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 6. Pallof Press (Band): standing sideways to chest-height anchor, pressing straight forward resisting rotation
    MovementTemplate(
        ez_id="pallofPress",
        name="Pallof Press",
        stance="standing_squat",
        muscles=("Obliques",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "hip": (2, 26), "knee": (8, 30)},
        reach={"start": {"elbow": (95, 130)}, "end": {**LOCKED_ELBOWS, "shoulder_elv": (75, 102)}},
        camera=(-46.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 12, "hip_add": -8, "hip_rot": -8, "knee": 20, "ankle": 8, "lumbar": 0, "lumbar_rot": 0, "lumbar_lat": 0, "elv": 68, "shoulder": 48, "shoulder_rot": 24, "elbow": 114, "pro_sup": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            hand_pos_l_r=(0.03, 1.24, 0.24),
            hand_pos_r_r=(-0.03, 1.24, 0.24),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 12, "hip_add": -8, "hip_rot": -8, "knee": 20, "ankle": 8, "lumbar": 0, "lumbar_rot": 0, "lumbar_lat": 0, "elv": 105, "shoulder": 88, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=2.5, sides="two_hand", grip="neutral", band_mode="anchor_post", cable_anchor_r=(-0.86, 1.32, 0.24)),
                motion=MotionPlan(mode="joint_drive", duration_s=1.80, symmetric=False, com_w=72.0, pelvis_rot_w=85.0, hand_track_w=12.0, stiff_joints=("knee_l", "knee_r", "hip_l", "hip_r", "lumbar", "lumbar_lat", "lumbar_rot", "elbow", "shoulder", "elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 7. Side Bend (Band): standing upright with low right-side band anchor, bending laterally against tension
    MovementTemplate(
        ez_id="sideBend",
        name="Side Bend",
        stance="standing_bilateral",
        muscles=("Obliques",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES, "lumbar": (-4, 8), "lumbar_lat": (-20, 25), "lumbar_rot": (-6, 6), "hip": (-5, 12), "knee": (0, 14), "elbow_r": (0, 14)},
        reach={"start": {"lumbar_lat": (14, 25)}, "end": {"lumbar_lat": (-18, 2)}},
        camera=(-24.0, 14.0),
        start_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "lumbar": 0, "lumbar_lat": 20, "lumbar_rot": 0,
                "elv_r": 10, "shoulder_r": 18, "shoulder_rot_r": 0, "elbow_r": 6, "pro_sup_r": 0,
                "elv_l": -14, "shoulder_l": 28, "shoulder_rot_l": 46, "elbow_l": 88,
            },
            pelvis_deg=(0.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "lumbar": 0, "lumbar_lat": -10, "lumbar_rot": 0,
                "elv_r": 10, "shoulder_r": 18, "shoulder_rot_r": 0, "elbow_r": 6, "pro_sup_r": 0,
                "elv_l": -14, "shoulder_l": 28, "shoulder_rot_l": 46, "elbow_l": 88,
            },
            pelvis_deg=(0.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=4.5, sides="right", grip="neutral", band_mode="anchor_post", cable_anchor_r=(-0.34, 0.14, 0.02)),
                motion=MotionPlan(mode="joint_drive", symmetric=False, com_w=72.0, pelvis_rot_w=40.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "lumbar_rot", "elbow_r", "shoulder_r"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 8. Side Crunch (Band): standing sideways to high right-side anchor, crunching torso laterally right
    MovementTemplate(
        ez_id="sideCrunch",
        name="Side Crunch",
        stance="standing_bilateral",
        muscles=("Obliques",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES, "lumbar": (-4, 8), "lumbar_lat": (-8, 25), "lumbar_rot": (-6, 6), "hip": (-5, 12), "knee": (0, 14)},
        reach={"start": {"lumbar_lat": (-6, 6)}, "end": {"lumbar_lat": (16, 25)}},
        camera=(-24.0, 14.0),
        start_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "lumbar": 0, "lumbar_lat": -4, "lumbar_rot": 0,
                "elv_r": 58, "shoulder_r": 54, "shoulder_rot_r": -18, "elbow_r": 124, "pro_sup_r": 0, "wrist_dev_r": 0,
                "elv_l": 18, "shoulder_l": 6, "shoulder_rot_l": 0, "elbow_l": 14,
            },
            pelvis_deg=(0.0, 0.0, 0.0),
            hand_pos_r_r=(-0.20, 1.52, 0.14),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "lumbar": 0, "lumbar_lat": 22, "lumbar_rot": 0,
                "elv_r": 58, "shoulder_r": 54, "shoulder_rot_r": -18, "elbow_r": 124, "pro_sup_r": 0,
                "elv_l": 82, "shoulder_l": 22, "shoulder_rot_l": 35, "elbow_l": 62,
            },
            pelvis_deg=(0.0, 0.0, 0.0),
            hand_pos_r_r=(-0.34, 1.24, 0.14),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=4.0, sides="right", grip="neutral", band_mode="anchor_post", cable_anchor_r=(-0.74, 1.88, 0.14)),
                motion=MotionPlan(mode="joint_drive", symmetric=False, com_w=72.0, pelvis_rot_w=40.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "lumbar_rot", "elbow_r", "shoulder_r", "wrist_dev_r", "elbow_l", "shoulder_l", "elv_l"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 9. V Up (Band): supine on floor with ankle cuffs to low anchor beyond feet, raising legs and trunk into a V
    MovementTemplate(
        ez_id="vUp",
        name="V Up",
        stance="floor_vup",
        muscles=("Rectus Abdominis",),
        form={**SQUARE, "lumbar": (-26, 8), "knee": (0, 30), "elbow": (0, 22), "neck": (-20, 32)},
        reach={"start": {"hip": (-5, 20)}, "end": {"hip": (60, 105)}},
        camera=(64.0, 18.0),
        start_pose=PoseIntent(
            joints={"hip": 2, "hip_add": -4, "knee": 2, "ankle": -10, "lumbar": 0, "neck": -10, "elv": 80, "shoulder": 166, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.20, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 78, "hip_add": -4, "knee": 2, "ankle": -10, "lumbar": -22, "neck": -10, "elv": 80, "shoulder": 84, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.20, 0.0),
            pelvis_deg=(-40.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="band", mass_kg=2.5, sides="both", band_mode="anchor_post", attachment="ankle_cuff", cable_anchor_r=(0.12, 0.14, 1.38)),
                motion=MotionPlan(mode="joint_drive", duration_s=2.2, track_pelvis_z=True, pelvis_rot_w=36.0, stiff_joints=("hip", "knee", "lumbar", "neck", "shoulder", "elbow")),
            ),
        ),
    ),
]
