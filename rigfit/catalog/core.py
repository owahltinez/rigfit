"""Ab, oblique, rotational core, plank, bridge, and inverted bodyweight MovementTemplates."""

from __future__ import annotations

import math

from rigfit.catalog.form_rules import (
    DEAD_HANG,
    KNEES_OVER_TOES,
    LOCKED_ELBOWS,
    NEUTRAL_NECK,
    NEUTRAL_NECK_DEG,
    NEUTRAL_SPINE,
    NEUTRAL_WRIST,
    NO_BODY_ENGLISH,
    SOFT_ELBOWS,
    SQUARE,
    SQUARE_UNILATERAL,
    STRAIGHT_ARMS,
)
from rigfit.recipes import (
    BACK_RACK,
    ImplementSpec,
    MotionPlan,
    MovementTemplate,
    PoseIntent,
    VariantSpec,
)


def _rot_y(pt: tuple[float, float, float], pivot: tuple[float, float, float], deg: float) -> tuple[float, float, float]:
    """Rotate renderer point around vertical Y axis through pivot."""
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    dx, dz = pt[0] - pivot[0], pt[2] - pivot[2]
    return (round(pivot[0] + dx * c + dz * s, 4), pt[1], round(pivot[2] - dx * s + dz * c, 4))

_ROT_PIVOT = (0.0, 1.58, -0.02)

_ROT_HAND_L0 = (0.20, 1.15, 0.34)

_ROT_HAND_R0 = (-0.20, 1.15, 0.34)

# Palms on the floor under the shoulders, fingers toward the feet
HANDS = {"hand_pos_l_r": (0.20, 0.0, -0.46), "hand_pos_r_r": (-0.20, 0.0, -0.46), "palm_dir_r": (0.0, -1.0, 0.0)}

SUPERMAN_STIFF = (
    "lumbar", "lumbar_lat", "lumbar_rot", "neck",
    "hip", "hip_add", "hip_rot", "knee",
    "shoulder", "elv", "elbow", "wrist_flex", "wrist_dev",
)

CROW_HANDS = {
    "hand_pos_l_r": (0.19, 0.0, 0.24),
    "hand_pos_r_r": (-0.19, 0.0, 0.24),
    "palm_dir_r": (0.0, -1.0, 0.0),
}

HANDSTAND_HANDS = {
    "hand_pos_l_r": (0.19, 0.0, 0.24),
    "hand_pos_r_r": (-0.19, 0.0, 0.24),
    "palm_dir_r": (0.0, -1.0, 0.0),
}

WALL_HANDSTAND_HANDS = {
    "hand_pos_l_r": (0.19, 0.0, 0.08),
    "hand_pos_r_r": (-0.19, 0.0, 0.08),
    "palm_dir_r": (0.0, -1.0, 0.0),
}

HSPU_HANDS = {
    "hand_pos_l_r": (0.22, 0.0, 0.24),
    "hand_pos_r_r": (-0.22, 0.0, 0.24),
    "palm_dir_r": (0.0, -1.0, 0.0),
}

CORE_TEMPLATES: list[MovementTemplate] = [
    # --- bodyweight ---
    # 1. Pull Up: pronated dead hang -> chin clears 2.28 m bar
    MovementTemplate(
        ez_id="pullUp",
        name="Pull Up",
        stance="hanging_bar",
        muscles=("Latissimus Dorsi", "Biceps & Brachialis", "Forearms"),
        # Strict, no kipping: the back stays neutral and the legs hang near straight under the body; the body rises to clear the bar, the head no more than 1 deg past neutral
        form={**DEAD_HANG, **NEUTRAL_WRIST, "lumbar": (-4, 6), "hip": (-5, 12), "knee": (0, 12), "neck": (-16, -12)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (120, 150)}},
        camera=(40.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 36, "shoulder": 162, "shoulder_rot": -16, "elbow": 10, "pro_sup": 72, "hip": 2, "hip_add": 0, "hip_rot": 0, "knee": 6, "ankle": -18},
            pelvis_pos_r=(0.0, 1.32, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, -0.02),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        end_pose=PoseIntent(
            # Elbows driven down to the sides, the chest up under the bar: the trunk hangs near upright, the chin just over it
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 5, "shoulder": 28, "shoulder_rot": -38, "elbow": 142, "pro_sup": 72, "hip": 8, "hip_add": 0, "hip_rot": 0, "knee": 8, "ankle": -20},
            pelvis_pos_r=(0.0, 1.74, -0.02),
            pelvis_deg=(0.0, 0.0, 0.0),
            torso_dir_r=(0.0, 1.0, 0.0),
            chin_y_r=2.38,
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.33),
                # From a straight-arm dead hang the chin travels further, so the pull takes a little longer; the elbows hang soft, never locked flat
                motion=MotionPlan(mode="pullup_chin", duration_s=2.1, com_w=32.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "elbow")),
            ),
        ),
    ),
    # 2. Chin Up: supinated narrower grip -> biceps + lats
    MovementTemplate(
        ez_id="chinUp",
        name="Chin Up",
        stance="hanging_bar",
        muscles=("Latissimus Dorsi", "Biceps & Brachialis"),
        form={**DEAD_HANG, "neck": (-16, -12)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (90, 150)}},
        camera=(40.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 68, "shoulder": 162, "shoulder_rot": 10, "elbow": 10, "pro_sup": -70, "hip": 4, "hip_add": 0, "hip_rot": 0, "knee": 20, "ankle": -18},
            pelvis_pos_r=(0.0, 1.32, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.10, -0.99),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 45, "shoulder": 44, "shoulder_rot": 10, "elbow": 120, "pro_sup": -70, "hip": 10, "hip_add": 0, "hip_rot": 0, "knee": 32, "ankle": -20},
            pelvis_pos_r=(0.0, 1.74, -0.02),
            pelvis_deg=(-10.0, 0.0, 0.0),
            chin_y_r=2.39,
            palm_dir_r=(0.0, 0.10, -0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="supinated", grip_offset=0.25),
                motion=MotionPlan(mode="pullup_chin", duration_s=1.95, com_w=32.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot")),
            ),
        ),
    ),
    # 3. Wide Pull Up: wide overhand grip
    MovementTemplate(
        ez_id="widePullUp",
        name="Wide Pull Up",
        stance="hanging_bar",
        muscles=("Latissimus Dorsi", "Teres Major", "Trapezius"),
        form={**DEAD_HANG, "neck": (-16, -12)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (90, 150)}},
        camera=(32.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 14, "shoulder": 150, "shoulder_rot": -24, "elbow": 8, "pro_sup": 72, "hip": 4, "hip_add": 0, "hip_rot": 0, "knee": 20, "ankle": -18},
            pelvis_pos_r=(0.0, 1.34, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": -16, "shoulder": 58, "shoulder_rot": -42, "elbow": 112, "pro_sup": 72, "hip": 10, "hip_add": 0, "hip_rot": 0, "knee": 32, "ankle": -20},
            pelvis_pos_r=(0.0, 1.74, -0.02),
            pelvis_deg=(-10.0, 0.0, 0.0),
            chin_y_r=2.38,
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        variants=(
            VariantSpec(
                # Wide, yet narrow enough for a straight-arm hang: wider, the knuckle line stays on the bar only with bent elbows
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.38),
                motion=MotionPlan(mode="pullup_chin", duration_s=1.95, com_w=32.0, pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "elbow")),
            ),
        ),
    ),
    # 4. Chest Dip: forward-lean dip on parallel bars
    MovementTemplate(
        ez_id="chestDip",
        name="Chest Dip",
        stance="dip_bars",
        muscles=("Pectoralis Major", "Triceps Brachii", "Anterior Deltoid"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, "hip": (0, 25), "elbow": (0, 100)},
        reach={"start": LOCKED_ELBOWS},
        camera=(46.0, 14.0),
        start_pose=PoseIntent(
            joints={"elv": 10, "shoulder": 14, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0, "hip": 8, "hip_add": -4, "hip_rot": 0, "knee": 42, "ankle": -20},
            pelvis_pos_r=(0.0, 1.24, -0.02),
            pelvis_deg=(18.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.94, 0.34),
        ),
        end_pose=PoseIntent(
            joints={"elv": -42, "shoulder": 48, "shoulder_rot": -10, "elbow": 78, "pro_sup": 0, "hip": 16, "hip_add": -4, "hip_rot": 0, "knee": 52, "ankle": -20},
            pelvis_pos_r=(0.0, 1.06, -0.04),
            pelvis_deg=(26.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.88, 0.48),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="neutral"),
                motion=MotionPlan(duration_s=2.15, com_w=64.0, pelvis_rot_w=32.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar")),
            ),
        ),
    ),
    # 5. Triceps Dip: upright parallel-bar dip emphasizing triceps
    MovementTemplate(
        ez_id="tricepsDip",
        name="Triceps Dip",
        stance="dip_bars",
        muscles=("Triceps Brachii", "Anterior Deltoid"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, "hip": (0, 25), "elbow": (0, 112)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (88, 112)}},
        camera=(44.0, 14.0),
        start_pose=PoseIntent(
            joints={"elv": 10, "shoulder": 12, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0, "hip": 8, "hip_add": -4, "hip_rot": 0, "knee": 60, "ankle": -18},
            pelvis_pos_r=(0.0, 1.24, -0.01),
            pelvis_deg=(4.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.996, 0.07),
        ),
        end_pose=PoseIntent(
            joints={"elv": -54, "shoulder": 58, "shoulder_rot": -8, "elbow": 98, "pro_sup": 0, "hip": 12, "hip_add": -4, "hip_rot": 0, "knee": 62, "ankle": -18},
            pelvis_pos_r=(0.0, 0.96, -0.02),
            pelvis_deg=(8.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.985, 0.14),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="neutral"),
                motion=MotionPlan(duration_s=2.15, com_w=64.0, pelvis_rot_w=32.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar", "elbow", "shoulder", "elv")),
            ),
        ),
    ),
    # 6. Push Up: full straight-body push-up on floor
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
            pelvis_pos_r=(0.0, 0.30, -0.06),
            pelvis_deg=(76.0, 0.0, 0.0),
            hand_pos_l_r=(0.28, 0.0, 0.33),
            hand_pos_r_r=(-0.28, 0.0, 0.33),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        # Chest a hand's breadth off the floor, elbows about 40 deg out from the trunk
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 2, "ankle": 22, "lumbar": 0, "elv": 20, "shoulder": 58, "shoulder_rot": 0, "elbow": 120, "pro_sup": 75, "wrist_flex": -45},
            pelvis_pos_r=(0.0, 0.09, -0.02),
            pelvis_deg=(88.0, 0.0, 0.0),
            hand_pos_l_r=(0.28, 0.0, 0.33),
            hand_pos_r_r=(-0.28, 0.0, 0.33),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(mode="joint_drive", duration_s=1.95, track_pelvis_z=True, hand_track_w=16.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "elbow")),
            ),
        ),
    ),
    # 6b. Pike Push Up: hips piked high, the crown of the head lowers to the floor in front of the hands
    MovementTemplate(
        ez_id="pikePushup",
        name="Pike Push Up",
        stance="floor_pike_hands",
        muscles=("Anterior Deltoid", "Triceps Brachii"),
        form={**SQUARE, **NEUTRAL_NECK, "lumbar": (-6, 6), "knee": (0, 8), "hip": (85, 125), "hip_add": (-8, 6), "hip_rot": (-10, 10)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (85, 130)}},
        camera=(80.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 105, "knee": 3, "ankle": 30, "lumbar": 0, "elv": 70, "shoulder": 165, "shoulder_rot": 0, "elbow": 6, "pro_sup": 75, "wrist_flex": -80},
            pelvis_pos_r=(0.0, 0.94, -0.02),
            pelvis_deg=(148.0, 0.0, 0.0),
            hand_pos_l_r=(0.20, 0.0, 0.40),
            hand_pos_r_r=(-0.20, 0.0, 0.40),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 105, "knee": 3, "ankle": 30, "lumbar": 0, "elv": 40, "shoulder": 118, "shoulder_rot": 0, "elbow": 118, "pro_sup": 75, "wrist_flex": -80},
            pelvis_pos_r=(0.0, 0.86, 0.10),
            pelvis_deg=(158.0, 0.0, 0.0),
            hand_pos_l_r=(0.20, 0.0, 0.40),
            hand_pos_r_r=(-0.20, 0.0, 0.40),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(mode="joint_drive", duration_s=1.95, track_pelvis_z=True, hand_track_w=16.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "elbow")),
            ),
        ),
    ),
    # 7. Diamond Push Up: narrow close-hand push-up for triceps
    MovementTemplate(
        ez_id="diamondPushup",
        name="Diamond Push Up",
        stance="floor_prone_hands",
        muscles=("Triceps Brachii", "Pectoralis Major"),
        # Elbows track back close to the ribs while chest lowers to the hands on the floor
        form={"lumbar": (-6, 6), **SQUARE, **NEUTRAL_NECK, "hip": (-5, 10), "hip_add": (-8, 6), "hip_rot": (-10, 10), "knee": (0, 8), "elv": (20, 100)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (100, 140)}},
        # Hands together under the chest: the arms slope back from the shoulders to the sternum, which the wrists stack under
        lockout_hands_under="sternum",
        camera=(80.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 2, "ankle": 20, "lumbar": 0, "elv": 82, "shoulder": 82, "shoulder_rot": 18, "elbow": 6, "pro_sup": 75, "wrist_flex": -85},
            pelvis_pos_r=(0.0, 0.30, -0.04),
            pelvis_deg=(76.0, 0.0, 0.0),
            hand_pos_l_r=(0.076, 0.0, 0.32),
            hand_pos_r_r=(-0.076, 0.0, 0.32),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        # Chest lowers right down onto the diamond hands at the bottom
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 2, "ankle": 22, "lumbar": 0, "elv": 38, "shoulder": 56, "shoulder_rot": 20, "elbow": 122, "pro_sup": 75, "wrist_flex": -65},
            pelvis_pos_r=(0.0, 0.09, -0.02),
            pelvis_deg=(88.0, 0.0, 0.0),
            hand_pos_l_r=(0.076, 0.0, 0.32),
            hand_pos_r_r=(-0.076, 0.0, 0.32),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                # Index fingers and thumbs touch: each hand turns in to form the diamond
                implement=ImplementSpec(kind="bodyweight", grip="pronated", hand_turn_deg=45.0),
                motion=MotionPlan(mode="joint_drive", duration_s=1.95, track_pelvis_z=True, hand_track_w=16.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "elbow")),
            ),
        ),
    ),
    # 8. Plank: knee-plank start -> rigid full straight-body forearm plank
    MovementTemplate(
        ez_id="plank",
        name="Plank",
        stance="floor_prone_forearms",
        muscles=("Abs", "Obliques", "Erector Spinae"),
        # One straight line from head to heels: no sagging or piked hips, legs locked
        form={"lumbar": (-6, 6), **SQUARE, **NEUTRAL_NECK, "hip": (-5, 12), "knee": (0, 10), "elbow": (80, 100), "shoulder": (78, 96)},
        camera=(88.0, 12.0),
        start_pose=PoseIntent(
            joints={"hip": 8, "hip_add": -4, "hip_rot": 0, "knee": 4, "ankle": 16, "neck": NEUTRAL_NECK_DEG, "mtp_angle_l": -35, "mtp_angle_r": -35, "elv": 78, "shoulder": 88, "shoulder_rot": 16, "elbow": 90, "pro_sup": 50},
            pelvis_pos_r=(0.0, 0.24, -0.05),
            pelvis_deg=(78.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 2, "hip_add": -4, "hip_rot": 0, "knee": 4, "ankle": 16, "neck": NEUTRAL_NECK_DEG, "mtp_angle_l": -35, "mtp_angle_r": -35, "elv": 78, "shoulder": 88, "shoulder_rot": 16, "elbow": 90, "pro_sup": 50},
            pelvis_pos_r=(0.0, 0.30, -0.04),
            pelvis_deg=(82.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(duration_s=1.95, track_pelvis_z=True, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "hip_add", "hip_rot", "ankle", "lumbar")),
            ),
        ),
    ),
    # 9. Side Plank: lateral forearm plank on foot outer edge (dipped hips -> rigid straight line)
    MovementTemplate(
        ez_id="sidePlank",
        name="Side Plank",
        stance="floor_side_l",
        muscles=("Obliques", "Gluteus Medius"),
        form={"lumbar": (-6, 6), "lumbar_lat": (-6, 13), "lumbar_rot": (-6, 6), **NEUTRAL_NECK, "hip": (-5, 12), "knee": (0, 8), "elbow_l": (80, 100), "shoulder_l": (55, 100), "hip_add_l": (-5, 25)},
        reach={"start": {"lat_bending": (5, 15), "hip_adduction_l": (4, 18), "shoulder_elv_l": (52, 72)}, "end": {"lat_bending": (-5, 4), "hip_adduction_l": (-5, 4), "shoulder_elv_l": (78, 96), "knee": (0, 8)}},
        camera=(18.0, 18.0),
        start_pose=PoseIntent(
            joints={"hip_l": 2, "hip_r": 2, "hip_add_l": 16, "hip_add_r": 0, "knee": 3, "ankle": 0, "neck": NEUTRAL_NECK_DEG, "elv_l": 8, "shoulder_l": 58, "elbow_l": 90, "pro_sup_l": 70, "elv_r": 12, "shoulder_r": 14, "elbow_r": 16, "lumbar_lat": 8},
            pelvis_pos_r=(-0.22, 0.11, 0.02),
            pelvis_deg=(0.0, 0.0, -90.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 2, "hip_r": 2, "hip_add_l": 0, "hip_add_r": 0, "knee": 2, "ankle": 0, "neck": NEUTRAL_NECK_DEG, "elv_l": 8, "shoulder_l": 86, "elbow_l": 90, "pro_sup_l": 70, "elv_r": 12, "shoulder_r": 14, "elbow_r": 16, "lumbar_lat": 0},
            pelvis_pos_r=(-0.22, 0.30, 0.02),
            pelvis_deg=(0.0, 0.0, -76.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=1.95, symmetric=False, com_w=60.0, pelvis_rot_w=38.0, stiff_joints=("knee", "hip", "hip_add", "lumbar", "lumbar_lat", "elbow_l", "shoulder_l")),
            ),
        ),
    ),
    # Copenhagen Plank: side plank on the forearm with the top leg's inner shin on a bench, the bottom leg lowered then lifted to meet it
    MovementTemplate(
        ez_id="copenhagenPlank",
        name="Copenhagen Plank",
        stance="floor_side_bench_l",
        muscles=("Adductor Magnus", "Obliques"),
        form={"lumbar": (-6, 6), "lumbar_lat": (-6, 6), "lumbar_rot": (-8, 8), **NEUTRAL_NECK, "hip": (-5, 18), "elbow_l": (80, 100), "shoulder_l": (75, 100)},
        camera=(18.0, 34.0),
        start_pose=PoseIntent(
            joints={"hip_l": 2, "hip_r": 4, "hip_add_l": -20, "lumbar_lat": 0, "knee": 4, "ankle_l": 0, "ankle_r": 15, "neck": NEUTRAL_NECK_DEG, "elv_l": 8, "shoulder_l": 84, "elbow_l": 90, "pro_sup_l": 70, "elv_r": 12, "shoulder_r": 14, "elbow_r": 12},
            pelvis_pos_r=(0.0, 0.40, 0.03),
            pelvis_deg=(0.0, 0.0, -90.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 2, "hip_r": 4, "hip_add_l": 6, "lumbar_lat": 0, "knee": 4, "ankle_l": 0, "ankle_r": 15, "neck": NEUTRAL_NECK_DEG, "elv_l": 8, "shoulder_l": 84, "elbow_l": 90, "pro_sup_l": 70, "elv_r": 12, "shoulder_r": 14, "elbow_r": 12},
            pelvis_pos_r=(0.0, 0.40, 0.03),
            pelvis_deg=(0.0, 0.0, -90.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=1.95, symmetric=False, com_w=60.0, pelvis_rot_w=38.0, stiff_joints=("knee", "ankle", "hip_l", "hip_r", "hip_add_l", "lumbar", "lumbar_lat", "elbow_l", "shoulder_l")),
            ),
        ),
    ),
    # 10. Crunch: supine spinal flexion on floor (-flex_extension = forward curl!)
    MovementTemplate(
        ez_id="crunch",
        name="Crunch",
        stance="floor_supine",
        muscles=("Abs", "Obliques"),
        # The wrists bend back so only the fingertips rest on the temples
        form={"lumbar": (-28, 4), **SQUARE, "hip": (45, 62), "knee": (85, 115), "neck": (-10, 25), "wrist_flex": (-45, -15)},
        camera=(54.0, 20.0),
        # Fingertips at the temples, elbows flared out to the sides: the arms hold that shape on the curling trunk
        start_pose=PoseIntent(
            joints={"hip": 52, "knee": 96, "ankle": 6, "neck": 0, "lumbar": 0, "elv": -5, "shoulder": 95, "shoulder_rot": -75, "elbow": 149, "pro_sup": 55, "wrist_flex": -39, "wrist_dev": 20},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 54, "knee": 96, "ankle": 6, "neck": 0, "lumbar": -22, "elv": -5, "shoulder": 95, "shoulder_rot": -75, "elbow": 149, "pro_sup": 55, "wrist_flex": -39, "wrist_dev": 20},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-84.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(pelvis_rot_w=22.0, stiff_joints=("hip", "knee", "lumbar", "neck", "elv", "shoulder", "shoulder_rot", "elbow", "wrist_flex", "wrist_dev")),
            ),
        ),
    ),
    # 11. Hanging Leg Raise: dead hang -> straight legs raised to horizontal!
    MovementTemplate(
        ez_id="hangingLegRaise",
        name="Hanging Leg Raise",
        stance="hanging_bar",
        muscles=("Abs", "Hip Flexors"),
        # Legs raised together, never crossed or spread
        form={**SQUARE, **STRAIGHT_ARMS, **NEUTRAL_NECK, **NEUTRAL_WRIST, "knee": (0, 15), "shoulder": (150, 175), "hip_add": (-6, 4)},
        # Dead hang at the bottom, hips folded to horizontal or higher at the top
        reach={"start": {"hip": (-5, 20)}, "end": {"hip": (80, 130)}},
        camera=(54.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 45, "shoulder": 164, "shoulder_rot": -12, "elbow": 8, "pro_sup": 72, "hip": 4, "knee": 8, "ankle": -14},
            pelvis_pos_r=(0.0, 1.24, -0.02),
            pelvis_deg=(-2.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 45, "shoulder": 164, "shoulder_rot": -12, "elbow": 8, "pro_sup": 72, "hip": 96, "knee": 10, "ankle": -16, "lumbar": -12},
            pelvis_pos_r=(0.0, 1.24, -0.06),
            pelvis_deg=(-12.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.28),
                motion=MotionPlan(com_w=30.0, pelvis_rot_w=26.0, stiff_joints=("hip", "knee", "elbow", "shoulder", "lumbar")),
            ),
        ),
    ),
    # 12. Back Extension: 45-deg Roman chair BW + Leverage Machine!
    MovementTemplate(
        ez_id="backExtension",
        name="Back Extension",
        stance="back_ext_bench",
        muscles=("Erector Spinae", "Gluteus Maximus", "Hamstrings"),
        form={"lumbar": (-8, 8), **SQUARE, **NEUTRAL_NECK, "knee": (0, 15), "elbow": (95, 130)},
        # Hinge to 60-70 deg of hip flexion with a neutral spine, rise to a straight head-to-heels line without hyperextending
        reach={"start": {"hip": (55, 75)}, "end": {"hip": (-5, 10)}},
        camera=(58.0, 15.0),
        start_pose=PoseIntent(
            joints={"hip": 64, "hip_add": -8, "hip_rot": 0, "knee": 6, "ankle": -10, "neck": NEUTRAL_NECK_DEG, "lumbar": -6, "elv": 68, "shoulder": 54, "elbow": 112},
            pelvis_deg=(100.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": -2, "hip_add": -8, "hip_rot": 0, "knee": 6, "ankle": -10, "neck": NEUTRAL_NECK_DEG, "lumbar": 0, "elv": 68, "shoulder": 48, "elbow": 112},
            pelvis_deg=(44.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(duration_s=1.95, pelvis_rot_w=48.0, stiff_joints=("hip", "hip_add", "knee", "lumbar", "elv", "shoulder", "elbow")),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="back_extension", mass_kg=25.0, load_target="upper_back", load_dir_r=(0.0, -0.82, 0.57)),
                motion=MotionPlan(duration_s=1.95, pelvis_rot_w=48.0, stiff_joints=("hip", "hip_add", "knee", "lumbar", "elv", "shoulder", "elbow")),
            ),
        ),
    ),
    # --- oblique_crunches ---
    # 1. Bicycle Crunch: supine alternating elbow-to-opposite-knee crunch with legs elevated off floor
    MovementTemplate(
        ez_id="bicycleCrunch",
        name="Bicycle Crunch",
        stance="floor_supine_bicycle",
        muscles=("Obliques", "Rectus Abdominis"),
        form={"lumbar": (-30, 0), "lumbar_lat": (-10, 10), "lumbar_rot": (-10, 42), "neck": (-15, 24), "elbow": (110, 150), "wrist_flex": (-35, 5)},
        reach={
            "start": {"hip_l": (35, 65), "hip_r": (35, 65), "knee_l": (0, 25), "knee_r": (0, 25)},
            "end": {"flex_extension": (-30, -18), "axial_rotation": (20, 42), "hip_l": (85, 118), "knee_l": (85, 118), "hip_r": (20, 55), "knee_r": (0, 25)},
        },
        camera=(56.0, 22.0),
        start_pose=PoseIntent(
            joints={"hip": 46, "knee": 12, "ankle": 8, "neck": 8, "lumbar": -14, "lumbar_rot": 0, "elv": 22, "shoulder": 84, "shoulder_rot": -48, "elbow": 134, "pro_sup": 55, "wrist_flex": -18, "wrist_dev": 10},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 102, "knee_l": 104, "ankle_l": 6, "hip_r": 34, "knee_r": 12, "ankle_r": 8, "neck": 14, "lumbar": -26, "lumbar_rot": 36, "elv_l": 18, "shoulder_l": 84, "shoulder_rot_l": -48, "elbow_l": 134, "elv_r": 42, "shoulder_r": 76, "shoulder_rot_r": -44, "elbow_r": 136, "pro_sup": 55, "wrist_flex": -18, "wrist_dev": 10},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-82.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, duration_s=1.9, pelvis_rot_w=34.0, stiff_joints=("hip_l", "hip_r", "knee_l", "knee_r", "lumbar", "lumbar_rot", "lumbar_lat", "neck", "elv", "shoulder", "shoulder_rot", "elbow", "wrist_flex", "wrist_dev")),
            ),
        ),
    ),
    # 2. Cross-Body Crunch: supine bent-knee floor setup, left foot planted while right knee lifts to meet left elbow
    MovementTemplate(
        ez_id="crossBodyCrunch",
        name="Cross Body Crunch",
        stance="floor_supine_cross_l",
        muscles=("Obliques", "Rectus Abdominis"),
        form={"lumbar": (-28, 4), "lumbar_lat": (-10, 10), "lumbar_rot": (-42, 8), "hip_l": (44, 65), "knee_l": (84, 116), "neck": (-15, 25), "elbow": (118, 150), "wrist_flex": (-45, -15)},
        reach={
            "start": {"hip_r": (44, 65), "knee_r": (84, 116), "axial_rotation": (-6, 6)},
            "end": {"flex_extension": (-28, -16), "axial_rotation": (-42, -20), "hip_r": (85, 118), "knee_r": (85, 120)},
        },
        camera=(54.0, 22.0),
        start_pose=PoseIntent(
            joints={"hip": 52, "knee": 96, "ankle": 6, "neck": -6, "lumbar": 0, "lumbar_rot": 0, "elv": 22, "shoulder": 86, "shoulder_rot": -52, "elbow": 134, "pro_sup": 55, "wrist_flex": -39, "wrist_dev": 20},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip_l": 52, "knee_l": 96, "ankle_l": 6, "hip_r": 100, "knee_r": 104, "ankle_r": 6, "neck": -6, "lumbar": -25, "lumbar_rot": -34, "elv": 22, "shoulder": 86, "shoulder_rot": -52, "elbow": 134, "pro_sup": 55, "wrist_flex": -39, "wrist_dev": 20},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-86.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, duration_s=2.1, pelvis_rot_w=32.0, stiff_joints=("hip_l", "hip_r", "knee_l", "knee_r", "ankle_r", "lumbar", "lumbar_rot", "lumbar_lat", "neck", "elv", "shoulder", "shoulder_rot", "elbow", "wrist_flex", "wrist_dev")),
            ),
        ),
    ),
    # 3. Oblique Crunch: supine with lower legs on flat bench, right arm extended beside hip, left elbow curling across
    MovementTemplate(
        ez_id="obliqueCrunch",
        name="Oblique Crunch",
        stance="floor_supine_bench_legs",
        muscles=("Obliques", "Rectus Abdominis"),
        form={"lumbar": (-28, 4), "lumbar_lat": (-16, 10), "lumbar_rot": (-42, 8), "hip": (74, 110), "knee": (70, 108), "ankle": (-15, 15), "neck": (-15, 25), "elbow_l": (118, 150), "elbow_r": (5, 25), "wrist_flex_l": (-45, -15)},
        reach={
            "start": {"flex_extension": (-8, 4), "axial_rotation": (-6, 6)},
            "end": {"flex_extension": (-28, -14), "axial_rotation": (-42, -20)},
        },
        camera=(74.0, 20.0),
        start_pose=PoseIntent(
            joints={"hip": 88, "knee": 84, "ankle": 0, "neck": 0, "lumbar": 0, "lumbar_rot": 0, "elv_l": 22, "shoulder_l": 86, "shoulder_rot_l": -52, "elbow_l": 134, "pro_sup_l": 55, "wrist_flex_l": -39, "wrist_dev_l": 20, "elv_r": 26, "shoulder_r": 28, "shoulder_rot_r": 0, "elbow_r": 12, "pro_sup_r": 0},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 88, "knee": 84, "ankle": 0, "neck": 0, "lumbar": -24, "lumbar_rot": -34, "elv_l": 22, "shoulder_l": 86, "shoulder_rot_l": -52, "elbow_l": 134, "pro_sup_l": 55, "wrist_flex_l": -39, "wrist_dev_l": 20, "elv_r": 66, "shoulder_r": 46, "shoulder_rot_r": 0, "elbow_r": 12, "pro_sup_r": 0},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, duration_s=2.0, pelvis_rot_w=28.0, stiff_joints=("hip", "knee", "ankle", "lumbar", "lumbar_rot", "lumbar_lat", "neck", "elv_l", "shoulder_l", "shoulder_rot_l", "elbow_l", "wrist_flex_l", "wrist_dev_l", "elv_r", "shoulder_r", "shoulder_rot_r", "elbow_r")),
            ),
        ),
    ),
    # 4. Side Crunch (Bodyweight): side-lying on left hip/thigh, knees softly bent, lateral torso crunch upward
    MovementTemplate(
        ez_id="sideCrunch",
        name="Side Crunch",
        stance="floor_side_lying_crunch_l",
        muscles=("Obliques",),
        form={"lumbar": (-8, 8), "lumbar_rot": (-8, 8), "lumbar_lat": (-8, 25), "hip": (24, 58), "knee": (38, 72), "neck": (-20, 12), "elbow": (120, 150), "wrist_flex": (-45, -15)},
        reach={
            "start": {"lat_bending": (-8, 4)},
            "end": {"lat_bending": (16, 25)},
        },
        camera=(18.0, 22.0),
        start_pose=PoseIntent(
            joints={"hip": 40, "hip_add_l": -10, "hip_add_r": 2, "hip_rot": 0, "knee": 54, "ankle": 8, "neck": -10, "lumbar": 0, "lumbar_lat": -4, "lumbar_rot": 0, "elv": 12, "shoulder": 92, "shoulder_rot": -62, "elbow": 144, "pro_sup": 55, "wrist_flex": -39, "wrist_dev": 20},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(0.0, 0.0, -90.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 40, "hip_add_l": -10, "hip_add_r": 2, "hip_rot": 0, "knee": 54, "ankle": 8, "neck": -10, "lumbar": 0, "lumbar_lat": 24, "lumbar_rot": 0, "elv": 12, "shoulder": 92, "shoulder_rot": -62, "elbow": 144, "pro_sup": 55, "wrist_flex": -39, "wrist_dev": 20},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(0.0, 0.0, -90.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, duration_s=1.85, pelvis_rot_w=36.0, stiff_joints=("hip", "hip_add", "hip_rot", "knee", "lumbar", "lumbar_lat", "lumbar_rot", "neck", "elv", "shoulder", "shoulder_rot", "elbow", "wrist_flex", "wrist_dev")),
            ),
        ),
    ),
    # 5. Side Crunch (Cable): standing under overhead right pulley, right elbow tucked beside ribs, lateral waist crunch down
    MovementTemplate(
        ez_id="sideCrunch",
        name="Side Crunch",
        stance="standing_squat",
        muscles=("Obliques",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "lumbar": (-6, 8), "lumbar_rot": (-6, 6), "lumbar_lat": (-6, 25), "shoulder_r": (10, 42), "elbow_r": (118, 148), "elbow_l": (4, 30)},
        reach={
            "start": {"lat_bending": (-6, 4)},
            "end": {"lat_bending": (16, 25)},
        },
        camera=(16.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "hip_add": -10, "knee": 6, "lumbar": 0, "lumbar_lat": 0, "lumbar_rot": 0, "elv_r": 32, "shoulder_r": 24, "shoulder_rot_r": -14, "elbow_r": 138, "pro_sup_r": -10, "wrist_flex_r": 0, "elv_l": 20, "shoulder_l": 12, "shoulder_rot_l": 0, "elbow_l": 14, "pro_sup_l": 20},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "hip_add": -10, "knee": 6, "lumbar": 0, "lumbar_lat": 24, "lumbar_rot": 0, "elv_r": 32, "shoulder_r": 24, "shoulder_rot_r": -14, "elbow_r": 138, "pro_sup_r": -10, "wrist_flex_r": 0, "elv_l": 20, "shoulder_l": 12, "shoulder_rot_l": 0, "elbow_l": 14, "pro_sup_l": 20},
            pelvis_deg=(2.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=6.0, sides="right", grip="neutral", cable_anchor_r=(-0.34, 2.22, 0.08), attachment="handle"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, duration_s=1.8, com_w=68.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "lumbar_rot", "elbow_r", "shoulder_r", "elv_r", "shoulder_rot_r", "elbow_l", "shoulder_l"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # --- rotational_core ---
    # 1. Seated Barbell Twist (cabletwist_barbell): seated tall on flat bench, light bar on upper traps, controlled axial twist
    MovementTemplate(
        ez_id="cableTwist",
        name="Cable Twist",
        stance="seated_free",
        muscles=("Obliques", "Transverse Abdominis"),
        form={**NEUTRAL_NECK, **BACK_RACK, "lumbar": (-4, 10), "lumbar_lat": (-5, 5), "lumbar_rot": (-45, 45), "hip": (75, 100), "knee": (75, 105), **KNEES_OVER_TOES},
        reach={"start": {"axial_rotation": (-6, 6)}, "end": {"axial_rotation": (26, 45)}},
        camera=(18.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 88, "hip_add": -10, "knee": 88, "ankle": 0, "lumbar": 0, "lumbar_rot": 0, "elv": 0, "shoulder": 48, "shoulder_rot": -80, "elbow": 115, "pro_sup": 5, "wrist_flex": -20, "wrist_dev": 15},
            pelvis_deg=(0.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.04, -0.08),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 88, "hip_add": -10, "knee": 88, "ankle": 0, "lumbar": 0, "lumbar_rot": 38, "elv": 0, "shoulder": 48, "shoulder_rot": -80, "elbow": 115, "pro_sup": 5, "wrist_flex": -20, "wrist_dev": 15},
            pelvis_deg=(0.0, 0.0, 0.0),
            bar_pos_r=(0.0, 1.04, -0.08),
            palm_dir_r=(0.62, 0.0, 0.79),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="barbell", mass_kg=10.0, grip="pronated", grip_offset=0.38, bar_mount="back_shelf", plate_count=1),
                motion=MotionPlan(mode="joint_drive", symmetric=False, duration_s=1.8, pelvis_rot_w=32.0, bar_pos_w=(14.0, 22.0, 14.0), stiff_joints=("hip", "hip_add", "knee", "ankle", "lumbar", "lumbar_lat", "lumbar_rot", "neck")),
            ),
        ),
    ),
    # 2. Seated Straddle Windmill Twist / Saw (cabletwist_bodyweight): seated straddle on floor, T-arms -> twist & opposite ankle reach
    MovementTemplate(
        ez_id="cableTwist",
        name="Cable Twist",
        stance="floor_straddle_heels",
        muscles=("Obliques", "Rectus Abdominis"),
        form={"lumbar": (-28, 12), "lumbar_lat": (-18, 18), "lumbar_rot": (-45, 45), "neck": (-25, 15), "hip": (78, 125), "knee": (0, 24)},
        reach={"start": {"axial_rotation": (-8, 8), "elbow": (0, 22)}, "end": {"axial_rotation": (18, 45), "elbow": (0, 25)}},
        camera=(38.0, 24.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 96, "hip_add": -24, "hip_rot": -6, "knee": 6, "ankle": 10, "lumbar": -4, "lumbar_rot": 0, "elv": 0, "shoulder": 88, "shoulder_rot": -15, "elbow": 8, "pro_sup": 60},
            pelvis_pos_r=(0.0, 0.14, 0.0),
            pelvis_deg=(6.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": -5, "hip": 104, "hip_add": -24, "hip_rot": -6, "knee": 6, "ankle": 10, "lumbar": -20, "lumbar_lat": -10, "lumbar_rot": 36, "elv_l": -30, "shoulder_l": 112, "elbow_l": 8, "elv_r": 82, "shoulder_r": 86, "elbow_r": 10, "pro_sup": 60},
            pelvis_pos_r=(0.0, 0.14, 0.0),
            pelvis_deg=(12.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, duration_s=1.9, pelvis_rot_w=38.0, stiff_joints=("hip", "hip_add", "hip_rot", "knee", "lumbar", "lumbar_rot", "elbow", "neck")),
            ),
        ),
    ),
    # 3. Standing Cable Twist (cabletwist_cable): side-on to chest-height pulley, straight arms rotating across midline
    MovementTemplate(
        ez_id="cableTwist",
        name="Cable Twist",
        stance="standing_squat",
        muscles=("Obliques", "Transverse Abdominis"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **SOFT_ELBOWS, "lumbar": (-4, 10), "lumbar_lat": (-8, 8), "lumbar_rot": (-45, 45), "hip": (-5, 18), "knee": (0, 20), **KNEES_OVER_TOES},
        reach={"start": {"axial_rotation": (-45, -16)}, "end": {"axial_rotation": (16, 45)}},
        camera=(24.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 6, "hip_add": -12, "hip_rot": -6, "knee": 10, "lumbar": 0, "lumbar_rot": -30, "elv": 80, "shoulder": 76, "shoulder_rot": 0, "elbow": 15, "pro_sup": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            hand_pos_l_r=(-0.24, 1.24, 0.36),
            hand_pos_r_r=(-0.24, 1.16, 0.36),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 6, "hip_add": -12, "hip_rot": -6, "knee": 10, "lumbar": 0, "lumbar_rot": 34, "elv": 80, "shoulder": 76, "shoulder_rot": 0, "elbow": 15, "pro_sup": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 1.24, 0.36),
            hand_pos_r_r=(0.24, 1.16, 0.36),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=2.0, sides="both", grip="neutral", cable_anchor_r=(-1.10, 1.22, 0.16), attachment="stirrup"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, duration_s=1.9, hand_track_w=10.0, com_w=90.0, pelvis_rot_w=24.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "lumbar_rot", "elbow"), soft_joints=("ankle", "subtalar_angle_l", "subtalar_angle_r")),
            ),
        ),
    ),
    # 4. Seated Rotary Torso Machine (cabletwist_leveragemachine): fixed seat & thigh roller, torso rotates handles along horizontal arc
    MovementTemplate(
        ez_id="cableTwist",
        name="Cable Twist",
        stance="seated_lat_pulldown",
        muscles=("Obliques", "Transverse Abdominis"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, "lumbar": (-4, 10), "lumbar_lat": (-6, 6), "lumbar_rot": (-45, 45), "hip": (75, 98), "knee": (78, 102), **KNEES_OVER_TOES, "elbow": (70, 120)},
        reach={"start": {"axial_rotation": (-45, -16)}, "end": {"axial_rotation": (16, 45)}},
        camera=(36.0, 20.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 86, "hip_add": -10, "knee": 88, "ankle": 0, "lumbar": 0, "lumbar_rot": -32, "elv": 55, "shoulder": 62, "shoulder_rot": 15, "elbow": 96, "pro_sup": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            hand_pos_l_r=_rot_y(_ROT_HAND_L0, _ROT_PIVOT, -32.0),
            hand_pos_r_r=_rot_y(_ROT_HAND_R0, _ROT_PIVOT, -32.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 86, "hip_add": -10, "knee": 88, "ankle": 0, "lumbar": 0, "lumbar_rot": 34, "elv": 55, "shoulder": 62, "shoulder_rot": 15, "elbow": 96, "pro_sup": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            hand_pos_l_r=_rot_y(_ROT_HAND_L0, _ROT_PIVOT, 34.0),
            hand_pos_r_r=_rot_y(_ROT_HAND_R0, _ROT_PIVOT, 34.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="rotary_torso", mass_kg=12.0, grip="neutral", load_target="hands", load_dir_r=(-1.0, 0.0, 0.0), lever_pivot_r=_ROT_PIVOT, lever_axis_r=(0.0, 1.0, 0.0)),
                motion=MotionPlan(mode="joint_drive", symmetric=False, duration_s=1.8, hand_track_w=24.0, pelvis_rot_w=34.0, stiff_joints=("hip", "hip_add", "knee", "ankle", "lumbar", "lumbar_lat", "lumbar_rot", "neck", "elbow", "shoulder", "elv")),
            ),
        ),
    ),
    # 5. Seated Cable Torso Rotation (torsorotation_cable): straddling flat bench sideways to seated-shoulder pulley
    MovementTemplate(
        ez_id="torsoRotation",
        name="Torso Rotation",
        stance="seated_free",
        muscles=("Obliques", "Transverse Abdominis"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **SOFT_ELBOWS, "lumbar": (-4, 10), "lumbar_lat": (-6, 6), "lumbar_rot": (-45, 45), "hip": (72, 102), "knee": (75, 105), **KNEES_OVER_TOES},
        reach={"start": {"axial_rotation": (-45, -16)}, "end": {"axial_rotation": (16, 45)}},
        camera=(24.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 88, "hip_add": -14, "knee": 88, "ankle": 0, "lumbar": 0, "lumbar_rot": -30, "elv": 84, "shoulder": 76, "shoulder_rot": 0, "elbow": 15, "pro_sup": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            hand_pos_l_r=(-0.24, 1.04, 0.36),
            hand_pos_r_r=(-0.24, 0.96, 0.36),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 88, "hip_add": -14, "knee": 88, "ankle": 0, "lumbar": 0, "lumbar_rot": 34, "elv": 84, "shoulder": 76, "shoulder_rot": 0, "elbow": 15, "pro_sup": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 1.04, 0.36),
            hand_pos_r_r=(0.24, 0.96, 0.36),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=2.0, sides="both", grip="neutral", cable_anchor_r=(-1.10, 1.00, 0.24), attachment="stirrup"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, duration_s=1.8, hand_track_w=0.0, pelvis_rot_w=34.0, stiff_joints=("hip", "hip_add", "knee", "ankle", "lumbar", "lumbar_lat", "lumbar_rot", "elbow", "shoulder", "elv")),
            ),
        ),
    ),
    # 6. Standing Bodyweight Torso Rotation (torsorotation_bodyweight): standing tall, bent arms at chest height, rotating side to side
    MovementTemplate(
        ez_id="torsoRotation",
        name="Torso Rotation",
        stance="standing_bilateral",
        muscles=("Obliques", "Transverse Abdominis"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NO_BODY_ENGLISH, **KNEES_OVER_TOES, "lumbar": (-4, 10), "lumbar_lat": (-5, 5), "lumbar_rot": (-45, 45), "elbow": (78, 118), "shoulder": (20, 65)},
        reach={"start": {"axial_rotation": (-45, -20)}, "end": {"axial_rotation": (20, 45)}},
        camera=(14.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 6, "lumbar": 0, "lumbar_rot": -35, "elv": 68, "shoulder": 34, "shoulder_rot": 32, "elbow": 94, "pro_sup": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 4, "knee": 6, "lumbar": 0, "lumbar_rot": 35, "elv": 68, "shoulder": 34, "shoulder_rot": 32, "elbow": 94, "pro_sup": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, duration_s=1.8, com_w=64.0, pelvis_rot_w=36.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "lumbar_rot", "elbow", "shoulder", "elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # --- hip_flexor_raises ---
    # 1. Ab Wheel: kneeling rollout from stacked over wheel to extended anti-extension hold
    MovementTemplate(
        ez_id="abWheel",
        name="Ab Wheel",
        stance="floor_kneeling_abwheel",
        muscles=("Iliopsoas", "Rectus Abdominis", "Latissimus Dorsi"),
        form={
            "lumbar": (-16, 8),
            **SQUARE,
            "neck": (-20, 0),
            "elbow": (0, 22),
            "wrist_flex": (-34, 15),
            "hip_add": (-8, 6),
            "hip_rot": (-12, 12),
        },
        reach={"start": {"hip": (40, 92), "shoulder_elv": (40, 82)}, "end": {"hip": (0, 38), "shoulder_elv": (112, 160)}},
        camera=(76.0, 14.0),
        start_pose=PoseIntent(
            joints={
                "neck": -18.0, "lumbar": -4, "hip": 78, "hip_add": -2, "hip_rot": 0,
                "knee": 112, "ankle": 14, "mtp_angle_l": -28, "mtp_angle_r": -28, "elv": 78, "shoulder": 64, "shoulder_rot": 0,
                "elbow": 8, "pro_sup": 60, "wrist_flex": 0,
            },
            pelvis_pos_r=(0.0, 0.36, -0.35),
            pelvis_deg=(64.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.095, 0.16),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        mid_pose=PoseIntent(
            joints={
                "neck": -18.0, "lumbar": -6, "hip": 38, "hip_add": -2, "hip_rot": 0,
                "knee": 90, "ankle": 14, "mtp_angle_l": -28, "mtp_angle_r": -28, "elv": 80, "shoulder": 106, "shoulder_rot": 0,
                "elbow": 6, "pro_sup": 60, "wrist_flex": -6,
            },
            pelvis_pos_r=(0.0, 0.33, -0.18),
            pelvis_deg=(74.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.095, 0.50),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": -18.0, "lumbar": -6, "hip": 14, "hip_add": -2, "hip_rot": 0,
                "knee": 78, "ankle": 14, "mtp_angle_l": -28, "mtp_angle_r": -28, "elv": 82, "shoulder": 138, "shoulder_rot": 0,
                "elbow": 6, "pro_sup": 60, "wrist_flex": -12,
            },
            pelvis_pos_r=(0.0, 0.28, -0.04),
            pelvis_deg=(82.0, 0.0, 0.0),
            bar_pos_r=(0.0, 0.095, 0.90),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.125, ab_wheel=True),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.0, pelvis_rot_w=42.0,
                    bar_pos_w=(48.0, 180.0, 56.0),
                    stiff_joints=("neck", "lumbar", "lumbar_lat", "lumbar_rot", "hip", "hip_add", "hip_rot", "knee", "ankle", "shoulder", "elbow"),
                ),
            ),
        ),
    ),
    # 2. Flat Knee Raise: supine on floor, palms at sides, raising straight legs into tucked knee raise
    MovementTemplate(
        ez_id="flatKneeRaise",
        name="Flat Knee Raise",
        stance="floor_supine_raise",
        muscles=("Iliopsoas", "Rectus Abdominis"),
        form={"lumbar": (-14, 4), **SQUARE, "neck": (-20, 0), "hip_add": (-6, 4), "hip_rot": (-10, 10)},
        reach={"start": {"hip": (-5, 16), "knee": (0, 18)}, "end": {"hip": (90, 118), "knee": (84, 114)}},
        lockout_hands_under="free",
        camera=(82.0, 10.0),
        start_pose=PoseIntent(
            joints={
                "hip": 0, "hip_add": -2, "hip_rot": 0, "knee": 4, "ankle": -8,
                "neck": NEUTRAL_NECK_DEG, "lumbar": 0, "elv": 10, "shoulder": 14, "shoulder_rot": 0,
                "elbow": 8, "pro_sup": 70,
            },
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.26, 0.02, -0.02),
            hand_pos_r_r=(-0.26, 0.02, -0.02),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "hip": 102, "hip_add": -2, "hip_rot": 0, "knee": 98, "ankle": -8,
                "neck": NEUTRAL_NECK_DEG, "lumbar": -4, "elv": 10, "shoulder": 14, "shoulder_rot": 0,
                "elbow": 8, "pro_sup": 70,
            },
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.26, 0.02, -0.02),
            hand_pos_r_r=(-0.26, 0.02, -0.02),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.0, pelvis_rot_w=28.0,
                    stiff_joints=("hip", "hip_add", "hip_rot", "knee", "lumbar", "lumbar_lat", "lumbar_rot", "neck", "elv", "shoulder", "elbow"),
                ),
            ),
        ),
    ),
    # 3. Flat Leg Raise: supine on floor, palms at sides, raising straight legs from floor hover to vertical
    MovementTemplate(
        ez_id="flatLegRaise",
        name="Flat Leg Raise",
        stance="floor_supine_raise",
        muscles=("Iliopsoas", "Rectus Abdominis"),
        form={"lumbar": (-14, 4), **SQUARE, "neck": (-20, 0), "knee": (0, 14), "hip_add": (-6, 4), "hip_rot": (-10, 10)},
        reach={"start": {"hip": (-5, 18), "knee": (0, 14)}, "end": {"hip": (82, 108), "knee": (0, 14)}},
        lockout_hands_under="free",
        camera=(82.0, 10.0),
        start_pose=PoseIntent(
            joints={
                "hip": 2, "hip_add": -2, "hip_rot": 0, "knee": 6, "ankle": -10,
                "neck": NEUTRAL_NECK_DEG, "lumbar": 0, "elv": 10, "shoulder": 14, "shoulder_rot": 0,
                "elbow": 8, "pro_sup": 70,
            },
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.26, 0.02, -0.02),
            hand_pos_r_r=(-0.26, 0.02, -0.02),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "hip": 96, "hip_add": -2, "hip_rot": 0, "knee": 6, "ankle": -10,
                "neck": NEUTRAL_NECK_DEG, "lumbar": -4, "elv": 10, "shoulder": 14, "shoulder_rot": 0,
                "elbow": 8, "pro_sup": 70,
            },
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.26, 0.02, -0.02),
            hand_pos_r_r=(-0.26, 0.02, -0.02),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.1, pelvis_rot_w=28.0,
                    stiff_joints=("hip", "hip_add", "hip_rot", "knee", "lumbar", "lumbar_lat", "lumbar_rot", "neck", "elv", "shoulder", "elbow"),
                ),
            ),
        ),
    ),
    # 4. Hanging Knee Raise: dead hang from pull-up bar -> knees raised above horizontal
    MovementTemplate(
        ez_id="hangingKneeRaise",
        name="Hanging Knee Raise",
        stance="hanging_bar",
        muscles=("Iliopsoas", "Rectus Abdominis"),
        form={**SQUARE, **STRAIGHT_ARMS, **NEUTRAL_NECK, **NEUTRAL_WRIST, "shoulder": (150, 175), "hip_add": (-6, 4), "lumbar": (-20, 4)},
        reach={"start": {"hip": (-5, 20), "knee": (0, 25)}, "end": {"hip": (85, 120), "knee": (80, 118)}},
        camera=(54.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 45, "shoulder": 164, "shoulder_rot": -12, "elbow": 8, "pro_sup": 72, "hip": 4, "knee": 10, "ankle": -14},
            pelvis_pos_r=(0.0, 1.24, -0.02),
            pelvis_deg=(-2.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 45, "shoulder": 164, "shoulder_rot": -12, "elbow": 8, "pro_sup": 72, "hip": 102, "knee": 98, "ankle": -14, "lumbar": -14},
            pelvis_pos_r=(0.0, 1.24, -0.04),
            pelvis_deg=(-12.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.28),
                motion=MotionPlan(duration_s=2.2, com_w=30.0, pelvis_rot_w=34.0, stiff_joints=("hip", "hip_add", "knee", "elbow", "shoulder", "lumbar")),
            ),
        ),
    ),
    # 5. Hanging Leg Raise (Cable): dead hang on bar with bilateral low-pulley ankle cuffs -> straight legs raised horizontal
    MovementTemplate(
        ez_id="hangingLegRaise",
        name="Hanging Leg Raise",
        stance="hanging_bar",
        muscles=("Iliopsoas", "Rectus Abdominis"),
        form={**SQUARE, **STRAIGHT_ARMS, **NEUTRAL_NECK, **NEUTRAL_WRIST, "knee": (0, 15), "shoulder": (150, 175), "hip_add": (-6, 4), "lumbar": (-18, 4)},
        reach={"start": {"hip": (-5, 20), "knee": (0, 15)}, "end": {"hip": (80, 125), "knee": (0, 15)}},
        camera=(44.0, 12.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 45, "shoulder": 164, "shoulder_rot": -12, "elbow": 8, "pro_sup": 72, "hip": 4, "knee": 8, "ankle": -14},
            pelvis_pos_r=(0.0, 1.24, -0.02),
            pelvis_deg=(-2.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 45, "shoulder": 164, "shoulder_rot": -12, "elbow": 8, "pro_sup": 72, "hip": 96, "knee": 10, "ankle": -16, "lumbar": -12},
            pelvis_pos_r=(0.0, 1.24, -0.06),
            pelvis_deg=(-12.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="cable", mass_kg=6.0, sides="both", grip="pronated", grip_offset=0.28,
                    dual_pulley=True, attachment="ankle_cuff", cable_anchor_r=(0.82, 0.16, -0.22),
                ),
                motion=MotionPlan(duration_s=2.2, com_w=30.0, pelvis_rot_w=34.0, stiff_joints=("hip", "hip_add", "knee", "elbow", "shoulder", "lumbar")),
            ),
        ),
    ),
    # 6. Knee Raise: captain's chair station with forearms on pads, back supported, raising knees to chest
    MovementTemplate(
        ez_id="kneeRaise",
        name="Knee Raise",
        stance="captains_chair",
        muscles=("Iliopsoas", "Rectus Abdominis"),
        form={"lumbar": (-14, 6), **SQUARE, **NEUTRAL_NECK, **NEUTRAL_WRIST, "hip_add": (-6, 4), "shoulder": (5, 55), "elv": (10, 55), "elbow": (75, 120)},
        reach={"start": {"hip": (-5, 20), "knee": (0, 25)}, "end": {"hip": (85, 118), "knee": (80, 115)}},
        camera=(46.0, 14.0),
        start_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "lumbar": 0, "hip": 4, "hip_add": -2, "hip_rot": 0,
                "knee": 10, "ankle": -12, "elv": 30, "shoulder": 24, "shoulder_rot": -10,
                "elbow": 90, "pro_sup": 0, "wrist_flex": 0,
            },
            pelvis_pos_r=(0.0, 0.96, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            hand_pos_l_r=(0.25, 1.21, 0.29),
            hand_pos_r_r=(-0.25, 1.21, 0.29),
            palm_dir_r=(-1.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "lumbar": -6, "hip": 106, "hip_add": -2, "hip_rot": 0,
                "knee": 104, "ankle": -12, "elv": 30, "shoulder": 24, "shoulder_rot": -10,
                "elbow": 90, "pro_sup": 0, "wrist_flex": 0,
            },
            pelvis_pos_r=(0.0, 0.96, 0.0),
            pelvis_deg=(-6.0, 0.0, 0.0),
            hand_pos_l_r=(0.25, 1.21, 0.29),
            hand_pos_r_r=(-0.25, 1.21, 0.29),
            palm_dir_r=(-1.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="neutral"),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.0, pelvis_rot_w=28.0,
                    stiff_joints=("neck", "hip", "hip_add", "knee", "lumbar", "elv", "shoulder", "elbow", "wrist_flex", "wrist_dev", "pro_sup"),
                ),
            ),
        ),
    ),
    # 7. Mountain Climber: high plank start on hands and toes -> single knee drive toward chest
    MovementTemplate(
        ez_id="mountainClimber",
        name="Mountain Climber",
        stance="floor_mountain_climber",
        muscles=("Iliopsoas", "Rectus Abdominis", "Anterior Deltoid"),
        form={
            "lumbar": (-14, 6), **SQUARE_UNILATERAL, **NEUTRAL_NECK, "elbow": (0, 18),
            "hip_add_l": (-10, 8), "hip_add_r": (-10, 8), "hip_rot_l": (-15, 15), "hip_rot_r": (-15, 15),
        },
        reach={
            "start": {"hip_l": (-5, 18), "hip_r": (-5, 18), "knee_l": (0, 16), "knee_r": (0, 16)},
            "end": {"hip_l": (-5, 20), "knee_l": (0, 16), "hip_r": (85, 118), "knee_r": (85, 120)},
        },
        camera=(82.0, 12.0),
        start_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "lumbar": 0,
                "hip_l": 4, "hip_add_l": -3, "hip_rot_l": 0, "knee_l": 4, "ankle_l": 20, "mtp_angle_l": -32,
                "hip_r": 4, "hip_add_r": -3, "hip_rot_r": 0, "knee_r": 4, "ankle_r": 20, "mtp_angle_r": -32,
                "elv": 82, "shoulder": 74, "shoulder_rot": 0, "elbow": 6, "pro_sup": 75, "wrist_flex": -52,
            },
            pelvis_pos_r=(0.0, 0.39, -0.02),
            pelvis_deg=(68.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 0.0, 0.44),
            hand_pos_r_r=(-0.24, 0.0, 0.44),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        mid_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "lumbar": -2,
                "hip_l": 4, "hip_add_l": -3, "hip_rot_l": 0, "knee_l": 4, "ankle_l": 20, "mtp_angle_l": -32,
                "hip_r": 68, "hip_add_r": -3, "hip_rot_r": 0, "knee_r": 104, "ankle_r": 22, "mtp_angle_r": 0,
                "elv": 82, "shoulder": 74, "shoulder_rot": 0, "elbow": 6, "pro_sup": 75, "wrist_flex": -52,
            },
            pelvis_pos_r=(0.0, 0.41, -0.02),
            pelvis_deg=(66.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 0.0, 0.44),
            hand_pos_r_r=(-0.24, 0.0, 0.44),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "lumbar": -4,
                "hip_l": 4, "hip_add_l": -3, "hip_rot_l": 0, "knee_l": 4, "ankle_l": 20, "mtp_angle_l": -32,
                "hip_r": 124, "hip_add_r": -3, "hip_rot_r": 0, "knee_r": 122, "ankle_r": 22, "mtp_angle_r": 0,
                "elv": 82, "shoulder": 74, "shoulder_rot": 0, "elbow": 6, "pro_sup": 75, "wrist_flex": -52,
            },
            pelvis_pos_r=(0.0, 0.42, -0.02),
            pelvis_deg=(65.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 0.0, 0.44),
            hand_pos_r_r=(-0.24, 0.0, 0.44),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=1.95, symmetric=False, track_pelvis_z=True,
                    hand_track_w=16.0, pelvis_rot_w=38.0,
                    stiff_joints=("hip_l", "hip_r", "hip_rot_r", "knee_l", "knee_r", "ankle_r", "lumbar", "lumbar_lat", "lumbar_rot", "elbow"),
                ),
            ),
        ),
    ),
    # --- crunches_extra ---
    # 1. Standing Cable Crunch: hips locked upright, pure spinal flexion rounding upper back to ~45-50 deg
    MovementTemplate(
        ez_id="cableCrunch",
        name="Cable Crunch",
        stance="standing_bilateral",
        muscles=("Rectus Abdominis",),
        form={
            "lumbar": (-28, 12),
            **SQUARE,
            **KNEES_OVER_TOES,
            **NEUTRAL_WRIST,
            "neck": (-20, 22),
            "hip": (-5, 22),
            "knee": (0, 25),
            "elbow": (88, 142),
        },
        reach={"start": {"flex_extension": (-2, 12), "hip": (-5, 18)}, "end": {"flex_extension": (-28, -22), "hip": (-5, 20)}},
        camera=(62.0, 14.0),
        start_pose=PoseIntent(
            joints={
                "neck": -10, "lumbar": 6, "hip": 8, "hip_add": -4, "hip_rot": 0, "knee": 12, "ankle": -6,
                "elv": 74, "shoulder": 84, "shoulder_rot": -10, "elbow": 118, "pro_sup": 70, "wrist_flex": 0,
            },
            pelvis_pos_r=(0.0, 0.92, -0.01),
            pelvis_deg=(4.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": 14, "lumbar": -27, "hip": 10, "hip_add": -4, "hip_rot": 0, "knee": 14, "ankle": -6,
                "elv": 74, "shoulder": 84, "shoulder_rot": -10, "elbow": 118, "pro_sup": 70, "wrist_flex": 0,
            },
            pelvis_pos_r=(0.0, 0.91, -0.02),
            pelvis_deg=(4.0, 0.0, 0.0),
            palm_dir_r=(0.0, -0.6, 0.8),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="cable", mass_kg=5.0, grip="pronated", cable_anchor_r=(0.0, 2.18, 0.42), attachment="lat_bar",
                ),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.0, com_w=68.0, pelvis_rot_w=36.0,
                    stiff_joints=("knee", "hip", "lumbar", "neck", "elv", "shoulder", "elbow"), soft_joints=("ankle",),
                ),
            ),
        ),
    ),
    # 2. Kneeling Cable Crunch: rope held beside temples facing high pulley, curling ribs toward pelvis
    MovementTemplate(
        ez_id="crunch",
        name="Crunch",
        stance="floor_kneeling_crunch",
        muscles=("Rectus Abdominis",),
        form={
            "lumbar": (-28, 10),
            **SQUARE,
            **NEUTRAL_WRIST,
            "neck": (-20, 5),
            "hip": (35, 85),
            "hip_add": (-10, 6),
            "hip_rot": (-15, 15),
            "elbow": (85, 138),
        },
        reach={"start": {"flex_extension": (-6, 10), "hip": (35, 75)}, "end": {"flex_extension": (-28, -16), "hip": (45, 85)}},
        camera=(68.0, 14.0),
        start_pose=PoseIntent(
            joints={
                "neck": -12, "lumbar": 2, "hip": 62, "hip_add": -3, "hip_rot": 0, "knee": 110, "ankle": -24,
                "mtp_angle_l": -24, "mtp_angle_r": -24,
                "elv": 72, "shoulder": 88, "shoulder_rot": -6, "elbow": 116, "pro_sup": 15, "wrist_flex": 0,
            },
            pelvis_pos_r=(0.0, 0.44, -0.48),
            pelvis_deg=(18.0, 0.0, 0.0),
            hand_pos_l_r=(0.11, 1.00, -0.22),
            hand_pos_r_r=(-0.11, 1.00, -0.22),
            palm_dir_r=(-1.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": -6, "lumbar": -26, "hip": 70, "hip_add": -3, "hip_rot": 0, "knee": 110, "ankle": -24,
                "mtp_angle_l": -24, "mtp_angle_r": -24,
                "elv": 72, "shoulder": 88, "shoulder_rot": -6, "elbow": 116, "pro_sup": 15, "wrist_flex": 0,
            },
            pelvis_pos_r=(0.0, 0.42, -0.50),
            pelvis_deg=(28.0, 0.0, 0.0),
            palm_dir_r=(-1.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="cable", mass_kg=12.0, grip="neutral", cable_anchor_r=(0.0, 2.08, 0.46), attachment="rope",
                ),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.0, pelvis_rot_w=32.0,
                    stiff_joints=("hip", "knee", "lumbar", "elv", "shoulder", "shoulder_rot", "elbow", "neck"),
                ),
            ),
        ),
    ),
    # 3. Crunch (Leverage Machine): seated on ab crunch machine, shins behind roller, handles pulled down by spinal flexion
    MovementTemplate(
        ez_id="crunch",
        name="Crunch",
        stance="seated_ab_crunch",
        muscles=("Rectus Abdominis",),
        form={
            "lumbar": (-28, 10),
            **SQUARE,
            **KNEES_OVER_TOES,
            **NEUTRAL_WRIST,
            "neck": (-20, 5),
            "hip": (70, 108),
            "elbow": (80, 132),
        },
        reach={"start": {"flex_extension": (-8, 10), "hip": (72, 96)}, "end": {"flex_extension": (-28, -15), "hip": (75, 108)}},
        camera=(54.0, 16.0),
        start_pose=PoseIntent(
            joints={
                "neck": -12, "lumbar": 2, "hip": 82, "hip_add": -6, "hip_rot": 0, "knee": 92, "ankle": 0,
                "elv": 72, "shoulder": 90, "shoulder_rot": -10, "elbow": 112, "pro_sup": 10, "wrist_flex": 0,
            },
            pelvis_pos_r=(0.0, 0.53, 0.0),
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 1.24, 0.02),
            hand_pos_r_r=(-0.24, 1.24, 0.02),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": -6, "lumbar": -25, "hip": 88, "hip_add": -6, "hip_rot": 0, "knee": 92, "ankle": 0,
                "elv": 72, "shoulder": 90, "shoulder_rot": -10, "elbow": 112, "pro_sup": 10, "wrist_flex": 0,
            },
            pelvis_pos_r=(0.0, 0.53, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 0.96, 0.415),
            hand_pos_r_r=(-0.24, 0.96, 0.415),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="machine", machine_kind="ab_crunch", mass_kg=24.0, grip="neutral",
                    load_target="hands", load_dir_r=(0.0, 0.65, -0.76),
                    lever_pivot_r=(0.28, 0.72, -0.05), lever_axis_r=(1.0, 0.0, 0.0),
                ),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.0, hand_track_w=36.0, pelvis_rot_w=28.0,
                    stiff_joints=("hip", "knee", "lumbar", "elv", "shoulder", "shoulder_rot", "elbow", "neck"),
                ),
            ),
        ),
    ),
    # 4. Decline Crunch (Bodyweight): supine on -12 deg decline bench, shins hooked, curling upper back off pad
    MovementTemplate(
        ez_id="declineCrunch",
        name="Decline Crunch",
        stance="decline_crunch_bench",
        muscles=("Rectus Abdominis",),
        form={
            "lumbar": (-28, 8),
            **SQUARE,
            **KNEES_OVER_TOES,
            "hip": (8, 52),
            "knee": (80, 112),
            "elbow": (120, 150),
            "wrist_flex": (-45, -15),
        },
        reach={"start": {"flex_extension": (-6, 8), "hip": (10, 32)}, "end": {"flex_extension": (-28, -16), "hip": (10, 32)}},
        camera=(56.0, 20.0),
        start_pose=PoseIntent(
            joints={
                "hip": 16, "hip_add": -16, "hip_rot": 0, "knee": 96, "ankle": 0,
                "lumbar": 0, "elv": -5, "shoulder": 95, "shoulder_rot": -75,
                "elbow": 146, "pro_sup": 55, "wrist_flex": -39, "wrist_dev": 20,
            },
            pelvis_pos_r=(0.0, 0.60, 0.22),
            pelvis_deg=(-102.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "hip": 16, "hip_add": -16, "hip_rot": 0, "knee": 96, "ankle": 0,
                "lumbar": -24, "elv": -5, "shoulder": 95, "shoulder_rot": -75,
                "elbow": 146, "pro_sup": 55, "wrist_flex": -39, "wrist_dev": 20,
            },
            pelvis_pos_r=(0.0, 0.60, 0.22),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.4, pelvis_rot_w=28.0,
                    stiff_joints=("hip", "knee", "lumbar", "neck", "elv", "shoulder", "shoulder_rot", "elbow", "pro_sup", "wrist_flex", "wrist_dev"),
                ),
            ),
        ),
    ),
    # 5 & 6. Reverse Crunch (Bodyweight + Low-Pulley Cable): supine, palms at sides, curling pelvis off floor
    MovementTemplate(
        ez_id="reverseCrunch",
        name="Reverse Crunch",
        stance="floor_reverse_crunch",
        muscles=("Rectus Abdominis",),
        form={
            "lumbar": (-28, 4),
            **SQUARE,
            "neck": (-20, 0),
            "hip": (72, 128),
            "hip_add": (-8, 4),
            "hip_rot": (-12, 12),
            "knee": (76, 108),
            "elbow": (0, 25),
        },
        reach={
            "start": {"flex_extension": (-10, 4), "hip": (75, 102), "knee": (78, 105)},
            "end": {"flex_extension": (-28, -16), "hip": (92, 126), "knee": (78, 105)},
        },
        lockout_hands_under="free",
        camera=(82.0, 12.0),
        start_pose=PoseIntent(
            joints={
                "hip": 88, "hip_add": -2, "hip_rot": 0, "knee": 92, "ankle": -10,
                "neck": -15, "lumbar": 0, "elv": 10, "shoulder": 14, "shoulder_rot": 0,
                "elbow": 8, "pro_sup": 70,
            },
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.26, 0.02, -0.02),
            hand_pos_r_r=(-0.26, 0.02, -0.02),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "hip": 108, "hip_add": -2, "hip_rot": 0, "knee": 92, "ankle": -10,
                "neck": -15, "lumbar": -26, "elv": 10, "shoulder": 14, "shoulder_rot": 0,
                "elbow": 8, "pro_sup": 70,
            },
            pelvis_pos_r=(0.0, 0.26, -0.05),
            pelvis_deg=(-120.0, 0.0, 0.0),
            hand_pos_l_r=(0.26, 0.02, -0.02),
            hand_pos_r_r=(-0.26, 0.02, -0.02),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.0, track_pelvis_z=True, pelvis_rot_w=34.0,
                    stiff_joints=("hip", "hip_add", "hip_rot", "knee", "lumbar", "lumbar_lat", "lumbar_rot", "neck", "elv", "shoulder", "elbow"),
                ),
            ),
            VariantSpec(
                implement=ImplementSpec(
                    kind="cable", mass_kg=6.0, sides="both", grip="pronated",
                    cable_anchor_r=(0.0, 0.22, 1.38), attachment="ankle_cuff",
                ),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.0, track_pelvis_z=True, pelvis_rot_w=34.0,
                    stiff_joints=("hip", "hip_add", "hip_rot", "knee", "lumbar", "lumbar_lat", "lumbar_rot", "neck", "elv", "shoulder", "elbow"),
                ),
            ),
        ),
    ),
    # --- advanced_abs ---
    # 1. Dragon Flag: supine on flat bench anchored by upper back and behind-head hands, lowering rigid body from candlestick
    MovementTemplate(
        ez_id="dragonFlag",
        name="Dragon Flag",
        stance="dragon_flag_bench",
        muscles=("Rectus Abdominis",),
        form={
            "lumbar": (-24, 6),
            **SQUARE,
            "neck": (-15, 25),
            "hip": (-8, 20),
            "knee": (0, 14),
            "hip_add": (-6, 4),
            "hip_rot": (-10, 10),
        },
        reach={
            "start": {"hip": (-8, 20), "knee": (0, 14), "flex_extension": (-24, -4)},
            "end": {"hip": (-8, 20), "knee": (0, 14), "flex_extension": (-12, 6)},
        },
        camera=(76.0, 14.0),
        start_pose=PoseIntent(
            joints={
                "neck": 14.0, "lumbar": -14.0, "hip": 4.0, "hip_add": -2.0, "hip_rot": 0.0,
                "knee": 4.0, "ankle": -18.0, "elv": 72.0, "shoulder": 140.0, "shoulder_rot": 0.0,
                "elbow": 108.0, "pro_sup": -68.0, "wrist_flex": 0.0,
            },
            pelvis_pos_r=(0.0, 0.80, -0.14),
            pelvis_deg=(-160.0, 0.0, 0.0),
            hand_pos_l_r=(0.162, 0.405, -0.636),
            hand_pos_r_r=(-0.162, 0.405, -0.636),
            palm_dir_r=(0.0, -0.25, 0.97),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": 6.0, "lumbar": -2.0, "hip": 4.0, "hip_add": -2.0, "hip_rot": 0.0,
                "knee": 4.0, "ankle": -18.0, "elv": 72.0, "shoulder": 140.0, "shoulder_rot": 0.0,
                "elbow": 108.0, "pro_sup": -68.0, "wrist_flex": 0.0,
            },
            pelvis_pos_r=(0.0, 0.54, 0.05),
            pelvis_deg=(-106.0, 0.0, 0.0),
            hand_pos_l_r=(0.162, 0.405, -0.636),
            hand_pos_r_r=(-0.162, 0.405, -0.636),
            palm_dir_r=(0.0, -0.25, 0.97),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="supinated"),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.4, pelvis_rot_w=60.0, track_pelvis_z=True,
                    stiff_joints=("hip", "hip_add", "hip_rot", "knee", "lumbar", "lumbar_lat", "lumbar_rot", "neck", "shoulder", "elbow", "pro_sup"),
                ),
            ),
        ),
    ),
    # 2. Kneeling Ring Ab Rollout: kneeling under low rings, extending forward on swinging straps into overhead anti-extension
    MovementTemplate(
        ez_id="kneelingRingAbRollout",
        name="Kneeling Ring Ab Rollout",
        stance="kneeling_rings",
        muscles=("Rectus Abdominis",),
        form={
            "lumbar": (-16, 6),
            **SQUARE,
            "neck": (-20, 0),
            "elbow": (0, 22),
            "wrist_flex": (-25, 25),
            "hip_add": (-8, 6),
            "hip_rot": (-12, 12),
        },
        reach={
            "start": {"hip": (24, 65), "shoulder_elv": (24, 65), "elbow": (0, 22)},
            "end": {"hip": (0, 32), "shoulder_elv": (118, 162), "elbow": (0, 22)},
        },
        camera=(74.0, 14.0),
        start_pose=PoseIntent(
            joints={
                "neck": -16.0, "lumbar": -4.0, "hip": 44.0, "hip_add": -2.0, "hip_rot": 0.0,
                "knee": 96.0, "ankle": 14.0, "mtp_angle_l": -28.0, "mtp_angle_r": -28.0,
                "elv": 72.0, "shoulder": 38.0, "shoulder_rot": 0.0, "elbow": 6.0, "pro_sup": 75.0, "wrist_flex": 0.0,
            },
            pelvis_pos_r=(0.0, 0.48, -0.35),
            pelvis_deg=(34.0, 0.0, 0.0),
            hand_pos_l_r=(0.23, 0.40, 0.0),
            hand_pos_r_r=(-0.23, 0.40, 0.0),
            palm_dir_r=(0.0, -0.5, -0.866),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": -16.0, "lumbar": -6.0, "hip": 12.0, "hip_add": -2.0, "hip_rot": 0.0,
                "knee": 76.0, "ankle": 14.0, "mtp_angle_l": -28.0, "mtp_angle_r": -28.0,
                "elv": 82.0, "shoulder": 142.0, "shoulder_rot": 0.0, "elbow": 6.0, "pro_sup": 75.0, "wrist_flex": 0.0,
            },
            pelvis_pos_r=(0.0, 0.29, -0.04),
            pelvis_deg=(82.0, 0.0, 0.0),
            hand_pos_l_r=(0.23, 0.56, 0.88),
            hand_pos_r_r=(-0.23, 0.56, 0.88),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.1, com_w=0.0, hand_track_w=28.0, pelvis_rot_w=42.0,
                    stiff_joints=("neck", "lumbar", "lumbar_lat", "lumbar_rot", "hip", "hip_add", "hip_rot", "knee", "ankle", "shoulder", "elbow"),
                ),
            ),
        ),
    ),
    # 3. Ring Ab Rollout: standing on toes holding waist-height rings, leaning into inclined plank with arms overhead
    MovementTemplate(
        ez_id="ringAbRollout",
        name="Ring Ab Rollout",
        stance="standing_rings",
        muscles=("Rectus Abdominis",),
        form={
            "lumbar": (-14, 6),
            **SQUARE,
            "neck": (-20, 0),
            "hip": (-5, 18),
            "knee": (0, 14),
            "elbow": (0, 20),
            "wrist_flex": (-25, 25),
            "hip_add": (-8, 4),
            "hip_rot": (-12, 12),
        },
        reach={
            "start": {"shoulder_elv": (10, 45), "hip": (-5, 18), "knee": (0, 14), "elbow": (0, 20)},
            "end": {"shoulder_elv": (125, 168), "hip": (-5, 18), "knee": (0, 14), "elbow": (0, 20)},
        },
        camera=(74.0, 12.0),
        start_pose=PoseIntent(
            joints={
                "neck": -16.0, "lumbar": -2.0, "hip": 4.0, "hip_add": -2.0, "hip_rot": 0.0,
                "knee": 4.0, "ankle": 12.0, "mtp_angle_l": -26.0, "mtp_angle_r": -26.0,
                "elv": 72.0, "shoulder": 24.0, "shoulder_rot": 0.0, "elbow": 6.0, "pro_sup": 75.0, "wrist_flex": 0.0,
            },
            pelvis_pos_r=(0.0, 0.94, -0.18),
            pelvis_deg=(10.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 0.90, 0.0),
            hand_pos_r_r=(-0.24, 0.90, 0.0),
            palm_dir_r=(0.0, -0.3, -0.95),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": -16.0, "lumbar": -4.0, "hip": 4.0, "hip_add": -2.0, "hip_rot": 0.0,
                "knee": 4.0, "ankle": 28.0, "mtp_angle_l": -34.0, "mtp_angle_r": -34.0,
                "elv": 82.0, "shoulder": 148.0, "shoulder_rot": 0.0, "elbow": 6.0, "pro_sup": 75.0, "wrist_flex": 0.0,
            },
            pelvis_pos_r=(0.0, 0.72, 0.36),
            pelvis_deg=(50.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 1.32, 1.04),
            hand_pos_r_r=(-0.24, 1.32, 1.04),
            palm_dir_r=(0.0, -0.85, 0.52),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.1, com_w=0.0, hand_track_w=28.0, pelvis_rot_w=42.0,
                    stiff_joints=("neck", "lumbar", "lumbar_lat", "lumbar_rot", "hip", "hip_add", "hip_rot", "knee", "shoulder", "elbow"),
                ),
            ),
        ),
    ),
    # 4. Knees to Elbows: hanging from pull-up bar -> lat lean-back + pelvic curl driving flexed knees to elbows
    MovementTemplate(
        ez_id="kneestoElbows",
        name="Knees to Elbows",
        stance="hanging_bar",
        muscles=("Rectus Abdominis",),
        form={
            **SQUARE,
            **NEUTRAL_NECK,
            **NEUTRAL_WRIST,
            "elbow": (0, 22),
            "lumbar": (-28, 6),
            "hip_add": (-6, 4),
            "hip_rot": (-12, 12),
        },
        reach={
            "start": {"hip": (-5, 20), "knee": (0, 25), "elbow": (0, 20)},
            "end": {"hip": (105, 132), "knee": (100, 126), "flex_extension": (-28, -10)},
        },
        camera=(56.0, 12.0),
        start_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "elv": 45.0, "shoulder": 164.0, "shoulder_rot": -12.0,
                "elbow": 8.0, "pro_sup": 72.0, "hip": 4.0, "knee": 10.0, "ankle": -14.0, "lumbar": 0.0,
            },
            pelvis_pos_r=(0.0, 1.24, -0.02),
            pelvis_deg=(-2.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        mid_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "elv": 48.0, "shoulder": 144.0, "shoulder_rot": -10.0,
                "elbow": 8.0, "pro_sup": 72.0, "hip": 92.0, "knee": 92.0, "ankle": -16.0, "lumbar": -12.0,
            },
            pelvis_pos_r=(0.0, 1.28, -0.05),
            pelvis_deg=(-18.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "elv": 52.0, "shoulder": 108.0, "shoulder_rot": -10.0,
                "elbow": 8.0, "pro_sup": 72.0, "hip": 124.0, "knee": 120.0, "ankle": -18.0, "lumbar": -24.0,
            },
            pelvis_pos_r=(0.0, 1.38, -0.07),
            pelvis_deg=(-46.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.28),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.8, com_w=34.0, pelvis_rot_w=38.0,
                    stiff_joints=("hip", "hip_add", "knee", "elbow", "shoulder", "lumbar"),
                ),
            ),
        ),
    ),
    # 5. Toes to Bar: hanging from pull-up bar -> lat lean-back + pelvic curl raising straight legs until toes reach bar
    MovementTemplate(
        ez_id="toesToBar",
        name="Toes To Bar",
        stance="hanging_bar",
        muscles=("Rectus Abdominis",),
        form={
            **SQUARE,
            **NEUTRAL_NECK,
            **NEUTRAL_WRIST,
            "elbow": (0, 22),
            "knee": (0, 22),
            "lumbar": (-28, 6),
            "hip_add": (-6, 4),
            "hip_rot": (-12, 12),
        },
        reach={
            "start": {"hip": (-5, 20), "knee": (0, 18), "elbow": (0, 20)},
            "end": {"hip": (105, 132), "knee": (0, 22), "flex_extension": (-28, -12)},
        },
        camera=(56.0, 12.0),
        start_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "elv": 45.0, "shoulder": 164.0, "shoulder_rot": -12.0,
                "elbow": 8.0, "pro_sup": 72.0, "hip": 4.0, "knee": 8.0, "ankle": -14.0, "lumbar": 0.0,
            },
            pelvis_pos_r=(0.0, 1.24, -0.02),
            pelvis_deg=(-2.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        mid_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "elv": 48.0, "shoulder": 144.0, "shoulder_rot": -10.0,
                "elbow": 8.0, "pro_sup": 72.0, "hip": 88.0, "knee": 8.0, "ankle": -14.0, "lumbar": -12.0,
            },
            pelvis_pos_r=(0.0, 1.28, -0.05),
            pelvis_deg=(-20.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "elv": 52.0, "shoulder": 110.0, "shoulder_rot": -10.0,
                "elbow": 8.0, "pro_sup": 72.0, "hip": 124.0, "knee": 8.0, "ankle": -14.0, "lumbar": -26.0,
            },
            pelvis_pos_r=(0.0, 1.40, -0.07),
            pelvis_deg=(-48.0, 0.0, 0.0),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.28),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.8, com_w=34.0, pelvis_rot_w=38.0,
                    stiff_joints=("hip", "hip_add", "knee", "elbow", "shoulder", "lumbar"),
                ),
            ),
        ),
    ),
    # --- side_core ---
    # 1. Russian Twist (Bodyweight): seated V-sit on floor with knees bent, rotating torso deeply side to side
    MovementTemplate(
        ez_id="russianTwist",
        name="Russian Twist",
        stance="floor_russian_twist",
        muscles=("Obliques",),
        form={**NEUTRAL_WRIST, "neck": (-26, 16), "lumbar": (-16, 6), "lumbar_lat": (-16, 16), "lumbar_rot": (-45, 45), "hip": (64, 105), "knee": (72, 115), "elbow": (95, 142)},
        reach={"start": {"lumbar_rot": (-45, -32)}, "end": {"lumbar_rot": (32, 45)}},
        camera=(32.0, 22.0),
        start_pose=PoseIntent(
            joints={
                "neck": -10, "hip": 66, "hip_add": -8, "knee": 74, "ankle": 6, "lumbar": -4, "lumbar_rot": -38,
                "elv": 64, "shoulder": 38, "shoulder_rot": 50, "elbow": 120, "pro_sup": 0,
            },
            pelvis_pos_r=(0.0, 0.05, 0.0),
            pelvis_deg=(-6.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": -10, "hip": 66, "hip_add": -8, "knee": 74, "ankle": 6, "lumbar": -4, "lumbar_rot": 34,
                "elv": 64, "shoulder": 38, "shoulder_rot": 50, "elbow": 120, "pro_sup": 0,
            },
            pelvis_pos_r=(0.0, 0.05, 0.0),
            pelvis_deg=(-6.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.2, symmetric=False, hand_track_w=0.0, pelvis_rot_w=55.0, stiff_joints=("hip", "knee", "lumbar", "lumbar_lat", "lumbar_rot", "neck", "shoulder", "elv", "elbow")),
            ),
        ),
    ),
    # 2. Russian Twist (Dumbbell): seated V-sit sweeping dumbbell deeply across ribs from side to side
    MovementTemplate(
        ez_id="russianTwist",
        name="Russian Twist",
        stance="floor_russian_twist",
        muscles=("Obliques",),
        form={**NEUTRAL_WRIST, "neck": (-26, 16), "lumbar": (-16, 6), "lumbar_lat": (-20, 20), "lumbar_rot": (-45, 45), "hip": (64, 105), "knee": (72, 115), "elbow": (36, 115)},
        reach={"start": {"lumbar_rot": (-45, -28)}, "end": {"lumbar_rot": (28, 45)}},
        camera=(32.0, 22.0),
        start_pose=PoseIntent(
            joints={"neck": -10, "hip": 70, "hip_add": -8, "knee": 78, "ankle": 6, "lumbar": -10, "lumbar_rot": -36, "elv_l": 64, "elv_r": 82, "shoulder": 58, "shoulder_rot": 4, "elbow": 54, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.05, 0.0),
            pelvis_deg=(-14.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": -10, "hip": 70, "hip_add": -8, "knee": 78, "ankle": 6, "lumbar": -10, "lumbar_rot": 36, "elv_l": 82, "elv_r": 64, "shoulder": 58, "shoulder_rot": 4, "elbow": 54, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.05, 0.0),
            pelvis_deg=(-14.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=3.0, sides="goblet", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.6, symmetric=False, hand_track_w=0.0, pelvis_rot_w=55.0, stiff_joints=("hip", "knee", "lumbar", "lumbar_lat", "lumbar_rot", "neck", "shoulder", "elv", "elbow")),
            ),
        ),
    ),
    # 3. Russian Twist (Cable): supine tabletop on stability ball, rotating straight arms across chest against side cable
    MovementTemplate(
        ez_id="russianTwist",
        name="Russian Twist",
        stance="stability_ball_supine",
        muscles=("Obliques",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES, "lumbar": (-10, 10), "lumbar_lat": (-10, 10), "lumbar_rot": (-42, 42), "hip": (-10, 25), "knee": (55, 110), "elbow": (0, 24)},
        reach={"start": {"lumbar_rot": (-42, -12)}, "end": {"lumbar_rot": (12, 42)}},
        camera=(-48.0, 22.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 10, "hip_add": -8, "knee": 84, "ankle": 0, "lumbar": 0, "lumbar_rot": -26, "elv": 82, "shoulder": 84, "shoulder_rot": 18, "elbow": 15, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.50, 0.16),
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(-0.18, 1.24, -0.14),
            hand_pos_r_r=(-0.24, 1.24, -0.14),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 10, "hip_add": -8, "knee": 84, "ankle": 0, "lumbar": 0, "lumbar_rot": 26, "elv": 82, "shoulder": 84, "shoulder_rot": 18, "elbow": 15, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.50, 0.16),
            pelvis_deg=(-90.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 1.24, -0.14),
            hand_pos_r_r=(0.18, 1.24, -0.14),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=3.0, sides="two_hand", grip="neutral", cable_anchor_r=(-0.92, 1.38, -0.44), attachment="handle"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.6, symmetric=False, hand_track_w=24.0, pelvis_rot_w=60.0, stiff_joints=("hip", "hip_rot", "knee", "lumbar", "lumbar_lat", "lumbar_rot", "shoulder", "elv", "elbow")),
            ),
        ),
    ),
    # 4. Side Bend (Cable): standing sideways to low right-side pulley, bending laterally against tension
    MovementTemplate(
        ez_id="sideBend",
        name="Side Bend",
        stance="standing_bilateral",
        muscles=("Obliques",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES, "lumbar": (-4, 8), "lumbar_lat": (-22, 25), "lumbar_rot": (-6, 6), "hip": (-5, 12), "knee": (0, 14), "elbow_r": (0, 14)},
        reach={"start": {"lumbar_lat": (12, 25)}, "end": {"lumbar_lat": (-20, 2)}},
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
                "neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "lumbar": 0, "lumbar_lat": -12, "lumbar_rot": 0,
                "elv_r": 10, "shoulder_r": 18, "shoulder_rot_r": 0, "elbow_r": 6, "pro_sup_r": 0,
                "elv_l": -14, "shoulder_l": 28, "shoulder_rot_l": 46, "elbow_l": 88,
            },
            pelvis_deg=(0.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="cable", mass_kg=8.0, sides="right", grip="neutral", cable_anchor_r=(-0.50, 0.20, 0.14), attachment="handle"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, com_w=72.0, pelvis_rot_w=40.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "lumbar_rot", "elbow_r", "shoulder_r"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 5. Side Bend (Dumbbell): standing upright with single dumbbell at right side, bending laterally
    MovementTemplate(
        ez_id="sideBend",
        name="Side Bend",
        stance="standing_bilateral",
        muscles=("Obliques",),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES, "lumbar": (-4, 8), "lumbar_lat": (-22, 25), "lumbar_rot": (-6, 6), "hip": (-5, 12), "knee": (0, 14), "elbow_r": (0, 18)},
        reach={"start": {"lumbar_lat": (12, 25)}, "end": {"lumbar_lat": (-20, 0)}},
        camera=(-24.0, 14.0),
        start_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "lumbar": 0, "lumbar_lat": 18, "lumbar_rot": 0,
                "elv_r": 10, "shoulder_r": 18, "shoulder_rot_r": 0, "elbow_r": 8, "pro_sup_r": 0,
                "elv_l": -14, "shoulder_l": 28, "shoulder_rot_l": 46, "elbow_l": 88,
            },
            pelvis_deg=(0.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "neck": NEUTRAL_NECK_DEG, "hip": 2, "knee": 4, "lumbar": 0, "lumbar_lat": -14, "lumbar_rot": 0,
                "elv_r": 10, "shoulder_r": 4, "shoulder_rot_r": 0, "elbow_r": 8, "pro_sup_r": 0,
                "elv_l": -14, "shoulder_l": 28, "shoulder_rot_l": 46, "elbow_l": 88,
            },
            pelvis_deg=(0.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=16.0, sides="right", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", symmetric=False, com_w=72.0, pelvis_rot_w=40.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "lumbar_rot", "elbow_r", "shoulder_r"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # --- floor_abs_extra ---
    # 1. Sit-Up (Bodyweight): supine bent knees with fingertips at temples -> curl torso upright onto sit bones
    MovementTemplate(
        ez_id="sitUp",
        name="Sit Up",
        stance="floor_situp",
        muscles=("Rectus Abdominis",),
        form={**SQUARE, "lumbar": (-26, 8), "hip": (40, 125), "knee": (75, 122), "neck": (-22, 24), "wrist_flex": (-45, -15)},
        reach={"start": {"hip": (40, 68)}, "end": {"hip": (85, 125), "lumbar": (-26, -5)}},
        camera=(56.0, 20.0),
        start_pose=PoseIntent(
            joints={"hip": 52, "knee": 96, "ankle": 6, "neck": -8, "lumbar": 0, "elv": -5, "shoulder": 95, "shoulder_rot": -75, "elbow": 149, "pro_sup": 55, "wrist_flex": -39, "wrist_dev": 20},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 106, "knee": 96, "ankle": 6, "neck": -8, "lumbar": -14, "elv": -5, "shoulder": 95, "shoulder_rot": -75, "elbow": 149, "pro_sup": 55, "wrist_flex": -39, "wrist_dev": 20},
            pelvis_pos_r=(0.0, 0.20, 0.08),
            pelvis_deg=(-35.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.4, pelvis_rot_w=38.0, stiff_joints=("hip", "knee", "lumbar", "neck", "elv", "shoulder", "shoulder_rot", "elbow", "wrist_flex", "wrist_dev")),
            ),
        ),
    ),
    # 2. V-Up (Bodyweight): supine long with straight legs and arms overhead -> simultaneous V-peak onto sit bones
    MovementTemplate(
        ez_id="vUp",
        name="V Up",
        stance="floor_vup_hold",
        muscles=("Rectus Abdominis",),
        form={**SQUARE, **NEUTRAL_WRIST, "lumbar": (-28, 8), "knee": (0, 28), "elbow": (0, 24), "neck": (-22, 38)},
        reach={"start": {"hip": (-5, 20)}, "end": {"hip": (55, 105), "lumbar": (-29, -5)}},
        camera=(64.0, 18.0),
        start_pose=PoseIntent(
            joints={"hip": 2, "hip_add": -4, "knee": 2, "ankle": -10, "lumbar": 0, "neck": -15, "elv": 80, "shoulder": 166, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.20, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 76, "hip_add": -4, "knee": 2, "ankle": -10, "lumbar": -20, "neck": -15, "elv": 80, "shoulder": 84, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.18, 0.0),
            pelvis_deg=(-42.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.9, com_w=48.0, track_pelvis_z=True, pelvis_rot_w=42.0, stiff_joints=("hip", "knee", "lumbar", "neck", "shoulder", "elbow")),
            ),
        ),
    ),
    # 3. V-Up (Dumbbell): supine long holding light dumbbells overhead -> simultaneous V-peak reaching toward feet
    MovementTemplate(
        ez_id="vUp",
        name="V Up",
        stance="floor_vup_hold",
        muscles=("Rectus Abdominis",),
        form={**SQUARE, **NEUTRAL_WRIST, "lumbar": (-28, 8), "knee": (0, 34), "elbow": (0, 30), "neck": (-22, 38)},
        reach={"start": {"hip": (-5, 20)}, "end": {"hip": (45, 105), "lumbar": (-29, -5)}},
        camera=(64.0, 18.0),
        start_pose=PoseIntent(
            joints={"hip": 2, "hip_add": -4, "knee": 2, "ankle": -10, "lumbar": 0, "neck": -15, "elv": 80, "shoulder": 156, "shoulder_rot": 0, "elbow": 8, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.20, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 76, "hip_add": -4, "knee": 2, "ankle": -10, "lumbar": -20, "neck": -15, "elv": 80, "shoulder": 84, "shoulder_rot": 0, "elbow": 8, "pro_sup": 75},
            pelvis_pos_r=(0.0, 0.18, 0.0),
            pelvis_deg=(-42.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=2.5, sides="both", grip="neutral"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.8, com_w=32.0, track_pelvis_z=True, pelvis_rot_w=38.0, stiff_joints=("hip", "knee", "lumbar", "neck", "shoulder", "elbow")),
            ),
        ),
    ),
    # 4. Jackknife Sit-Up (Bodyweight): supine long with arms overhead -> fold into V with soft knees reaching to shins
    MovementTemplate(
        ez_id="jackknifeSitUp",
        name="Jackknife Sit Up",
        stance="floor_vup_hold",
        muscles=("Rectus Abdominis",),
        form={**SQUARE, **NEUTRAL_WRIST, "lumbar": (-28, 8), "knee": (0, 48), "elbow": (0, 68), "neck": (-22, 36)},
        reach={"start": {"hip": (-5, 20)}, "end": {"hip": (55, 105), "knee": (12, 48), "elbow": (0, 38), "lumbar": (-29, -5)}},
        camera=(64.0, 18.0),
        start_pose=PoseIntent(
            joints={"hip": 2, "hip_add": -4, "knee": 4, "ankle": -10, "lumbar": 0, "neck": -15, "elv": 68, "shoulder": 158, "shoulder_rot": -10, "elbow": 46, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.20, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 76, "hip_add": -4, "knee": 24, "ankle": -10, "lumbar": -20, "neck": -15, "elv": 78, "shoulder": 78, "shoulder_rot": 0, "elbow": 6, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.16, 0.0),
            pelvis_deg=(-38.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.7, com_w=48.0, track_pelvis_z=True, pelvis_rot_w=38.0, stiff_joints=("hip", "knee", "lumbar", "neck", "elv", "shoulder", "elbow")),
            ),
        ),
    ),
    # 5. Dead Bug (Bodyweight): supine 90/90 tabletop with arms vertical -> contralateral leg and arm extension hover
    MovementTemplate(
        ez_id="deadBug",
        name="Dead Bug",
        stance="floor_supine_tabletop",
        muscles=("Rectus Abdominis",),
        form={**SQUARE, **NEUTRAL_WRIST, "lumbar": (-14, 4), "neck": (-20, 12), "elbow": (0, 22), "hip_r": (75, 105), "knee_r": (75, 105)},
        reach={
            "start": {"hip_l": (75, 105), "hip_r": (75, 105), "knee_l": (75, 105), "knee_r": (75, 105)},
            "end": {"hip_l": (8, 32), "knee_l": (0, 20), "shoulder_elv_r": (140, 178), "hip_r": (75, 105), "knee_r": (75, 105)},
        },
        camera=(62.0, 20.0),
        start_pose=PoseIntent(
            joints={
                "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "hip": 88, "hip_add": -6, "knee": 90, "ankle": -2,
                "elv": 80, "shoulder": 88, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0,
            },
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-94.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "lumbar": 0, "neck": NEUTRAL_NECK_DEG,
                "hip_l": 24, "knee_l": 6, "hip_r": 88, "knee_r": 90, "hip_add": -6, "ankle": -2,
                "elv": 80, "shoulder_l": 88, "shoulder_r": 152, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0,
            },
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-94.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(
                    mode="joint_drive", duration_s=2.4, symmetric=False, pelvis_rot_w=48.0,
                    stiff_joints=("hip", "hip_add", "knee", "lumbar", "lumbar_lat", "lumbar_rot", "neck", "elv", "shoulder", "elbow"),
                ),
            ),
        ),
    ),
    # 6. Hollow Body Hold (Bodyweight): flat lower back supine setup -> shallow banana hold on lower back
    MovementTemplate(
        ez_id="hollowBodyHold",
        name="Hollow Body Hold",
        stance="floor_vup_hollow",
        muscles=("Rectus Abdominis",),
        form={**SQUARE, **NEUTRAL_WRIST, "lumbar": (-28, 6), "knee": (0, 26), "elbow": (0, 20), "neck": (-22, 25)},
        reach={"start": {"hip": (-5, 12)}, "end": {"hip": (6, 40), "lumbar": (-28, -8), "knee": (0, 26)}},
        camera=(64.0, 16.0),
        start_pose=PoseIntent(
            joints={"hip": 2, "hip_add": -4, "knee": 4, "ankle": -14, "lumbar": -4, "neck": -12, "elv": 80, "shoulder": 166, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(-90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 32, "hip_add": -4, "knee": 2, "ankle": -18, "lumbar": -20, "neck": -10, "elv": 80, "shoulder": 158, "shoulder_rot": 0, "elbow": 8, "pro_sup": 0},
            pelvis_pos_r=(0.0, 0.14, 0.0),
            pelvis_deg=(-76.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.6, track_pelvis_z=True, pelvis_rot_w=44.0, stiff_joints=("hip", "knee", "lumbar", "neck", "shoulder", "elbow")),
            ),
        ),
    ),
    # --- reverse_plank ---
    MovementTemplate(
        ez_id="reversePlank",
        name="Reverse Plank",
        stance="floor_reverse_plank",
        muscles=("Gluteus Maximus", "Rectus Abdominis", "Erector Spinae"),
        # One straight line heels to shoulders: no sagging hips, no overarching, straight arms and legs, head level with the chest
        form={"lumbar": (-8, 8), **SQUARE, "neck": (-20, 10), "hip": (-15, 12), "hip_add": (-8, 6), "hip_rot": (-10, 10), "knee": (0, 8), "elbow": (0, 15)},
        reach={"start": {"elbow": (0, 15)}, "end": {"hip": (-15, 5)}},
        camera=(75.0, 12.0),
        start_pose=PoseIntent(
            joints={"hip": 12, "knee": 2, "ankle": 10, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 20, "shoulder": 40, "shoulder_rot": 0, "elbow": 6, "pro_sup": 80},
            pelvis_pos_r=(0.0, 0.30, 0.0),
            pelvis_deg=(-57.0, 0.0, 0.0),
            **HANDS,
        ),
        end_pose=PoseIntent(
            joints={"hip": -2, "knee": 2, "ankle": 10, "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": 20, "shoulder": 40, "shoulder_rot": 0, "elbow": 6, "pro_sup": 80},
            pelvis_pos_r=(0.0, 0.42, 0.0),
            pelvis_deg=(-63.0, 0.0, 0.0),
            **HANDS,
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=1.5, hand_track_w=16.0, pelvis_rot_w=28.0, stiff_joints=("knee", "hip", "lumbar", "lumbar_lat", "elbow")),
            ),
        ),
    ),
    # --- blocker_prone_bridge ---
    # 1-2. Superman (bodyweight + light overhead dumbbells): prone floor extension lifting chest, arms, and straight legs
    MovementTemplate(
        ez_id="superman",
        name="Superman",
        stance="floor_prone_lift",
        muscles=("Erector Spinae", "Gluteus Maximus"),
        form={
            "lumbar": (-4, 22),
            **SQUARE,
            **NEUTRAL_NECK,
            **NEUTRAL_WRIST,
            "hip": (-28, 10),
            "hip_add": (-8, 6),
            "hip_rot": (-12, 12),
            "knee": (0, 14),
            "elbow": (0, 22),
            "shoulder": (140, 180),
            "elv": (55, 105),
        },
        reach={
            "start": {"flex_extension": (-4, 6), "hip": (-6, 10), "shoulder_elv": (155, 180)},
            "end": {"flex_extension": (5, 22), "hip": (-24, -6), "shoulder_elv": (145, 180)},
        },
        camera=(72.0, 18.0),
        start_pose=PoseIntent(
            joints={
                "lumbar": 0, "hip": 0, "hip_add": -2, "hip_rot": 0, "knee": 4, "ankle": -26,
                "neck": NEUTRAL_NECK_DEG, "elv": 80, "shoulder": 172, "shoulder_rot": 0, "elbow": 10, "pro_sup": 60, "wrist_flex": 0, "wrist_dev": 5,
            },
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(90.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "lumbar": 12, "hip": -16, "hip_add": -2, "hip_rot": 0, "knee": 4, "ankle": -28,
                "neck": NEUTRAL_NECK_DEG, "elv": 80, "shoulder": 162, "shoulder_rot": 0, "elbow": 10, "pro_sup": 60, "wrist_flex": 0, "wrist_dev": 5,
            },
            pelvis_pos_r=(0.0, 0.12, 0.0),
            pelvis_deg=(90.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(mode="joint_drive", duration_s=2.35, pelvis_rot_w=18.0, stiff_joints=SUPERMAN_STIFF),
            ),
            VariantSpec(
                implement=ImplementSpec(kind="dumbbell", mass_kg=1.5, sides="both", grip="neutral"),
                start_override=PoseIntent(joints={"pro_sup": 10}),
                end_override=PoseIntent(joints={"shoulder": 160, "pro_sup": 10}, pelvis_deg=(92.0, 0.0, 0.0)),
                motion=MotionPlan(mode="joint_drive", duration_s=2.35, pelvis_rot_w=18.0, stiff_joints=SUPERMAN_STIFF),
            ),
        ),
    ),
    # 3. Glute Bridge March: bilateral elevated bridge -> single-leg knee drive keeping hips level
    MovementTemplate(
        ez_id="gluteBridgeMarch",
        name="Glute Bridge March",
        stance="floor_bridge_march_l",
        muscles=("Gluteus Maximus", "Rectus Abdominis"),
        form={
            "lumbar": (-10, 8),
            **SQUARE_UNILATERAL,
            "neck": (-20, 15),
            "hip_l": (-8, 24),
            "hip_add_l": (-10, 10),
            "hip_rot_l": (-18, 10),
            "knee_l": (72, 108),
            "hip_r": (-8, 105),
            "knee_r": (72, 118),
            "elbow": (0, 22),
        },
        reach={
            "start": {"hip_l": (-5, 20), "hip_r": (-5, 20), "knee_l": (75, 105), "knee_r": (75, 105)},
            "end": {"hip_l": (-5, 20), "knee_l": (75, 105), "hip_r": (70, 105), "knee_r": (75, 115)},
        },
        camera=(60.0, 18.0),
        start_pose=PoseIntent(
            joints={
                "hip_l": 4, "knee_l": 88, "ankle_l": 2, "hip_add_l": 0, "hip_rot_l": 0,
                "hip_r": 4, "knee_r": 88, "ankle_r": 2, "hip_add_r": 0, "hip_rot_r": 0,
                "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": -40, "shoulder": 26, "elbow": 12, "pro_sup": 80,
            },
            pelvis_pos_r=(0.0, 0.34, 0.04),
            pelvis_deg=(-68.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={
                "hip_l": 4, "knee_l": 88, "ankle_l": 2, "hip_add_l": 0, "hip_rot_l": 0,
                "hip_r": 86, "knee_r": 96, "ankle_r": 0, "hip_add_r": 0, "hip_rot_r": 0,
                "lumbar": 0, "neck": NEUTRAL_NECK_DEG, "elv": -40, "shoulder": 26, "elbow": 12, "pro_sup": 80,
            },
            pelvis_pos_r=(0.0, 0.34, 0.04),
            pelvis_deg=(-68.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight"),
                motion=MotionPlan(
                    mode="joint_drive",
                    symmetric=False,
                    track_pelvis_z=True,
                    pelvis_rot_w=36.0,
                    stiff_joints=("hip_l", "hip_r", "knee_l", "knee_r", "lumbar", "lumbar_lat", "lumbar_rot", "shoulder", "elv", "elbow", "pro_sup"),
                ),
            ),
        ),
    ),
    # --- blocker_inverted ---
    # 1. Crow Pose: deep squat with knees set on triceps -> shift forward onto palms, feet lifted
    MovementTemplate(
        ez_id="crowPose",
        name="Crow Pose",
        stance="floor_crow",
        muscles=("Anterior Deltoid", "Triceps Brachii", "Rectus Abdominis"),
        form={
            **SQUARE,
            "lumbar": (-26, 2),
            "neck": (-42, -10),
            "hip": (102, 122),
            "hip_add": (-28, -8),
            "hip_rot": (-36, 10),
            "knee": (85, 125),
            "elv": (45, 95),
            "wrist_flex": (-90, -50),
        },
        reach={
            "start": {"elbow": (25, 70)},
            "end": {"elbow": (35, 88), "hip": (105, 122), "knee": (95, 125)},
        },
        lockout_hands_under="free",
        camera=(78.0, 14.0),
        start_pose=PoseIntent(
            joints={
                "lumbar": -16, "neck": -26, "hip": 112, "hip_add": -14, "hip_rot": -10, "knee": 118, "ankle": 20,
                "elv": 68, "shoulder": 78, "shoulder_rot": 0, "elbow": 46, "pro_sup": 75, "wrist_flex": -76,
            },
            pelvis_pos_r=(0.0, 0.40, 0.01),
            pelvis_deg=(92.0, 0.0, 0.0),
            **CROW_HANDS,
        ),
        end_pose=PoseIntent(
            joints={
                "lumbar": -18, "neck": -26, "hip": 112, "hip_add": -14, "hip_rot": -10, "knee": 118, "ankle": 10,
                "elv": 72, "shoulder": 72, "shoulder_rot": 0, "elbow": 58, "pro_sup": 75, "wrist_flex": -68,
            },
            pelvis_pos_r=(0.0, 0.56, 0.06),
            pelvis_deg=(96.0, 0.0, 0.0),
            **CROW_HANDS,
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(
                    mode="joint_drive",
                    duration_s=2.0,
                    com_w=72.0,
                    pelvis_rot_w=120.0,
                    hand_track_w=16.0,
                    stiff_joints=("lumbar", "lumbar_lat", "hip", "hip_add", "hip_rot", "knee", "elbow", "shoulder", "elv"),
                ),
            ),
        ),
    ),
    # 2. Handstand: one-foot kick-up entry -> straight-line inverted handstand on palms only
    MovementTemplate(
        ez_id="handstand",
        name="Handstand",
        stance="floor_handstand_kick",
        muscles=("Anterior Deltoid", "Triceps Brachii", "Upper Trapezius", "Rectus Abdominis"),
        form={
            **SQUARE,
            "lumbar": (-10, 8),
            "neck": (-35, -10),
            "hip_add": (-12, 8),
            "hip_rot": (-10, 10),
            "elbow": (0, 22),
            "girdle_elv": (0, 31),
            "wrist_flex": (-90, -35),
        },
        reach={
            "start": {"hip_l": (70, 133), "hip_r": (-25, 25)},
            "end": {"elbow": (0, 18), "shoulder_elv": (160, 180), "hip": (-12, 12), "knee": (0, 14)},
        },
        lockout_hands_under="free",
        camera=(76.0, 12.0),
        start_pose=PoseIntent(
            joints={
                "lumbar": -2, "neck": -22,
                "hip_l": 112, "knee_l": 56, "ankle_l": 20, "hip_add_l": -2, "hip_rot_l": 0,
                "hip_r": -6, "knee_r": 4, "ankle_r": -20, "hip_add_r": -2, "hip_rot_r": 0,
                "elv": 82, "shoulder": 170, "shoulder_rot": 0, "elbow": 6, "pro_sup": 75, "wrist_flex": -78, "girdle_elv": 14,
            },
            pelvis_pos_r=(0.0, 0.94, 0.22),
            pelvis_deg=(172.0, 0.0, 0.0),
            **HANDSTAND_HANDS,
        ),
        end_pose=PoseIntent(
            joints={
                "lumbar": -2, "neck": -24,
                "hip_l": 0, "knee_l": 4, "ankle_l": -20, "hip_add_l": -2, "hip_rot_l": 0,
                "hip_r": 0, "knee_r": 4, "ankle_r": -20, "hip_add_r": -2, "hip_rot_r": 0,
                "elv": 84, "shoulder": 175, "shoulder_rot": 0, "elbow": 6, "pro_sup": 75, "wrist_flex": -82, "girdle_elv": 16,
            },
            pelvis_pos_r=(0.0, 1.15, 0.24),
            pelvis_deg=(180.0, 0.0, 0.0),
            **HANDSTAND_HANDS,
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(
                    mode="joint_drive",
                    symmetric=False,
                    duration_s=2.5,
                    com_w=76.0,
                    pelvis_rot_w=42.0,
                    hand_track_w=16.0,
                    stiff_joints=("lumbar", "lumbar_lat", "hip", "hip_add", "knee", "elbow", "shoulder", "elv", "girdle_elv"),
                ),
            ),
        ),
    ),
    # 3. Handstand Push-Up: locked-out stacked handstand -> controlled tripod descent to head near floor
    MovementTemplate(
        ez_id="handstandPushUp",
        name="Handstand Push Up",
        stance="floor_handstand",
        muscles=("Anterior Deltoid", "Triceps Brachii", "Upper Trapezius"),
        form={
            **SQUARE,
            "lumbar": (-10, 8),
            "neck": (-25, -10),
            "hip": (-12, 16),
            "hip_add": (-8, 6),
            "hip_rot": (-10, 10),
            "knee": (0, 14),
            "elv": (35, 95),
            "wrist_flex": (-90, -40),
        },
        reach={
            "start": {"elbow": (0, 20), "shoulder_elv": (160, 180)},
            "end": {"elbow": (88, 130)},
        },
        lockout_hands_under="free",
        camera=(76.0, 12.0),
        start_pose=PoseIntent(
            joints={
                "lumbar": -2, "neck": -20, "hip": 0, "hip_add": -2, "hip_rot": 0, "knee": 4, "ankle": -20,
                "elv": 82, "shoulder": 175, "shoulder_rot": 0, "elbow": 6, "pro_sup": 75, "wrist_flex": -82,
            },
            pelvis_pos_r=(0.0, 1.15, 0.24),
            pelvis_deg=(180.0, 0.0, 0.0),
            **HSPU_HANDS,
        ),
        end_pose=PoseIntent(
            joints={
                "lumbar": -2, "neck": -18, "hip": 2, "hip_add": -2, "hip_rot": 0, "knee": 4, "ankle": -20,
                "elv": 68, "shoulder": 112, "shoulder_rot": 0, "elbow": 112, "pro_sup": 75, "wrist_flex": -76,
            },
            pelvis_pos_r=(0.0, 0.88, 0.25),
            pelvis_deg=(175.0, 0.0, 0.0),
            **HSPU_HANDS,
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(
                    mode="joint_drive",
                    duration_s=2.1,
                    com_w=76.0,
                    pelvis_rot_w=46.0,
                    hand_track_w=16.0,
                    track_pelvis_z=True,
                    stiff_joints=("lumbar", "lumbar_lat", "hip", "knee", "elbow", "shoulder", "elv", "pro_sup"),
                ),
            ),
        ),
    ),
    # 4. Wall Handstand: one-foot kick-up entry -> straight-line inverted handstand with heels lightly on wall
    MovementTemplate(
        ez_id="wallHandstand",
        name="Wall Handstand",
        stance="wall_handstand",
        muscles=("Anterior Deltoid", "Triceps Brachii", "Upper Trapezius", "Rectus Abdominis"),
        form={
            **SQUARE,
            "lumbar": (-10, 8),
            "neck": (-38, -10),
            "hip_add": (-12, 8),
            "hip_rot": (-10, 10),
            "elbow": (0, 24),
            "girdle_elv": (0, 31),
            "wrist_flex": (-90, -35),
        },
        reach={
            "start": {"hip_l": (70, 133), "hip_r": (-25, 25)},
            "end": {"elbow": (0, 18), "shoulder_elv": (160, 180), "hip": (-12, 16), "knee": (0, 14)},
        },
        lockout_hands_under="free",
        camera=(108.0, 12.0),
        start_pose=PoseIntent(
            joints={
                "lumbar": -2, "neck": -22,
                "hip_l": 112, "knee_l": 56, "ankle_l": 20, "hip_add_l": -2, "hip_rot_l": 0,
                "hip_r": -6, "knee_r": 4, "ankle_r": -20, "hip_add_r": -2, "hip_rot_r": 0,
                "elv": 82, "shoulder": 170, "shoulder_rot": 0, "elbow": 6, "pro_sup": 75, "wrist_flex": -78, "girdle_elv": 14,
            },
            pelvis_pos_r=(0.0, 0.94, 0.06),
            pelvis_deg=(172.0, 0.0, 0.0),
            **WALL_HANDSTAND_HANDS,
        ),
        end_pose=PoseIntent(
            joints={
                "lumbar": -2, "neck": -22,
                "hip_l": 0, "knee_l": 4, "ankle_l": 0, "hip_add_l": -2, "hip_rot_l": 0,
                "hip_r": 0, "knee_r": 4, "ankle_r": 0, "hip_add_r": -2, "hip_rot_r": 0,
                "elv": 84, "shoulder": 175, "shoulder_rot": 0, "elbow": 6, "pro_sup": 75, "wrist_flex": -82, "girdle_elv": 16,
            },
            pelvis_pos_r=(0.0, 1.15, 0.175),
            pelvis_deg=(190.0, 0.0, 0.0),
            **WALL_HANDSTAND_HANDS,
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated"),
                motion=MotionPlan(
                    mode="joint_drive",
                    symmetric=False,
                    duration_s=2.5,
                    com_w=72.0,
                    pelvis_rot_w=42.0,
                    hand_track_w=16.0,
                    stiff_joints=("lumbar", "lumbar_lat", "hip", "hip_add", "knee", "elbow", "shoulder", "elv", "girdle_elv"),
                ),
            ),
        ),
    ),
    # 5. Muscle Up: pronated dead hang -> chest-to-bar pull & turnover -> locked-out bar dip support above bar
    MovementTemplate(
        ez_id="muscleUp",
        name="Muscle Up",
        stance="hanging_bar",
        muscles=("Latissimus Dorsi", "Pectoralis Major", "Triceps Brachii", "Biceps & Brachialis"),
        form={**DEAD_HANG, "lumbar": (-24, 14), "hip": (-28, 75), "knee": (0, 90), "wrist_flex": (-90, 35)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (0, 24), "shoulder_elv": (0, 32)}},
        camera=(44.0, 14.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "elv": 36, "shoulder": 162, "shoulder_rot": -16, "elbow": 8, "pro_sup": 72, "wrist_flex": 0, "hip": 2, "hip_add": 0, "hip_rot": 0, "knee": 6, "ankle": -18},
            pelvis_pos_r=(0.0, 1.32, 0.0),
            pelvis_deg=(-2.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.998, -0.02),
            palm_dir_r=(0.0, 0.10, 0.99),
        ),
        mid_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "lumbar": -10, "elv": -60, "shoulder": 22, "shoulder_rot": -10, "elbow": 105, "pro_sup": 72, "wrist_flex": -28, "hip": 28, "hip_add": 0, "hip_rot": 0, "knee": 18, "ankle": -18},
            pelvis_pos_r=(0.0, 2.08, -0.02),
            pelvis_deg=(22.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.86, 0.51),
            palm_dir_r=(0.0, -0.98, -0.20),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "lumbar": -8, "elv": -10, "shoulder": 28, "shoulder_rot": 0, "elbow": 6, "pro_sup": 72, "wrist_flex": -54, "hip": 16, "hip_add": 0, "hip_rot": 0, "knee": 6, "ankle": -18},
            pelvis_pos_r=(0.0, 2.44, -0.02),
            pelvis_deg=(20.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.90, 0.44),
            palm_dir_r=(0.0, -0.82, -0.57),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="bodyweight", grip="pronated", grip_offset=0.29),
                motion=MotionPlan(
                    mode="joint_drive",
                    duration_s=3.2,
                    track_pelvis_z=True,
                    com_w=92.0,
                    pelvis_rot_w=85.0,
                    stiff_joints=("knee", "hip", "hip_add", "hip_rot", "lumbar", "neck", "elbow", "shoulder", "elv"),
                ),
            ),
        ),
    ),
]
