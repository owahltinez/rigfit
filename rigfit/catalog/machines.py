"""Leverage and selectorized gym machine MovementTemplates."""

from __future__ import annotations

from rigfit.catalog.form_rules import (
    BENCH_SPINE,
    KNEES_OVER_TOES,
    LEG_PRESS_LOCKOUT,
    LOCKED_ELBOWS,
    LOCKED_KNEES,
    NEUTRAL_NECK,
    NEUTRAL_NECK_DEG,
    NEUTRAL_SPINE,
    NEUTRAL_WRIST,
    PULLDOWN_SEAT,
    SEATED_SPINE,
    SOFT_ELBOWS,
)
from rigfit.recipes import (
    ImplementSpec,
    MotionPlan,
    MovementTemplate,
    PoseIntent,
    VariantSpec,
)

MACHINE_TEMPLATES: list[MovementTemplate] = [
    # --- machines ---
    # 1. Leg Press (45-deg reclined sled — legs and footplate press along true 45-deg rail axis!)
    MovementTemplate(
        ez_id="legPress",
        name="Leg Press",
        stance="reclined_leg_press",
        muscles=("Quadriceps", "Gluteus Maximus", "Hamstrings"),
        form={**NEUTRAL_NECK, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "knee": (5, 120)},
        reach={"start": {"knee": (85, 105)}, "end": LEG_PRESS_LOCKOUT},
        camera=(62.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 118, "hip_add": -10, "knee": 98, "ankle": 14, "lumbar": 0, "elv": 18, "shoulder": 22, "elbow": 46},
            pelvis_deg=(-62.0, 0.0, 0.0),
            hand_pos_l_r=(0.34, 0.40, 0.08),
            hand_pos_r_r=(-0.34, 0.40, 0.08),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 94, "hip_add": -10, "knee": 10, "ankle": -10, "lumbar": 0, "elv": 18, "shoulder": 22, "elbow": 46},
            pelvis_deg=(-62.0, 0.0, 0.0),
            hand_pos_l_r=(0.34, 0.40, 0.08),
            hand_pos_r_r=(-0.34, 0.40, 0.08),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="leg_press", mass_kg=45.0, load_target="feet", load_dir_r=(0.0, -0.707, -0.707)),
                # The trunk and head stay square on the backrest, so the fists keep hold of the handles beside the seat
                motion=MotionPlan(mode="joint_drive", hand_track_w=14.0, pelvis_rot_w=32.0, stiff_joints=("knee", "hip", "ankle", "lumbar", "lumbar_lat", "lumbar_rot", "neck")),
            ),
        ),
    ),
    # 2. Seated Leg Press (horizontal seated footplate sled!)
    MovementTemplate(
        ez_id="seatedLegPress",
        name="Seated Leg Press",
        stance="seated_machine",
        muscles=("Quadriceps", "Gluteus Maximus"),
        form={**NEUTRAL_NECK, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "knee": (5, 120)},
        reach={"start": {"knee": (80, 105)}, "end": LEG_PRESS_LOCKOUT},
        camera=(62.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 114, "hip_add": -8, "knee": 92, "ankle": 10, "lumbar": 0, "elv": 14, "shoulder": 22, "elbow": 32, "pro_sup": 0},
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.30, 0.40, 0.06),
            hand_pos_r_r=(-0.30, 0.40, 0.06),
        ),
        end_pose=PoseIntent(
            # The sled rides above the seat: the knees extend to it while the hips stay flexed, so the thighs don't drive into the seat
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 104, "hip_add": -8, "knee": 12, "ankle": 0, "lumbar": 0, "elv": 14, "shoulder": 22, "elbow": 32, "pro_sup": 0},
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.30, 0.40, 0.06),
            hand_pos_r_r=(-0.30, 0.40, 0.06),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="seated_leg_press", mass_kg=35.0, load_target="feet", load_dir_r=(0.0, 0.0, -1.0)),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=32.0, stiff_joints=("knee", "hip", "ankle", "lumbar", "neck", "elv", "shoulder", "shoulder_rot", "elbow")),
            ),
        ),
    ),
    # 3. Calf Press on Leg Press (reclined straight-leg plantarflexion on 45-deg sled!)
    MovementTemplate(
        ez_id="calfPressOnLegPress",
        name="Calf Press on Leg Press",
        stance="reclined_leg_press",
        muscles=("Gastrocnemius", "Soleus"),
        form={**NEUTRAL_SPINE, "knee": (0, 15)},
        camera=(88.0, 10.0),
        start_pose=PoseIntent(
            joints={"hip": 94, "hip_add": -8, "knee": 10, "ankle": 12, "lumbar": 6, "elv": 18, "shoulder": 22, "elbow": 46},
            pelvis_deg=(-62.0, 0.0, 0.0),
            hand_pos_l_r=(0.34, 0.40, 0.08),
            hand_pos_r_r=(-0.34, 0.40, 0.08),
        ),
        end_pose=PoseIntent(
            joints={"hip": 94, "hip_add": -8, "knee": 10, "ankle": -26, "lumbar": 6, "elv": 18, "shoulder": 22, "elbow": 46},
            pelvis_deg=(-62.0, 0.0, 0.0),
            hand_pos_l_r=(0.34, 0.40, 0.08),
            hand_pos_r_r=(-0.34, 0.40, 0.08),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="calf_press", mass_kg=35.0, load_target="feet", load_dir_r=(0.0, -0.707, -0.707)),
                # Only the ankles move: the trunk square and settled on the pad, the arms set, so the fists keep hold of the handles
                motion=MotionPlan(
                    mode="joint_drive", pelvis_rot_w=32.0,
                    stiff_joints=("knee", "hip", "hip_add", "hip_rot", "ankle", "lumbar", "lumbar_lat", "lumbar_rot", "elv", "shoulder", "shoulder_rot", "elbow"),
                ),
            ),
        ),
    ),
    # Calf Press on Seated Leg Press: legs nearly straight, only the ankles move on the footplate
    MovementTemplate(
        ez_id="calfPressOnSeatedLegPress",
        name="Calf Press on Seated Leg Press",
        stance="seated_machine",
        muscles=("Gastrocnemius", "Soleus"),
        form={**NEUTRAL_NECK, **NEUTRAL_SPINE, "knee": (0, 15)},
        reach={"start": {"ankle": (5, 30)}, "end": {"ankle": (-45, -10)}},
        camera=(88.0, 10.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 104, "hip_add": -8, "knee": 12, "ankle": 12, "lumbar": 0, "elv": 14, "shoulder": 22, "elbow": 32, "pro_sup": 0},
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.30, 0.40, 0.06),
            hand_pos_r_r=(-0.30, 0.40, 0.06),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 104, "hip_add": -8, "knee": 12, "ankle": -26, "lumbar": 0, "elv": 14, "shoulder": 22, "elbow": 32, "pro_sup": 0},
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.30, 0.40, 0.06),
            hand_pos_r_r=(-0.30, 0.40, 0.06),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="seated_leg_press", mass_kg=35.0, load_target="feet", load_dir_r=(0.0, 0.0, -1.0)),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=32.0, stiff_joints=("knee", "hip", "hip_add", "ankle", "lumbar", "neck", "elv", "shoulder", "shoulder_rot", "elbow")),
            ),
        ),
    ),
    # 5. Leg Extension (Leverage Machine)
    MovementTemplate(
        ez_id="legExtension",
        name="Leg Extension",
        stance="seated_machine",
        muscles=("Quadriceps",),
        form={**NEUTRAL_NECK, **NEUTRAL_SPINE, "hip": (78, 95)},
        reach={"start": {"knee": (80, 105)}, "end": LOCKED_KNEES},
        camera=(64.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 86, "hip_add": -6, "knee": 96, "ankle": 5, "elv": 12, "shoulder": 22, "elbow": 34, "pro_sup": 0},
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.28, 0.42, 0.06),
            hand_pos_r_r=(-0.28, 0.42, 0.06),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 86, "hip_add": -6, "knee": 6, "ankle": 5, "elv": 12, "shoulder": 22, "elbow": 34, "pro_sup": 0},
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.28, 0.42, 0.06),
            hand_pos_r_r=(-0.28, 0.42, 0.06),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="leg_extension", mass_kg=28.0, load_target="shins", load_dir_r=(0.0, -0.82, -0.57)),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "neck", "elv", "shoulder", "shoulder_rot", "elbow")),
            ),
        ),
    ),
    # 6. Seated Leg Curl (Leverage Machine)
    MovementTemplate(
        ez_id="seatedLegCurl",
        name="Seated Leg Curl",
        stance="seated_machine",
        muscles=("Hamstrings",),
        form={**NEUTRAL_NECK, **NEUTRAL_SPINE, "hip": (78, 95)},
        reach={"start": {"knee": (0, 20)}, "end": {"knee": (95, 130)}},
        camera=(64.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 86, "hip_add": -6, "knee": 12, "ankle": 4, "elv": 12, "shoulder": 22, "elbow": 34, "pro_sup": 0},
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.28, 0.42, 0.06),
            hand_pos_r_r=(-0.28, 0.42, 0.06),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 86, "hip_add": -6, "knee": 106, "ankle": 4, "elv": 12, "shoulder": 22, "elbow": 34, "pro_sup": 0},
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.28, 0.42, 0.06),
            hand_pos_r_r=(-0.28, 0.42, 0.06),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="seated_leg_curl", mass_kg=28.0, load_target="ankles", load_dir_r=(0.0, 0.72, 0.69)),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=26.0, stiff_joints=("knee", "hip", "neck", "elv", "shoulder", "shoulder_rot", "elbow")),
            ),
        ),
    ),
    # 7. Lying Leg Curl (Leverage Machine): prone padded bench gripping front handles, curling heels toward glutes
    MovementTemplate(
        ez_id="lyingLegCurl",
        name="Lying Leg Curl",
        stance="prone_machine",
        muscles=("Hamstrings",),
        form={**NEUTRAL_SPINE, "hip": (-5, 12)},
        reach={"start": {"knee": (0, 20)}, "end": {"knee": (95, 130)}},
        camera=(64.0, 18.0),
        # Prone on the pad with elbows bent and hands gripping the twin front grab handles
        start_pose=PoseIntent(
            joints={"hip": 10, "knee": 10, "ankle": -8, "lumbar": 0, "elv": 68, "shoulder": 108, "shoulder_rot": -60, "elbow": 105, "pro_sup": 0},
            pelvis_deg=(88.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 0.46, 0.72),
            hand_pos_r_r=(-0.24, 0.46, 0.72),
        ),
        end_pose=PoseIntent(
            joints={"hip": 10, "knee": 108, "ankle": -8, "lumbar": 0, "elv": 68, "shoulder": 108, "shoulder_rot": -60, "elbow": 105, "pro_sup": 0},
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
    # 8. Seated Calf Raise (Leverage Machine): seated knee-pad soleus load with hands gripping T-bar handle
    MovementTemplate(
        ez_id="seatedCalfRaise",
        name="Seated Calf Raise",
        stance="seated_calf",
        muscles=("Soleus", "Gastrocnemius"),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, **NEUTRAL_WRIST, **KNEES_OVER_TOES, "hip": (75, 102), "knee": (80, 104)},
        reach={"start": {"ankle": (5, 30)}, "end": {"ankle": (-45, -10)}},
        camera=(58.0, 16.0),
        start_pose=PoseIntent(
            joints={"hip": 84, "hip_add": -4, "hip_rot": 0, "knee": 88, "ankle": 14, "neck": NEUTRAL_NECK_DEG, "elv": 74, "shoulder": 48, "shoulder_rot": 0, "elbow": 54, "pro_sup": 68, "wrist_flex": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            hand_pos_l_r=(0.15, 0.72, 0.42),
            hand_pos_r_r=(-0.15, 0.72, 0.42),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 96, "hip_add": -4, "hip_rot": 0, "knee": 88, "ankle": -28, "neck": NEUTRAL_NECK_DEG, "elv": 74, "shoulder": 54, "shoulder_rot": 0, "elbow": 60, "pro_sup": 68, "wrist_flex": 0},
            pelvis_deg=(0.0, 0.0, 0.0),
            hand_pos_l_r=(0.15, 0.78, 0.42),
            hand_pos_r_r=(-0.15, 0.78, 0.42),
            palm_dir_r=(0.0, -1.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="seated_calf", mass_kg=35.0, load_target="knees"),
                motion=MotionPlan(mode="calf_raise", pelvis_rot_w=26.0, stiff_joints=("ankle", "hip", "hip_add", "hip_rot", "knee", "elv", "shoulder", "elbow", "pro_sup"), soft_joints=("mtp_angle_l", "mtp_angle_r")),
            ),
        ),
    ),
    # 9. Chest Press (Leverage Machine): seated horizontal lever press!
    MovementTemplate(
        ez_id="chestPress",
        name="Chest Press",
        stance="seated_machine_feet",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **SEATED_SPINE},
        reach={"start": {"elbow": (80, 130)}, "end": LOCKED_ELBOWS},
        camera=(48.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 78, "knee": 88, "elv": -38, "shoulder": 68, "shoulder_rot": -34, "elbow": 98, "pro_sup": 70},
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.36, 1.00, 0.14),
            hand_pos_r_r=(-0.36, 1.00, 0.14),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 78, "knee": 88, "elv": 74, "shoulder": 88, "shoulder_rot": 18, "elbow": 10, "pro_sup": 70},
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 1.02, 0.56),
            hand_pos_r_r=(-0.24, 1.02, 0.56),
            palm_dir_r=(0.0, 0.0, 1.0),
        ),
        variants=(
            VariantSpec(
                # The handles hang on levers pivoted overhead, so they press out level
                implement=ImplementSpec(
                    kind="machine", machine_kind="chest_press", mass_kg=45.0, load_target="hands", load_dir_r=(0.0, 0.0, -1.0),
                    lever_pivot_r=(0.413, 1.724, 0.294), lever_axis_r=(0.962, 0.028, 0.272),
                ),
                motion=MotionPlan(mode="joint_drive", hand_track_w=40.0, pelvis_rot_w=24.0, stiff_joints=("hip", "knee")),
            ),
        ),
    ),
    # 10. Incline Chest Press (Leverage Machine): angled upward lever press!
    MovementTemplate(
        ez_id="inclineChestPress",
        name="Incline Chest Press",
        stance="seated_machine_feet",
        muscles=("Pectoralis Major", "Anterior Deltoid", "Triceps Brachii"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **SEATED_SPINE},
        reach={"start": {"elbow": (80, 125)}, "end": LOCKED_ELBOWS},
        camera=(44.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 78, "knee": 88, "elv": 14, "shoulder": 62, "shoulder_rot": -28, "elbow": 98, "pro_sup": 70, "wrist_flex": 0, "wrist_dev": 0},
            pelvis_deg=(-14.0, 0.0, 0.0),
            hand_pos_l_r=(0.35, 1.06, 0.22),
            hand_pos_r_r=(-0.35, 1.06, 0.22),
            palm_dir_r=(0.0, 0.45, 0.89),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 78, "knee": 88, "elv": 72, "shoulder": 122, "shoulder_rot": 10, "elbow": 10, "pro_sup": 70, "wrist_flex": 0, "wrist_dev": 0},
            pelvis_deg=(-14.0, 0.0, 0.0),
            hand_pos_l_r=(0.24, 1.40, 0.46),
            hand_pos_r_r=(-0.24, 1.40, 0.46),
            palm_dir_r=(0.0, 0.45, 0.89),
        ),
        variants=(
            VariantSpec(
                # The levers pivot high behind the head, so the handles rise as they press out
                implement=ImplementSpec(
                    kind="machine", machine_kind="incline_chest_press", mass_kg=40.0, load_target="hands", load_dir_r=(0.0, -0.57, -0.82),
                    lever_pivot_r=(0.432, 1.699, -0.313), lever_axis_r=(0.984, 0.143, 0.104),
                ),
                motion=MotionPlan(mode="joint_drive", hand_track_w=40.0, pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "neck", "wrist_flex", "wrist_dev")),
            ),
        ),
    ),
    # 11. Pec Deck (Leverage Machine)
    MovementTemplate(
        ez_id="pecDeck",
        name="Pec Deck",
        stance="seated_machine_feet",
        muscles=("Pectoralis Major", "Anterior Deltoid"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **BENCH_SPINE, **SOFT_ELBOWS},
        camera=(38.0, 18.0),
        # The handles swing about overhead vertical axes: wide stretch to full midline chest contraction with soft elbows
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 78, "knee": 88, "ankle": 0, "elv": -6, "shoulder": 82, "shoulder_rot": -38, "elbow": 24, "pro_sup": 0},
            pelvis_deg=(-8.0, 0.0, 0.0),
        ),
        # Arms converge cleanly toward midline in front of the chest
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 78, "knee": 88, "ankle": 0, "elv": 94, "shoulder": 72, "shoulder_rot": 22, "elbow": 24, "pro_sup": 0},
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.12, 1.15, 0.52),
            hand_pos_r_r=(-0.12, 1.15, 0.52),
        ),
        variants=(
            VariantSpec(
                # The arms swing about vertical axes overhead, set above the shoulders like the arms they carry
                implement=ImplementSpec(
                    kind="machine", machine_kind="pec_deck", mass_kg=40.0, grip="neutral", load_target="hands", load_dir_r=(0.0, 0.0, -1.0),
                    lever_pivot_r=(0.191, 1.86, -0.089), lever_axis_r=(0.0, 1.0, 0.0),
                ),
                motion=MotionPlan(mode="joint_drive", hand_track_w=40.0, pelvis_rot_w=24.0, stiff_joints=("hip", "knee", "lumbar", "elbow", "shoulder")),
            ),
        ),
    ),
    # 12. High Row (Leverage Machine): chest-supported, neutral handles on levers pivoted low in front, pulled down and back
    MovementTemplate(
        ez_id="highRow",
        name="High Row",
        stance="seated_chest_pad",
        muscles=("Latissimus Dorsi", "Trapezius", "Biceps & Brachialis"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, "hip": (70, 95), "knee": (75, 100)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (80, 125)}},
        camera=(50.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 80, "hip_add": -14, "knee": 88, "ankle": 0, "lumbar": 0, "elv": 80, "shoulder": 140, "shoulder_rot": 0, "elbow": 10, "pro_sup": 0},
            pelvis_deg=(4.0, 0.0, 0.0),
            hand_pos_l_r=(0.28, 1.56, 0.49),
            hand_pos_r_r=(-0.28, 1.56, 0.49),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 80, "hip_add": -14, "knee": 88, "ankle": 0, "lumbar": 0, "elv": -22, "shoulder": 40, "shoulder_rot": 0, "elbow": 100, "pro_sup": 0},
            pelvis_deg=(4.0, 0.0, 0.0),
            hand_pos_l_r=(0.28, 0.94, 0.34),
            hand_pos_r_r=(-0.28, 0.94, 0.34),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(
                    kind="machine", machine_kind="high_row", mass_kg=40.0, grip="neutral", load_target="hands", load_dir_r=(0.0, 0.65, 0.76),
                    lever_pivot_r=(0.28, 1.099, 0.944), lever_axis_r=(0.999, -0.034, -0.009),
                ),
                motion=MotionPlan(mode="joint_drive", hand_track_w=40.0, pelvis_rot_w=26.0, stiff_joints=("hip", "hip_add", "knee", "lumbar")),
            ),
        ),
    ),
    # 13. T-Bar Row (Leverage Machine): standing straddling rear-pivoted landmine lever beam on raised footplates
    MovementTemplate(
        ez_id="tBarRow",
        name="T Bar Row",
        stance="standing_tbar",
        muscles=("Latissimus Dorsi", "Trapezius", "Posterior Deltoid"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **NEUTRAL_SPINE, **KNEES_OVER_TOES, "hip": (45, 86), "knee": (14, 44)},
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (85, 130)}},
        camera=(126.0, 18.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 62, "hip_add": -14, "hip_rot": -10, "knee": 28, "ankle": 10, "lumbar": 0, "elv": 76, "shoulder": 52, "shoulder_rot": 0, "elbow": 8, "pro_sup": 70, "wrist_flex": 0},
            pelvis_pos_r=(0.0, 0.90, -0.14),
            pelvis_deg=(48.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.67, 0.74),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 62, "hip_add": -14, "hip_rot": -10, "knee": 28, "ankle": 10, "lumbar": 0, "elv": -34, "shoulder": 50, "shoulder_rot": 0, "elbow": 112, "pro_sup": 70, "wrist_flex": 0},
            pelvis_pos_r=(0.0, 0.90, -0.14),
            pelvis_deg=(48.0, 0.0, 0.0),
            torso_dir_r=(0.0, 0.67, 0.74),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="t_bar_row", mass_kg=25.0, load_target="hands", load_dir_r=(0.0, -0.96, -0.28)),
                motion=MotionPlan(mode="joint_drive", com_w=80.0, pelvis_rot_w=28.0, stiff_joints=("hip", "hip_add", "hip_rot", "knee", "lumbar", "shoulder_rot", "elbow", "shoulder", "elv"), soft_joints=("ankle",)),
            ),
        ),
    ),
    # 14. Lat Pulldown (Leverage Machine): iso-lateral overhead arms on thigh-pad station!
    MovementTemplate(
        ez_id="latPulldown",
        name="Lat Pulldown",
        stance="seated_lat_pulldown",
        muscles=("Latissimus Dorsi", "Biceps & Brachialis"),
        form={**NEUTRAL_NECK, **NEUTRAL_WRIST, **PULLDOWN_SEAT},
        # Handles finish at the upper chest, elbows down by the ribs
        reach={"start": LOCKED_ELBOWS, "end": {"elbow": (95, 130)}},
        camera=(46.0, 16.0),
        start_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 84, "knee": 88, "lumbar": 0, "elv": 55, "shoulder": 154, "shoulder_rot": -18, "elbow": 14, "pro_sup": 68},
            pelvis_deg=(-8.0, 0.0, 0.0),
            hand_pos_l_r=(0.36, 1.595, 0.26),
            hand_pos_r_r=(-0.36, 1.595, 0.26),
        ),
        end_pose=PoseIntent(
            joints={"neck": NEUTRAL_NECK_DEG, "hip": 84, "knee": 88, "lumbar": 0, "elv": -12, "shoulder": 48, "shoulder_rot": -35, "elbow": 112, "pro_sup": 68},
            pelvis_deg=(-12.0, 0.0, 0.0),
            hand_pos_l_r=(0.36, 1.035, 0.14),
            hand_pos_r_r=(-0.36, 1.035, 0.14),
        ),
        variants=(
            VariantSpec(
                # The levers pivot in front at head height and sweep the handles down past the face; their grips angle down like a lat bar's
                implement=ImplementSpec(
                    kind="machine", machine_kind="lat_pulldown", mass_kg=35.0, load_target="hands", load_dir_r=(0.0, 0.98, -0.20), attachment="lat_bar",
                    lever_pivot_r=(0.40, 1.305, 0.625), lever_axis_r=(1.0, -0.015, -0.008),
                ),
                motion=MotionPlan(mode="joint_drive", hand_track_w=40.0, pelvis_rot_w=36.0, stiff_joints=("hip", "knee", "lumbar", "elbow")),
            ),
        ),
    ),
    # 15. Hip Abductor (Leverage Machine)
    MovementTemplate(
        ez_id="hipAbductor",
        name="Hip Abductor",
        stance="seated_machine",
        muscles=("Gluteus Maximus & Medius",),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, "hip": (78, 98), "hip_add": (-45, 0), "hip_rot": (-6, 6)},
        reach={"start": {"hip_adduction": (-12, 0)}, "end": {"hip_adduction": (-45, -25)}},
        camera=(32.0, 22.0),
        start_pose=PoseIntent(
            joints={"hip": 86, "hip_add": -4, "hip_rot": 0, "knee": 88, "ankle": 0, "neck": NEUTRAL_NECK_DEG, "elv": 18, "shoulder": 22, "elbow": 72},
            pelvis_deg=(-8.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 86, "hip_add": -36, "hip_rot": 0, "knee": 88, "ankle": 0, "neck": NEUTRAL_NECK_DEG, "elv": 18, "shoulder": 22, "elbow": 72},
            pelvis_deg=(-8.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="hip_abductor", mass_kg=40.0, load_target="thighs_out"),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=24.0, stiff_joints=("hip", "hip_add", "hip_rot", "knee", "elbow", "shoulder")),
            ),
        ),
    ),
    # 16. Hip Adductor (Leverage Machine): wide knees squeezing inward without knee valgus
    MovementTemplate(
        ez_id="hipAdductor",
        name="Hip Adductor",
        stance="seated_machine",
        muscles=("Adductors",),
        form={**NEUTRAL_SPINE, **NEUTRAL_NECK, "hip": (78, 98), "hip_add": (-45, 0), "hip_rot": (-6, 6)},
        reach={"start": {"hip_adduction": (-45, -25)}, "end": {"hip_adduction": (-20, 0)}},
        camera=(32.0, 22.0),
        start_pose=PoseIntent(
            joints={"hip": 86, "hip_add": -34, "hip_rot": 0, "knee": 88, "ankle": 0, "neck": NEUTRAL_NECK_DEG, "elv": 18, "shoulder": 22, "elbow": 72},
            pelvis_deg=(-8.0, 0.0, 0.0),
        ),
        end_pose=PoseIntent(
            joints={"hip": 86, "hip_add": -4, "hip_rot": 0, "knee": 88, "ankle": 0, "neck": NEUTRAL_NECK_DEG, "elv": 18, "shoulder": 22, "elbow": 72},
            pelvis_deg=(-8.0, 0.0, 0.0),
        ),
        variants=(
            VariantSpec(
                implement=ImplementSpec(kind="machine", machine_kind="hip_adductor", mass_kg=35.0, load_target="thighs_in"),
                motion=MotionPlan(mode="joint_drive", pelvis_rot_w=24.0, stiff_joints=("hip", "hip_add", "hip_rot", "knee", "elbow", "shoulder")),
            ),
        ),
    ),
]
