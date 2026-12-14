"""Reusable physical support archetypes (stances) for forward-dynamics weightlifting."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class SupportSite:
    """Physical contact target and surface normal for one anatomical landmark."""

    site: str
    target: tuple[float, float, float]
    cost: tuple[float, float, float]
    normal: tuple[float, float, float] = (0.0, 1.0, 0.0)
    bilateral: bool = False


@dataclass(frozen=True)
class StanceProfile:
    """Physical environment geometry, support contacts, and balance anchor for an exercise stance."""

    name: str
    default_pelvis_pos_r: tuple[float, float, float]
    support_sites: tuple[SupportSite, ...]
    end_support_sites: tuple[SupportSite, ...] | None = None
    support_bodies: tuple[str, ...] = ("calcn_l", "calcn_r", "toes_l", "toes_r")
    end_support_bodies: tuple[str, ...] | None = None
    static_props: tuple[dict[str, Any], ...] = ()
    drop_to_floor: bool = True
    floor_bodies: tuple[str, ...] = ("calcn_l", "calcn_r", "toes_l", "toes_r")  # bodies whose skin rests on the floor
    floor_target_z: float = 0.0
    com_sites: tuple[str, ...] = ("heel_sole_l", "ball_sole_l", "heel_sole_r", "ball_sole_r")
    com_offset_r: tuple[float, float] = (0.0, 0.0)
    # Sites the end pose balances over when it ends on more feet than it starts on: both soles' medial offsets cancel
    end_com_sites: tuple[str, ...] | None = None
    end_com_offset_r: tuple[float, float] | None = None
    world_anchors: tuple[str, ...] = ()  # landmarks pinned by MuJoCo bilateral hold constraints
    primary_support: tuple[tuple[str, str], ...] = ()  # (pad_id, "torso" | "pelvis") for floating checks
    forearm_floor: bool = False
    hand_floor_sides: tuple[str, ...] = ()
    hand_support_normal: tuple[float, float, float] = (0.0, 1.0, 0.0)
    hand_anchors: tuple[str, ...] = ()  # machine grab handles pinned in world space where the start pose puts them
    hand_body_holds: tuple[tuple[str, str], ...] = ()  # (side, landmark) body-to-body holds pinned where the start pose puts them
    knee_arm_contact: bool = False
    suspended_grip: bool = False
    t_settle: float = 0.40
    t_hold: float = 0.48
    com_shift_limit: float = 0.14

    def active_support_sites(self, is_end: bool) -> tuple[SupportSite, ...]:
        return self.end_support_sites if (is_end and self.end_support_sites is not None) else self.support_sites

    def active_support_bodies(self, is_end: bool) -> tuple[str, ...]:
        return self.end_support_bodies if (is_end and self.end_support_bodies is not None) else self.support_bodies

    def active_com(self, is_end: bool) -> tuple[tuple[str, ...], tuple[float, float]]:
        """The sites a pose balances its CoM over, and the offset from their mean."""
        return (self.end_com_sites, self.end_com_offset_r or (0.0, 0.0)) if (is_end and self.end_com_sites is not None) else (self.com_sites, self.com_offset_r)


def _foot_sites(
    x_l: float = 0.15,
    x_r: float = -0.15,
    z_heel: float = -0.10,
    z_ball: float = 0.055,
    y: float = 0.0,
    sides: tuple[str, ...] = ("l", "r"),
) -> tuple[SupportSite, ...]:
    out: list[SupportSite] = []
    if "l" in sides:
        out.append(SupportSite("heel_sole_l", (x_l, y, z_heel), (190.0, 260.0, 190.0)))
        out.append(SupportSite("ball_sole_l", (x_l + 0.02, y, z_ball), (190.0, 260.0, 190.0)))
    if "r" in sides:
        out.append(SupportSite("heel_sole_r", (x_r, y, z_heel), (190.0, 260.0, 190.0)))
        out.append(SupportSite("ball_sole_r", (x_r - 0.02, y, z_ball), (190.0, 260.0, 190.0)))
    return tuple(out)


STANCES: dict[str, StanceProfile] = {
    "standing_bilateral": StanceProfile(
        name="standing_bilateral",
        default_pelvis_pos_r=(0.0, 0.93, -0.02),
        support_sites=_foot_sites(0.15, -0.15, -0.10, 0.055),
    ),
    "standing_squat": StanceProfile(
        name="standing_squat",
        default_pelvis_pos_r=(0.0, 0.92, -0.02),
        support_sites=_foot_sites(0.21, -0.21, -0.10, 0.055),
    ),
    "standing_wide": StanceProfile(
        name="standing_wide",
        default_pelvis_pos_r=(0.0, 0.88, -0.02),
        support_sites=_foot_sites(0.32, -0.32, -0.10, 0.055),
    ),
    "standing_staggered": StanceProfile(
        name="standing_staggered",
        default_pelvis_pos_r=(0.0, 0.91, -0.02),
        support_sites=(
            *_foot_sites(0.15, -0.15, 0.14, 0.295, sides=("l",)),
            *_foot_sites(0.15, -0.15, -0.32, -0.165, sides=("r",)),
        ),
        com_shift_limit=0.25,
    ),
    "standing_elliptical": StanceProfile(
        name="standing_elliptical",
        default_pelvis_pos_r=(0.0, 1.02, 0.0),
        support_sites=(
            *_foot_sites(0.15, -0.15, 0.145, 0.30, y=0.255, sides=("r",)),
            *_foot_sites(0.15, -0.15, -0.295, -0.14, y=0.155, sides=("l",)),
        ),
        end_support_sites=(
            *_foot_sites(0.15, -0.15, 0.145, 0.30, y=0.255, sides=("l",)),
            *_foot_sites(0.15, -0.15, -0.295, -0.14, y=0.155, sides=("r",)),
        ),
        support_bodies=("calcn_l", "calcn_r", "toes_l", "toes_r"),
        drop_to_floor=False,
        floor_bodies=("calcn_l", "calcn_r", "toes_l", "toes_r"),
        com_sites=("heel_sole_l", "ball_sole_l", "heel_sole_r", "ball_sole_r"),
        end_com_sites=("heel_sole_l", "ball_sole_l", "heel_sole_r", "ball_sole_r"),
        com_shift_limit=0.20,
    ),
    "box_squat": StanceProfile(
        name="box_squat",
        default_pelvis_pos_r=(0.0, 0.88, -0.02),
        support_sites=_foot_sites(0.30, -0.30, -0.10, 0.055),
        # Sat back on the box: the sit bones bear on it, the feet stay planted under the knees
        end_support_sites=(*_foot_sites(0.30, -0.30, -0.10, 0.055), SupportSite("pelvis_bottom", (0.0, 0.477, -0.30), (160.0, 280.0, 160.0), bilateral=True)),
        support_bodies=("pelvis", "calcn_l", "calcn_r", "toes_l", "toes_r"),
        static_props=({"type": "box", "id": "plyo_box", "position": [0.0, 0.0, -0.40], "height": 0.47, "width": 0.60, "depth": 0.45},),
        end_com_sites=("heel_sole_l", "ball_sole_l", "heel_sole_r", "ball_sole_r"),
    ),
    "standing_calf_block": StanceProfile(
        name="standing_calf_block",
        default_pelvis_pos_r=(0.0, 1.00, 0.02),
        support_sites=(
            SupportSite("ball_sole_l", (0.13, 0.076, 0.03), (200.0, 260.0, 200.0)),
            SupportSite("toe_tip_l", (0.13, 0.076, 0.09), (160.0, 240.0, 160.0)),
            SupportSite("ball_sole_r", (-0.13, 0.076, 0.03), (200.0, 260.0, 200.0)),
            SupportSite("toe_tip_r", (-0.13, 0.076, 0.09), (160.0, 240.0, 160.0)),
        ),
        end_support_sites=(
            SupportSite("ball_sole_l", (0.13, 0.076, 0.045), (140.0, 260.0, 40.0)),
            SupportSite("toe_tip_l", (0.13, 0.076, 0.09), (180.0, 240.0, 180.0)),
            SupportSite("ball_sole_r", (-0.13, 0.076, 0.045), (140.0, 260.0, 40.0)),
            SupportSite("toe_tip_r", (-0.13, 0.076, 0.09), (180.0, 240.0, 180.0)),
        ),
        support_bodies=("toes_l", "toes_r"),
        static_props=({"type": "calf_block", "id": "calf_block", "position": [0.0, 0.0, 0.06], "height": 0.075, "width": 0.56, "depth": 0.16},),
        floor_bodies=("toes_l", "toes_r"),
        floor_target_z=0.075,
        com_sites=("ball_sole_l", "ball_sole_r"),
        com_offset_r=(0.0, 0.048),
    ),
    "standing_unilateral_calf_l": StanceProfile(
        name="standing_unilateral_calf_l",
        default_pelvis_pos_r=(0.05, 1.00, 0.02),
        support_sites=(
            SupportSite("ball_sole_l", (0.06, 0.076, 0.03), (220.0, 260.0, 220.0)),
            SupportSite("toe_tip_l", (0.06, 0.076, 0.09), (180.0, 240.0, 180.0)),
        ),
        end_support_sites=(
            SupportSite("ball_sole_l", (0.06, 0.076, 0.045), (160.0, 260.0, 40.0)),
            SupportSite("toe_tip_l", (0.06, 0.076, 0.09), (180.0, 240.0, 180.0)),
        ),
        support_bodies=("toes_l",),
        static_props=({"type": "calf_block", "id": "calf_block", "position": [0.06, 0.0, 0.06], "height": 0.075, "width": 0.42, "depth": 0.16},),
        floor_bodies=("toes_l",),
        floor_target_z=0.075,
        com_sites=("ball_sole_l",),
        com_offset_r=(-0.01, 0.020),  # over the middle of the toe pads, which lie medial of the ball landmark (the toe bones' mean)
    ),
    "standing_unilateral_l": StanceProfile(
        name="standing_unilateral_l",
        default_pelvis_pos_r=(0.05, 0.92, -0.02),
        support_sites=_foot_sites(0.06, -0.15, -0.10, 0.055, sides=("l",)),
        support_bodies=("calcn_l", "toes_l"),
        floor_bodies=("calcn_l", "toes_l"),
        com_sites=("heel_sole_l", "ball_sole_l"),
    ),
    "split_floor_l": StanceProfile(
        name="split_floor_l",
        default_pelvis_pos_r=(0.02, 0.88, 0.08),
        support_sites=(
            *_foot_sites(0.14, -0.14, 0.30, 0.455, sides=("l",)),
            # The rear foot stands steep on its toes, a full stride behind the front foot so the rear knee drops near the floor
            SupportSite("ball_sole_r", (-0.14, 0.04, -0.44), (160.0, 260.0, 160.0)),
            # Rear toes turned out a touch, as the foot naturally points, so the hip needn't twist in to aim them
            SupportSite("toe_tip_r", (-0.155, 0.0, -0.38), (160.0, 240.0, 160.0)),
        ),
        support_bodies=("calcn_l", "toes_l", "toes_r"),
        floor_bodies=("calcn_l", "toes_l", "toes_r"),
        com_sites=("heel_sole_l", "ball_sole_l", "ball_sole_r"),
        # The hips drop straight down between the feet with CoM centered on the diagonal between front foot and rear toes
        com_offset_r=(-0.002, -0.01),
        com_shift_limit=0.25,
    ),
    "split_bench_r": StanceProfile(
        name="split_bench_r",
        default_pelvis_pos_r=(0.04, 0.90, 0.36),
        support_sites=(
            *_foot_sites(0.14, -0.14, 0.42, 0.575, sides=("l",)),
            # The rear foot rests behind its own hip, hip-width from the front one, so the rear knee drops straight down without the hip turning out
            SupportSite("instep_r", (-0.05, 0.455, -0.17), (140.0, 260.0, 140.0)),
        ),
        support_bodies=("calcn_l", "toes_l", "calcn_r", "toes_r"),
        # The bench stands behind the rear leg, its edge under the instep so the shin clears it as the knee drops
        static_props=({"type": "bench", "id": "bench", "position": [-0.05, 0.0, -0.64], "height": 0.44, "length": 1.15, "width": 0.30},),
        floor_bodies=("calcn_l", "toes_l"),
        com_sites=("heel_sole_l", "ball_sole_l"),
        # Over the front foot's own track: on this narrow base a CoM set inside it tips the body over the rear foot
        com_offset_r=(0.0, -0.06),
    ),
    "step_box_l": StanceProfile(
        name="step_box_l",
        default_pelvis_pos_r=(0.04, 0.94, 0.14),
        support_sites=(
            *_foot_sites(0.12, -0.12, 0.12, 0.275, y=0.20, sides=("l",)),
            SupportSite("ball_sole_r", (-0.12, 0.0, -0.16), (140.0, 220.0, 140.0)),
        ),
        end_support_sites=(
            *_foot_sites(0.12, -0.12, 0.12, 0.275, y=0.20, sides=("l", "r")),
        ),
        support_bodies=("calcn_l", "toes_l"),
        static_props=({"type": "box", "id": "plyo_box", "position": [0.0, 0.0, 0.25], "height": 0.20, "width": 0.56, "depth": 0.48},),
        floor_bodies=("calcn_l", "toes_l"),
        floor_target_z=0.20,
        com_sites=("heel_sole_l", "ball_sole_l"),
        com_offset_r=(-0.015, 0.0),  # over the middle of the sole primitives, which lie medial of the landmarks (the foot bones' means)
        # Up on the box, standing tall, both feet bear the weight evenly
        end_com_sites=("heel_sole_l", "ball_sole_l", "heel_sole_r", "ball_sole_r"),
        t_hold=0.80,  # the weight shifts across onto the landed foot and the trunk settles upright before the top is held
    ),
    "supine_bench": StanceProfile(
        name="supine_bench",
        default_pelvis_pos_r=(0.0, 0.56, 0.24),
        support_sites=(
            SupportSite("pelvis_back", (0.0, 0.45, 0.24), (80.0, 220.0, 80.0)),
            SupportSite("upper_back", (0.0, 0.45, -0.22), (80.0, 220.0, 80.0)),
            *_foot_sites(0.24, -0.24, 0.56, 0.71),
        ),
        support_bodies=("pelvis", "torso", "calcn_l", "calcn_r", "toes_l", "toes_r"),
        static_props=({"type": "bench", "id": "bench", "position": [0.0, 0.0, 0.0], "height": 0.44, "length": 1.24, "width": 0.30},),
        drop_to_floor=False,
        # Back and glutes set on the pad, as on the inclines: a press against a fixed track would otherwise shove the body along it
        world_anchors=("pelvis_back", "upper_back"),
        com_sites=(),
        primary_support=(("bench_back", "torso"), ("bench_seat", "pelvis")),
    ),
    "incline_bench_32": StanceProfile(
        name="incline_bench_32",
        default_pelvis_pos_r=(0.0, 0.55, 0.20),
        support_sites=(
            SupportSite("pelvis_bottom", (0.0, 0.448, 0.20), (120.0, 260.0, 120.0)),
            # As far up the pad as the shoulder blades reach from the seat: lower, the trunk slides down it and the back lifts off
            SupportSite("upper_back", (0.0, 0.725, -0.28), (100.0, 220.0, 180.0), normal=(0.0, 0.85, 0.53)),
            *_foot_sites(0.22, -0.22, 0.56, 0.71),
        ),
        support_bodies=("pelvis", "torso", "calcn_l", "calcn_r", "toes_l", "toes_r"),
        static_props=({"type": "bench", "id": "bench", "position": [0.0, 0.0, -0.06], "height": 0.44, "length": 1.24, "width": 0.30, "inclineDeg": 32.0},),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom", "upper_back"),
        primary_support=(("bench_seat", "pelvis"), ("bench_back", "torso")),
        com_sites=(),
    ),
    "incline_bench_45": StanceProfile(
        name="incline_bench_45",
        # Sat back against the backrest, the shoulder blades on the pad
        default_pelvis_pos_r=(0.0, 0.55, 0.14),
        support_sites=(
            SupportSite("pelvis_bottom", (0.0, 0.448, 0.14), (120.0, 260.0, 120.0)),
            SupportSite("upper_back", (0.0, 0.846, -0.246), (100.0, 220.0, 180.0), normal=(0.0, 0.71, 0.71)),
            *_foot_sites(0.20, -0.20, 0.54, 0.69),
        ),
        support_bodies=("pelvis", "torso", "calcn_l", "calcn_r", "toes_l", "toes_r"),
        static_props=({"type": "bench", "id": "bench", "position": [0.0, 0.0, -0.08], "height": 0.44, "length": 1.24, "width": 0.30, "inclineDeg": 45.0},),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom", "upper_back"),
        primary_support=(("bench_seat", "pelvis"), ("bench_back", "torso")),
        com_sites=(),
    ),
    "decline_bench": StanceProfile(
        name="decline_bench",
        default_pelvis_pos_r=(0.0, 0.56, 0.22),
        support_sites=(
            SupportSite("pelvis_back", (0.0, 0.45, 0.22), (100.0, 220.0, 100.0), normal=(0.0, 1.0, 0.0)),
            SupportSite("upper_back", (0.0, 0.355, -0.24), (100.0, 220.0, 100.0), normal=(0.0, 0.98, -0.20)),
            *_foot_sites(0.24, -0.24, 0.56, 0.71),
        ),
        support_bodies=("pelvis", "torso", "calcn_l", "calcn_r", "toes_l", "toes_r"),
        static_props=(
            {"type": "bench", "id": "bench", "position": [0.0, 0.0, 0.0], "height": 0.44, "length": 1.24, "width": 0.30, "inclineDeg": -12.0},
        ),
        drop_to_floor=False,
        world_anchors=("pelvis_back", "upper_back"),
        primary_support=(("bench_back", "torso"), ("bench_seat", "pelvis")),
        com_sites=(),
    ),
    "prone_incline_bench": StanceProfile(
        name="prone_incline_bench",
        default_pelvis_pos_r=(0.0, 0.70, 0.10),
        # The shoulders clear the pad's top edge so the arms hang free; the legs straddle the seat to feet planted behind
        support_sites=(
            SupportSite("chest_sternum", (0.0, 0.89, 0.50), (110.0, 240.0, 160.0), normal=(0.0, 0.83, -0.56)),
            SupportSite("pelvis_front", (0.0, 0.645, 0.14), (110.0, 240.0, 140.0), normal=(0.0, 0.83, -0.56)),
            SupportSite("ball_sole_l", (0.34, 0.0, -0.40), (180.0, 280.0, 180.0)),
            SupportSite("ball_sole_r", (-0.34, 0.0, -0.40), (180.0, 280.0, 180.0)),
        ),
        support_bodies=("pelvis", "torso", "toes_l", "toes_r"),
        static_props=({"type": "bench", "id": "bench", "position": [0.0, 0.0, 0.08], "height": 0.44, "length": 1.24, "width": 0.30, "inclineDeg": 34.0, "rotationYDeg": 180.0},),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom", "upper_back"),
        primary_support=(("bench_back", "torso"),),
        com_sites=(),
    ),
    "standing_tbar": StanceProfile(
        name="standing_tbar",
        default_pelvis_pos_r=(0.0, 0.94, -0.10),
        support_sites=_foot_sites(0.22, -0.22, -0.10, 0.055, y=0.12),
        support_bodies=("calcn_l", "calcn_r", "toes_l", "toes_r"),
        static_props=(
            {"type": "machine_pad", "id": "tbar_foot_l", "center": [0.22, 0.105, -0.02], "halfSize": [0.085, 0.015, 0.17]},
            {"type": "machine_pad", "id": "tbar_foot_r", "center": [-0.22, 0.105, -0.02], "halfSize": [0.085, 0.015, 0.17]},
            {"type": "machine_pad", "id": "tbar_post_l", "center": [0.22, 0.045, -0.02], "halfSize": [0.028, 0.045, 0.028], "structural": True},
            {"type": "machine_pad", "id": "tbar_post_r", "center": [-0.22, 0.045, -0.02], "halfSize": [0.028, 0.045, 0.028], "structural": True},
        ),
        floor_bodies=("calcn_l", "calcn_r", "toes_l", "toes_r"),
        floor_target_z=0.12,
        com_sites=("heel_sole_l", "ball_sole_l", "heel_sole_r", "ball_sole_r"),
    ),
    "hip_thrust_bench": StanceProfile(
        name="hip_thrust_bench",
        default_pelvis_pos_r=(0.0, 0.30, 0.26),
        support_sites=(
            SupportSite("upper_back", (0.0, 0.452, -0.07), (100.0, 240.0, 140.0), normal=(0.0, 0.92, 0.39)),
            *_foot_sites(0.18, -0.18, 0.64, 0.79),
        ),
        support_bodies=("torso", "calcn_l", "calcn_r", "toes_l", "toes_r"),
        static_props=({"type": "bench", "id": "bench", "position": [0.0, 0.0, -0.22], "height": 0.44, "length": 1.15, "width": 0.34, "rotationYDeg": 90.0},),
        drop_to_floor=False,
        world_anchors=("upper_back",),
        primary_support=(("bench_back", "torso"),),
        com_sites=(),
    ),
    "seated_upright": StanceProfile(
        name="seated_upright",
        default_pelvis_pos_r=(0.0, 0.53, 0.16),
        support_sites=(
            SupportSite("pelvis_bottom", (0.0, 0.420, 0.16), (140.0, 260.0, 140.0), bilateral=True),
            SupportSite("upper_back", (0.0, 0.904, 0.010), (100.0, 100.0, 200.0), normal=(0.0, 0.17, 0.98)),
            *_foot_sites(0.18, -0.18, 0.46, 0.61),
        ),
        support_bodies=("pelvis", "torso", "calcn_l", "calcn_r", "toes_l", "toes_r"),
        static_props=({"type": "bench", "id": "bench", "position": [0.0, 0.0, -0.16], "height": 0.41, "length": 1.15, "width": 0.32, "inclineDeg": 80.0},),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom", "upper_back"),
        primary_support=(("bench_seat", "pelvis"), ("bench_back", "torso")),
        com_sites=(),
    ),
    "seated_btn": StanceProfile(
        name="seated_btn",
        default_pelvis_pos_r=(0.0, 0.53, 0.17),
        support_sites=(
            SupportSite("pelvis_bottom", (0.0, 0.420, 0.17), (160.0, 260.0, 160.0), bilateral=True),
            SupportSite("upper_back", (0.0, 0.940, 0.020), (100.0, 100.0, 200.0), normal=(0.0, 0.04, 0.999)),
            *_foot_sites(0.18, -0.18, 0.46, 0.61),
        ),
        support_bodies=("pelvis", "torso", "calcn_l", "calcn_r", "toes_l", "toes_r"),
        static_props=({"type": "bench", "id": "bench", "position": [0.0, 0.0, -0.20], "height": 0.41, "length": 1.00, "width": 0.32, "inclineDeg": 88.0},),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom", "upper_back"),
        primary_support=(("bench_seat", "pelvis"), ("bench_back", "torso")),
        com_sites=(),
    ),
    "seated_free": StanceProfile(
        name="seated_free",
        default_pelvis_pos_r=(0.0, 0.53, 0.0),
        support_sites=(
            SupportSite("pelvis_bottom", (0.0, 0.422, 0.0), (160.0, 280.0, 160.0), bilateral=True),
            *_foot_sites(0.18, -0.18, 0.32, 0.47),
        ),
        support_bodies=("pelvis", "calcn_l", "calcn_r", "toes_l", "toes_r"),
        # Sat on the end of the bench: the thighs run free past it to the floor
        static_props=({"type": "bench", "id": "bench", "position": [0.0, 0.0, -0.42], "height": 0.415, "length": 1.10, "width": 0.32},),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom",),
        primary_support=(("bench_seat", "pelvis"),),
        com_sites=(),
    ),
    "seated_machine": StanceProfile(
        name="seated_machine",
        default_pelvis_pos_r=(0.0, 0.53, 0.0),
        support_sites=(
            SupportSite("pelvis_bottom", (0.0, 0.422, 0.0), (180.0, 280.0, 180.0), bilateral=True),
            SupportSite("upper_back", (0.0, 0.90, -0.165), (100.0, 80.0, 200.0), normal=(0.0, 0.14, 0.99), bilateral=True),
        ),
        support_bodies=("pelvis", "torso"),
        static_props=(
            {"type": "machine_pad", "id": "seat_pad", "center": [0.0, 0.38, 0.04], "halfSize": [0.20, 0.035, 0.20], "adjustAxis": [0.0, -1.0, 0.0]},
            {"type": "machine_pad", "id": "seat_post", "center": [0.0, 0.185, -0.10], "halfSize": [0.04, 0.185, 0.045], "structural": True, "adjustWith": "seat_pad"},
            {"type": "machine_pad", "id": "back_pad", "center": [0.0, 0.74, -0.193], "halfSize": [0.17, 0.30, 0.032], "eulerDeg": [-8.0, 0.0, 0.0]},
            {"type": "machine_pad", "id": "back_post", "center": [0.0, 0.44, -0.21], "halfSize": [0.035, 0.18, 0.035], "structural": True},
        ),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom", "upper_back"),
        primary_support=(("seat_pad", "pelvis"), ("back_pad", "torso")),
        com_sites=(),
    ),
    # The chest pad rests on the sternum and slides in z to meet it; its strut slides with it through the post
    "seated_chest_pad": StanceProfile(
        name="seated_chest_pad",
        default_pelvis_pos_r=(0.0, 0.53, 0.0),
        support_sites=(
            SupportSite("pelvis_bottom", (0.0, 0.422, 0.0), (180.0, 280.0, 180.0), bilateral=True),
            SupportSite("chest_sternum", (0.0, 0.98, 0.125), (100.0, 90.0, 200.0), normal=(0.0, 0.0, -1.0), bilateral=True),
            *_foot_sites(0.22, -0.22, 0.28, 0.43),
        ),
        support_bodies=("pelvis", "torso", "calcn_l", "calcn_r", "toes_l", "toes_r"),
        static_props=(
            {"type": "machine_pad", "id": "seat_pad", "center": [0.0, 0.38, 0.02], "halfSize": [0.20, 0.035, 0.20], "adjustAxis": [0.0, -1.0, 0.0]},
            {"type": "machine_pad", "id": "seat_post", "center": [0.0, 0.185, -0.06], "halfSize": [0.04, 0.185, 0.045], "structural": True, "adjustWith": "seat_pad"},
            {"type": "machine_pad", "id": "chest_pad", "center": [0.0, 0.98, 0.165], "halfSize": [0.12, 0.12, 0.035], "adjustAxis": [0.0, 0.0, 1.0]},
            {"type": "machine_pad", "id": "chest_strut", "center": [0.0, 0.88, 0.37], "halfSize": [0.03, 0.03, 0.19], "structural": True, "adjustWith": "chest_pad"},
            {"type": "machine_pad", "id": "chest_post", "center": [0.0, 0.45, 0.48], "halfSize": [0.03, 0.45, 0.03], "structural": True},
        ),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom", "upper_back"),
        primary_support=(("seat_pad", "pelvis"), ("chest_pad", "torso")),
        com_sites=(),
    ),
    "seated_lat_pulldown": StanceProfile(
        name="seated_lat_pulldown",
        default_pelvis_pos_r=(0.0, 0.53, 0.0),
        support_sites=(
            SupportSite("pelvis_bottom", (0.0, 0.422, 0.0), (220.0, 320.0, 220.0), bilateral=True),
            *_foot_sites(0.18, -0.18, 0.28, 0.43),
        ),
        support_bodies=("pelvis", "calcn_l", "calcn_r", "toes_l", "toes_r"),
        static_props=(
            {"type": "machine_pad", "id": "seat_pad", "center": [0.0, 0.38, 0.02], "halfSize": [0.20, 0.035, 0.20], "adjustAxis": [0.0, -1.0, 0.0]},
            {"type": "machine_pad", "id": "seat_post", "center": [0.0, 0.185, -0.06], "halfSize": [0.04, 0.185, 0.045], "structural": True, "adjustWith": "seat_pad"},
            {"type": "machine_pad", "id": "thigh_roller", "center": [0.0, 0.59, 0.33], "halfSize": [0.22, 0.04, 0.045], "adjustAxis": [0.0, 1.0, 0.0]},
            {"type": "machine_pad", "id": "thigh_post", "center": [0.0, 0.30, 0.41], "halfSize": [0.03, 0.30, 0.03], "structural": True},
        ),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom",),
        primary_support=(("seat_pad", "pelvis"),),
        com_sites=(),
    ),
    "seated_cable_row": StanceProfile(
        name="seated_cable_row",
        default_pelvis_pos_r=(0.0, 0.50, -0.10),
        support_sites=(
            SupportSite("pelvis_bottom", (0.0, 0.41, -0.10), (180.0, 280.0, 180.0), bilateral=True),
            # Whole soles flat on the plate's lower half, where the ankles reach it: up on the balls the feet slid down it
            SupportSite("heel_sole_l", (0.14, 0.03, 0.69), (180.0, 240.0, 220.0), normal=(0.0, 0.42, -0.91), bilateral=True),
            SupportSite("ball_sole_l", (0.14, 0.15, 0.745), (180.0, 240.0, 220.0), normal=(0.0, 0.42, -0.91), bilateral=True),
            SupportSite("heel_sole_r", (-0.14, 0.03, 0.69), (180.0, 240.0, 220.0), normal=(0.0, 0.42, -0.91), bilateral=True),
            SupportSite("ball_sole_r", (-0.14, 0.15, 0.745), (180.0, 240.0, 220.0), normal=(0.0, 0.42, -0.91), bilateral=True),
        ),
        support_bodies=("pelvis", "calcn_l", "calcn_r", "toes_l", "toes_r"),
        static_props=(
            # The seat ends under the buttocks: the thighs slope down to the footplate, and on a longer pad they would carry the hips
            {"type": "machine_pad", "id": "row_bench", "center": [0.0, 0.365, -0.16], "halfSize": [0.16, 0.035, 0.24]},
            {"type": "machine_pad", "id": "row_leg_b", "center": [0.0, 0.17, -0.34], "halfSize": [0.035, 0.17, 0.035], "structural": True},
            {"type": "machine_pad", "id": "row_leg_f", "center": [0.0, 0.17, 0.02], "halfSize": [0.035, 0.17, 0.035], "structural": True},
            {"type": "machine_pad", "id": "footplate", "center": [0.0, 0.1475, 0.766], "halfSize": [0.24, 0.15, 0.025], "eulerDeg": [-25.0, 0.0, 0.0], "structural": True},
        ),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom",),
        primary_support=(("row_bench", "pelvis"),),
        com_sites=(),
    ),
    "seated_preacher": StanceProfile(
        name="seated_preacher",
        default_pelvis_pos_r=(0.0, 0.53, -0.02),
        support_sites=(
            SupportSite("pelvis_bottom", (0.0, 0.422, -0.02), (180.0, 280.0, 180.0), bilateral=True),
            *_foot_sites(0.18, -0.18, 0.26, 0.41),
        ),
        support_bodies=("pelvis", "calcn_l", "calcn_r", "toes_l", "toes_r"),
        # The arm pad tucks up to the chest so both triceps and elbows rest flush down the 40-deg slope
        static_props=(
            {"type": "machine_pad", "id": "seat_pad", "center": [0.0, 0.38, -0.02], "halfSize": [0.20, 0.035, 0.18]},
            {"type": "machine_pad", "id": "seat_post", "center": [0.0, 0.185, -0.10], "halfSize": [0.04, 0.185, 0.045], "structural": True},
            {"type": "machine_pad", "id": "preacher_pad", "center": [0.0, 0.82, 0.36], "halfSize": [0.26, 0.022, 0.145], "eulerDeg": [40.0, 0.0, 0.0], "adjustAxis": [0.0, -0.766, -0.643], "adjustBodies": ["humerus_l", "humerus_r"]},
            {"type": "machine_pad", "id": "preacher_post", "center": [0.0, 0.39, 0.23], "halfSize": [0.03, 0.39, 0.03], "structural": True, "adjustWith": "preacher_pad"},
        ),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom",),
        primary_support=(("seat_pad", "pelvis"),),
        com_sites=(),
    ),
    "reclined_leg_press": StanceProfile(
        name="reclined_leg_press",
        default_pelvis_pos_r=(0.0, 0.46, 0.02),
        support_sites=(
            # The seat is level: the hips sit down onto it, not along the backrest's slope, which left them floating 2 cm over it
            SupportSite("pelvis_bottom", (0.0, 0.355, 0.02), (160.0, 260.0, 160.0), bilateral=True),
            SupportSite("upper_back", (0.0, 0.605, -0.39), (120.0, 240.0, 200.0), normal=(0.0, 0.88, 0.47), bilateral=True),
        ),
        support_bodies=("pelvis", "torso"),
        static_props=(
            {"type": "machine_pad", "id": "lp_seat", "center": [0.0, 0.30, 0.04], "halfSize": [0.22, 0.04, 0.20], "adjustAxis": [0.0, -1.0, 0.0]},
            {"type": "machine_pad", "id": "lp_post", "center": [0.0, 0.145, 0.04], "halfSize": [0.045, 0.145, 0.05], "structural": True, "adjustWith": "lp_seat"},
            # The backrest ends behind the seat; running on through it, it held the hips off the seat
            {"type": "machine_pad", "id": "lp_back", "center": [0.0, 0.520, -0.354], "halfSize": [0.20, 0.035, 0.2425], "eulerDeg": [28.0, 0.0, 0.0]},
        ),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom", "upper_back"),
        primary_support=(("lp_seat", "pelvis"), ("lp_back", "torso")),
        com_sites=(),
    ),
    "seated_calf": StanceProfile(
        name="seated_calf",
        default_pelvis_pos_r=(0.0, 0.54, 0.0),
        support_sites=(
            SupportSite("pelvis_bottom", (0.0, 0.44, 0.0), (180.0, 280.0, 180.0), bilateral=True),
            SupportSite("ball_sole_l", (0.16, 0.076, 0.38), (180.0, 240.0, 180.0)),
            SupportSite("toe_tip_l", (0.16, 0.076, 0.44), (160.0, 240.0, 160.0)),
            SupportSite("ball_sole_r", (-0.16, 0.076, 0.38), (180.0, 240.0, 180.0)),
            SupportSite("toe_tip_r", (-0.16, 0.076, 0.44), (160.0, 240.0, 160.0)),
        ),
        # As on the standing block, the toes stay flat while the ball of the foot rolls forward over them
        end_support_sites=(
            SupportSite("pelvis_bottom", (0.0, 0.44, 0.0), (180.0, 280.0, 180.0), bilateral=True),
            SupportSite("ball_sole_l", (0.16, 0.076, 0.395), (140.0, 240.0, 40.0)),
            SupportSite("toe_tip_l", (0.16, 0.076, 0.44), (160.0, 240.0, 160.0)),
            SupportSite("ball_sole_r", (-0.16, 0.076, 0.395), (140.0, 240.0, 40.0)),
            SupportSite("toe_tip_r", (-0.16, 0.076, 0.44), (160.0, 240.0, 160.0)),
        ),
        support_bodies=("pelvis", "toes_l", "toes_r"),
        static_props=(
            {"type": "machine_pad", "id": "calf_seat", "center": [0.0, 0.40, -0.02], "halfSize": [0.20, 0.035, 0.20], "adjustAxis": [0.0, -1.0, 0.0]},
            {"type": "machine_pad", "id": "calf_post", "center": [0.0, 0.195, -0.06], "halfSize": [0.04, 0.195, 0.045], "structural": True, "adjustWith": "calf_seat"},
            {"type": "calf_block", "id": "calf_block", "position": [0.0, 0.0, 0.42], "height": 0.075, "width": 0.52, "depth": 0.14},
        ),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom",),
        primary_support=(("calf_seat", "pelvis"),),
        com_sites=(),
    ),
    "seated_bench_calf": StanceProfile(
        name="seated_bench_calf",
        default_pelvis_pos_r=(0.0, 0.53, 0.0),
        support_sites=(
            SupportSite("pelvis_bottom", (0.0, 0.422, 0.0), (180.0, 280.0, 180.0), bilateral=True),
            SupportSite("ball_sole_l", (0.16, 0.076, 0.43), (180.0, 240.0, 180.0)),
            SupportSite("toe_tip_l", (0.16, 0.076, 0.49), (160.0, 240.0, 160.0)),
            SupportSite("ball_sole_r", (-0.16, 0.076, 0.43), (180.0, 240.0, 180.0)),
            SupportSite("toe_tip_r", (-0.16, 0.076, 0.49), (160.0, 240.0, 160.0)),
        ),
        end_support_sites=(
            SupportSite("pelvis_bottom", (0.0, 0.422, 0.0), (180.0, 280.0, 180.0), bilateral=True),
            SupportSite("ball_sole_l", (0.16, 0.076, 0.445), (140.0, 240.0, 40.0)),
            SupportSite("toe_tip_l", (0.16, 0.076, 0.49), (160.0, 240.0, 160.0)),
            SupportSite("ball_sole_r", (-0.16, 0.076, 0.445), (140.0, 240.0, 40.0)),
            SupportSite("toe_tip_r", (-0.16, 0.076, 0.49), (160.0, 240.0, 160.0)),
        ),
        support_bodies=("pelvis", "toes_l", "toes_r"),
        static_props=(
            {"type": "bench", "id": "bench", "position": [0.0, 0.0, -0.42], "height": 0.415, "length": 1.10, "width": 0.32},
            {"type": "calf_block", "id": "calf_block", "position": [0.0, 0.0, 0.47], "height": 0.075, "width": 0.52, "depth": 0.14},
        ),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom",),
        primary_support=(("bench_seat", "pelvis"),),
        com_sites=(),
    ),
    "prone_machine": StanceProfile(
        name="prone_machine",
        default_pelvis_pos_r=(0.0, 0.60, 0.05),
        support_sites=(
            SupportSite("pelvis_front", (0.0, 0.48, 0.05), (140.0, 260.0, 140.0), bilateral=True),
            SupportSite("chest_sternum", (0.0, 0.48, 0.44), (120.0, 240.0, 120.0), bilateral=True),
        ),
        support_bodies=("pelvis", "torso", "capitate_l", "capitate_r"),
        static_props=(
            {"type": "machine_pad", "id": "prone_pad", "center": [0.0, 0.43, 0.24], "halfSize": [0.20, 0.04, 0.48]},
            {"type": "machine_pad", "id": "prone_leg_b", "center": [0.0, 0.20, -0.14], "halfSize": [0.04, 0.20, 0.04], "structural": True},
            {"type": "machine_pad", "id": "prone_leg_f", "center": [0.0, 0.20, 0.62], "halfSize": [0.04, 0.20, 0.04], "structural": True},
        ),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom", "upper_back"),
        primary_support=(("prone_pad", "torso"), ("prone_pad", "pelvis")),
        hand_anchors=("l", "r"),
        com_sites=(),
    ),
    # High flat bench open beneath the chest so a straight barbell hangs and pulls cleanly to the underside
    "seal_row_bench": StanceProfile(
        name="seal_row_bench",
        default_pelvis_pos_r=(0.0, 0.99, 0.05),
        support_sites=(
            SupportSite("pelvis_front", (0.0, 0.912, 0.05), (140.0, 260.0, 140.0), bilateral=True),
            SupportSite("chest_sternum", (0.0, 0.912, 0.44), (120.0, 240.0, 120.0), bilateral=True),
            SupportSite("knee_front_l", (0.10, 0.912, -0.38), (40.0, 160.0, 40.0)),
            SupportSite("knee_front_r", (-0.10, 0.912, -0.38), (40.0, 160.0, 40.0)),
        ),
        support_bodies=("pelvis", "torso", "femur_l", "femur_r", "tibia_l", "tibia_r"),
        static_props=(
            {"type": "machine_pad", "id": "seal_pad", "center": [0.0, 0.875, -0.10], "halfSize": [0.16, 0.035, 0.70]},
            {"type": "machine_pad", "id": "seal_rail", "center": [0.0, 0.82, 0.04], "halfSize": [0.03, 0.02, 0.82], "structural": True},
            {"type": "machine_pad", "id": "seal_leg_b", "center": [0.0, 0.40, -0.76], "halfSize": [0.035, 0.40, 0.035], "structural": True},
            {"type": "machine_pad", "id": "seal_foot_b", "center": [0.0, 0.02, -0.76], "halfSize": [0.24, 0.02, 0.04], "structural": True},
            {"type": "machine_pad", "id": "seal_leg_f", "center": [0.0, 0.40, 0.84], "halfSize": [0.035, 0.40, 0.035], "structural": True},
            {"type": "machine_pad", "id": "seal_foot_f", "center": [0.0, 0.02, 0.84], "halfSize": [0.24, 0.02, 0.04], "structural": True},
        ),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom", "upper_back"),
        primary_support=(("seal_pad", "torso"), ("seal_pad", "pelvis")),
        com_sites=(),
    ),
    "hanging_bar": StanceProfile(
        name="hanging_bar",
        default_pelvis_pos_r=(0.0, 1.24, -0.02),
        support_sites=(),
        support_bodies=("capitate_l", "capitate_r"),
        static_props=({"type": "pullup_bar", "id": "pbar", "position": [0.0, 0.0, 0.0], "height": 2.28, "width": 1.18},),
        drop_to_floor=False,
        com_sites=(),
        suspended_grip=True,
        t_settle=0.42,
        t_hold=0.54,
    ),
    "dip_bars": StanceProfile(
        name="dip_bars",
        default_pelvis_pos_r=(0.0, 1.24, -0.04),
        support_sites=(),
        support_bodies=("capitate_l", "capitate_r"),
        static_props=({"type": "dip_bars", "id": "dbars", "position": [0.0, 0.0, 0.0], "height": 1.24, "width": 0.56},),
        drop_to_floor=False,
        com_sites=(),
        suspended_grip=True,
        t_settle=0.38,
        t_hold=0.68,
    ),
    "floor_prone_forearms": StanceProfile(
        name="floor_prone_forearms",
        default_pelvis_pos_r=(0.0, 0.22, -0.05),
        # A plank is held on the forearms and toes throughout; the knees never touch down
        support_sites=(
            SupportSite("elbow_back_l", (0.18, 0.015, 0.44), (160.0, 260.0, 160.0)),
            SupportSite("forearm_ulnar_l", (0.16, 0.015, 0.68), (140.0, 240.0, 140.0)),
            SupportSite("elbow_back_r", (-0.18, 0.015, 0.44), (160.0, 260.0, 160.0)),
            SupportSite("forearm_ulnar_r", (-0.16, 0.015, 0.68), (140.0, 240.0, 140.0)),
            SupportSite("toe_tip_l", (0.12, 0.012, -0.96), (160.0, 280.0, 160.0)),
            SupportSite("toe_tip_r", (-0.12, 0.012, -0.96), (160.0, 280.0, 160.0)),
        ),
        support_bodies=("ulna_l", "ulna_r", "radius_l", "radius_r", "toes_l", "toes_r"),
        floor_bodies=("ulna_l", "ulna_r", "radius_l", "radius_r", "toes_l", "toes_r"),
        forearm_floor=True,
        com_sites=(),
    ),
    "floor_prone_hands": StanceProfile(
        name="floor_prone_hands",
        default_pelvis_pos_r=(0.0, 0.34, -0.05),
        support_sites=(
            SupportSite("toe_tip_l", (0.10, 0.025, -0.82), (140.0, 240.0, 140.0)),
            SupportSite("toe_tip_r", (-0.10, 0.025, -0.82), (140.0, 240.0, 140.0)),
        ),
        support_bodies=("capitate_l", "capitate_r", "toes_l", "toes_r"),
        floor_bodies=("capitate_l", "secondmc_l", "thirdmc_l", "fourthmc_l", "fifthmc_l", "capitate_r", "secondmc_r", "thirdmc_r", "fourthmc_r", "fifthmc_r", "toes_l", "toes_r"),
        hand_floor_sides=("l", "r"),
        com_sites=(),
    ),
    "floor_prone_roll": StanceProfile(
        name="floor_prone_roll",
        default_pelvis_pos_r=(0.0, 0.40, -0.04),
        support_sites=(
            SupportSite("toe_tip_l", (0.10, 0.025, -0.82), (140.0, 240.0, 140.0)),
            SupportSite("toe_tip_r", (-0.10, 0.025, -0.82), (140.0, 240.0, 140.0)),
        ),
        support_bodies=("capitate_l", "capitate_r", "toes_l", "toes_r"),
        floor_bodies=("toes_l", "toes_r"),
        com_sites=(),
    ),
    "floor_supine": StanceProfile(
        name="floor_supine",
        default_pelvis_pos_r=(0.0, 0.12, 0.0),
        support_sites=(
            SupportSite("pelvis_back", (0.0, 0.02, 0.0), (80.0, 220.0, 80.0)),
            SupportSite("upper_back", (0.0, 0.02, -0.44), (80.0, 220.0, 80.0)),
            *_foot_sites(0.16, -0.16, 0.36, 0.51),
        ),
        # Crunch end curls the shoulder blades off the floor about the sacrum, which stays planted with the feet
        end_support_sites=(
            SupportSite("pelvis_back", (0.0, 0.02, 0.0), (120.0, 260.0, 120.0)),
            *_foot_sites(0.16, -0.16, 0.36, 0.51),
        ),
        support_bodies=("pelvis", "calcn_l", "calcn_r", "toes_l", "toes_r"),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom",),
        com_sites=(),
    ),
    "floor_supine_long": StanceProfile(
        name="floor_supine_long",
        default_pelvis_pos_r=(0.0, 0.12, 0.0),
        # Legs out straight, heels down: the back and glutes lie on the floor
        support_sites=(
            SupportSite("pelvis_back", (0.0, 0.02, 0.0), (80.0, 220.0, 80.0)),
            SupportSite("upper_back", (0.0, 0.02, -0.44), (80.0, 220.0, 80.0)),
            SupportSite("heel_sole_l", (0.10, 0.02, 0.84), (190.0, 260.0, 190.0)),
            SupportSite("heel_sole_r", (-0.10, 0.02, 0.84), (190.0, 260.0, 190.0)),
        ),
        support_bodies=("pelvis", "calcn_l", "calcn_r"),
        drop_to_floor=False,
        world_anchors=("pelvis_bottom",),
        com_sites=(),
    ),
    "floor_bridge": StanceProfile(
        name="floor_bridge",
        default_pelvis_pos_r=(0.0, 0.12, 0.0),
        support_sites=(
            SupportSite("pelvis_back", (0.0, 0.02, 0.0), (60.0, 180.0, 60.0)),
            SupportSite("upper_back", (0.0, 0.02, -0.44), (90.0, 220.0, 90.0)),
            *_foot_sites(0.16, -0.16, 0.44, 0.59),
        ),
        end_support_sites=(
            SupportSite("upper_back", (0.0, 0.02, -0.44), (90.0, 220.0, 90.0)),
            *_foot_sites(0.16, -0.16, 0.44, 0.59),
        ),
        support_bodies=("torso", "calcn_l", "calcn_r", "toes_l", "toes_r"),
        drop_to_floor=False,
        world_anchors=("upper_back",),
        com_sites=(),
    ),
    "floor_side_l": StanceProfile(
        name="floor_side_l",
        default_pelvis_pos_r=(-0.22, 0.28, 0.02),
        # Left forearm directly under the shoulder, left foot resting on its lateral edge so legs stay straight
        support_sites=(
            SupportSite("elbow_back_l", (0.34, 0.015, -0.08), (220.0, 300.0, 220.0)),
            SupportSite("forearm_ulnar_l", (0.34, 0.015, 0.20), (200.0, 280.0, 200.0)),
            SupportSite("heel_lat_l", (-1.00, 0.015, -0.08), (180.0, 260.0, 180.0)),
            SupportSite("ball_lat_l", (-1.00, 0.015, 0.08), (160.0, 240.0, 160.0)),
        ),
        support_bodies=("ulna_l", "radius_l", "capitate_l", "calcn_l", "toes_l"),
        floor_bodies=("ulna_l", "radius_l", "capitate_l", "secondmc_l", "thirdmc_l", "fourthmc_l", "fifthmc_l", "calcn_l", "toes_l"),
        forearm_floor=True,
        hand_floor_sides=("l",),
        # The forearm bearing the body is planted from elbow to wrist: resting on its round hull alone it rolled up onto the upper arm
        world_anchors=("elbow_back_l", "forearm_ulnar_l"),
        com_sites=("elbow_back_l", "forearm_ulnar_l", "heel_lat_l", "ball_lat_l"),
        com_offset_r=(0.0, 0.02),
        t_settle=0.46,
    ),
    "floor_side_bench_l": StanceProfile(
        name="floor_side_bench_l",
        default_pelvis_pos_r=(0.0, 0.40, 0.03),
        # Left forearm on the floor, the top (right) leg's inner shin on the bench end; the bottom leg hangs free past its rail
        support_sites=(
            SupportSite("elbow_back_l", (0.48, 0.02, -0.08), (220.0, 300.0, 220.0)),
            SupportSite("forearm_ulnar_l", (0.48, 0.02, 0.20), (200.0, 280.0, 200.0)),
            SupportSite("shin_medial_r", (-0.72, 0.44, 0.06), (160.0, 240.0, 160.0), normal=(0.0, 1.0, 0.0)),
        ),
        support_bodies=("ulna_l", "radius_l", "capitate_l", "tibia_r"),
        floor_bodies=("ulna_l", "radius_l", "capitate_l", "secondmc_l", "thirdmc_l", "fourthmc_l", "fifthmc_l"),
        static_props=({"type": "bench", "id": "bench", "position": [-0.72, 0.0, -0.54], "height": 0.44, "length": 1.24, "width": 0.30, "rotationYDeg": 180.0},),
        forearm_floor=True,
        hand_floor_sides=("l",),
        world_anchors=("elbow_back_l", "forearm_ulnar_l"),
        com_sites=("elbow_back_l", "forearm_ulnar_l", "shin_medial_r"),
        t_settle=0.46,
    ),
    "back_ext_bench": StanceProfile(
        name="back_ext_bench",
        default_pelvis_pos_r=(0.0, 0.74, 0.04),
        support_sites=(
            SupportSite("pelvis_front", (0.0, 0.71, 0.04), (140.0, 240.0, 140.0), normal=(0.0, 0.74, -0.67), bilateral=True),
            SupportSite("ball_sole_l", (0.14, 0.18, -0.56), (160.0, 220.0, 160.0), normal=(0.0, 0.70, 0.70), bilateral=True),
            SupportSite("ball_sole_r", (-0.14, 0.18, -0.56), (160.0, 220.0, 160.0), normal=(0.0, 0.70, 0.70), bilateral=True),
        ),
        support_bodies=("calcn_l", "calcn_r", "toes_l", "toes_r"),
        static_props=(
            {"type": "machine_pad", "id": "bext_hip", "center": [0.0, 0.605, -0.02], "halfSize": [0.22, 0.045, 0.11], "eulerDeg": [-42.0, 0.0, 0.0]},
            {"type": "machine_pad", "id": "bext_foot", "center": [0.0, 0.11, -0.68], "halfSize": [0.24, 0.10, 0.025], "eulerDeg": [-42.0, 0.0, 0.0], "structural": True},
            {"type": "machine_pad", "id": "bext_strut", "center": [0.0, 0.25, -0.35], "halfSize": [0.03, 0.03, 0.40], "eulerDeg": [-32.0, 0.0, 0.0], "structural": True},
            {"type": "machine_pad", "id": "bext_post", "center": [0.0, 0.28, 0.04], "halfSize": [0.03, 0.28, 0.03], "structural": True},
            {"type": "machine_pad", "id": "bext_base", "center": [0.0, 0.02, -0.26], "halfSize": [0.26, 0.02, 0.46], "structural": True},
        ),
        drop_to_floor=False,
        world_anchors=("thigh_dist_l", "thigh_dist_r", "ankle_back_l", "ankle_back_r"),
        primary_support=(("bext_hip", "pelvis"),),
        com_sites=(),
    ),
}

# Legs-up bench press: the feet float over the hips, so only the back and glutes bear on the pad
STANCES["supine_bench_legs_up"] = replace(
    STANCES["supine_bench"],
    name="supine_bench_legs_up",
    support_sites=STANCES["supine_bench"].support_sites[:2],
    support_bodies=("pelvis", "torso"),
)

# Incline push-up: the hands on a bench, the feet on the floor
STANCES["floor_prone_hands_bench"] = replace(
    STANCES["floor_prone_hands"],
    name="floor_prone_hands_bench",
    static_props=({"type": "box", "id": "hand_bench", "position": [0.0, 0.0, 0.17], "height": 0.45, "width": 0.72, "depth": 0.30},),
)

# Box incline push-up: hands on a 58 cm plyo box, feet on the floor
STANCES["floor_prone_hands_box"] = replace(
    STANCES["floor_prone_hands"],
    name="floor_prone_hands_box",
    static_props=({"type": "box", "id": "hand_box", "position": [0.0, 0.0, 0.22], "height": 0.58, "width": 0.68, "depth": 0.40},),
)

# Floor-seated unilateral cable curl: right foot flat, left leg extended forward, left palm posted behind the hip
STANCES["floor_seated_posted_l"] = StanceProfile(
    name="floor_seated_posted_l",
    default_pelvis_pos_r=(0.0, 0.12, 0.0),
    support_sites=(
        SupportSite("pelvis_bottom", (0.0, 0.02, 0.0), (140.0, 260.0, 140.0), bilateral=True),
        *_foot_sites(0.22, -0.22, 0.32, 0.475, sides=("r",)),
        SupportSite("heel_sole_l", (0.18, 0.02, 0.82), (160.0, 240.0, 160.0)),
    ),
    support_bodies=("pelvis", "calcn_r", "toes_r", "calcn_l", "capitate_l"),
    drop_to_floor=False,
    floor_bodies=("calcn_r", "toes_r", "calcn_l", "capitate_l", "secondmc_l", "thirdmc_l", "fourthmc_l", "fifthmc_l"),
    hand_floor_sides=("l",),
    world_anchors=("pelvis_bottom",),
    com_sites=(),
)

# Knee push-up: the body hinges at the knees, the shins raised behind
STANCES["floor_prone_hands_knees"] = replace(
    STANCES["floor_prone_hands"],
    name="floor_prone_hands_knees",
    support_sites=(
        SupportSite("knee_front_l", (0.10, 0.0, -0.40), (140.0, 240.0, 140.0)),
        SupportSite("knee_front_r", (-0.10, 0.0, -0.40), (140.0, 240.0, 140.0)),
    ),
    support_bodies=("capitate_l", "capitate_r", "patella_l", "patella_r"),
    floor_bodies=(*STANCES["floor_prone_hands"].floor_bodies[:-2], "patella_l", "patella_r"),
)

# Ring dip: the same support as parallel bars, on rings hung clear of the shoulders
STANCES["rings"] = replace(
    STANCES["dip_bars"],
    name="rings",
    static_props=({"type": "rings", "id": "rings", "position": [0.0, 0.0, 0.0], "height": 1.20, "width": 0.62, "turnOutDeg": 15.0},),
)

# Upper-body machines: the legs work no pad, so the feet plant on the floor and the thighs slope down to them
STANCES["seated_machine_feet"] = replace(
    STANCES["seated_machine"],
    name="seated_machine_feet",
    support_sites=(*STANCES["seated_machine"].support_sites, *_foot_sites(0.18, -0.18, 0.32, 0.47)),
    support_bodies=(*STANCES["seated_machine"].support_bodies, "calcn_l", "calcn_r", "toes_l", "toes_r"),
)

# Concentration curls: the legs spread wide, so the dumbbell hanging between them clears the shins
STANCES["seated_wide"] = replace(
    STANCES["seated_free"],
    name="seated_wide",
    support_sites=(STANCES["seated_free"].support_sites[0], *_foot_sites(0.28, -0.28, 0.32, 0.47)),
)

# The dumbbell across the hips pins the hips lower, so the feet plant closer to keep the knees near a right angle
# Bilateral glute bridge pivoting on the upper traps (bar_shelf) so the hips thrust above the shoulder-knee line
STANCES["floor_bridge_thrust"] = StanceProfile(
    name="floor_bridge_thrust",
    default_pelvis_pos_r=(0.0, 0.12, 0.0),
    support_sites=(
        SupportSite("pelvis_back", (0.0, 0.02, 0.0), (60.0, 180.0, 60.0)),
        SupportSite("bar_shelf", (0.0, 0.02, -0.54), (90.0, 220.0, 90.0)),
        *_foot_sites(0.16, -0.16, 0.38, 0.53),
    ),
    end_support_sites=(
        SupportSite("bar_shelf", (0.0, 0.02, -0.54), (90.0, 220.0, 90.0)),
        *_foot_sites(0.16, -0.16, 0.38, 0.53),
    ),
    support_bodies=("torso", "calcn_l", "calcn_r", "toes_l", "toes_r"),
    drop_to_floor=False,
    world_anchors=("bar_shelf",),
    com_sites=(),
)

# A single-leg calf raise from a step's edge, the heel hanging off it, the free palm steadying the body on a box beside it
STANCES["step_edge_calf_l"] = replace(
    STANCES["standing_unilateral_calf_l"],
    name="step_edge_calf_l",
    support_sites=(
        SupportSite("ball_sole_l", (0.06, 0.076, 0.01), (220.0, 260.0, 220.0)),
        SupportSite("toe_tip_l", (0.06, 0.076, 0.07), (180.0, 240.0, 180.0)),
    ),
    end_support_sites=(
        SupportSite("ball_sole_l", (0.06, 0.076, 0.025), (160.0, 260.0, 40.0)),
        SupportSite("toe_tip_l", (0.06, 0.076, 0.07), (180.0, 240.0, 180.0)),
    ),
    static_props=(
        {"type": "calf_block", "id": "calf_block", "position": [0.06, 0.0, 0.09], "height": 0.075, "width": 0.42, "depth": 0.16},
        {"type": "box", "id": "hand_box", "position": [-0.46, 0.0, 0.10], "height": 0.98, "width": 0.30, "depth": 0.30},
    ),
    hand_floor_sides=("r",),
    # The body shifts off the dumbbell's side so the CoM, dumbbell and all, stays over the toe pads rather than hanging on the palm
    com_offset_r=(-0.04, 0.02),
)

# Pike push-up: the feet walked in toward the hands, the hips piked high
STANCES["floor_pike_hands"] = replace(
    STANCES["floor_prone_hands"],
    name="floor_pike_hands",
    support_sites=(
        SupportSite("toe_tip_l", (0.10, 0.025, -0.45), (140.0, 240.0, 140.0)),
        SupportSite("toe_tip_r", (-0.10, 0.025, -0.45), (140.0, 240.0, 140.0)),
    ),
)

# Deficit deadlift: standing on a 4 cm plinth, the bar still on the floor
STANCES["standing_deficit"] = replace(
    STANCES["standing_bilateral"],
    name="standing_deficit",
    default_pelvis_pos_r=(0.0, 0.97, -0.02),
    support_sites=_foot_sites(0.15, -0.15, -0.10, 0.055, y=0.04),
    static_props=({"type": "box", "id": "plinth", "position": [0.0, 0.0, 0.0], "height": 0.04, "width": 0.44, "depth": 0.40},),
    floor_target_z=0.04,
)

# Hip thrust machine: the upper back on a backrest sloping up toward the head, the feet on the floor frame
STANCES["hip_thrust_machine"] = replace(
    STANCES["hip_thrust_bench"],
    name="hip_thrust_machine",
    static_props=(
        {"type": "machine_pad", "id": "htm_back_pad", "center": [0.0, 0.502, -0.29], "halfSize": [0.2, 0.04, 0.25], "eulerDeg": [23.0, 0.0, 0.0]},
        {"type": "machine_pad", "id": "htm_post", "center": [0.0, 0.21, -0.42], "halfSize": [0.05, 0.21, 0.05], "structural": True},
    ),
    primary_support=(("htm_back_pad", "torso"),),
)

# Reverse hyperextension machine: prone on a high 4-post pad gripping forward handles while legs swing a pendulum below
STANCES["reverse_hyper"] = StanceProfile(
    name="reverse_hyper",
    default_pelvis_pos_r=(0.0, 1.05, 0.10),
    support_sites=(
        SupportSite("pelvis_front", (0.0, 0.93, 0.10), (140.0, 260.0, 140.0), bilateral=True),
        SupportSite("chest_sternum", (0.0, 0.93, 0.49), (120.0, 240.0, 120.0), bilateral=True),
    ),
    support_bodies=("pelvis", "torso", "capitate_l", "capitate_r"),
    static_props=(
        {"type": "machine_pad", "id": "rhyper_pad", "center": [0.0, 0.88, 0.50], "halfSize": [0.22, 0.04, 0.36]},
        {"type": "machine_pad", "id": "rhyper_post_bl", "center": [0.24, 0.43, 0.22], "halfSize": [0.025, 0.43, 0.025], "structural": True},
        {"type": "machine_pad", "id": "rhyper_post_br", "center": [-0.24, 0.43, 0.22], "halfSize": [0.025, 0.43, 0.025], "structural": True},
        {"type": "machine_pad", "id": "rhyper_post_fl", "center": [0.24, 0.43, 0.86], "halfSize": [0.025, 0.43, 0.025], "structural": True},
        {"type": "machine_pad", "id": "rhyper_post_fr", "center": [-0.24, 0.43, 0.86], "halfSize": [0.025, 0.43, 0.025], "structural": True},
        {"type": "machine_pad", "id": "rhyper_base_l", "center": [0.24, 0.02, 0.54], "halfSize": [0.03, 0.02, 0.42], "structural": True},
        {"type": "machine_pad", "id": "rhyper_base_r", "center": [-0.24, 0.02, 0.54], "halfSize": [0.03, 0.02, 0.42], "structural": True},
    ),
    drop_to_floor=False,
    world_anchors=("pelvis_bottom", "upper_back"),
    primary_support=(("rhyper_pad", "torso"), ("rhyper_pad", "pelvis")),
    hand_anchors=("l", "r"),
    com_sites=(),
)

# Reverse hyperextension on a 30-deg incline bench: prone facing down the backrest, hips at the high edge, gripping bench rails
STANCES["reverse_hyper_incline"] = StanceProfile(
    name="reverse_hyper_incline",
    default_pelvis_pos_r=(0.0, 0.93, -0.072),
    support_sites=(
        SupportSite("pelvis_front", (0.0, 0.865, -0.052), (140.0, 260.0, 140.0), normal=(0.0, 0.866, 0.500), bilateral=True),
        SupportSite("chest_sternum", (0.0, 0.655, 0.308), (120.0, 240.0, 120.0), normal=(0.0, 0.866, 0.500), bilateral=True),
    ),
    support_bodies=("pelvis", "torso", "capitate_l", "capitate_r"),
    static_props=({"type": "bench", "id": "bench", "position": [0.0, 0.0, 0.45], "height": 0.44, "length": 1.24, "width": 0.30, "inclineDeg": 30.0},),
    drop_to_floor=False,
    world_anchors=("pelvis_bottom", "upper_back"),
    primary_support=(("bench_back", "torso"), ("bench_back", "pelvis")),
    hand_anchors=("l", "r"),
    com_sites=(),
)

# Reverse hyperextension on a standard flat long bench: prone with hips at rear edge and hands gripping bench sides
STANCES["reverse_hyper_bench"] = StanceProfile(
    name="reverse_hyper_bench",
    default_pelvis_pos_r=(0.0, 0.56, 0.0),
    support_sites=(
        SupportSite("pelvis_front", (0.0, 0.45, 0.00), (140.0, 260.0, 140.0), bilateral=True),
        SupportSite("chest_sternum", (0.0, 0.45, 0.39), (120.0, 240.0, 120.0), bilateral=True),
    ),
    support_bodies=("pelvis", "torso", "capitate_l", "capitate_r"),
    static_props=({"type": "bench", "id": "bench", "position": [0.0, 0.0, 0.48], "height": 0.44, "length": 1.24, "width": 0.30},),
    drop_to_floor=False,
    world_anchors=("pelvis_bottom", "upper_back"),
    primary_support=(("bench_back", "torso"), ("bench_back", "pelvis")),
    hand_anchors=("l", "r"),
    com_sites=(),
)

# Reverse plank: face up on the palms and heels, the body one straight incline from the heels up to the shoulders
STANCES["floor_reverse_plank"] = StanceProfile(
    name="floor_reverse_plank",
    default_pelvis_pos_r=(0.0, 0.42, 0.0),
    support_sites=(
        SupportSite("heel_sole_l", (0.10, 0.02, 0.76), (190.0, 260.0, 190.0)),
        SupportSite("heel_sole_r", (-0.10, 0.02, 0.76), (190.0, 260.0, 190.0)),
    ),
    support_bodies=("capitate_l", "capitate_r", "calcn_l", "calcn_r"),
    floor_bodies=("capitate_l", "secondmc_l", "thirdmc_l", "fourthmc_l", "fifthmc_l", "capitate_r", "secondmc_r", "thirdmc_r", "fourthmc_r", "fifthmc_r", "calcn_l", "calcn_r"),
    hand_floor_sides=("l", "r"),
    com_sites=(),
)

# Pistol squat: the weight rides over the front of the standing foot, the shin leaning well past the toes at depth
STANCES["standing_pistol_l"] = replace(
    STANCES["standing_unilateral_l"],
    name="standing_pistol_l",
    com_offset_r=(0.0, 0.14),
)

# Wall push-up: standing leaning into a vertical wall in front, feet planted on the floor, palms flat on the wall
STANCES["standing_wall"] = StanceProfile(
    name="standing_wall",
    default_pelvis_pos_r=(0.0, 0.90, 0.18),
    support_sites=_foot_sites(0.14, -0.14, -0.10, 0.055),
    support_bodies=("calcn_l", "calcn_r", "toes_l", "toes_r", "capitate_l", "capitate_r"),
    static_props=({"type": "wall", "id": "wall", "center": [0.0, 1.05, 0.86], "halfSize": [0.65, 1.05, 0.04]},),
    floor_bodies=("calcn_l", "calcn_r", "toes_l", "toes_r"),
    hand_floor_sides=("l", "r"),
    hand_support_normal=(0.0, 0.0, -1.0),
    com_sites=(),
)

# Bench dip: palms planted on a sideways bench behind the hips, heels on the floor in front
STANCES["bench_dip"] = StanceProfile(
    name="bench_dip",
    default_pelvis_pos_r=(0.0, 0.44, 0.0),
    support_sites=(
        SupportSite("heel_sole_l", (0.11, 0.02, 0.84), (190.0, 260.0, 190.0)),
        SupportSite("heel_sole_r", (-0.11, 0.02, 0.84), (190.0, 260.0, 190.0)),
    ),
    support_bodies=("capitate_l", "capitate_r", "calcn_l", "calcn_r"),
    static_props=({"type": "bench", "id": "bench", "position": [0.02, 0.0, -0.34], "height": 0.44, "length": 1.24, "width": 0.30, "rotationYDeg": 90.0},),
    floor_bodies=("capitate_l", "secondmc_l", "thirdmc_l", "fourthmc_l", "fifthmc_l", "capitate_r", "secondmc_r", "thirdmc_r", "fourthmc_r", "fifthmc_r", "calcn_l", "calcn_r"),
    hand_floor_sides=("l", "r"),
    com_sites=(),
)

# Assisted dip & pull-up machines: suspended on handles with knees supported by the assistance pad
STANCES["assisted_dip"] = StanceProfile(
    name="assisted_dip",
    default_pelvis_pos_r=(0.0, 1.18, -0.02),
    support_sites=(),
    support_bodies=("capitate_l", "capitate_r"),
    static_props=(),
    drop_to_floor=False,
    com_sites=(),
    suspended_grip=True,
    t_settle=0.38,
    t_hold=0.68,
)
STANCES["assisted_pullup"] = replace(
    STANCES["assisted_dip"],
    name="assisted_pullup",
    default_pelvis_pos_r=(0.0, 1.32, -0.02),
    t_settle=0.40,
    t_hold=0.54,
)

# Prone 34-deg incline bench with open clearance under the chest so a straight barbell hangs and pulls cleanly
STANCES["prone_incline_barbell"] = StanceProfile(
    name="prone_incline_barbell",
    default_pelvis_pos_r=(0.0, 0.70, 0.10),
    support_sites=STANCES["prone_incline_bench"].support_sites,
    support_bodies=STANCES["prone_incline_bench"].support_bodies,
    static_props=(
        {"type": "machine_pad", "id": "incline_back", "center": [0.0, 0.637, 0.209], "halfSize": [0.15, 0.03, 0.415], "eulerDeg": [-34.0, 0.0, 0.0]},
        {"type": "machine_pad", "id": "incline_seat", "center": [0.0, 0.41, -0.319], "halfSize": [0.15, 0.03, 0.186]},
        {"type": "machine_pad", "id": "incline_post_f", "center": [0.0, 0.23, 0.0], "halfSize": [0.035, 0.23, 0.035], "structural": True},
        {"type": "machine_pad", "id": "incline_post_b", "center": [0.0, 0.19, -0.40], "halfSize": [0.03, 0.19, 0.03], "structural": True},
        {"type": "machine_pad", "id": "incline_base", "center": [0.0, 0.02, -0.20], "halfSize": [0.22, 0.02, 0.26], "structural": True},
    ),
    drop_to_floor=False,
    world_anchors=("pelvis_bottom", "upper_back"),
    primary_support=(("incline_back", "torso"),),
    com_sites=(),
)

# Incline inverted row: hands gripping a waist-height bar inside a rack, heels planted on the floor in front
STANCES["incline_inverted_bar"] = StanceProfile(
    name="incline_inverted_bar",
    default_pelvis_pos_r=(0.0, 0.49, 0.01),
    support_sites=(
        SupportSite("heel_sole_l", (0.12, 0.02, 0.80), (190.0, 260.0, 190.0)),
        SupportSite("heel_sole_r", (-0.12, 0.02, 0.80), (190.0, 260.0, 190.0)),
    ),
    support_bodies=("capitate_l", "capitate_r", "calcn_l", "calcn_r"),
    static_props=({"type": "pullup_bar", "id": "pbar", "position": [0.0, 0.0, 0.0], "height": 1.05, "width": 1.24, "depth": 1.06},),
    drop_to_floor=False,
    floor_bodies=("calcn_l", "calcn_r"),
    com_sites=(),
    suspended_grip=True,
    t_settle=0.40,
    t_hold=0.52,
)

# Three-point dumbbell row bench: right knee and right palm on flat bench, left foot planted on floor
STANCES["bench_three_point_r"] = StanceProfile(
    name="bench_three_point_r",
    default_pelvis_pos_r=(0.0, 0.86, -0.22),
    support_sites=(
        *_foot_sites(0.24, -0.24, -0.34, -0.185, sides=("l",)),
        SupportSite("knee_front_r", (-0.16, 0.44, -0.32), (140.0, 240.0, 140.0)),
    ),
    support_bodies=("calcn_l", "toes_l", "patella_r", "capitate_r"),
    static_props=({"type": "bench", "id": "bench", "position": [-0.16, 0.0, 0.0], "height": 0.44, "length": 1.24, "width": 0.30},),
    drop_to_floor=False,
    floor_bodies=("calcn_l", "toes_l"),
    hand_floor_sides=("r",),
    com_sites=(),
)

# Single-leg floor glute bridge: upper back on floor, working foot near midline, arms resting along sides
STANCES["floor_bridge_unilateral_l"] = replace(
    STANCES["floor_bridge"],
    name="floor_bridge_unilateral_l",
    support_sites=(
        SupportSite("pelvis_back", (0.0, 0.02, 0.0), (60.0, 180.0, 60.0)),
        SupportSite("upper_back", (0.0, 0.02, -0.44), (90.0, 220.0, 90.0)),
        *_foot_sites(0.04, -0.16, 0.52, 0.67, sides=("l",)),
    ),
    end_support_sites=(
        SupportSite("upper_back", (0.0, 0.02, -0.44), (90.0, 220.0, 90.0)),
        *_foot_sites(0.04, -0.16, 0.52, 0.67, sides=("l",)),
    ),
    support_bodies=("torso", "calcn_l", "toes_l"),
    floor_bodies=("calcn_l", "toes_l", "capitate_l", "capitate_r"),
)

# Bench-elevated single-leg glute bridge: supine on floor pivoting on upper traps with working heel resting on a sideways bench
STANCES["floor_bridge_bench_l"] = replace(
    STANCES["floor_bridge_unilateral_l"],
    name="floor_bridge_bench_l",
    support_sites=(
        SupportSite("pelvis_back", (0.0, 0.02, 0.0), (60.0, 180.0, 60.0)),
        SupportSite("bar_shelf", (0.0, 0.03, -0.52), (90.0, 220.0, 90.0)),
        SupportSite("heel_sole_l", (0.08, 0.468, 0.58), (190.0, 260.0, 190.0)),
    ),
    end_support_sites=(
        SupportSite("bar_shelf", (0.0, 0.03, -0.52), (90.0, 220.0, 90.0)),
        SupportSite("heel_sole_l", (0.08, 0.468, 0.58), (190.0, 260.0, 190.0)),
    ),
    support_bodies=("calcn_l",),
    world_anchors=("bar_shelf",),
    static_props=({"type": "bench", "id": "bench", "position": [0.0, 0.0, 0.68], "height": 0.44, "length": 1.24, "width": 0.40, "rotationYDeg": 90.0},),
    floor_bodies=("capitate_l", "capitate_r"),
    t_hold=0.75,
)

# Single-leg hip thrust on bench: upper back on bench, working foot centered on floor
STANCES["hip_thrust_bench_unilateral_l"] = replace(
    STANCES["hip_thrust_bench"],
    name="hip_thrust_bench_unilateral_l",
    support_sites=(
        SupportSite("upper_back", (0.0, 0.452, -0.07), (100.0, 240.0, 140.0), normal=(0.0, 0.92, 0.39)),
        *_foot_sites(0.0, -0.18, 0.70, 0.85, sides=("l",)),
    ),
    support_bodies=("torso", "calcn_l", "toes_l"),
)

# Single-leg hip thrust on machine: upper back on sloped backrest, working foot centered on floor frame
STANCES["hip_thrust_machine_unilateral_l"] = replace(
    STANCES["hip_thrust_machine"],
    name="hip_thrust_machine_unilateral_l",
    support_sites=(
        SupportSite("upper_back", (0.0, 0.452, -0.07), (100.0, 240.0, 140.0), normal=(0.0, 0.92, 0.39)),
        *_foot_sites(0.0, -0.18, 0.70, 0.85, sides=("l",)),
    ),
    support_bodies=("torso", "calcn_l", "toes_l"),
)

# Side-lying on the left side: hip, trunk, and bent bottom leg rest on the floor while top palm steadies in front
STANCES["floor_side_lying_l"] = StanceProfile(
    name="floor_side_lying_l",
    default_pelvis_pos_r=(0.0, 0.14, 0.02),
    support_sites=(
        SupportSite("pelvis_bottom", (-0.22, 0.02, -0.06), (80.0, 220.0, 80.0)),
        SupportSite("upper_back", (0.38, 0.02, -0.18), (80.0, 220.0, 80.0)),
        SupportSite("thigh_dist_l", (-0.30, 0.02, 0.14), (100.0, 220.0, 100.0)),
        SupportSite("shin_medial_l", (-0.56, 0.02, -0.04), (100.0, 220.0, 100.0)),
        SupportSite("heel_sole_l", (-0.65, 0.02, -0.18), (120.0, 240.0, 120.0)),
    ),
    support_bodies=("pelvis", "torso", "femur_l", "tibia_l", "calcn_l", "capitate_r"),
    drop_to_floor=False,
    floor_bodies=("pelvis", "torso", "femur_l", "tibia_l", "calcn_l", "capitate_r"),
    hand_floor_sides=("r",),
    com_sites=(),
)

# Side-lying barbell abduction: straight bottom arm and bent bottom leg stabilize pelvis while top hand steadies Olympic barbell
STANCES["floor_side_lying_barbell_l"] = StanceProfile(
    name="floor_side_lying_barbell_l",
    default_pelvis_pos_r=(0.0, 0.14, 0.02),
    support_sites=(
        SupportSite("pelvis_bottom", (-0.22, 0.02, -0.06), (90.0, 220.0, 90.0)),
        SupportSite("upper_back", (0.38, 0.02, -0.14), (90.0, 220.0, 90.0)),
        SupportSite("thigh_dist_l", (-0.34, 0.02, 0.14), (100.0, 220.0, 100.0)),
        SupportSite("shin_medial_l", (-0.60, 0.02, 0.00), (100.0, 220.0, 100.0)),
        SupportSite("heel_sole_l", (-0.70, 0.02, -0.12), (120.0, 240.0, 120.0)),
    ),
    support_bodies=("pelvis", "torso", "femur_l", "tibia_l", "calcn_l", "capitate_l"),
    drop_to_floor=False,
    floor_bodies=("pelvis", "torso", "femur_l", "tibia_l", "calcn_l", "humerus_l", "ulna_l", "radius_l", "capitate_l"),
    hand_floor_sides=("l",),
    com_sites=(),
)

# Sit-up: lifts off the lower back onto the sit bones on the floor while feet stay anchored
STANCES["floor_situp"] = replace(
    STANCES["floor_supine"],
    name="floor_situp",
    support_sites=(
        *STANCES["floor_supine"].support_sites[:2],
        *_foot_sites(0.16, -0.16, 0.42, 0.57),
    ),
    end_support_sites=(
        SupportSite("pelvis_bottom", (0.0, 0.05, 0.04), (120.0, 260.0, 120.0)),
        *(replace(s, bilateral=True) for s in _foot_sites(0.16, -0.16, 0.42, 0.57)),
    ),
    floor_bodies=("pelvis", "calcn_l", "calcn_r", "toes_l", "toes_r"),
    world_anchors=("heel_sole_l", "heel_sole_r", "ball_sole_l", "ball_sole_r"),
)

# Athletic split-stance press: hip-width lateral spacing with moderate fore-aft stagger so CoM stays centered under rear band tension
STANCES["standing_split_press"] = replace(
    STANCES["standing_staggered"],
    name="standing_split_press",
    support_sites=(
        *_foot_sites(0.11, -0.11, 0.08, 0.235, sides=("l",)),
        *_foot_sites(0.11, -0.11, -0.24, -0.085, sides=("r",)),
    ),
    com_offset_r=(0.0, 0.04),
)

# Shrimp squat: single-leg squat balancing over the midfoot while the trailing knee drops behind
STANCES["standing_shrimp_l"] = replace(
    STANCES["standing_unilateral_l"],
    name="standing_shrimp_l",
    com_offset_r=(0.0, 0.02),
    hand_body_holds=(("r", "ankle_back_r"),),
)

# Standing hip abduction machine: left foot planted on low platform, facing the front handles
STANCES["standing_hip_abductor_l"] = replace(
    STANCES["standing_unilateral_l"],
    name="standing_hip_abductor_l",
    default_pelvis_pos_r=(0.06, 1.04, -0.02),
    support_sites=_foot_sites(0.06, -0.15, -0.10, 0.055, y=0.12, sides=("l",)),
    static_props=({"type": "box", "id": "platform", "position": [0.0, 0.0, -0.02], "height": 0.12, "width": 0.62, "depth": 0.44},),
    floor_target_z=0.12,
    hand_anchors=("l", "r"),
)

# Nordic curl bench: knees and shins on a raised pad, ankles locked under a rear roller so the body lowers straight
STANCES["nordic_bench"] = StanceProfile(
    name="nordic_bench",
    default_pelvis_pos_r=(0.0, 0.88, 0.0),
    support_sites=(
        SupportSite("knee_front_l", (0.092, 0.38, -0.04), (20.0, 260.0, 160.0), normal=(0.0, 1.0, 0.0)),
        SupportSite("knee_front_r", (-0.092, 0.38, -0.04), (20.0, 260.0, 160.0), normal=(0.0, 1.0, 0.0)),
        SupportSite("shin_low_l", (0.086, 0.385, -0.36), (140.0, 240.0, 140.0), normal=(0.0, 1.0, 0.0)),
        SupportSite("shin_low_r", (-0.086, 0.385, -0.36), (140.0, 240.0, 140.0), normal=(0.0, 1.0, 0.0)),
        SupportSite("ankle_back_l", (0.088, 0.48, -0.36), (160.0, 260.0, 160.0), normal=(0.0, -1.0, 0.0)),
        SupportSite("ankle_back_r", (-0.088, 0.48, -0.36), (160.0, 260.0, 160.0), normal=(0.0, -1.0, 0.0)),
    ),
    support_bodies=("patella_l", "patella_r", "tibia_l", "tibia_r"),
    static_props=(
        {"type": "machine_pad", "id": "nordic_pad", "center": [0.0, 0.340, -0.225], "halfSize": [0.22, 0.04, 0.165]},
        {"type": "machine_pad", "id": "nordic_ankle_roller", "center": [0.0, 0.520, -0.36], "halfSize": [0.24, 0.035, 0.035]},
        {"type": "machine_pad", "id": "nordic_post_f", "center": [0.0, 0.17, -0.08], "halfSize": [0.035, 0.17, 0.035], "structural": True},
        {"type": "machine_pad", "id": "nordic_post_l", "center": [0.24, 0.275, -0.36], "halfSize": [0.025, 0.275, 0.025], "structural": True},
        {"type": "machine_pad", "id": "nordic_post_r", "center": [-0.24, 0.275, -0.36], "halfSize": [0.025, 0.275, 0.025], "structural": True},
        {"type": "machine_pad", "id": "nordic_base_l", "center": [0.24, 0.02, -0.22], "halfSize": [0.03, 0.02, 0.24], "structural": True},
        {"type": "machine_pad", "id": "nordic_base_r", "center": [-0.24, 0.02, -0.22], "halfSize": [0.03, 0.02, 0.24], "structural": True},
        {"type": "machine_pad", "id": "nordic_cross_f", "center": [0.0, 0.02, -0.08], "halfSize": [0.24, 0.02, 0.03], "structural": True},
    ),
    drop_to_floor=False,
    world_anchors=("shin_low_l", "shin_low_r", "ankle_back_l", "ankle_back_r"),
    com_sites=(),
    t_settle=0.75,
    t_hold=0.55,
)

# Smith good morning: start forward over forefoot so the hips can hinge back deeply along the vertical Smith rails
STANCES["standing_smith_goodmorning"] = replace(
    STANCES["standing_bilateral"],
    name="standing_smith_goodmorning",
    com_offset_r=(0.0, 0.08),
    end_com_sites=STANCES["standing_bilateral"].com_sites,
    end_com_offset_r=(0.0, -0.04),
)

# Seated good morning: same low-row bench and footplate, freeing pelvis contact/anchor so the hips can hinge
STANCES["seated_goodmorning_bench"] = replace(
    STANCES["seated_cable_row"],
    name="seated_goodmorning_bench",
    support_bodies=("calcn_l", "calcn_r", "toes_l", "toes_r"),
    static_props=(
        *[p for p in STANCES["seated_cable_row"].static_props if p.get("id") != "footplate"],
        {"type": "machine_pad", "id": "footplate_l", "center": [0.16, 0.1475, 0.766], "halfSize": [0.08, 0.15, 0.025], "eulerDeg": [-25.0, 0.0, 0.0], "structural": True},
        {"type": "machine_pad", "id": "footplate_r", "center": [-0.16, 0.1475, 0.766], "halfSize": [0.08, 0.15, 0.025], "eulerDeg": [-25.0, 0.0, 0.0], "structural": True},
    ),
    world_anchors=(),
)

# Assisted squat: bilateral squat holding a stationary front support rail at waist/chest height
STANCES["standing_assisted_squat"] = replace(
    STANCES["standing_squat"],
    name="standing_assisted_squat",
    static_props=({"type": "support_rail", "id": "support_rail", "position": [0.0, 0.0, 0.44], "height": 1.00, "width": 0.78},),
    hand_anchors=("l", "r"),
    com_shift_limit=0.22,
)

# Leverage squat machine: feet planted flat on a raised platform under a rear-pivoted shoulder-pad yoke
STANCES["standing_leverage_squat"] = replace(
    STANCES["standing_squat"],
    name="standing_leverage_squat",
    default_pelvis_pos_r=(0.0, 1.06, -0.02),
    support_sites=_foot_sites(0.20, -0.20, -0.10, 0.055, y=0.14),
    static_props=({"type": "box", "id": "platform", "position": [0.0, 0.0, 0.0], "height": 0.14, "width": 0.72, "depth": 0.56},),
    floor_target_z=0.14,
    t_hold=0.65,
)

# Sissy squat: heels elevated on a slant block while knees drive forward and hips stay extended
STANCES["standing_sissy"] = replace(
    STANCES["standing_squat"],
    name="standing_sissy",
    default_pelvis_pos_r=(0.0, 0.98, -0.02),
    support_sites=(
        SupportSite("heel_sole_l", (0.14, 0.085, -0.10), (190.0, 260.0, 190.0)),
        SupportSite("ball_sole_l", (0.14, 0.0, 0.055), (190.0, 260.0, 190.0)),
        SupportSite("heel_sole_r", (-0.14, 0.085, -0.10), (190.0, 260.0, 190.0)),
        SupportSite("ball_sole_r", (-0.14, 0.0, 0.055), (190.0, 260.0, 190.0)),
    ),
    static_props=({"type": "calf_block", "id": "heel_block", "position": [0.0, 0.0, -0.12], "height": 0.085, "width": 0.50, "depth": 0.14},),
    com_offset_r=(0.0, 0.02),
    com_shift_limit=0.18,
    t_hold=0.80,
)

# Vertical Smith leg press: supine on floor under Smith bar, hands resting flat at sides
STANCES["floor_supine_legpress"] = StanceProfile(
    name="floor_supine_legpress",
    default_pelvis_pos_r=(0.0, 0.12, 0.0),
    support_sites=(
        SupportSite("pelvis_back", (0.0, 0.02, 0.0), (80.0, 220.0, 80.0)),
        SupportSite("upper_back", (0.0, 0.02, -0.44), (80.0, 220.0, 80.0)),
    ),
    support_bodies=("pelvis", "torso", "capitate_l", "capitate_r"),
    drop_to_floor=False,
    world_anchors=("pelvis_bottom", "upper_back"),
    floor_bodies=(
        "pelvis", "torso",
        "capitate_l", "secondmc_l", "thirdmc_l", "fourthmc_l", "fifthmc_l",
        "capitate_r", "secondmc_r", "thirdmc_r", "fourthmc_r", "fifthmc_r",
    ),
    hand_floor_sides=("l", "r"),
    com_sites=(),
)

# Superman: lying prone on the floor, pivoting on the anterior pelvis and lower belly as chest, arms, and legs lift off
STANCES["floor_prone_lift"] = StanceProfile(
    name="floor_prone_lift",
    default_pelvis_pos_r=(0.0, 0.12, 0.0),
    support_sites=(
        SupportSite("pelvis_front", (0.0, 0.015, -0.018), (90.0, 240.0, 90.0)),
        SupportSite("chest_sternum", (0.0, 0.02, 0.35), (80.0, 220.0, 80.0)),
        SupportSite("toe_tip_l", (0.10, 0.02, -0.96), (30.0, 50.0, 30.0)),
        SupportSite("toe_tip_r", (-0.10, 0.02, -0.96), (30.0, 50.0, 30.0)),
    ),
    end_support_sites=(
        SupportSite("pelvis_front", (0.0, 0.015, -0.018), (120.0, 260.0, 120.0)),
    ),
    support_bodies=("pelvis", "lumbar5", "lumbar3", "lumbar1", "femur_l", "femur_r"),
    floor_bodies=("pelvis", "lumbar5", "lumbar3", "lumbar1", "torso", "toes_l", "toes_r"),
    drop_to_floor=True,
    com_sites=(),
    t_hold=0.65,
)

# Glute bridge march: start in a bilateral supine bridge, then march the right knee up while holding hips high on the left foot
STANCES["floor_bridge_march_l"] = replace(
    STANCES["floor_bridge"],
    name="floor_bridge_march_l",
    support_sites=(
        SupportSite("upper_back", (0.0, 0.02, -0.44), (90.0, 220.0, 90.0)),
        *_foot_sites(0.14, -0.14, 0.52, 0.67),
    ),
    end_support_sites=(
        SupportSite("upper_back", (0.0, 0.02, -0.44), (90.0, 220.0, 90.0)),
        *_foot_sites(0.14, -0.14, 0.52, 0.67, sides=("l",)),
    ),
    support_bodies=("torso", "calcn_l", "toes_l"),
    floor_bodies=("calcn_l", "toes_l", "calcn_r", "toes_r"),
)

# Crow pose: squat start on balls of feet and flat palms, shifting forward onto palms only with knees resting on triceps
STANCES["floor_crow"] = StanceProfile(
    name="floor_crow",
    default_pelvis_pos_r=(0.0, 0.42, 0.02),
    support_sites=(
        SupportSite("toe_tip_l", (0.14, 0.02, 0.06), (140.0, 240.0, 140.0)),
        SupportSite("toe_tip_r", (-0.14, 0.02, 0.06), (140.0, 240.0, 140.0)),
    ),
    end_support_sites=(),
    support_bodies=("capitate_l", "capitate_r", "toes_l", "toes_r"),
    end_support_bodies=("capitate_l", "capitate_r"),
    floor_bodies=("capitate_l", "secondmc_l", "thirdmc_l", "fourthmc_l", "fifthmc_l", "capitate_r", "secondmc_r", "thirdmc_r", "fourthmc_r", "fifthmc_r", "toes_l", "toes_r"),
    hand_floor_sides=("l", "r"),
    knee_arm_contact=True,
    com_sites=("toe_tip_l", "toe_tip_r", "palm_l", "palm_r"),
    com_offset_r=(0.0, 0.07),
    end_com_sites=("palm_l", "palm_r"),
    end_com_offset_r=(0.0, 0.04),
    com_shift_limit=0.25,
    t_hold=0.90,
)

# Freestanding handstand: one-foot kick-up start on palms + left ball/toes, ending fully inverted on palms only
STANCES["floor_handstand_kick"] = StanceProfile(
    name="floor_handstand_kick",
    default_pelvis_pos_r=(0.0, 0.94, 0.22),
    support_sites=(
        SupportSite("toe_tip_l", (0.07, 0.025, 0.22), (160.0, 260.0, 160.0)),
    ),
    end_support_sites=(),
    support_bodies=("capitate_l", "capitate_r", "toes_l"),
    end_support_bodies=("capitate_l", "capitate_r"),
    floor_bodies=("capitate_l", "secondmc_l", "thirdmc_l", "fourthmc_l", "fifthmc_l", "capitate_r", "secondmc_r", "thirdmc_r", "fourthmc_r", "fifthmc_r", "toes_l"),
    hand_floor_sides=("l", "r"),
    com_sites=("toe_tip_l", "palm_l", "palm_r"),
    com_offset_r=(0.0, 0.07),
    end_com_sites=("palm_l", "palm_r"),
    end_com_offset_r=(0.0, 0.04),
    com_shift_limit=0.25,
    t_hold=0.90,
)

# Pure hands-only inverted stance (handstand push-up): both start and end balanced over the palms
STANCES["floor_handstand"] = StanceProfile(
    name="floor_handstand",
    default_pelvis_pos_r=(0.0, 1.12, 0.24),
    support_sites=(),
    support_bodies=("capitate_l", "capitate_r"),
    floor_bodies=("capitate_l", "secondmc_l", "thirdmc_l", "fourthmc_l", "fifthmc_l", "capitate_r", "secondmc_r", "thirdmc_r", "fourthmc_r", "fifthmc_r"),
    hand_floor_sides=("l", "r"),
    com_sites=("palm_l", "palm_r"),
    com_offset_r=(0.0, 0.03),
    t_hold=0.60,
)

# Wall handstand: kick-up from one foot onto a vertical wall behind the heels, stacked straight with heels touching wall
STANCES["wall_handstand"] = StanceProfile(
    name="wall_handstand",
    default_pelvis_pos_r=(0.0, 0.94, 0.06),
    support_sites=(
        SupportSite("toe_tip_l", (0.07, 0.025, 0.06), (160.0, 260.0, 160.0)),
    ),
    end_support_sites=(
        SupportSite("heel_sole_l", (0.08, 1.92, 0.45), (140.0, 80.0, 220.0), normal=(0.0, 0.0, -1.0)),
        SupportSite("heel_sole_r", (-0.08, 1.92, 0.45), (140.0, 80.0, 220.0), normal=(0.0, 0.0, -1.0)),
    ),
    support_bodies=("capitate_l", "capitate_r", "toes_l"),
    end_support_bodies=("capitate_l", "capitate_r"),
    static_props=({"type": "wall", "id": "wall", "position": [0.0, 0.0, 0.47], "width": 1.10, "height": 2.35, "depth": 0.04},),
    floor_bodies=("capitate_l", "secondmc_l", "thirdmc_l", "fourthmc_l", "fifthmc_l", "capitate_r", "secondmc_r", "thirdmc_r", "fourthmc_r", "fifthmc_r", "toes_l"),
    hand_floor_sides=("l", "r"),
    com_sites=("toe_tip_l", "palm_l", "palm_r"),
    com_offset_r=(0.0, 0.07),
    end_com_sites=("palm_l", "palm_r"),
    end_com_offset_r=(0.0, 0.04),
    com_shift_limit=0.25,
    t_hold=0.90,
)

# Half-kneeling stance: left foot flat forward, right knee and toes planted behind
STANCES["half_kneeling_l"] = StanceProfile(
    name="half_kneeling_l",
    default_pelvis_pos_r=(0.02, 0.42, -0.02),
    support_sites=(
        *_foot_sites(0.13, -0.13, 0.24, 0.395, sides=("l",)),
        SupportSite("knee_front_r", (-0.13, 0.0, -0.04), (180.0, 280.0, 180.0)),
        SupportSite("toe_tip_r", (-0.13, 0.0, -0.46), (160.0, 240.0, 160.0)),
    ),
    support_bodies=("calcn_l", "toes_l", "femur_r", "tibia_r", "toes_r"),
    floor_bodies=("calcn_l", "toes_l", "femur_r", "tibia_r", "toes_r"),
    world_anchors=("knee_front_r",),
    com_sites=("heel_sole_l", "ball_sole_l", "knee_front_r", "toe_tip_r"),
    com_offset_r=(0.03, 0.0),
    com_shift_limit=0.14,
)

# Seated on the floor with legs extended forward on the heels (for resistance band seated rows)
STANCES["seated_floor_band"] = StanceProfile(
    name="seated_floor_band",
    default_pelvis_pos_r=(0.0, 0.12, 0.0),
    support_sites=(
        SupportSite("pelvis_bottom", (0.0, 0.05, 0.0), (140.0, 260.0, 140.0), bilateral=True),
        SupportSite("heel_sole_l", (0.12, 0.01, 0.84), (190.0, 260.0, 190.0)),
        SupportSite("heel_sole_r", (-0.12, 0.01, 0.84), (190.0, 260.0, 190.0)),
    ),
    support_bodies=("pelvis", "calcn_l", "calcn_r"),
    floor_bodies=("pelvis", "calcn_l", "calcn_r"),
    drop_to_floor=False,
    world_anchors=("pelvis_bottom",),
    com_sites=(),
)

# Prone on a low hip pad with forearms resting on the floor in front (for banded lying leg curls)
STANCES["floor_prone_curl"] = StanceProfile(
    name="floor_prone_curl",
    default_pelvis_pos_r=(0.0, 0.20, 0.0),
    support_sites=(
        SupportSite("pelvis_front", (0.0, 0.082, 0.0), (160.0, 280.0, 160.0), bilateral=True),
        SupportSite("elbow_back_l", (0.18, 0.015, 0.42), (160.0, 260.0, 160.0)),
        SupportSite("forearm_ulnar_l", (0.12, 0.015, 0.64), (140.0, 240.0, 140.0)),
        SupportSite("elbow_back_r", (-0.18, 0.015, 0.42), (160.0, 260.0, 160.0)),
        SupportSite("forearm_ulnar_r", (-0.12, 0.015, 0.64), (140.0, 240.0, 140.0)),
    ),
    support_bodies=("pelvis", "ulna_l", "ulna_r", "radius_l", "radius_r"),
    static_props=({"type": "machine_pad", "id": "curl_mat", "center": [0.0, 0.04, -0.06], "halfSize": [0.22, 0.04, 0.24]},),
    floor_bodies=("ulna_l", "ulna_r", "radius_l", "radius_r"),
    forearm_floor=True,
    drop_to_floor=False,
    world_anchors=("pelvis_bottom", "upper_back"),
    primary_support=(("curl_mat", "pelvis"),),
    com_sites=(),
)

# Supine long on floor -> balanced on sit bones in a V-up with straight legs and arms raised
STANCES["floor_vup"] = StanceProfile(
    name="floor_vup",
    default_pelvis_pos_r=(0.0, 0.20, 0.0),
    support_sites=(
        SupportSite("pelvis_back", (0.0, 0.02, 0.0), (80.0, 220.0, 80.0)),
        SupportSite("upper_back", (0.0, 0.02, -0.42), (80.0, 220.0, 80.0)),
        SupportSite("heel_sole_l", (0.10, 0.02, 0.90), (190.0, 260.0, 190.0)),
        SupportSite("heel_sole_r", (-0.10, 0.02, 0.90), (190.0, 260.0, 190.0)),
    ),
    end_support_sites=(
        SupportSite("pelvis_back", (0.0, 0.02, -0.04), (120.0, 260.0, 120.0)),
    ),
    support_bodies=("pelvis", "calcn_l", "calcn_r"),
    drop_to_floor=False,
    com_sites=(),
    t_hold=0.52,
)

# Kneeling Nordic hamstring curl: knees on a low pad, ankles anchored under a padded bar behind
STANCES["kneeling_nordic"] = StanceProfile(
    name="kneeling_nordic",
    default_pelvis_pos_r=(0.0, 0.60, 0.0),
    support_sites=(
        SupportSite("knee_front_l", (0.11, 0.06, -0.01), (180.0, 280.0, 180.0)),
        SupportSite("knee_front_r", (-0.11, 0.06, -0.01), (180.0, 280.0, 180.0)),
        SupportSite("ankle_back_l", (0.11, 0.16, -0.34), (160.0, 260.0, 160.0), normal=(0.0, -1.0, 0.0), bilateral=True),
        SupportSite("ankle_back_r", (-0.11, 0.16, -0.34), (160.0, 260.0, 160.0), normal=(0.0, -1.0, 0.0), bilateral=True),
    ),
    support_bodies=("patella_l", "patella_r", "femur_l", "femur_r", "tibia_l", "tibia_r"),
    static_props=(
        {"type": "machine_pad", "id": "nordic_mat", "center": [0.0, 0.03, 0.02], "halfSize": [0.24, 0.03, 0.12]},
        {"type": "machine_pad", "id": "nordic_roller", "center": [0.0, 0.23, -0.36], "halfSize": [0.24, 0.035, 0.035]},
        {"type": "machine_pad", "id": "nordic_post", "center": [0.0, 0.12, -0.44], "halfSize": [0.03, 0.12, 0.03], "structural": True},
    ),
    drop_to_floor=False,
    world_anchors=("ankle_back_l", "ankle_back_r"),
    com_sites=(),
)

# Split jerk: hip-width bilateral dip stepping into a deep front-flat / rear-ball Olympic split catch
STANCES["standing_to_split"] = StanceProfile(
    name="standing_to_split",
    default_pelvis_pos_r=(0.0, 0.91, -0.02),
    support_sites=_foot_sites(0.15, -0.15, -0.10, 0.055),
    end_support_sites=(
        *_foot_sites(0.15, -0.15, 0.24, 0.395, sides=("l",)),
        SupportSite("ball_sole_r", (-0.15, 0.04, -0.44), (160.0, 260.0, 160.0)),
        SupportSite("toe_tip_r", (-0.165, 0.0, -0.38), (160.0, 240.0, 160.0)),
    ),
    end_support_bodies=("calcn_l", "toes_l", "toes_r"),
    end_com_sites=("heel_sole_l", "ball_sole_l", "ball_sole_r"),
    end_com_offset_r=(-0.050, -0.070),
    com_shift_limit=0.25,
    t_hold=0.90,
)

# Unilateral leverage squat: left foot centered on the raised platform under rear-pivoted shoulder-pad yoke
STANCES["standing_leverage_squat_l"] = replace(
    STANCES["standing_leverage_squat"],
    name="standing_leverage_squat_l",
    default_pelvis_pos_r=(0.06, 1.06, -0.02),
    support_sites=_foot_sites(0.06, -0.15, -0.10, 0.055, y=0.14, sides=("l",)),
    support_bodies=("calcn_l", "toes_l"),
    floor_bodies=("calcn_l", "toes_l"),
    com_sites=("heel_sole_l", "ball_sole_l"),
)

# Jump squat: start flat-footed in the squat loading dip, then drive into plantarflexed triple extension on the balls of the feet
STANCES["standing_squat_to_toes"] = StanceProfile(
    name="standing_squat_to_toes",
    default_pelvis_pos_r=(0.0, 0.64, -0.14),
    support_sites=_foot_sites(0.18, -0.18, -0.10, 0.055),
    end_support_sites=(
        SupportSite("ball_sole_l", (0.18, 0.022, 0.055), (200.0, 260.0, 200.0)),
        SupportSite("toe_tip_l", (0.18, 0.0, 0.11), (180.0, 240.0, 180.0)),
        SupportSite("ball_sole_r", (-0.18, 0.022, 0.055), (200.0, 260.0, 200.0)),
        SupportSite("toe_tip_r", (-0.18, 0.0, 0.11), (180.0, 240.0, 180.0)),
    ),
    end_support_bodies=("toes_l", "toes_r"),
    end_com_sites=("ball_sole_l", "ball_sole_r"),
    end_com_offset_r=(0.0, 0.040),
    com_shift_limit=0.22,
    t_hold=0.80,
)

# Jump rope / rebound onto balls of feet: weight stays over forefoot/balls rather than rocking back to heels
STANCES["standing_to_balls"] = replace(
    STANCES["standing_squat_to_toes"],
    name="standing_to_balls",
    default_pelvis_pos_r=(0.0, 0.91, 0.01),
    com_sites=("heel_sole_l", "ball_sole_l", "heel_sole_r", "ball_sole_r"),
    com_offset_r=(0.0, 0.045),
    end_com_offset_r=(0.0, 0.035),
)

# Seated on floor sit-bones with bent knees and planted feet for rotational core twists
STANCES["floor_russian_twist"] = StanceProfile(
    name="floor_russian_twist",
    default_pelvis_pos_r=(0.0, 0.07, 0.0),
    support_sites=(
        SupportSite("pelvis_bottom", (0.0, 0.02, 0.0), (160.0, 280.0, 160.0), bilateral=True),
        *_foot_sites(0.16, -0.16, 0.42, 0.57),
    ),
    support_bodies=("pelvis", "calcn_l", "calcn_r", "toes_l", "toes_r"),
    floor_bodies=("pelvis", "calcn_l", "calcn_r", "toes_l", "toes_r"),
    drop_to_floor=False,
    world_anchors=("pelvis_bottom",),
    com_sites=(),
    t_settle=0.75,
    t_hold=0.68,
)

# Supine tabletop with upper back on a stability ball, hips bridged level, and feet flat on floor
STANCES["stability_ball_supine"] = StanceProfile(
    name="stability_ball_supine",
    default_pelvis_pos_r=(0.0, 0.52, 0.16),
    support_sites=(
        SupportSite("upper_back", (0.0, 0.644, -0.23), (360.0, 360.0, 360.0), normal=(0.0, 0.99, 0.12)),
        *_foot_sites(0.18, -0.18, 0.56, 0.71),
    ),
    support_bodies=("torso", "calcn_l", "calcn_r", "toes_l", "toes_r"),
    static_props=({"type": "stability_ball", "id": "stability_ball", "position": [0.0, 0.322, -0.23], "radius": 0.322},),
    drop_to_floor=False,
    world_anchors=("upper_back",),
    primary_support=(("stability_ball", "torso"),),
    com_sites=(),
)

# Supine tabletop on floor: lower and upper back stay flat on the floor while limbs move in mid-air
STANCES["floor_supine_tabletop"] = StanceProfile(
    name="floor_supine_tabletop",
    default_pelvis_pos_r=(0.0, 0.12, 0.0),
    support_sites=(
        SupportSite("pelvis_back", (0.0, 0.02, 0.0), (80.0, 220.0, 80.0)),
        SupportSite("upper_back", (0.0, 0.02, -0.44), (80.0, 220.0, 80.0)),
    ),
    support_bodies=("pelvis", "torso"),
    floor_bodies=("pelvis", "torso"),
    drop_to_floor=False,
    world_anchors=("pelvis_bottom", "upper_back"),
    com_sites=(),
)

# Unloaded V-up / jackknife: sacrum-only end support and CoM balance over pelvis_back
STANCES["floor_vup_hold"] = replace(
    STANCES["floor_vup"],
    name="floor_vup_hold",
    end_support_bodies=("pelvis",),
    com_sites=("pelvis_back", "upper_back", "heel_sole_l", "heel_sole_r"),
    end_com_sites=("pelvis_back",),
    end_com_offset_r=(0.0, 0.10),
    t_hold=0.80,
)

# Hollow body hold: sacrum-only end support with longer hold to settle still
STANCES["floor_vup_hollow"] = replace(
    STANCES["floor_vup"],
    name="floor_vup_hollow",
    end_support_bodies=("pelvis",),
    t_hold=0.90,
)

# Dumbbell pullover across a flat bench: upper back rests across the pad, feet planted on floor, hips bridged free
STANCES["supine_bench_across"] = StanceProfile(
    name="supine_bench_across",
    default_pelvis_pos_r=(0.0, 0.48, 0.24),
    support_sites=(
        SupportSite("upper_back", (0.0, 0.45, -0.22), (80.0, 220.0, 80.0)),
        *_foot_sites(0.22, -0.22, 0.52, 0.67),
    ),
    support_bodies=("torso", "calcn_l", "calcn_r", "toes_l", "toes_r"),
    static_props=({"type": "bench", "id": "bench", "position": [0.0, 0.0, -0.22], "height": 0.44, "length": 1.24, "width": 0.30, "rotationYDeg": 90.0},),
    drop_to_floor=False,
    world_anchors=("upper_back",),
    com_sites=(),
    primary_support=(("bench_back", "torso"),),
)

# Standing dual-cable row: squat-width feet with weight shifted slightly toward the heels to counter horizontal cable pull
STANCES["standing_cable_row"] = replace(
    STANCES["standing_squat"],
    name="standing_cable_row",
    com_offset_r=(0.0, -0.045),
)

# Renegade row: high plank gripping two dumbbells on the floor, right hand stays planted while left hand rows
STANCES["floor_prone_dumbbells"] = StanceProfile(
    name="floor_prone_dumbbells",
    default_pelvis_pos_r=(-0.12, 0.36, -0.05),
    support_sites=(
        SupportSite("toe_tip_l", (0.12, 0.025, -0.82), (140.0, 240.0, 140.0)),
        SupportSite("toe_tip_r", (-0.36, 0.025, -0.82), (140.0, 240.0, 140.0)),
    ),
    support_bodies=("capitate_r", "toes_l", "toes_r"),
    floor_bodies=("toes_l", "toes_r"),
    hand_floor_sides=("r",),
    com_sites=("toe_tip_l", "toe_tip_r"),
    com_offset_r=(-0.06, 0.86),
)

# Low inverted row: hands gripping a low rack bar (~0.88 m), heels planted forward for a ~20 deg incline
STANCES["inverted_bar"] = StanceProfile(
    name="inverted_bar",
    default_pelvis_pos_r=(0.0, 0.34, 0.16),
    support_sites=(
        SupportSite("heel_sole_l", (0.12, 0.02, 1.00), (190.0, 260.0, 190.0)),
        SupportSite("heel_sole_r", (-0.12, 0.02, 1.00), (190.0, 260.0, 190.0)),
    ),
    support_bodies=("capitate_l", "capitate_r", "calcn_l", "calcn_r"),
    static_props=({"type": "pullup_bar", "id": "pbar", "position": [0.0, 0.0, 0.0], "height": 0.88, "width": 1.28, "depth": 1.06},),
    drop_to_floor=False,
    floor_bodies=("calcn_l", "calcn_r"),
    com_sites=(),
    suspended_grip=True,
    t_settle=0.40,
    t_hold=0.52,
)

# Feet-elevated ring row: neutral grip on suspended rings with heels planted on a flat bench in front
STANCES["ring_row_bench"] = StanceProfile(
    name="ring_row_bench",
    default_pelvis_pos_r=(0.0, 0.48, 0.18),
    support_sites=(
        SupportSite("heel_sole_l", (0.09, 0.445, 1.10), (190.0, 260.0, 190.0)),
        SupportSite("heel_sole_r", (-0.09, 0.445, 1.10), (190.0, 260.0, 190.0)),
    ),
    support_bodies=("capitate_l", "capitate_r", "calcn_l", "calcn_r"),
    static_props=(
        {"type": "rings", "id": "rings", "position": [0.0, 0.0, 0.0], "height": 0.96, "width": 0.46, "turnOutDeg": 0.0},
        {"type": "bench", "id": "bench", "position": [0.0, 0.0, 1.54], "height": 0.44, "length": 1.24, "width": 0.38},
    ),
    drop_to_floor=True,
    floor_bodies=("calcn_l", "calcn_r"),
    floor_target_z=0.44,
    com_sites=(),
    suspended_grip=True,
    t_settle=0.46,
    t_hold=0.52,
)

# Vertical doorway/rack row: standing nearly upright facing chest-height vertical handles on frame uprights
STANCES["vertical_row"] = StanceProfile(
    name="vertical_row",
    default_pelvis_pos_r=(0.0, 0.90, -0.14),
    support_sites=_foot_sites(0.14, -0.14, -0.12, 0.035),
    support_bodies=("capitate_l", "capitate_r", "calcn_l", "calcn_r", "toes_l", "toes_r"),
    static_props=({"type": "pullup_bar", "id": "pbar", "position": [0.0, 0.0, 0.38], "height": 2.15, "width": 0.72, "gripHeight": 1.16},),
    drop_to_floor=False,
    floor_bodies=("calcn_l", "calcn_r", "toes_l", "toes_r"),
    com_sites=(),
    suspended_grip=True,
    t_settle=0.40,
    t_hold=0.52,
)

# Hanging gymnastic rings for front lever / tucked pulls clear of any crossbar
STANCES["hanging_rings"] = StanceProfile(
    name="hanging_rings",
    default_pelvis_pos_r=(0.0, 1.25, 0.14),
    support_sites=(),
    support_bodies=("capitate_l", "capitate_r"),
    static_props=({"type": "rings", "id": "rings", "position": [0.0, 0.0, 0.0], "height": 1.75, "width": 0.56, "turnOutDeg": 0.0},),
    drop_to_floor=False,
    com_sites=(),
    suspended_grip=True,
    t_settle=0.42,
    t_hold=0.54,
)

# Seated straddle with heels resting on the floor (Pilates Saw)
STANCES["floor_straddle_heels"] = StanceProfile(
    name="floor_straddle_heels",
    default_pelvis_pos_r=(0.0, 0.14, 0.0),
    support_sites=(
        SupportSite("pelvis_bottom", (0.0, 0.02, 0.0), (140.0, 260.0, 140.0), bilateral=False),
        SupportSite("heel_sole_l", (0.42, 0.02, 0.74), (180.0, 260.0, 180.0)),
        SupportSite("heel_sole_r", (-0.42, 0.02, 0.74), (180.0, 260.0, 180.0)),
    ),
    support_bodies=("pelvis", "calcn_l", "calcn_r"),
    drop_to_floor=False,
    floor_bodies=("pelvis", "calcn_l", "calcn_r"),
    world_anchors=("pelvis_bottom",),
    com_sites=(),
)

# Stationary upright bike: seated on saddle with opposing 180-deg crank pedals and fixed handlebars
STANCES["seated_bike"] = StanceProfile(
    name="seated_bike",
    default_pelvis_pos_r=(0.0, 0.915, -0.15),
    support_sites=(
        SupportSite("pelvis_bottom", (0.0, 0.810, -0.15), (220.0, 320.0, 220.0), bilateral=True),
        *_foot_sites(0.145, -0.145, 0.00, 0.155, y=0.105, sides=("r",)),
        *_foot_sites(0.145, -0.145, -0.08, 0.075, y=0.395, sides=("l",)),
    ),
    end_support_sites=(
        SupportSite("pelvis_bottom", (0.0, 0.810, -0.15), (220.0, 320.0, 220.0), bilateral=True),
        *_foot_sites(0.145, -0.145, 0.00, 0.155, y=0.105, sides=("l",)),
        *_foot_sites(0.145, -0.145, -0.08, 0.075, y=0.395, sides=("r",)),
    ),
    support_bodies=("pelvis", "calcn_l", "calcn_r", "toes_l", "toes_r"),
    static_props=(
        {"type": "machine_pad", "id": "bike_seat", "center": [0.0, 0.750, -0.22], "halfSize": [0.08, 0.025, 0.065]},
    ),
    drop_to_floor=False,
    world_anchors=("pelvis_bottom",),
    primary_support=(("bike_seat", "pelvis"),),
    com_sites=(),
)

# Indoor rowing (ergometer & cable): sliding seat on monorail with feet planted on angled footplates
STANCES["seated_rowing"] = StanceProfile(
    name="seated_rowing",
    default_pelvis_pos_r=(0.0, 0.49, 0.24),
    support_sites=(
        SupportSite("pelvis_bottom", (0.0, 0.40, 0.24), (180.0, 280.0, 180.0)),
        SupportSite("heel_sole_l", (0.145, 0.145, 0.750), (180.0, 240.0, 220.0), normal=(0.0, 0.82, -0.57), bilateral=True),
        SupportSite("ball_sole_l", (0.165, 0.230, 0.870), (180.0, 240.0, 220.0), normal=(0.0, 0.82, -0.57), bilateral=True),
        SupportSite("heel_sole_r", (-0.145, 0.145, 0.750), (180.0, 240.0, 220.0), normal=(0.0, 0.82, -0.57), bilateral=True),
        SupportSite("ball_sole_r", (-0.165, 0.230, 0.870), (180.0, 240.0, 220.0), normal=(0.0, 0.82, -0.57), bilateral=True),
    ),
    end_support_sites=(
        SupportSite("pelvis_bottom", (0.0, 0.40, -0.02), (180.0, 280.0, 180.0)),
        SupportSite("heel_sole_l", (0.145, 0.145, 0.750), (180.0, 240.0, 220.0), normal=(0.0, 0.82, -0.57), bilateral=True),
        SupportSite("ball_sole_l", (0.165, 0.230, 0.870), (180.0, 240.0, 220.0), normal=(0.0, 0.82, -0.57), bilateral=True),
        SupportSite("heel_sole_r", (-0.145, 0.145, 0.750), (180.0, 240.0, 220.0), normal=(0.0, 0.82, -0.57), bilateral=True),
        SupportSite("ball_sole_r", (-0.165, 0.230, 0.870), (180.0, 240.0, 220.0), normal=(0.0, 0.82, -0.57), bilateral=True),
    ),
    support_bodies=("pelvis", "calcn_l", "calcn_r", "toes_l", "toes_r"),
    static_props=(
        {"type": "machine_pad", "id": "footplate", "center": [0.0, 0.165, 0.825], "halfSize": [0.24, 0.16, 0.025], "eulerDeg": [55.0, 0.0, 0.0], "structural": True},
        {"type": "machine_pad", "id": "row_rail", "center": [0.0, 0.22, 0.04], "halfSize": [0.045, 0.025, 0.50], "structural": True},
    ),
    drop_to_floor=False,
    com_sites=(),
    t_hold=0.78,
)

# Kneeling ab wheel rollout: knees planted on the floor, hands gripping the rolling wheel handles in front
STANCES["floor_kneeling_abwheel"] = StanceProfile(
    name="floor_kneeling_abwheel",
    default_pelvis_pos_r=(0.0, 0.36, -0.32),
    support_sites=(
        SupportSite("knee_front_l", (0.10, 0.025, -0.38), (140.0, 240.0, 140.0)),
        SupportSite("knee_front_r", (-0.10, 0.025, -0.38), (140.0, 240.0, 140.0)),
        SupportSite("toe_tip_l", (0.10, 0.025, -0.82), (140.0, 240.0, 140.0)),
        SupportSite("toe_tip_r", (-0.10, 0.025, -0.82), (140.0, 240.0, 140.0)),
    ),
    support_bodies=("tibia_l", "tibia_r", "femur_l", "femur_r", "toes_l", "toes_r", "capitate_l", "capitate_r"),
    drop_to_floor=False,
    world_anchors=("knee_front_l", "knee_front_r", "toe_tip_l", "toe_tip_r"),
    floor_bodies=("femur_l", "femur_r", "tibia_l", "tibia_r", "toes_l", "toes_r"),
    com_sites=(),
    t_settle=0.65,
    t_hold=0.55,
)

# Supine floor knee/leg raises: lower back, upper back, and flat palms anchored on the floor while legs stay above it
STANCES["floor_supine_raise"] = replace(
    STANCES["floor_supine_legpress"],
    name="floor_supine_raise",
    floor_bodies=(
        *STANCES["floor_supine_legpress"].floor_bodies,
        "femur_l", "femur_r", "tibia_l", "tibia_r", "calcn_l", "calcn_r", "toes_l", "toes_r",
    ),
)

# Captain's chair (vertical knee raise station): forearms on pads, hands gripping parallel front bars, back against backrest
STANCES["captains_chair"] = StanceProfile(
    name="captains_chair",
    default_pelvis_pos_r=(0.0, 0.96, 0.0),
    support_sites=(
        SupportSite("upper_back", (0.0, 1.54, -0.12), (120.0, 120.0, 220.0), normal=(0.0, 0.0, 1.0), bilateral=True),
        SupportSite("elbow_back_l", (0.25, 1.21, -0.02), (160.0, 260.0, 160.0), normal=(0.0, 1.0, 0.0)),
        SupportSite("elbow_back_r", (-0.25, 1.21, -0.02), (160.0, 260.0, 160.0), normal=(0.0, 1.0, 0.0)),
    ),
    support_bodies=("torso", "ulna_l", "ulna_r", "capitate_l", "capitate_r"),
    static_props=(
        {"type": "dip_bars", "id": "vkr_frame", "position": [0.0, 0.0, 0.04], "height": 1.16, "width": 0.50, "captainsChair": True},
        {"type": "machine_pad", "id": "vkr_back_pad", "center": [0.0, 1.42, -0.175], "halfSize": [0.16, 0.24, 0.03]},
        {"type": "machine_pad", "id": "vkr_arm_l", "center": [0.25, 1.132, 0.04], "halfSize": [0.055, 0.025, 0.16]},
        {"type": "machine_pad", "id": "vkr_arm_r", "center": [-0.25, 1.132, 0.04], "halfSize": [0.055, 0.025, 0.16]},
        {"type": "machine_pad", "id": "vkr_back_rail", "center": [0.0, 1.42, -0.22], "halfSize": [0.25, 0.025, 0.02], "structural": True},
    ),
    drop_to_floor=False,
    world_anchors=("upper_back", "elbow_back_l", "elbow_back_r"),
    primary_support=(("vkr_back_pad", "torso"),),
    hand_anchors=("l", "r"),
    com_sites=(),
    t_settle=0.40,
    t_hold=0.60,
)

# Mountain climber: high plank start on both palms and toes, ending with right knee driven forward while left toes stay planted
STANCES["floor_mountain_climber"] = replace(
    STANCES["floor_prone_hands"],
    name="floor_mountain_climber",
    end_support_sites=(
        SupportSite("toe_tip_l", (0.10, 0.025, -0.82), (140.0, 240.0, 140.0)),
    ),
    end_support_bodies=("capitate_l", "capitate_r", "toes_l"),
)

# Kneeling cable crunch: knees and toes anchored hip-width on floor facing high pulley
STANCES["floor_kneeling_crunch"] = StanceProfile(
    name="floor_kneeling_crunch",
    default_pelvis_pos_r=(0.0, 0.45, -0.42),
    support_sites=(
        SupportSite("knee_front_l", (0.11, 0.025, -0.12), (140.0, 240.0, 140.0)),
        SupportSite("knee_front_r", (-0.11, 0.025, -0.12), (140.0, 240.0, 140.0)),
        SupportSite("toe_tip_l", (0.11, 0.025, -0.56), (140.0, 240.0, 140.0)),
        SupportSite("toe_tip_r", (-0.11, 0.025, -0.56), (140.0, 240.0, 140.0)),
    ),
    support_bodies=("tibia_l", "tibia_r", "femur_l", "femur_r", "toes_l", "toes_r"),
    drop_to_floor=False,
    world_anchors=("knee_front_l", "knee_front_r", "toe_tip_l", "toe_tip_r"),
    floor_bodies=("femur_l", "femur_r", "tibia_l", "tibia_r", "toes_l", "toes_r"),
    com_sites=(),
    t_settle=0.50,
    t_hold=0.55,
)

# Seated ab crunch machine: pelvis fixed on seat, upper back starts at backrest and curls forward, shins behind ankle roller
STANCES["seated_ab_crunch"] = StanceProfile(
    name="seated_ab_crunch",
    default_pelvis_pos_r=(0.0, 0.53, 0.0),
    support_sites=(
        SupportSite("pelvis_bottom", (0.0, 0.422, 0.0), (180.0, 280.0, 180.0), bilateral=True),
        SupportSite("upper_back", (0.0, 0.90, -0.165), (80.0, 60.0, 160.0), normal=(0.0, 0.14, 0.99), bilateral=True),
        SupportSite("shin_low_l", (0.14, 0.22, 0.33), (120.0, 160.0, 180.0), normal=(0.0, 0.0, -1.0), bilateral=True),
        SupportSite("shin_low_r", (-0.14, 0.22, 0.33), (120.0, 160.0, 180.0), normal=(0.0, 0.0, -1.0), bilateral=True),
    ),
    end_support_sites=(
        SupportSite("pelvis_bottom", (0.0, 0.422, 0.0), (180.0, 280.0, 180.0), bilateral=True),
        SupportSite("shin_low_l", (0.14, 0.22, 0.33), (120.0, 160.0, 180.0), normal=(0.0, 0.0, -1.0), bilateral=True),
        SupportSite("shin_low_r", (-0.14, 0.22, 0.33), (120.0, 160.0, 180.0), normal=(0.0, 0.0, -1.0), bilateral=True),
    ),
    support_bodies=("pelvis", "tibia_l", "tibia_r"),
    static_props=(
        {"type": "machine_pad", "id": "seat_pad", "center": [0.0, 0.38, 0.04], "halfSize": [0.20, 0.035, 0.20], "adjustAxis": [0.0, -1.0, 0.0]},
        {"type": "machine_pad", "id": "seat_post", "center": [0.0, 0.185, -0.10], "halfSize": [0.04, 0.185, 0.045], "structural": True, "adjustWith": "seat_pad"},
        {"type": "machine_pad", "id": "back_pad", "center": [0.0, 0.74, -0.193], "halfSize": [0.17, 0.30, 0.032], "eulerDeg": [-8.0, 0.0, 0.0]},
        {"type": "machine_pad", "id": "back_post", "center": [0.0, 0.44, -0.21], "halfSize": [0.035, 0.18, 0.035], "structural": True},
        {"type": "machine_pad", "id": "ankle_roller", "center": [0.0, 0.22, 0.38], "halfSize": [0.22, 0.04, 0.04]},
        {"type": "machine_pad", "id": "ankle_strut", "center": [0.0, 0.22, 0.14], "halfSize": [0.03, 0.03, 0.24], "structural": True},
    ),
    drop_to_floor=False,
    world_anchors=("pelvis_bottom",),
    primary_support=(("seat_pad", "pelvis"),),
    com_sites=(),
)

# Bicycle crunch: supine on floor with lower back/pelvis grounded and both legs elevated off floor
STANCES["floor_supine_bicycle"] = StanceProfile(
    name="floor_supine_bicycle",
    default_pelvis_pos_r=(0.0, 0.12, 0.0),
    support_sites=(
        SupportSite("pelvis_back", (0.0, 0.02, 0.0), (120.0, 260.0, 120.0)),
    ),
    support_bodies=("pelvis",),
    drop_to_floor=False,
    floor_bodies=("pelvis",),
    world_anchors=("pelvis_bottom",),
    com_sites=(),
)

# Cross-body crunch: supine on floor with left foot planted throughout while right knee lifts to meet left elbow
STANCES["floor_supine_cross_l"] = replace(
    STANCES["floor_supine"],
    name="floor_supine_cross_l",
    end_support_sites=(
        SupportSite("pelvis_back", (0.0, 0.02, 0.0), (120.0, 260.0, 120.0)),
        *_foot_sites(0.16, -0.16, 0.36, 0.51, sides=("l",)),
    ),
    support_bodies=("pelvis", "calcn_l", "toes_l"),
    floor_bodies=("pelvis", "calcn_l", "toes_l"),
)

# Bench-leg oblique crunch: supine on floor with both lower legs/heels resting on a crosswise flat bench
STANCES["floor_supine_bench_legs"] = StanceProfile(
    name="floor_supine_bench_legs",
    default_pelvis_pos_r=(0.0, 0.12, 0.0),
    support_sites=(
        SupportSite("pelvis_back", (0.0, 0.02, 0.0), (100.0, 240.0, 100.0)),
        SupportSite("upper_back", (0.0, 0.02, -0.44), (80.0, 220.0, 80.0)),
        SupportSite("ankle_back_l", (0.088, 0.44, 0.408), (140.0, 240.0, 140.0)),
        SupportSite("ankle_back_r", (-0.088, 0.44, 0.408), (140.0, 240.0, 140.0)),
    ),
    end_support_sites=(
        SupportSite("pelvis_back", (0.0, 0.02, 0.0), (120.0, 260.0, 120.0)),
        SupportSite("ankle_back_l", (0.088, 0.44, 0.408), (140.0, 240.0, 140.0)),
        SupportSite("ankle_back_r", (-0.088, 0.44, 0.408), (140.0, 240.0, 140.0)),
    ),
    support_bodies=("pelvis", "tibia_l", "tibia_r"),
    static_props=({"type": "bench", "id": "bench", "position": [0.0, 0.0, 0.39], "height": 0.44, "length": 1.24, "width": 0.30, "rotationYDeg": 90.0},),
    drop_to_floor=False,
    floor_bodies=("pelvis",),
    world_anchors=("pelvis_bottom",),
    com_sites=(),
)

# Side-lying crunch: left hip, outer thigh and outer lower leg resting on the floor, knees softly bent
STANCES["floor_side_lying_crunch_l"] = StanceProfile(
    name="floor_side_lying_crunch_l",
    default_pelvis_pos_r=(0.0, 0.12, 0.0),
    support_sites=(
        SupportSite("pelvis_bottom", (-0.07, 0.02, 0.0), (140.0, 260.0, 140.0), bilateral=False),
        SupportSite("ankle_back_l", (-0.51, 0.02, 0.13), (120.0, 220.0, 120.0)),
        SupportSite("heel_sole_l", (-0.68, 0.02, 0.11), (120.0, 220.0, 120.0)),
    ),
    support_bodies=("pelvis", "femur_l", "tibia_l", "calcn_l"),
    floor_bodies=("pelvis", "femur_l", "tibia_l", "calcn_l"),
    world_anchors=("pelvis_bottom",),
    com_sites=(),
)

# Decline crunch: shins hooked under cylindrical roller mounted to front frame, upper back curls off declined pad
STANCES["decline_crunch_bench"] = StanceProfile(
    name="decline_crunch_bench",
    default_pelvis_pos_r=(0.0, 0.60, 0.22),
    support_sites=(
        SupportSite("pelvis_back", (0.0, 0.495, 0.22), (100.0, 220.0, 100.0), normal=(0.0, 0.98, -0.20)),
        SupportSite("upper_back", (0.0, 0.405, -0.24), (100.0, 220.0, 100.0), normal=(0.0, 0.98, -0.20)),
        SupportSite("shin_low_l", (0.17, 0.53, 0.735), (100.0, 160.0, 160.0), normal=(0.0, 0.0, -1.0)),
        SupportSite("shin_low_r", (-0.17, 0.53, 0.735), (100.0, 160.0, 160.0), normal=(0.0, 0.0, -1.0)),
    ),
    end_support_sites=(
        SupportSite("pelvis_back", (0.0, 0.495, 0.22), (100.0, 220.0, 100.0), normal=(0.0, 0.98, -0.20)),
        SupportSite("shin_low_l", (0.17, 0.53, 0.735), (100.0, 160.0, 160.0), normal=(0.0, 0.0, -1.0)),
        SupportSite("shin_low_r", (-0.17, 0.53, 0.735), (100.0, 160.0, 160.0), normal=(0.0, 0.0, -1.0)),
    ),
    support_bodies=("pelvis", "tibia_l", "tibia_r"),
    static_props=(
        {"type": "bench", "id": "bench", "position": [0.0, 0.0, 0.0], "height": 0.48, "length": 1.24, "width": 0.30, "inclineDeg": -12.0},
        {"type": "machine_pad", "id": "decline_roller", "shape": "cylinder", "center": [0.0, 0.53, 0.78], "halfSize": [0.24, 0.04, 0.04]},
        {"type": "machine_pad", "id": "decline_roller_arm", "center": [0.0, 0.4625, 0.613], "halfSize": [0.022, 0.022, 0.18], "eulerDeg": [-22.0, 0.0, 0.0], "structural": True},
    ),
    drop_to_floor=False,
    world_anchors=("pelvis_bottom",),
    primary_support=(("bench_back", "pelvis"),),
    com_sites=(),
    t_hold=0.85,
)

# Reverse crunch: supine with upper back and flat palms anchored on floor while pelvis curls upward
STANCES["floor_reverse_crunch"] = StanceProfile(
    name="floor_reverse_crunch",
    default_pelvis_pos_r=(0.0, 0.12, 0.0),
    support_sites=(
        SupportSite("pelvis_back", (0.0, 0.02, 0.0), (80.0, 220.0, 80.0)),
        SupportSite("upper_back", (0.0, 0.02, -0.44), (100.0, 240.0, 100.0)),
    ),
    end_support_sites=(
        SupportSite("upper_back", (0.0, 0.02, -0.44), (100.0, 240.0, 100.0)),
    ),
    support_bodies=("torso", "capitate_l", "capitate_r"),
    drop_to_floor=False,
    world_anchors=("upper_back",),
    floor_bodies=(
        "pelvis", "torso", "femur_l", "femur_r", "tibia_l", "tibia_r", "calcn_l", "calcn_r", "toes_l", "toes_r",
        "capitate_l", "secondmc_l", "thirdmc_l", "fourthmc_l", "fifthmc_l",
        "capitate_r", "secondmc_r", "thirdmc_r", "fourthmc_r", "fifthmc_r",
    ),
    hand_floor_sides=("l", "r"),
    com_sites=(),
)

# Dragon flag: supine on flat bench, pivoting on upper back/shoulders while hands anchor behind head
STANCES["dragon_flag_bench"] = StanceProfile(
    name="dragon_flag_bench",
    default_pelvis_pos_r=(0.0, 0.68, -0.02),
    support_sites=(
        SupportSite("upper_back", (0.0, 0.45, -0.38), (120.0, 240.0, 140.0), normal=(0.0, 1.0, 0.0), bilateral=True),
    ),
    support_bodies=("torso", "capitate_l", "capitate_r"),
    static_props=({"type": "bench", "id": "bench", "position": [0.0, 0.0, 0.0], "height": 0.44, "length": 1.24, "width": 0.30},),
    drop_to_floor=False,
    world_anchors=("upper_back",),
    primary_support=(("bench_back", "torso"),),
    hand_anchors=("l", "r"),
    com_sites=(),
    t_settle=0.45,
    t_hold=0.65,
)

# Kneeling ring ab rollout: knees and toes anchored on floor, low swinging rings gripped in front
STANCES["kneeling_rings"] = StanceProfile(
    name="kneeling_rings",
    default_pelvis_pos_r=(0.0, 0.48, -0.35),
    support_sites=(
        SupportSite("knee_front_l", (0.10, 0.025, -0.38), (140.0, 240.0, 140.0)),
        SupportSite("knee_front_r", (-0.10, 0.025, -0.38), (140.0, 240.0, 140.0)),
        SupportSite("toe_tip_l", (0.10, 0.025, -0.82), (140.0, 240.0, 140.0)),
        SupportSite("toe_tip_r", (-0.10, 0.025, -0.82), (140.0, 240.0, 140.0)),
    ),
    support_bodies=("tibia_l", "tibia_r", "femur_l", "femur_r", "toes_l", "toes_r", "capitate_l", "capitate_r"),
    static_props=({"type": "rings", "id": "rings", "position": [0.0, 0.0, 0.0], "height": 0.40, "width": 0.46, "anchor": [0.0, 2.40, 0.0], "turnOutDeg": 90.0, "swing": True},),
    drop_to_floor=False,
    world_anchors=("knee_front_l", "knee_front_r", "toe_tip_l", "toe_tip_r"),
    floor_bodies=("femur_l", "femur_r", "tibia_l", "tibia_r", "toes_l", "toes_r"),
    com_sites=(),
    suspended_grip=True,
    t_settle=0.55,
    t_hold=0.55,
)

# Seated calf raise on one leg: working right forefoot on the calf block, resting left foot flat behind it on the floor
STANCES["seated_calf_unilateral_r"] = replace(
    STANCES["seated_calf"],
    name="seated_calf_unilateral_r",
    support_sites=(
        SupportSite("pelvis_bottom", (0.0, 0.44, 0.0), (180.0, 280.0, 180.0), bilateral=True),
        SupportSite("heel_sole_l", (0.16, 0.0, 0.16), (140.0, 240.0, 140.0)),
        SupportSite("ball_sole_l", (0.16, 0.0, 0.28), (140.0, 240.0, 140.0)),
        SupportSite("ball_sole_r", (-0.16, 0.076, 0.38), (180.0, 240.0, 180.0)),
        SupportSite("toe_tip_r", (-0.16, 0.076, 0.44), (160.0, 240.0, 160.0)),
    ),
    end_support_sites=(
        SupportSite("pelvis_bottom", (0.0, 0.44, 0.0), (180.0, 280.0, 180.0), bilateral=True),
        SupportSite("heel_sole_l", (0.16, 0.0, 0.16), (140.0, 240.0, 140.0)),
        SupportSite("ball_sole_l", (0.16, 0.0, 0.28), (140.0, 240.0, 140.0)),
        SupportSite("ball_sole_r", (-0.16, 0.076, 0.395), (140.0, 240.0, 40.0)),
        SupportSite("toe_tip_r", (-0.16, 0.076, 0.44), (160.0, 240.0, 160.0)),
    ),
    support_bodies=("pelvis", "calcn_l", "toes_l", "toes_r"),
)

# Standing ring ab rollout: balls/toes of feet planted behind swinging waist-height rings
STANCES["standing_rings"] = StanceProfile(
    name="standing_rings",
    default_pelvis_pos_r=(0.0, 0.94, -0.18),
    support_sites=(
        SupportSite("toe_tip_l", (0.12, 0.02, -0.22), (160.0, 260.0, 160.0)),
        SupportSite("toe_tip_r", (-0.12, 0.02, -0.22), (160.0, 260.0, 160.0)),
    ),
    support_bodies=("toes_l", "toes_r", "capitate_l", "capitate_r"),
    static_props=({"type": "rings", "id": "rings", "position": [0.0, 0.0, 0.0], "height": 0.90, "width": 0.48, "anchor": [0.0, 2.55, 0.0], "turnOutDeg": 90.0, "swing": True},),
    drop_to_floor=False,
    floor_bodies=("toes_l", "toes_r", "calcn_l", "calcn_r"),
    com_sites=(),
    suspended_grip=True,
    t_settle=0.50,
    t_hold=0.55,
)

# Glute-ham developer (GHD): elevated dome pad under knees/thighs, twin ankle rollers and rear footplate
STANCES["ghd_bench"] = StanceProfile(
    name="ghd_bench",
    default_pelvis_pos_r=(0.0, 1.30, 0.0),
    support_sites=(
        SupportSite("knee_front_l", (0.092, 0.90, -0.04), (20.0, 260.0, 160.0), normal=(0.0, 1.0, 0.0)),
        SupportSite("knee_front_r", (-0.092, 0.90, -0.04), (20.0, 260.0, 160.0), normal=(0.0, 1.0, 0.0)),
        SupportSite("shin_low_l", (0.086, 0.905, -0.36), (140.0, 240.0, 140.0), normal=(0.0, 1.0, 0.0)),
        SupportSite("shin_low_r", (-0.086, 0.905, -0.36), (140.0, 240.0, 140.0), normal=(0.0, 1.0, 0.0)),
        SupportSite("ankle_back_l", (0.088, 1.00, -0.36), (160.0, 260.0, 160.0), normal=(0.0, -1.0, 0.0)),
        SupportSite("ankle_back_r", (-0.088, 1.00, -0.36), (160.0, 260.0, 160.0), normal=(0.0, -1.0, 0.0)),
    ),
    support_bodies=("patella_l", "patella_r", "tibia_l", "tibia_r"),
    static_props=(
        {"type": "machine_pad", "id": "ghd_dome", "shape": "cylinder", "center": [0.0, 0.78, -0.08], "halfSize": [0.24, 0.12, 0.12]},
        {"type": "machine_pad", "id": "ghd_roller_bot", "shape": "cylinder", "center": [0.0, 0.855, -0.36], "halfSize": [0.24, 0.045, 0.045]},
        {"type": "machine_pad", "id": "ghd_roller_top", "shape": "cylinder", "center": [0.0, 1.045, -0.36], "halfSize": [0.24, 0.045, 0.045]},
        {"type": "machine_pad", "id": "ghd_footplate", "center": [0.0, 0.85, -0.62], "halfSize": [0.22, 0.16, 0.02], "structural": True},
        {"type": "machine_pad", "id": "ghd_post_f", "center": [0.0, 0.34, -0.08], "halfSize": [0.04, 0.34, 0.04], "structural": True},
        {"type": "machine_pad", "id": "ghd_post_b", "center": [0.0, 0.43, -0.62], "halfSize": [0.035, 0.43, 0.035], "structural": True},
        {"type": "machine_pad", "id": "ghd_rail", "center": [0.0, 0.54, -0.35], "halfSize": [0.035, 0.035, 0.27], "structural": True},
        {"type": "machine_pad", "id": "ghd_upright_l", "center": [0.25, 0.525, -0.36], "halfSize": [0.025, 0.525, 0.025], "structural": True},
        {"type": "machine_pad", "id": "ghd_upright_r", "center": [-0.25, 0.525, -0.36], "halfSize": [0.025, 0.525, 0.025], "structural": True},
        {"type": "machine_pad", "id": "ghd_base_l", "center": [0.25, 0.02, -0.28], "halfSize": [0.03, 0.02, 0.38], "structural": True},
        {"type": "machine_pad", "id": "ghd_base_r", "center": [-0.25, 0.02, -0.28], "halfSize": [0.03, 0.02, 0.38], "structural": True},
        {"type": "machine_pad", "id": "ghd_cross_f", "center": [0.0, 0.02, 0.06], "halfSize": [0.25, 0.02, 0.03], "structural": True},
        {"type": "machine_pad", "id": "ghd_cross_m", "center": [0.0, 0.02, -0.08], "halfSize": [0.25, 0.02, 0.03], "structural": True},
        {"type": "machine_pad", "id": "ghd_cross_b", "center": [0.0, 0.02, -0.62], "halfSize": [0.25, 0.02, 0.03], "structural": True},
    ),
    drop_to_floor=False,
    world_anchors=("shin_low_l", "shin_low_r", "ankle_back_l", "ankle_back_r"),
    com_sites=(),
    t_settle=0.75,
    t_hold=0.55,
)
