"""Real forward-dynamics MuJoCo gym world builder via MjSpec on MyoFullBody."""

from __future__ import annotations

import itertools
import weakref
from dataclasses import dataclass, field, replace
from typing import Any

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from rigfit.equipment import (
    AB_WHEEL_HALF_WIDTH,
    AB_WHEEL_HANDLE_HALF_LEN,
    AB_WHEEL_HANDLE_RADIUS,
    AB_WHEEL_RADIUS,
    BAR_PLATE_HALF_THICK,
    BAR_PLATE_RADIUS,
    BAR_PLATE_X,
    BAR_SHAFT_HALF_LEN,
    BAR_SHAFT_RADIUS,
    DB_HANDLE_LEN,
    DB_HEAD_LEN,
    DB_HEAD_RADIUS,
    EZ_BAR_PLATE_HALF_THICK,
    EZ_BAR_PLATE_RADIUS,
    EZ_BAR_PLATE_X,
    KB_BELL_RADIUS,
    KB_HANDLE_Y,
    LEG_LEVER_PLATE_HALF_THICK,
    LEG_LEVER_PLATE_RADIUS,
    LEG_LEVER_PLATE_X,
    LEG_LEVER_SHAFT_HALF_LEN,
    MED_BALL_RADIUS,
    PLATE_HALF_THICK,
    PLATE_RADIUS,
    ROLL_BAR_PLATE_HALF_THICK,
    ROLL_BAR_PLATE_RADIUS,
    ROLL_BAR_PLATE_Z,
    ROLL_BAR_SHAFT_HALF_LEN,
    SSB_CAMBER_DROP,
    SSB_CAMBER_FWD,
    TRAP_BAR_PLATE_X,
    PropOBB,
    band_anchor_for_side,
    ez_bar_local_segments,
    goblet_db_pose,
    hip_db_centre,
    kettlebell_goblet_pose,
    kettlebell_hand_pose,
    kettlebell_local_segments,
    lever_frame,
    med_ball_centre,
    plate_pose_render,
    prop_obbs,
    prop_signed_distance,
    ring_swing_frame,
    trap_bar_local_segments,
)
from rigfit.musculoskeletal import (
    GRAVITY_M_S2,
    MyoBody,
    clamp_joint_range_rad,
    mj_to_render_mat,
    mj_to_render_pos,
    render_to_mj_mat,
    render_to_mj_pos,
    unit,
)
from rigfit.recipes import ExerciseRecipe, ImplementSpec, active_sides
from rigfit.stances import StanceProfile

# Generalized torque limits (Nm) on the independent hinges (lumbar scaled by 2.52x 6-joint coupling ratio)
JOINT_TORQUE_LIMITS_NM: dict[str, float] = {
    "flex_extension": 1500.0,
    "lat_bending": 650.0,
    "axial_rotation": 500.0,
    "neck_flexion": 50.0,
    "elv_angle": 240.0,
    "shoulder_elv": 340.0,
    "shoulder_rot": 180.0,
    "elbow_flex": 200.0,
    "pro_sup": 75.0,
    "deviation": 55.0,
    "flexion": 80.0,
    "hip_flexion": 540.0,
    "hip_adduction": 300.0,
    "hip_rotation": 180.0,
    "knee_angle": 480.0,
    "ankle_angle": 300.0,
    "subtalar_angle": 150.0,
    "mtp_angle": 110.0,
}

GRIP_AXIS_SPAN_M = 0.03
PALM_ANCHOR_SPAN_M = 0.03  # how far toward the fingers and across the knuckles a planted palm's second and third pins lie
LEVER_LINK_SPAN_M = 0.5  # how far along the axis, either side of the handle, the two points a lever links it to lie
# Segments a racked bar rests on, per mount
BAR_REST_BODIES: dict[str, tuple[str, ...]] = {
    "back_shelf": ("torso", "lumbar1", "head", "clavicle_l", "clavicle_r", "scapula_l", "scapula_r"),
    "ssb_yoke": ("torso", "lumbar1", "head", "clavicle_l", "clavicle_r", "scapula_l", "scapula_r"),
    "front_shelf": ("torso", "lumbar1", "head", "clavicle_l", "clavicle_r", "scapula_l", "scapula_r"),
    "hip_crease": ("pelvis", "femur_l", "femur_r"),
    "zercher": ("ulna_l", "ulna_r", "radius_l", "radius_r", "humerus_l", "humerus_r"),
    "feet": ("calcn_l", "calcn_r", "toes_l", "toes_r"),
    "leg_lever": ("femur_r", "patella_r", "tibia_r", "calcn_r", "toes_r"),
}
# A front rack rides on the raised front delts, over the humeral heads the scapulae carry
BAR_DELT_BODIES = ("humerus_l", "humerus_r", "scapula_l", "scapula_r")
# Segments whose skin blends most with their neighbours' and that bear pads, seats and bars: they get hulls from both poses
BLEND_BODIES = frozenset({"pelvis", "lumbar5", "femur_l", "femur_r"})
# MuJoCo scales a contact's give with its segment's inverse inertia: the light toes' pads get a near-hard impedance or sink ~15 mm under load
TOE_SOLIMP = [0.95, 0.99, 0.005, 0.5, 2.0]
# Skin's impedance rises from nothing at its 1 mm margin's edge to full 0.5 mm in: at full there, a contact leaving drops its whole load in one step
SKIN_SOLIMP = [1e-4, 0.95, 0.0005, 0.5, 2.0]
NOSLIP_ITERATIONS = 100  # cap on the noslip pass that removes residual friction slip
FOOT_DORSUM_MIN_Y_M = 0.0  # foot-frame height above which foot skin is the instep, clear of the sole
HULL_FLOOR_TOL_M = 1e-4  # how far below the floor the IK may leave skin resting on it
HULL_PATH_SAMPLES = (0.25, 0.5, 0.75)  # fractions of the way from the start to the end pose where hulls must also clear the pads

# Compliance per anchor landmark kind
_ANCHOR_SOLREF: dict[str, tuple[list[float], list[float]]] = {
    "pelvis_bottom": ([0.012, 1.0], [0.90, 0.97, 0.002, 0.5, 2.0]),
    "upper_back": ([0.014, 1.0], [0.88, 0.96, 0.002, 0.5, 2.0]),
    "ankle_back_l": ([0.010, 1.0], [0.92, 0.98, 0.002, 0.5, 2.0]),
    "ankle_back_r": ([0.010, 1.0], [0.92, 0.98, 0.002, 0.5, 2.0]),
}


@dataclass(frozen=True)
class ExternalForceSpec:
    """Real 3D physical resistance force (cable tension or machine vector load)."""

    kind: str  # "cable" | "vector" | "lever"
    body_id: int
    magnitude_n: float
    site_id: int = -1
    landmark_name: str = ""
    side: str | None = None
    anchor_mj: np.ndarray | None = None
    dir_mj: np.ndarray | None = None
    axis_mj: np.ndarray | None = None  # a lever's swing axis
    target_site_id: int = -1
    target_landmark: str = ""
    rest_len_m: float = 0.0
    stretch_span_m: float = 0.10


@dataclass
class SimWorld:
    """Compiled forward-dynamics MuJoCo scene with unactuated root + physical gym equipment."""

    myo: MyoBody
    model: mujoco.MjModel
    data: mujoco.MjData
    red_dof_adrs: np.ndarray  # (n_red_dofs,) indices into data.qvel
    body_act_limits: np.ndarray
    finger_act_ids: list[tuple[int, int]]
    has_barbell: bool
    is_smith: bool
    is_trap_bar: bool
    is_ez_bar: bool
    is_kettlebell: bool
    bar_ndof: int
    bar_body_id: int
    bar_qpos_adr: int
    bar_dof_adr: int
    bar_mass_kg: float
    bar_shaft_geom_id: int
    bar_mount_pairs: list[tuple[int, int]]  # (body site, bar site) of each mount connect
    grip_site_ids: dict[str, int]
    hand_bar_site_pairs: list[tuple[int, int]]  # (hand site, bar site) of each hand-bar connect
    world_anchor_sites: list[tuple[int, int]]
    thorax_geom_ids: set[int]
    n_red_dofs: int
    external_forces: list[ExternalForceSpec] = field(default_factory=list)
    lever_links: list[tuple[int, int, int, int]] = field(default_factory=list)  # (equality, tendon, axis site, grip site) holding each handle on its lever
    palm_anchors: list[tuple[int, int]] = field(default_factory=list)  # (hand site, world site) pinning each palm planted on the floor
    pedal_body_ids: set[int] = field(default_factory=set)  # moving machine support bodies (pedals, sliding seat) treated as world supports
    pedal_act_ids: dict[tuple[str, str], int] = field(default_factory=dict)  # (side, axis) actuator indices for moving pedals
    seat_act_id: int = -1  # sliding rower seat actuator index
    seat_pin_site: int = -1  # human pelvis site resting on the sliding rower seat
    bar_top_anchors: list[tuple[int, int, int, float, int, int]] = field(default_factory=list)  # (eq, body, grip_site, dz_mj, hand_site, world_site) for bar-top press
    catch_mounted: bool = False
    start_unracked: bool = False
    hand_bar_eq_ids: list[int] = field(default_factory=list)
    start_mount_eq_ids: list[int] = field(default_factory=list)
    catch_mount_eq_ids: list[int] = field(default_factory=list)
    catch_mount_pairs: list[tuple[int, int]] = field(default_factory=list)
    catch_hand_pairs: list[tuple[int, int]] = field(default_factory=list)
    has_rolling_bars: bool = False
    rolling_bar_bodies: dict[str, tuple[int, int, int]] = field(default_factory=dict)  # side -> (bid, qadr, dadr)

    def hold_levers(self) -> None:
        """Fix each lever link at its current length: the handles ride the circles they start on."""
        for eq, ten, _, _ in self.lever_links:
            self.model.eq_data[eq, 0] = self.data.ten_length[ten] - self.model.tendon_length0[ten]

    def plant_palms(self) -> None:
        """Pin each planted palm where the sim starts it."""
        for hand_site, world_site in self.palm_anchors:
            self.model.site_pos[world_site] = self.data.site_xpos[hand_site]
        mujoco.mj_forward(self.model, self.data)

    def activate_bar_top_anchors(self) -> None:
        """Engage fore/aft palm pins on top of a pull-up bar once the hands turn over into dip support."""
        changed = False
        for eq_id, bid, g_sid, dz_mj, hs, ws in self.bar_top_anchors:
            if self.data.eq_active[eq_id]:
                continue
            pt_mj = self.data.site_xpos[g_sid] + np.array([0.0, dz_mj, 0.0])
            r_b, p_b = self.data.xmat[bid].reshape(3, 3), self.data.xpos[bid]
            self.model.site_pos[hs] = r_b.T @ (pt_mj - p_b)
            self.model.site_pos[ws] = pt_mj
            self.data.eq_active[eq_id] = 1
            changed = True
        if changed:
            mujoco.mj_forward(self.model, self.data)

    def activate_catch_mount(self) -> None:
        """Switch from closed-hand pull grip to racked catch mount mid-rep."""
        if self.catch_mounted or not self.catch_mount_eq_ids:
            return
        for eq_id in self.hand_bar_eq_ids:
            self.data.eq_active[eq_id] = 0
        for eq_id in self.catch_mount_eq_ids:
            self.data.eq_active[eq_id] = 1
        self.hand_bar_site_pairs = list(self.catch_hand_pairs)
        self.bar_mount_pairs = list(self.catch_mount_pairs)
        self.catch_mounted = True
        mujoco.mj_forward(self.model, self.data)

    def deactivate_start_mount(self) -> None:
        """Release initial shelf mount so the hands press the bar overhead mid-rep."""
        if self.start_unracked or not self.start_mount_eq_ids:
            return
        for eq_id in self.start_mount_eq_ids:
            self.data.eq_active[eq_id] = 0
        self.bar_mount_pairs = []
        self.start_unracked = True
        mujoco.mj_forward(self.model, self.data)

    def coupling_jacobian(self, qpos: np.ndarray) -> np.ndarray:
        """Return exact (sim_nv, n_red_dofs) coupling matrix P including optional 1D/6D barbell."""
        nv_h, nb = self.myo.model.nv, self.myo.n_body_dofs
        p_mat = np.zeros((self.model.nv, self.n_red_dofs), dtype=np.float64)
        p_mat[:nv_h, :nb] = self.myo.coupling_jacobian(qpos[: self.myo.model.nq])
        if self.has_barbell and self.bar_ndof > 0:
            p_mat[self.bar_dof_adr : self.bar_dof_adr + self.bar_ndof, nb : nb + self.bar_ndof] = np.eye(self.bar_ndof)
        elif self.has_rolling_bars:
            for i, (_, _, dadr) in enumerate(self.rolling_bar_bodies.values()):
                p_mat[dadr, nb + i] = 1.0
        return p_mat

    def set_finger_targets(self, qpos_ref: np.ndarray) -> None:
        for aid, qadr in self.finger_act_ids:
            self.data.ctrl[aid] = float(qpos_ref[qadr])

    def bar_pos_render(self, data: mujoco.MjData | None = None) -> np.ndarray:
        if not self.has_barbell:
            return np.zeros(3)
        return mj_to_render_pos((self.data if data is None else data).xpos[self.bar_body_id])

    def bar_quat_render(self, data: mujoco.MjData | None = None) -> list[float]:
        if not self.has_barbell:
            return [0.0, 0.0, 0.0, 1.0]
        r_r = mj_to_render_mat((self.data if data is None else data).xmat[self.bar_body_id].reshape(3, 3))
        return [round(float(x), 5) for x in Rotation.from_matrix(r_r).as_quat()]

    def rolling_bar_poses_render(self, data: mujoco.MjData | None = None) -> dict[str, tuple[np.ndarray, list[float]]]:
        d = self.data if data is None else data
        out: dict[str, tuple[np.ndarray, list[float]]] = {}
        for s, (bid, _, _) in self.rolling_bar_bodies.items():
            pos_r = mj_to_render_pos(d.xpos[bid]).copy()
            r_r = mj_to_render_mat(d.xmat[bid].reshape(3, 3))
            out[s] = (pos_r, [round(float(x), 5) for x in Rotation.from_matrix(r_r).as_quat()])
        return out

    def combined_com_mj(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (com_pos_mj, com_vel_mj, J_com_full) for human (incl. attached DBs) + barbell."""
        m_body = float(self.model.body_subtreemass[1])
        com_w = m_body * self.data.subtree_com[1].copy()
        j_body = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSubtreeCom(self.model, self.data, j_body, 1)
        j_w = m_body * j_body
        m_tot = m_body

        if self.has_barbell and self.bar_mass_kg > 0.0:
            com_w += self.bar_mass_kg * self.data.xpos[self.bar_body_id]
            j_bar = np.zeros((3, self.model.nv), dtype=np.float64)
            mujoco.mj_jacBody(self.model, self.data, j_bar, None, self.bar_body_id)
            j_w += self.bar_mass_kg * j_bar
            m_tot += self.bar_mass_kg

        com_pos = com_w / m_tot
        j_com = j_w / m_tot
        return com_pos, j_com @ self.data.qvel, j_com

    def evaluate_external_forces(self) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Evaluate cable/machine 3D resistance forces and write spatial wrench into data.xfrc_applied."""
        qfrc_ext = np.zeros(self.model.nv, dtype=np.float64)
        loads_out: list[dict[str, Any]] = []
        self.data.xfrc_applied[:] = 0.0
        if not self.external_forces:
            return qfrc_ext, loads_out

        zero_t = np.zeros(3, dtype=np.float64)
        for ef in self.external_forces:
            if ef.site_id >= 0:
                pt_mj = self.data.site_xpos[ef.site_id].copy()
            elif ef.landmark_name:
                lm = self.myo.landmarks[ef.landmark_name]
                pt_mj = self.data.xpos[ef.body_id] + self.data.xmat[ef.body_id].reshape(3, 3) @ lm.local_pos
            else:
                pt_mj = self.data.xpos[ef.body_id].copy()

            if ef.kind == "cable" and ef.anchor_mj is not None:
                f_mj = ef.magnitude_n * unit(ef.anchor_mj - pt_mj)
            elif ef.kind == "band" and (ef.target_site_id >= 0 or ef.target_landmark or ef.anchor_mj is not None):
                if ef.target_site_id >= 0:
                    anc_pt = self.data.site_xpos[ef.target_site_id]
                elif ef.target_landmark:
                    t_lm = self.myo.landmarks[ef.target_landmark]
                    anc_pt = self.data.xpos[t_lm.body_id] + self.data.xmat[t_lm.body_id].reshape(3, 3) @ t_lm.local_pos
                else:
                    anc_pt = ef.anchor_mj
                diff = anc_pt - pt_mj
                dist = float(np.linalg.norm(diff))
                scale = 0.40 + 0.60 * float(np.clip((dist - ef.rest_len_m) / max(ef.stretch_span_m, 0.10), 0.0, 1.5))
                f_mj = (ef.magnitude_n * scale) * unit(diff)
            elif ef.kind == "lever" and ef.anchor_mj is not None and ef.dir_mj is not None and ef.axis_mj is not None:
                # A hinged lever pushes only across itself; its pivot takes any load along it
                d = pt_mj - ef.anchor_mj
                rad = unit(d - float(d @ ef.axis_mj) * ef.axis_mj)
                f_mj = ef.magnitude_n * unit(ef.dir_mj - float(ef.dir_mj @ rad) * rad)
            elif ef.dir_mj is not None:
                f_mj = ef.magnitude_n * unit(ef.dir_mj)
            else:
                continue

            mujoco.mj_applyFT(self.model, self.data, f_mj, zero_t, pt_mj, ef.body_id, qfrc_ext)
            com_b = self.data.xipos[ef.body_id]
            self.data.xfrc_applied[ef.body_id, :3] += f_mj
            self.data.xfrc_applied[ef.body_id, 3:] += np.cross(pt_mj - com_b, f_mj)
            loads_out.append({"body_id": ef.body_id, "pos_mj": pt_mj, "forceMj": f_mj, "side": ef.side})
        return qfrc_ext, loads_out

    def contact_force_between(self, geom_a: int, geom_b_set: set[int]) -> tuple[float, float]:
        total_fn = 0.0
        min_dist = 1e9
        cf = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if (c.geom1 == geom_a and c.geom2 in geom_b_set) or (c.geom2 == geom_a and c.geom1 in geom_b_set):
                min_dist = min(min_dist, float(c.dist))
                mujoco.mj_contactForce(self.model, self.data, i, cf)
                total_fn += float(max(0.0, cf[0]))
        return total_fn, min_dist

    def support_slips(self, body_ids: set[int] | None = None) -> list[tuple[int, np.ndarray, np.ndarray, float]]:
        """(body, point, tangential velocity, normal force) of the body's skin at each contact pressing on the floor or a static prop."""
        out: list[tuple[int, np.ndarray, np.ndarray, float]] = []
        cf = np.zeros(6, dtype=np.float64)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1, b2 = int(self.model.geom_bodyid[c.geom1]), int(self.model.geom_bodyid[c.geom2])
            w1 = b1 == 0 or b1 in self.pedal_body_ids
            w2 = b2 == 0 or b2 in self.pedal_body_ids
            if w1 == w2:
                continue
            bid = b2 if w1 else b1
            if body_ids is not None and bid not in body_ids:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, cf)
            if cf[0] <= 0.0:
                continue
            mujoco.mj_jac(self.model, self.data, jacp, None, c.pos, bid)
            v = jacp @ self.data.qvel
            n = c.frame[:3]
            out.append((bid, c.pos.copy(), v - (v @ n) * n, float(cf[0])))
        return out


def _add_static_box(
    mj: mujoco.MjSpec,
    name: str,
    center_r: np.ndarray | list[float],
    size_r: np.ndarray | list[float],
    rot_r: np.ndarray | None = None,
    conaffinity: int = 5,
) -> None:
    """Add a static collision box in worldbody given renderer (+X left, +Y up, +Z fwd) coords."""
    c_mj = render_to_mj_pos(np.asarray(center_r, dtype=np.float64))
    sz_mj = [float(size_r[0]), float(size_r[2]), float(size_r[1])]
    g = mj.worldbody.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=c_mj.tolist(),
        size=sz_mj,
        contype=2,
        conaffinity=conaffinity,
        friction=[1.15, 0.02, 0.01],
    )
    if rot_r is not None and not np.allclose(rot_r, np.eye(3), atol=1e-6):
        g.quat = Rotation.from_matrix(render_to_mj_mat(rot_r)).as_quat(scalar_first=True).tolist()


def _compile_external_forces(
    myo: MyoBody,
    model: mujoco.MjModel,
    recipe: ExerciseRecipe,
    hull_qpos: list[np.ndarray],
) -> list[ExternalForceSpec]:
    """Build compiled ExternalForceSpec list directly from ExerciseRecipe.implement."""
    imp = recipe.implement
    if imp.mass_kg <= 0.0:
        return []
    f_tot = imp.mass_kg * GRAVITY_M_S2

    def site_force(kind: str, sfx: str, mag: float, anchor_r: list[float] | None = None, dir_r: list[float] | None = None) -> ExternalForceSpec:
        sid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"grip_site_{sfx}"))
        return ExternalForceSpec(
            kind=kind,
            body_id=int(model.site_bodyid[sid]),
            magnitude_n=mag,
            site_id=sid,
            side=sfx,
            anchor_mj=render_to_mj_pos(np.asarray(anchor_r, dtype=np.float64)) if anchor_r is not None else None,
            dir_mj=unit(render_to_mj_pos(np.asarray(dir_r, dtype=np.float64))) if dir_r is not None else None,
        )

    def lm_force(kind: str, lname: str, mag: float, anchor_r: list[float] | None = None, dir_r: list[float] | None = None) -> ExternalForceSpec:
        return ExternalForceSpec(
            kind=kind,
            body_id=myo.landmarks[lname].body_id,
            magnitude_n=mag,
            landmark_name=lname,
            anchor_mj=render_to_mj_pos(np.asarray(anchor_r, dtype=np.float64)) if anchor_r is not None else None,
            dir_mj=unit(render_to_mj_pos(np.asarray(dir_r, dtype=np.float64))) if dir_r is not None else None,
        )

    if imp.kind == "band":
        d_st, d_en = mujoco.MjData(myo.model), mujoco.MjData(myo.model)
        d_st.qpos[:], d_en.qpos[:] = hull_qpos[0], hull_qpos[-1]
        mujoco.mj_kinematics(myo.model, d_st)
        mujoco.mj_kinematics(myo.model, d_en)
        if imp.band_mode == "between_hands":
            sid_l = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grip_site_l"))
            sid_r = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grip_site_r"))
            lens = [float(np.linalg.norm(myo.grip_world("l", d)[0] - myo.grip_world("r", d)[0])) for d in (d_st, d_en)]
            rest, span = 0.85 * min(lens), max(abs(lens[1] - lens[0]), 0.15)
            return [
                ExternalForceSpec(kind="band", body_id=int(model.site_bodyid[sid_l]), magnitude_n=0.5 * f_tot, site_id=sid_l, side="l", target_site_id=sid_r, rest_len_m=rest, stretch_span_m=span),
                ExternalForceSpec(kind="band", body_id=int(model.site_bodyid[sid_r]), magnitude_n=0.5 * f_tot, site_id=sid_r, side="r", target_site_id=sid_l, rest_len_m=rest, stretch_span_m=span),
            ]
        if imp.band_mode == "upper_back":
            out = []
            for s in ("l", "r"):
                palm_mj = myo.grip_world(s, d_st, myo.palm_point(s))[0]
                lens = [float(np.linalg.norm(palm_mj - myo.landmark_world("upper_back", d))) for d in (d_st, d_en)]
                out.append(ExternalForceSpec(
                    kind="band", body_id=myo.landmarks["upper_back"].body_id, magnitude_n=0.5 * f_tot,
                    landmark_name="upper_back", anchor_mj=palm_mj.copy(),
                    rest_len_m=min(lens), stretch_span_m=max(abs(lens[1] - lens[0]), 0.10),
                ))
            return out
        if imp.band_mode == "bar_assist":
            out = []
            for s in ("l", "r"):
                lm = f"knee_front_{s}"
                anc_mj = render_to_mj_pos(band_anchor_for_side(imp, s))
                lens = [float(np.linalg.norm(anc_mj - myo.landmark_world(lm, d))) for d in (d_st, d_en)]
                out.append(ExternalForceSpec(
                    kind="band", body_id=myo.landmarks[lm].body_id, magnitude_n=0.5 * f_tot,
                    landmark_name=lm, anchor_mj=anc_mj,
                    rest_len_m=min(lens), stretch_span_m=max(abs(lens[1] - lens[0]), 0.10),
                ))
            return out
        if imp.band_mode in ("thigh_loop", "ankle_loop"):
            lm_l, lm_r = ("thigh_dist_l", "thigh_dist_r") if imp.band_mode == "thigh_loop" else ("ankle_back_l", "ankle_back_r")
            lens = [float(np.linalg.norm(myo.landmark_world(lm_l, d) - myo.landmark_world(lm_r, d))) for d in (d_st, d_en)]
            rest, span = 0.85 * min(lens), max(abs(lens[1] - lens[0]), 0.12)
            return [
                ExternalForceSpec(kind="band", body_id=myo.landmarks[lm_l].body_id, magnitude_n=0.5 * f_tot, landmark_name=lm_l, side="l", target_landmark=lm_r, rest_len_m=rest, stretch_span_m=span),
                ExternalForceSpec(kind="band", body_id=myo.landmarks[lm_r].body_id, magnitude_n=0.5 * f_tot, landmark_name=lm_r, side="r", target_landmark=lm_l, rest_len_m=rest, stretch_span_m=span),
            ]
        if imp.band_mode == "hip_loop":
            out = []
            for s in ("l", "r"):
                anc_mj = render_to_mj_pos(band_anchor_for_side(imp, s))
                lens = [float(np.linalg.norm(anc_mj - myo.landmark_world("pelvis_front", d))) for d in (d_st, d_en)]
                out.append(ExternalForceSpec(
                    kind="band", body_id=myo.landmarks["pelvis_front"].body_id, magnitude_n=0.5 * f_tot,
                    landmark_name="pelvis_front", side=s, anchor_mj=anc_mj,
                    rest_len_m=min(lens), stretch_span_m=max(abs(lens[1] - lens[0]), 0.10),
                ))
            return out
        if imp.attachment == "ankle_cuff":
            sides = active_sides(imp.sides)
            share = f_tot / len(sides)
            out = []
            for s in sides:
                lm = f"ankle_back_{s}"
                anc_mj = render_to_mj_pos(band_anchor_for_side(imp, s))
                lens = [float(np.linalg.norm(anc_mj - myo.landmark_world(lm, d))) for d in (d_st, d_en)]
                out.append(ExternalForceSpec(
                    kind="band", body_id=myo.landmarks[lm].body_id, magnitude_n=share,
                    landmark_name=lm, side=s, anchor_mj=anc_mj,
                    rest_len_m=min(lens), stretch_span_m=max(abs(lens[1] - lens[0]), 0.10),
                ))
            return out
        sides = active_sides(imp.sides)
        share = f_tot / len(sides)
        out = []
        for s in sides:
            anc_mj = render_to_mj_pos(band_anchor_for_side(imp, s))
            lens = [float(np.linalg.norm(anc_mj - myo.grip_world(s, d)[0])) for d in (d_st, d_en)]
            sid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"grip_site_{s}"))
            out.append(ExternalForceSpec(
                kind="band", body_id=int(model.site_bodyid[sid]), magnitude_n=share, site_id=sid, side=s,
                anchor_mj=anc_mj, rest_len_m=min(lens), stretch_span_m=max(abs(lens[1] - lens[0]), 0.10),
            ))
        return out

    if imp.kind == "cable":
        anc = list(imp.cable_anchor_r or (0.0, 2.15, 0.65))
        sides = active_sides(imp.sides)
        share = f_tot / len(sides)
        if imp.attachment == "ankle_cuff":
            return [
                lm_force(
                    "cable",
                    f"ankle_back_{s}",
                    share,
                    anchor_r=[anc[0] if s == "l" else -anc[0], anc[1], anc[2]] if imp.dual_pulley else anc,
                )
                for s in sides
            ]
        return [
            site_force(
                "cable",
                s,
                share,
                anchor_r=[anc[0] if s == "l" else -anc[0], anc[1], anc[2]] if imp.dual_pulley else anc,
            )
            for s in sides
        ]

    if imp.kind == "battle_ropes":
        return [site_force("vector", s, 0.5 * f_tot, dir_r=[0.0, -1.0, 0.0]) for s in ("l", "r")]

    if imp.kind == "machine":
        if imp.lever_pivot_r is not None:
            out = []
            for name, mag, d in machine_loads(imp):
                piv, axis = lever_frame(imp.lever_pivot_r, imp.lever_axis_r, name)
                out.append(replace(site_force("lever", name, mag, anchor_r=list(piv), dir_r=d), axis_mj=render_to_mj_pos(axis)))
            return out
        return [
            site_force("vector", name, mag, dir_r=d) if name in ("l", "r") else lm_force("vector", name, mag, dir_r=d)
            for name, mag, d in machine_loads(imp)
        ]
    if imp.wrist_roller:
        return [site_force("vector", s, 0.5 * f_tot, dir_r=[0.0, -1.0, 0.0]) for s in ("l", "r")]
    return []


def machine_loads(imp: ImplementSpec) -> list[tuple[str, float, list[float]]]:
    """Machine vector loads as (hand side 'l'/'r' or landmark name, newtons, renderer direction)."""
    f_tot = imp.mass_kg * GRAVITY_M_S2
    tgt = imp.load_target
    ldir = list(imp.load_dir_r) if imp.load_dir_r is not None else [0.0, -1.0, 0.0]
    sides = active_sides(imp.sides)
    if tgt == "hands":
        return [(s, f_tot / len(sides), ldir) for s in sides]
    if tgt == "feet":
        if imp.machine_kind == "calf_press":
            return [(f"ball_sole_{s}", f_tot / len(sides), ldir) for s in sides]
        return [(f"{part}_{s}", 0.5 * f_tot / len(sides), ldir) for s in sides for part in ("heel_sole", "ball_sole")]
    if tgt == "shins":
        return [(f"shin_low_{s}", f_tot / len(sides), ldir) for s in sides]
    if tgt == "ankles":
        return [(f"ankle_back_{s}", f_tot / len(sides), ldir) for s in sides]
    if tgt == "thighs_out":
        if imp.sides == "right":
            return [("thigh_dist_r", f_tot, [1.0, 0.0, 0.0])]
        return [("thigh_dist_l", 0.5 * f_tot, [-1.0, 0.0, 0.0]), ("thigh_dist_r", 0.5 * f_tot, [1.0, 0.0, 0.0])]
    if tgt == "thighs_in":
        return [("thigh_dist_l", 0.5 * f_tot, [1.0, 0.0, 0.0]), ("thigh_dist_r", 0.5 * f_tot, [-1.0, 0.0, 0.0])]
    if tgt == "shoulders":
        return [("bar_shelf", f_tot, [0.0, -1.0, 0.0])]
    if tgt == "knees":
        return [(f"knee_front_{s}", f_tot / len(sides), ldir) for s in sides]
    if tgt == "upper_back":
        return [("upper_back", f_tot, ldir)]
    if tgt == "hips":
        return [("pelvis_front", f_tot, ldir)]
    return []


def skin_hulls(
    myo: MyoBody,
    qpos: np.ndarray | None = None,
    slab_m: float = 0.03,
    overlap_m: float = 0.004,
    min_verts: int = 12,
    bodies: set[str] | frozenset[str] | None = None,
) -> dict[str, list[np.ndarray]]:
    """Body-frame skin point clouds per body, sliced along the body's long axis so each convex hull hugs the skin.

    The skin is taken as posed at qpos (default standing): blended skin near joints follows two bodies, so hulls
    built in the pose an exercise starts in sit on the real surface where its contacts begin.
    """
    d = mujoco.MjData(myo.model)
    d.qpos[:] = myo.qpos_stand if qpos is None else qpos
    mujoco.mj_kinematics(myo.model, d)
    sk = myo.skin
    v = sk.vertices(d)
    out: dict[str, list[np.ndarray]] = {}
    for bid, bname in zip(sk.body_ids, sk.body_names):
        if bodies is not None and bname not in bodies:
            continue
        vi = sk.body_verts[int(bid)]
        if len(vi) < min_verts:
            continue
        pts = (v[vi] - d.xpos[bid]) @ d.xmat[bid].reshape(3, 3)
        axis = np.linalg.svd(pts - pts.mean(0), full_matrices=False)[2][0]
        t = (pts - pts.mean(0)) @ axis
        n = max(1, int(np.ceil((t.max() - t.min()) / slab_m)))
        edges = np.linspace(t.min(), t.max(), n + 1)
        bands = [(lo - overlap_m, hi + overlap_m) for lo, hi in itertools.pairwise(edges)]
        # Sparse slabs join their neighbours rather than leave their skin without collision geometry
        chunks = [bands[0]]
        for band in bands[1:]:
            if int(((t >= chunks[-1][0]) & (t <= chunks[-1][1])).sum()) < min_verts:
                chunks[-1] = (chunks[-1][0], band[1])
            else:
                chunks.append(band)
        if len(chunks) > 1 and int(((t >= chunks[-1][0]) & (t <= chunks[-1][1])).sum()) < min_verts:
            tail = chunks.pop()
            chunks[-1] = (chunks[-1][0], tail[1])
        # The mesh's vertex rings can lie a slab apart: hulls also take the edges crossing their band ends, or notches open between rings
        e = sk.body_edges(int(bid))
        ta, tb = t[e[:, 0]], t[e[:, 1]]
        out[bname] = []
        for lo, hi in chunks:
            cuts = []
            for c in (lo, hi):
                x = (ta - c) * (tb - c) < 0.0
                u = (c - ta[x]) / (tb[x] - ta[x])
                cuts.append(pts[e[x, 0]] + u[:, None] * (pts[e[x, 1]] - pts[e[x, 0]]))
            out[bname].append(np.concatenate([pts[(t >= lo) & (t <= hi)], *cuts]))
    return out


def hull_box_depth(pts: np.ndarray, box: PropOBB) -> float:
    """How far the convex hull of pts reaches into an OBB: the least overlap over all separating axes (<= 0 if apart)."""
    hull = ConvexHull(pts, qhull_options="QJ")  # joggled: a group cut at a band end can lie flat
    tri = pts[hull.simplices]
    edges = (np.roll(tri, -1, axis=1) - tri).reshape(-1, 3)
    axes = np.concatenate([box.rot.T, hull.equations[:, :3], np.cross(box.rot.T[:, None, :], edges[None, :, :]).reshape(-1, 3)])
    norm = np.linalg.norm(axes, axis=1)
    axes = axes[norm > 1e-9] / norm[norm > 1e-9, None]
    proj = pts @ axes.T
    c, r = axes @ box.center, np.abs(axes @ box.rot) @ box.half_size
    return float(np.min(np.minimum(proj.max(axis=0) - (c - r), (c + r) - proj.min(axis=0))))


def split_clear_of_box(pts: np.ndarray, box: PropOBB) -> list[np.ndarray]:
    """Index groups of points outside a box whose hulls stay out of it: all of them, or, if their hull cuts its corner, those beyond each face."""
    if box.sphere_r > 0.0 or box.cyl_r > 0.0:
        return [np.arange(len(pts))]
    loc = (pts - box.center) @ box.rot
    excess = np.abs(loc) - box.half_size
    # Quick reject: apart along one of the box's own axes
    if np.any(loc.min(axis=0) > box.half_size) or np.any(loc.max(axis=0) < -box.half_size) or len(pts) < 4 or hull_box_depth(pts, box) <= 0.0:
        return [np.arange(len(pts))]
    a = np.argmax(excess, axis=1)
    face = 2 * a + (loc[np.arange(len(pts)), a] > 0.0)
    return [np.flatnonzero(face == f) for f in np.unique(face)]


def _lerp_qpos(myo: MyoBody, q0: np.ndarray, q1: np.ndarray, s: float) -> np.ndarray:
    """The pose a fraction s of the way between two poses: joints and root position linear, root orientation slerped."""
    q = (1.0 - s) * q0 + s * q1
    r0, r1 = (Rotation.from_quat(x[3:7], scalar_first=True) for x in (q0, q1))
    q[3:7] = (r0 * Rotation.from_rotvec(s * (r0.inv() * r1).as_rotvec())).as_quat(scalar_first=True)
    myo.apply_couplings(q)
    return q


def _add_point_mass(body: mujoco.MjsBody, mass: float, pos: np.ndarray) -> None:
    """Fold a point mass at body-frame pos into a body's explicit inertia (keeps the body tree unchanged)."""
    m0, c0 = float(body.mass), np.asarray(body.ipos, dtype=np.float64)
    q = np.asarray(body.iquat, dtype=np.float64)
    rot = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    i0 = rot @ np.diag(body.inertia) @ rot.T
    c = (m0 * c0 + mass * pos) / (m0 + mass)

    def shift(m: float, r: np.ndarray) -> np.ndarray:
        return m * (float(r @ r) * np.eye(3) - np.outer(r, r))

    i_new = i0 + shift(m0, c0 - c) + shift(mass, pos - c)
    evals, evecs = np.linalg.eigh(i_new)
    if np.linalg.det(evecs) < 0:
        evecs[:, 0] = -evecs[:, 0]
    qx, qy, qz, qw = Rotation.from_matrix(evecs).as_quat()
    body.mass, body.ipos, body.inertia, body.iquat = m0 + mass, c, evals, [qw, qx, qy, qz]


_SOLE_DROPS: weakref.WeakKeyDictionary[MyoBody, dict[str, np.ndarray]] = weakref.WeakKeyDictionary()


def sole_drops(myo: MyoBody) -> dict[str, np.ndarray]:
    """Per foot body, the body-frame shift taking the foot's collision primitives down onto its skin sole."""
    if myo in _SOLE_DROPS:
        return _SOLE_DROPS[myo]
    m, d = myo.model, myo.data
    out: dict[str, np.ndarray] = {}
    for side in ("l", "r"):
        bids = [myo.body_id(f"calcn_{side}"), myo.body_id(f"toes_{side}")]
        low = np.inf
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) not in bids or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
                continue
            xmat, sz = d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                low = min(low, float(d.geom_xpos[g][2] - sz[0] - sz[1] * abs(xmat[2, 2])))
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                low = min(low, float(d.geom_xpos[g][2] - np.abs(xmat[2, :]) @ sz))
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
                low = min(low, float(d.geom_xpos[g][2] - sz[0]))
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                low = min(low, float(d.geom_xpos[g][2] - np.linalg.norm(xmat[2, :] * sz)))
        skin_low = float(myo.skin.vertices(d, myo.skin.vertex_mask(set(bids)))[:, 2].min())
        for bid in bids:
            out[m.body(bid).name] = d.xmat[bid].reshape(3, 3).T @ np.array([0.0, 0.0, skin_low - low])
    _SOLE_DROPS[myo] = out
    return out


def sole_points(myo: MyoBody, data: mujoco.MjData, drop: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Bottom points of the feet's collision primitives as the simulation places them, and their bodies."""
    m = myo.model
    pts: list[np.ndarray] = []
    own: list[int] = []
    for g in range(m.ngeom):
        bid = int(m.geom_bodyid[g])
        bname = m.body(bid).name
        if bname not in drop or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        xm, sz = data.geom_xmat[g].reshape(3, 3), m.geom_size[g]
        c = data.geom_xpos[g] + data.xmat[bid].reshape(3, 3) @ drop[bname]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            low = [c + t * sz[1] * xm[:, 2] - np.array([0.0, 0.0, sz[0]]) for t in (-1.0, 0.0, 1.0)]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            u = sz * xm[2, :]
            low = [c - xm @ (sz * u) / max(float(np.linalg.norm(u)), 1e-9)]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
            low = [c - np.array([0.0, 0.0, sz[0]])]
        else:
            low = [c - xm @ (np.sign(xm[2, :]) * sz)]
        pts += low
        own += [bid] * len(low)
    return np.asarray(pts, dtype=np.float64), np.asarray(own, dtype=np.int64)


_STRIPPED_SPECS: weakref.WeakKeyDictionary[MyoBody, mujoco.MjSpec] = weakref.WeakKeyDictionary()


def _stripped_spec(myo: MyoBody) -> mujoco.MjSpec:
    """A copy of myo's spec minus muscles, tendons, pairs and collision geoms but the floor's and soles' (stripped in XML)."""
    if myo not in _STRIPPED_SPECS:
        soles = sole_drops(myo)
        m = myo.model
        skip = frozenset(
            gname
            for g in range(m.ngeom)
            if (gname := mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g))
            and gname != "floor"
            and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) not in soles
            and (m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0)
        )
        mj = myo.spec(strip_geoms=skip)
        for b in mj.bodies:
            for g in list(b.geoms):
                if g.name != "floor" and b.name not in soles and (g.contype != 0 or g.conaffinity != 0):
                    mj.delete(g)
        _STRIPPED_SPECS[myo] = mj
    return _STRIPPED_SPECS[myo].copy()


def build_sim_world(
    myo: MyoBody,
    recipe: ExerciseRecipe,
    stance: StanceProfile,
    props_list: list[dict[str, Any]],
    world_anchor_targets: list[tuple[str, np.ndarray]],
    hull_qpos: list[np.ndarray],
    grip_axis_sign: dict[str, float] | None = None,
    grip_pairs: dict[str, list[tuple[np.ndarray, np.ndarray]]] | None = None,
    mount_local: dict[str, tuple[str, np.ndarray, np.ndarray]] | None = None,
    sim_start_qpos: np.ndarray | None = None,
    catch_grip_pairs: dict[str, list[tuple[np.ndarray, np.ndarray]]] | None = None,
) -> SimWorld:
    """Build a real forward-dynamics MuJoCo gym scene directly from Recipe + Stance + Props.

    hull_qpos: the poses whose skin shapes the collision hulls (start pose first, then the end pose for the
        hips and thighs).
    grip_axis_sign: per hand, the sign of its grip axis along the bar's +x in the start pose.
    grip_pairs: per hand, (hand-frame point, bar-frame renderer point) pairs to connect; defaults to two points
        along the grip axis at the recipe's grip offset.
    mount_local: per bar-mount site name, (its body, its position in that body's frame, the bar-frame point it holds).
    sim_start_qpos: the pose the simulation starts in, if not the first hull pose.
    """
    grip_axis_sign = grip_axis_sign or {"l": -1.0, "r": 1.0}
    if grip_pairs is None:
        off = recipe.implement.grip_offset
        kb_y = KB_HANDLE_Y if (recipe.implement.kind == "kettlebell" and recipe.implement.sides == "two_hand") else 0.0
        grip_pairs = {}
        for sgn, sfx in ((1.0, "l"), (-1.0, "r")):
            hg = myo.hand_grips[sfx]
            grip_pairs[sfx] = [
                (hg.local_pos + t * GRIP_AXIS_SPAN_M * hg.local_rot[:, 0], np.array([sgn * off + t * GRIP_AXIS_SPAN_M * grip_axis_sign[sfx], kb_y, 0.0]))
                for t in (1.0, -1.0)
            ]
    mj = _stripped_spec(myo)
    imp = recipe.implement

    mj.option.timestep = 0.002
    mj.option.iterations = 60
    mj.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # Soft friction creeps under steady shear (slip speed ~ regularizer x force): the noslip pass holds static contacts fast
    mj.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    mj.option.noslip_iterations = NOSLIP_ITERATIONS

    # Soft tissue: each segment collides through the convex hull of its own skin, except the feet, which keep
    # MyoFullBody's tuned sole primitives lowered onto the skin sole (a hull gives a rocking point contact)
    upper_limb_bodies = myo.subtree_bodies("humerus_l", "humerus_r")
    arm_floor = stance.forearm_floor or bool(stance.hand_floor_sides)
    leg_arm_legs = {"femur_l", "femur_r", "tibia_l", "tibia_r"} if stance.knee_arm_contact else set()
    leg_arm_arms = {"humerus_l", "humerus_r", "ulna_l", "ulna_r"} if stance.knee_arm_contact else set()
    sole_drop = sole_drops(myo)
    for b in mj.bodies:
        for g in list(b.geoms):
            if g.name == "floor":
                g.contype = 1
                g.conaffinity = 5 if arm_floor else 3
                g.friction = [1.15, 0.02, 0.01]
            elif b.name in sole_drop and (g.contype != 0 or g.conaffinity != 0):
                if np.isnan(g.fromto[0]):
                    g.pos = np.asarray(g.pos) + sole_drop[b.name]
                else:
                    g.fromto = np.asarray(g.fromto) + np.tile(sole_drop[b.name], 2)
                g.contype, g.conaffinity, g.friction = 1, 0, [1.0, 0.02, 0.01]
                g.condim = 4  # a sole's contact patch resists twisting: on one point a foot pivots freely about it
                if b.name.startswith("toes"):
                    g.solimp, g.solmix = TOE_SOLIMP, 100.0  # the pad's own impedance outweighs the surface's
    # Hulls from each pose's skin (blend bodies also from the end pose), minus skin blended off its bone: points a planned pose sinks into a support
    # A rigid hull swings with its segment while the skin slides over the joint: it clears the pads along the rep, not just at its ends
    non_pel = (
        [(ln, render_to_mj_pos(np.asarray(p, dtype=np.float64))) for ln, p in world_anchor_targets]
        if not any(myo.landmarks[ln].body_id == myo.bid_pelvis for ln, _ in world_anchor_targets)
        else []
    )
    d_path = mujoco.MjData(myo.model) if non_pel and len(hull_qpos) > 1 else None
    path = []
    for s in HULL_PATH_SAMPLES if len(hull_qpos) > 1 else ():
        q = _lerp_qpos(myo, hull_qpos[0], hull_qpos[-1], s)
        if d_path is not None:
            d_path.qpos[:] = q
            mujoco.mj_kinematics(myo.model, d_path)
            q[:3] += np.mean([tgt - myo.landmark_world(ln, d_path) for ln, tgt in non_pel], axis=0)
        path.append(q)
    poses = [mujoco.MjData(myo.model) for _ in range(len(hull_qpos) + 1 + len(path))]
    for d_p, qp in zip(poses, [hull_qpos[0] if sim_start_qpos is None else sim_start_qpos, *hull_qpos, *path], strict=True):
        d_p.qpos[:] = qp
        mujoco.mj_kinematics(myo.model, d_p)
    n_ends = len(hull_qpos) + 1
    pads = prop_obbs(props_list, include_frame=True, include_boxes=True)

    def clear_of_supports(bid: int, pts: np.ndarray) -> list[np.ndarray]:
        world = [mj_to_render_pos(pts @ d_p.xmat[bid].reshape(3, 3).T + d_p.xpos[bid]) for d_p in poses]
        keep = np.all([w[:, 1] >= -HULL_FLOOR_TOL_M for w in world[:n_ends]], axis=0)
        for w, o in itertools.product(world, pads):
            keep &= prop_signed_distance(w, o) >= 0.0
        pts, world = pts[keep], [w[keep] for w in world]
        if not len(pts):
            return []
        # A hull draped over a pad's edge cuts its corner: split it by the face each point lies beyond
        for w, o in itertools.product(world, pads):
            if len(groups := split_clear_of_box(w, o)) > 1:
                return [sub for g in groups for sub in clear_of_supports(bid, pts[g])]
        return [pts]

    for p_i, qh in enumerate(hull_qpos):
        for bname, chunks in skin_hulls(myo, qh, bodies=BLEND_BODIES if p_i > 0 else None).items():
            if bname in sole_drop:
                # The sole stands on its primitives; the instep, which a rear foot rests on, gets its own hull
                chunks = [c[c[:, 1] > FOOT_DORSUM_MIN_Y_M] for c in chunks]
            bid = myo.body_id(bname)
            clear = (sub for ch in chunks for sub in clear_of_supports(bid, ch))
            for k, verts in enumerate(c for c in clear if len(c) >= 12):
                mj.add_mesh(name=f"skin_hull_{bname}_{p_i}_{k}", uservert=verts.ravel().tolist())
                mj.body(bname).add_geom(
                    name=f"skin_{bname}_{p_i}_{k}",
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=f"skin_hull_{bname}_{p_i}_{k}",
                    contype=9 if bname in leg_arm_legs else (4 if bname in upper_limb_bodies else 1),
                    conaffinity=4 if bname in leg_arm_legs else (8 if bname in leg_arm_arms else 0),
                    friction=[1.0, 0.02, 0.01],
                    solimp=SKIN_SOLIMP,
                    solmix=100.0,  # the skin's fade-in, not the pad's or floor's impedance, sets the contact's
                    group=3,
                )

    for side in ("l", "r"):
        hg = myo.hand_grips[side]
        cap_body = mj.body(hg.body_name)
        cap_body.add_site(name=f"grip_site_{side}", pos=hg.local_pos.tolist(), size=[0.01, 0.01, 0.01])

    # Bar-mounting sites: where the start pose rested the bar, else one radius off the skin over the torso or pelvis
    mounts = dict(mount_local or {})
    for site, lname, sgn in (("bar_shelf_site", "bar_shelf", 1.0), ("hip_crease_site", "pelvis_front", -1.0)):
        lm = myo.landmarks[lname]
        r_lm = myo.data.xmat[lm.body_id].reshape(3, 3)
        mounts.setdefault(site, (lm.body_name, lm.local_pos + r_lm.T @ np.array([0.0, sgn * (BAR_SHAFT_RADIUS + 0.002), 0.0]), np.zeros(3)))
    for site, (body, pos, _) in mounts.items():
        mj.body(body).add_site(name=site, pos=np.asarray(pos).tolist(), size=[0.012, 0.012, 0.012])

    # Static collision shapes for benches, machine_pads, stability balls, calf_blocks, and plyo boxes
    for obb in prop_obbs(props_list, include_frame=True, include_boxes=True):
        if obb.sphere_r > 0.0:
            mj.worldbody.add_geom(
                name=f"prop_col_{obb.name}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=render_to_mj_pos(obb.center).tolist(),
                size=[obb.sphere_r, 0.0, 0.0],
                contype=2,
                conaffinity=5,
                friction=[1.0, 0.02, 0.01],
                group=3,
            )
        elif obb.cyl_r > 0.0:
            # Single convex 8-gon prism inscribed in the cylinder (strictly inside radius r, wide flat faces at 0/45/90 deg)
            ang = np.deg2rad(np.arange(8) * 45.0 + 22.5)
            verts_loc = np.array(
                [[sx * float(obb.half_size[0]), obb.cyl_r * float(np.cos(a)), obb.cyl_r * float(np.sin(a))] for sx in (-1.0, 1.0) for a in ang],
                dtype=np.float64,
            )
            verts_mj = render_to_mj_pos(verts_loc @ obb.rot.T + obb.center)
            mname = f"prop_cyl_{obb.name}"
            mj.add_mesh(name=mname, uservert=verts_mj.ravel().tolist())
            mj.worldbody.add_geom(
                name=f"prop_col_{obb.name}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mname,
                contype=2,
                conaffinity=7 if obb.structural else 5,
                friction=[1.15, 0.02, 0.01],
                group=3,
            )
        else:
            _add_static_box(
                mj,
                f"prop_col_{obb.name}",
                obb.center,
                obb.half_size,
                rot_r=obb.rot,
                conaffinity=7 if obb.structural else 5,
            )

    if imp.machine_kind in ("elliptical", "stationary_bike"):
        pts_mj, own_s = sole_points(myo, poses[0], sole_drop)
        ped_sz = [0.055, 0.075, 0.014] if imp.machine_kind == "stationary_bike" else [0.085, 0.165, 0.018]
        for s in ("l", "r"):
            bids = [myo.body_id(f"calcn_{s}"), myo.body_id(f"toes_{s}")]
            fp_r = mj_to_render_pos(pts_mj[np.isin(own_s, bids)])
            c_ped_r = np.array([float(fp_r[:, 0].mean()), float(fp_r[:, 1].min()) - ped_sz[2], 0.5 * (float(fp_r[:, 2].min()) + float(fp_r[:, 2].max()))])
            pb = mj.worldbody.add_body(name=f"pedal_{s}", pos=render_to_mj_pos(c_ped_r).tolist())
            for ax_name, ax_mj in (("y", [0.0, 0.0, 1.0]), ("z", [0.0, -1.0, 0.0])):
                pb.add_joint(name=f"pedal_{s}_{ax_name}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax_mj, damping=20.0)
            pb.add_geom(name=f"pedal_col_{s}", type=mujoco.mjtGeom.mjGEOM_BOX, size=ped_sz, mass=200.0, contype=2, conaffinity=5, friction=[1.15, 0.02, 0.01])

    if imp.machine_kind in ("rowing_erg", "rowing_cable"):
        pel_r = mj_to_render_pos(myo.landmark_world("pelvis_bottom", poses[0]))
        c_seat_r = np.array([0.0, float(pel_r[1]) - 0.020, float(pel_r[2])])
        sb = mj.worldbody.add_body(name="rower_seat", pos=render_to_mj_pos(c_seat_r).tolist())
        sb.add_joint(name="rower_seat_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0.0, -1.0, 0.0], damping=20.0)
        sb.add_geom(name="rower_seat_col", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.15, 0.08, 0.020], mass=200.0, contype=0, conaffinity=0)
        sb.add_site(name="rower_seat_pin_site", pos=[0.0, 0.0, 0.020], size=[0.012, 0.012, 0.012])
        lm_pel = myo.landmarks["pelvis_bottom"]
        mj.body(lm_pel.body_name).add_site(name="pelvis_seat_pin_site", pos=lm_pel.local_pos.tolist(), size=[0.012, 0.012, 0.012])
        mj.add_equality(
            name="eq_rower_seat_pin",
            type=mujoco.mjtEq.mjEQ_CONNECT,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            name1="pelvis_seat_pin_site",
            name2="rower_seat_pin_site",
            solref=[0.008, 1.0],
            solimp=[0.90, 0.97, 0.002, 0.5, 2.0],
        )

    has_barbell = False
    is_smith = False
    is_trap_bar = False
    is_ez_bar = False
    is_kettlebell = False
    is_ab_wheel = False
    bar_mass_kg = 0.0
    bar_mount_names: list[tuple[str, str]] = []
    hand_bar_eq_names: list[str] = []
    start_mount_eq_names: list[str] = []
    catch_mount_eq_names: list[str] = []
    catch_mount_names: list[tuple[str, str]] = []
    catch_hand_names: list[tuple[str, str]] = []
    world_anchor_specs: list[tuple[str, str]] = []
    bar_top_specs: list[tuple[str, str, str, float, str, str]] = []
    rolling_bar_names: list[str] = []

    for p_idx, pspec in enumerate(props_list):
        ptype = pspec["type"]
        if ptype in ("barbell", "trap_bar", "ez_bar", "ab_wheel") or (ptype == "kettlebell" and pspec.get("attachTo") == "two_hand"):
            has_barbell = True
            is_trap_bar = ptype == "trap_bar"
            is_ez_bar = ptype == "ez_bar"
            is_kettlebell = ptype == "kettlebell"
            is_ab_wheel = ptype == "ab_wheel"
            is_smith = bool(pspec.get("smith", False))
            is_leg_lever = bool(pspec.get("legLever", False))
            bar_mass_kg = float(pspec.get("massKg", 60.0))
            init_pos_r = np.asarray(pspec.get("position", [0.0, BAR_PLATE_RADIUS, 0.05]), dtype=np.float64)
            shaft_mass = min(20.0, 0.4 * bar_mass_kg)
            plate_each = max(1.0, (bar_mass_kg - shaft_mass) if is_leg_lever else 0.5 * (bar_mass_kg - shaft_mass))

            bar_body = mj.worldbody.add_body(name="barbell", pos=render_to_mj_pos(init_pos_r).tolist())
            if is_smith:
                bar_body.add_joint(name="bar_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0.0, 0.0, 1.0], damping=2.0)
                # A Smith bar turns in its carriage (that is how its hooks engage), so the hands roll it as they press
                bar_body.add_joint(name="bar_roll", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1.0, 0.0, 0.0], damping=2.0)
            else:
                bar_body.add_freejoint(name="bar_free")
            if is_kettlebell:
                bar_body.add_geom(
                    name="kb_bell_col",
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    pos=[0.0, 0.0, 0.0],
                    size=[KB_BELL_RADIUS, 0.0, 0.0],
                    mass=0.85 * bar_mass_kg,
                    contype=2,
                    conaffinity=3,
                    friction=[1.0, 0.02, 0.01],
                )
                segs = kettlebell_local_segments()
                seg_mass = 0.15 * bar_mass_kg / len(segs)
                for seg_name, a_r, b_r, seg_r in segs:
                    a_mj, b_mj = render_to_mj_pos(a_r), render_to_mj_pos(b_r)
                    bar_body.add_geom(
                        name=f"kb_{seg_name}_col",
                        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                        fromto=[*a_mj.tolist(), *b_mj.tolist()],
                        size=[seg_r, 0.0, 0.0],
                        mass=seg_mass,
                        contype=2,
                        conaffinity=3,
                        friction=[0.35, 0.01, 0.005],
                        priority=1,
                    )
            elif is_trap_bar or is_ez_bar:
                segs = trap_bar_local_segments() if is_trap_bar else ez_bar_local_segments()
                seg_pfx = "bar_trap" if is_trap_bar else "bar_ez"
                seg_mass = shaft_mass / len(segs)
                for seg_name, a_r, b_r, seg_r in segs:
                    a_mj, b_mj = render_to_mj_pos(a_r), render_to_mj_pos(b_r)
                    bar_body.add_geom(
                        name=f"{seg_pfx}_{seg_name}_col",
                        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                        fromto=[*a_mj.tolist(), *b_mj.tolist()],
                        size=[seg_r, 0.0, 0.0],
                        mass=seg_mass,
                        contype=2,
                        conaffinity=3,
                        friction=[0.35, 0.01, 0.005],
                        priority=1,
                    )
            elif is_ab_wheel:
                bar_body.add_geom(
                    name="ab_wheel_col",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[0.0, 0.0, 0.0],
                    size=[AB_WHEEL_RADIUS, AB_WHEEL_HALF_WIDTH, 0.0],
                    mass=0.6 * bar_mass_kg,
                    contype=2,
                    conaffinity=3,
                    friction=[1.0, 0.02, 0.01],
                    euler=[0.0, 90.0, 0.0],
                )
                bar_body.add_geom(
                    name="ab_wheel_shaft_col",
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    fromto=[-AB_WHEEL_HANDLE_HALF_LEN, 0.0, 0.0, AB_WHEEL_HANDLE_HALF_LEN, 0.0, 0.0],
                    size=[AB_WHEEL_HANDLE_RADIUS, 0.0, 0.0],
                    mass=0.4 * bar_mass_kg,
                    contype=2,
                    conaffinity=3,
                    friction=[0.35, 0.01, 0.005],
                    priority=1,
                )
            else:
                shaft_hx = LEG_LEVER_SHAFT_HALF_LEN if is_leg_lever else BAR_SHAFT_HALF_LEN
                bar_body.add_geom(
                    name="bar_shaft_col",
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    fromto=[-shaft_hx, 0.0, 0.0, shaft_hx, 0.0, 0.0],
                    size=[BAR_SHAFT_RADIUS, 0.0, 0.0],
                    mass=shaft_mass,
                    contype=2,
                    conaffinity=3,
                    # A steel shaft slides along skin and clothing; its friction wins every contact it is in
                    friction=[0.35, 0.01, 0.005],
                    priority=1,
                )
            if not is_kettlebell and not is_ab_wheel:
                is_ssb = bool(pspec.get("ssb", False))
                plate_x = TRAP_BAR_PLATE_X if is_trap_bar else (EZ_BAR_PLATE_X if is_ez_bar else (LEG_LEVER_PLATE_X if is_leg_lever else BAR_PLATE_X))
                plate_r = EZ_BAR_PLATE_RADIUS if is_ez_bar else (LEG_LEVER_PLATE_RADIUS if is_leg_lever else BAR_PLATE_RADIUS)
                plate_ht = EZ_BAR_PLATE_HALF_THICK if is_ez_bar else (LEG_LEVER_PLATE_HALF_THICK if is_leg_lever else BAR_PLATE_HALF_THICK)
                plate_ori = {"quat": [0.70710678, 0.0, 0.70710678, 0.0]} if is_trap_bar else {"euler": [0.0, 90.0, 0.0]}
                plate_sides = ((1.0, "r"),) if is_leg_lever else ((1.0, "l"), (-1.0, "r"))
                for sgn, sfx in plate_sides:
                    p_r = [sgn * plate_x, -SSB_CAMBER_DROP, SSB_CAMBER_FWD] if is_ssb else [sgn * plate_x, 0.0, 0.0]
                    bar_body.add_geom(
                        name=f"bar_plate_{sfx}_col",
                        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                        pos=render_to_mj_pos(np.array(p_r)).tolist() if is_ssb else [sgn * plate_x, 0.0, 0.0],
                        size=[plate_r, plate_ht, 0.0],
                        mass=plate_each,
                        contype=2,
                        conaffinity=3,
                        friction=[1.0, 0.02, 0.01],
                        **plate_ori,
                    )
            # Connects per hand: two along the grip axis let the bar roll in the fist but never tilt through it;
            # racked bars pass a third point and are held rigidly where the hands rest on them
            if imp.bar_mount not in ("zercher", "feet") and grip_pairs is not None:
                for sfx in grip_pairs:
                    hg = myo.hand_grips[sfx]
                    for k, (hand_pt, bar_pt) in enumerate(grip_pairs[sfx]):
                        mj.body(hg.body_name).add_site(name=f"grip_site_{sfx}_{k}", pos=np.asarray(hand_pt).tolist(), size=[0.005, 0.005, 0.005])
                        bar_body.add_site(name=f"bar_grip_{sfx}_{k}", pos=render_to_mj_pos(bar_pt).tolist(), size=[0.005, 0.005, 0.005])
                        eq_name = f"hand_bar_{sfx}_{k}"
                        mj.add_equality(
                            name=eq_name,
                            type=mujoco.mjtEq.mjEQ_CONNECT,
                            objtype=mujoco.mjtObj.mjOBJ_SITE,
                            name1=f"grip_site_{sfx}_{k}",
                            name2=f"bar_grip_{sfx}_{k}",
                            solref=[0.006, 1.0],
                            solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
                        )
                        hand_bar_eq_names.append(eq_name)
            if catch_grip_pairs is not None:
                for sfx in ("l", "r"):
                    hg = myo.hand_grips[sfx]
                    for k, (hand_pt, bar_pt) in enumerate(catch_grip_pairs[sfx]):
                        hs, bs = f"rack_grip_site_{sfx}_{k}", f"bar_rack_{sfx}_{k}"
                        mj.body(hg.body_name).add_site(name=hs, pos=np.asarray(hand_pt).tolist(), size=[0.005, 0.005, 0.005])
                        bar_body.add_site(name=bs, pos=render_to_mj_pos(bar_pt).tolist(), size=[0.005, 0.005, 0.005])
                        eq_name = f"rack_bar_{sfx}_{k}"
                        mj.add_equality(
                            name=eq_name,
                            type=mujoco.mjtEq.mjEQ_CONNECT,
                            objtype=mujoco.mjtObj.mjOBJ_SITE,
                            name1=hs,
                            name2=bs,
                            solref=[0.006, 1.0],
                            solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
                            active=False,
                        )
                        catch_mount_eq_names.append(eq_name)
                        catch_hand_names.append((hs, bs))
            mount_map = {
                "back_shelf": ("bar_shelf_site",),
                "ssb_yoke": ("bar_shelf_site",),
                "front_shelf": ("front_shelf_site_l", "front_shelf_site_r"),
                "hip_crease": ("hip_crease_site",),
                "zercher": ("zercher_site_l", "zercher_site_r"),
                "feet": ("foot_bar_site_l", "foot_bar_site_r"),
                "leg_lever": ("leg_lever_site",),
            }
            # The mount carries a racked bar; contact with the segments under it would fight the mount
            end_mount = imp.mount_at(True)
            for mname in (imp.bar_mount, end_mount):
                for bn in BAR_REST_BODIES.get(mname, ()):
                    mj.add_exclude(bodyname1="barbell", bodyname2=bn)
            is_delayed_mount = end_mount != imp.bar_mount and end_mount in mount_map
            active_mount = end_mount if is_delayed_mount else imp.bar_mount
            for k, site in enumerate(mount_map.get(active_mount, ())):
                bar_body.add_site(name=f"bar_mount_{k}", pos=np.asarray(mounts[site][2]).tolist(), size=[0.01, 0.01, 0.01])
                eq_name = f"bar_body_mount_{k}"
                if is_delayed_mount:
                    catch_mount_names.append((site, f"bar_mount_{k}"))
                    catch_mount_eq_names.append(eq_name)
                else:
                    bar_mount_names.append((site, f"bar_mount_{k}"))
                    if end_mount != imp.bar_mount:
                        start_mount_eq_names.append(eq_name)
                mj.add_equality(
                    name=eq_name,
                    type=mujoco.mjtEq.mjEQ_CONNECT,
                    objtype=mujoco.mjtObj.mjOBJ_SITE,
                    name1=site,
                    name2=f"bar_mount_{k}",
                    solref=[0.008, 1.0],
                    solimp=[0.92, 0.98, 0.002, 0.5, 2.0],
                    active=not is_delayed_mount,
                )

        elif ptype == "rolling_barbell":
            s = str(pspec["side"])
            rolling_bar_names.append(s)
            rb_mass = float(pspec.get("massKg", 15.0))
            shaft_m = min(8.0, 0.4 * rb_mass)
            plate_each = max(1.0, 0.5 * (rb_mass - shaft_m))
            init_pos_r = np.asarray(pspec["position"], dtype=np.float64)
            rb_body = mj.worldbody.add_body(name=f"rolling_bar_{s}", pos=render_to_mj_pos(init_pos_r).tolist())
            rb_body.add_joint(name=f"rbar_slide_{s}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1.0, 0.0, 0.0], damping=2.0)
            rb_body.add_geom(
                name=f"rbar_shaft_{s}_col",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=[0.0, -ROLL_BAR_SHAFT_HALF_LEN, 0.0, 0.0, ROLL_BAR_SHAFT_HALF_LEN, 0.0],
                size=[BAR_SHAFT_RADIUS, 0.0, 0.0],
                mass=shaft_m,
                contype=2,
                conaffinity=1,
                friction=[0.35, 0.01, 0.005],
                priority=1,
            )
            for sgn, ptag in ((1.0, "f"), (-1.0, "b")):
                rb_body.add_geom(
                    name=f"rbar_plate_{s}_{ptag}_col",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[0.0, sgn * ROLL_BAR_PLATE_Z, 0.0],
                    size=[ROLL_BAR_PLATE_RADIUS, ROLL_BAR_PLATE_HALF_THICK, 0.0],
                    mass=plate_each,
                    contype=2,
                    conaffinity=0,
                    euler=[90.0, 0.0, 0.0],
                )
            hg = myo.hand_grips[s]
            for k, (hand_pt, bar_pt) in enumerate(grip_pairs[s]):
                mj.body(hg.body_name).add_site(name=f"grip_site_{s}_{k}", pos=np.asarray(hand_pt).tolist(), size=[0.005, 0.005, 0.005])
                rb_body.add_site(name=f"rbar_grip_{s}_{k}", pos=render_to_mj_pos(bar_pt).tolist(), size=[0.005, 0.005, 0.005])
                mj.add_equality(
                    name=f"hand_rbar_{s}_{k}",
                    type=mujoco.mjtEq.mjEQ_CONNECT,
                    objtype=mujoco.mjtObj.mjOBJ_SITE,
                    name1=f"grip_site_{s}_{k}",
                    name2=f"rbar_grip_{s}_{k}",
                    solref=[0.006, 1.0],
                    solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
                )

        elif ptype in ("pullup_bar", "dip_bars") or (ptype == "rings" and not pspec.get("swing")) or (ptype == "gym_machine" and stance.suspended_grip):
            is_dip = ptype == "dip_bars" or (ptype == "gym_machine" and imp.machine_kind == "assisted_dip") or (ptype == "rings" and stance.name == "rings")
            ph = float(pspec.get("gripHeight", pspec.get("height", 2.28 if ptype == "pullup_bar" else 1.24)))
            ppos_r = np.asarray(pspec.get("position", [0.0, 0.0, 0.0]), dtype=np.float64)
            goff = float(pspec.get("width", 0.56)) * 0.5 if is_dip else imp.grip_offset
            for sgn, sfx in ((1.0, "l"), (-1.0, "r")):
                pt_r = (
                    mj_to_render_pos(myo.grip_world(sfx, poses[0])[0])
                    if (ptype == "gym_machine" or stance.name == "captains_chair")
                    else np.array([ppos_r[0] + sgn * goff, ph, ppos_r[2]], dtype=np.float64)
                )
                hg = myo.hand_grips[sfx]
                if is_dip:
                    # Fore/aft palm contact span (±35 mm along bar Z, or vertical handle Y on captain's chair)
                    bar_loc = hg.local_rot[:, 0]
                    cap_body = mj.body(hg.body_name)
                    for tag, dp in (("f", 0.035), ("b", -0.035)):
                        bs, ws = f"grip_dip_{tag}_{sfx}", f"world_grip_{tag}_{sfx}"
                        cap_body.add_site(name=bs, pos=(hg.local_pos + dp * bar_loc).tolist(), size=[0.01, 0.01, 0.01])
                        d_world = np.array([0.0, dp, 0.0]) if stance.name == "captains_chair" else np.array([0.0, 0.0, dp])
                        mj.worldbody.add_site(name=ws, pos=render_to_mj_pos(pt_r + d_world).tolist(), size=[0.01, 0.01, 0.01])
                        mj.add_equality(
                            name=f"hand_anchor_{tag}_{sfx}",
                            type=mujoco.mjtEq.mjEQ_CONNECT,
                            objtype=mujoco.mjtObj.mjOBJ_SITE,
                            name1=bs,
                            name2=ws,
                            solref=[0.008, 1.0],
                            solimp=[0.94, 0.98, 0.001, 0.5, 2.0],
                        )
                        world_anchor_specs.append((hg.body_name, ws))
                else:
                    ws = f"world_grip_{sfx}"
                    mj.worldbody.add_site(name=ws, pos=render_to_mj_pos(pt_r).tolist(), size=[0.012, 0.012, 0.012])
                    mj.add_equality(
                        name=f"hand_anchor_{sfx}",
                        type=mujoco.mjtEq.mjEQ_CONNECT,
                        objtype=mujoco.mjtObj.mjOBJ_SITE,
                        name1=f"grip_site_{sfx}",
                        name2=ws,
                        solref=[0.006, 1.0],
                        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
                    )
                    world_anchor_specs.append((hg.body_name, ws))
                    if recipe.end_pose.pelvis_pos_r is not None and recipe.end_pose.pelvis_pos_r[1] > ph - 0.05:
                        # Fore/aft palm pins activated once wrists turn over onto top of the bar (dip press-out)
                        for tag, dz_mj in (("f", 0.035), ("b", -0.035)):
                            eqn, b_top, w_top = f"bar_top_eq_{tag}_{sfx}", f"grip_top_{tag}_{sfx}", f"world_top_{tag}_{sfx}"
                            mj.body(hg.body_name).add_site(name=b_top, pos=hg.local_pos.tolist(), size=[0.008, 0.008, 0.008])
                            mj.worldbody.add_site(name=w_top, pos=render_to_mj_pos(pt_r).tolist(), size=[0.008, 0.008, 0.008])
                            mj.add_equality(
                                name=eqn, type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_SITE,
                                name1=b_top, name2=w_top, solref=[0.008, 1.0], solimp=[0.94, 0.98, 0.001, 0.5, 2.0], active=False,
                            )
                            bar_top_specs.append((eqn, hg.body_name, sfx, dz_mj, b_top, w_top))

        elif ptype == "dumbbell":
            att = pspec.get("attachTo")
            dmass = float(pspec.get("massKg", 16.0))
            if dmass <= 0.0:
                continue
            shares = {att[-1]: dmass} if att in ("hand_l", "hand_r") else {"l": 0.5 * dmass, "r": 0.5 * dmass}
            if att == "hip_db":
                # It rests on the hips, where the start pose put it; the hands only steady it
                d0 = mujoco.MjData(myo.model)
                d0.qpos[:] = hull_qpos[0]
                mujoco.mj_kinematics(myo.model, d0)
                c_w = hip_db_centre(myo, d0)
                r_p, p_p = d0.xmat[myo.bid_pelvis].reshape(3, 3), d0.xpos[myo.bid_pelvis]
                _add_point_mass(mj.body("pelvis"), dmass, r_p.T @ (c_w - p_p))
            elif att in ("hand_l", "hand_r", "goblet"):
                for side, m_add in shares.items():
                    hg = myo.hand_grips[side]
                    _add_point_mass(mj.body(hg.body_name), m_add, hg.local_pos)
            # The heads collide with the trunk and legs, so a weight can't pass through the body mid-movement
            heads: list[tuple[str, np.ndarray, np.ndarray, float]] = []
            if att == "hip_db":
                # A bell on the hips instead meets the hands that steady it, which may not pass into its ends
                heads = [("pelvis", r_p.T @ (c_w - p_p), r_p.T @ render_to_mj_pos(np.array([1.0, 0.0, 0.0])), float(pspec.get("headRadius", DB_HEAD_RADIUS)))]
            elif att in ("hand_l", "hand_r"):
                hg = myo.hand_grips[att[-1]]
                heads = [(hg.body_name, hg.local_pos, hg.local_rot[:, 0], DB_HEAD_RADIUS)]
            elif att == "goblet":
                d0 = mujoco.MjData(myo.model)
                d0.qpos[:] = hull_qpos[0]
                mujoco.mj_kinematics(myo.model, d0)
                hg = myo.hand_grips["l"]
                r_h, p_h = d0.xmat[hg.body_id].reshape(3, 3), d0.xpos[hg.body_id]
                c_w, ax_w = goblet_db_pose(myo, d0, arm_axis=pspec.get("armAxis", False))
                c_loc = r_h.T @ (c_w - p_h)
                heads = [(hg.body_name, c_loc, r_h.T @ ax_w, float(pspec.get("headRadius", DB_HEAD_RADIUS)))]
                # The bell is rigid: the hands squeezing it keep their start pose relative to each other
                for side in ("l", "r"):
                    hb = myo.hand_grips[side]
                    r_b, p_b = d0.xmat[hb.body_id].reshape(3, 3), d0.xpos[hb.body_id]
                    mj.body(hb.body_name).add_site(name=f"goblet_{side}", pos=(r_b.T @ (c_w - p_b)).tolist(),
                                                   quat=Rotation.from_matrix(r_b.T).as_quat(scalar_first=True).tolist())
                mj.add_equality(name="goblet_hands", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_SITE,
                                name1="goblet_l", name2="goblet_r", solref=[0.006, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2.0])
            for bname, c_loc, a_loc, head_r in heads:
                q_ax = Rotation.from_rotvec(np.cross([0.0, 0.0, 1.0], a_loc) / max(np.linalg.norm(np.cross([0.0, 0.0, 1.0], a_loc)), 1e-9)
                                            * np.arccos(np.clip(a_loc[2], -1.0, 1.0))).as_quat()
                for sgn in (-1.0, 1.0):
                    mj.body(bname).add_geom(
                        name=f"db_head_{p_idx}_{bname}_{int(sgn)}",
                        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                        pos=(c_loc + sgn * (0.5 * DB_HANDLE_LEN + 0.5 * DB_HEAD_LEN) * a_loc).tolist(),
                        quat=[q_ax[3], q_ax[0], q_ax[1], q_ax[2]],
                        size=[head_r, 0.5 * DB_HEAD_LEN, 0.0],
                        contype=0,
                        conaffinity=4 if att == "hip_db" else 1,
                        group=3,
                    )

        elif ptype == "kettlebell":
            att = str(pspec.get("attachTo", ""))
            kmass = float(pspec.get("massKg", 16.0))
            if kmass <= 0.0:
                continue
            d0 = mujoco.MjData(myo.model)
            d0.qpos[:] = hull_qpos[0]
            mujoco.mj_kinematics(myo.model, d0)
            if att == "goblet":
                c_w, _ = kettlebell_goblet_pose(myo, d0)
                for side in ("l", "r"):
                    hb = myo.hand_grips[side]
                    r_b, p_b = d0.xmat[hb.body_id].reshape(3, 3), d0.xpos[hb.body_id]
                    _add_point_mass(mj.body(hb.body_name), 0.5 * kmass, myo.palm_point(side))
                    mj.body(hb.body_name).add_site(name=f"kb_goblet_{side}", pos=(r_b.T @ (c_w - p_b)).tolist(), quat=Rotation.from_matrix(r_b.T).as_quat(scalar_first=True).tolist())
                mj.add_equality(name="kb_goblet_hands", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_SITE, name1="kb_goblet_l", name2="kb_goblet_r", solref=[0.006, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2.0])
                hl = myo.hand_grips["l"]
                r_hl, p_hl = d0.xmat[hl.body_id].reshape(3, 3), d0.xpos[hl.body_id]
                mj.body(hl.body_name).add_geom(name=f"kb_col_{p_idx}", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=(r_hl.T @ (c_w - p_hl)).tolist(), size=[KB_BELL_RADIUS, 0.0, 0.0], contype=0, conaffinity=1, group=3)
            elif att in ("hand_l", "hand_r", "rack_l", "rack_r"):
                side = att[-1]
                hb = myo.hand_grips[side]
                _add_point_mass(mj.body(hb.body_name), kmass, hb.local_pos)
                c_w, _ = kettlebell_hand_pose(myo, d0, side, rack=att.startswith("rack_"))
                r_b, p_b = d0.xmat[hb.body_id].reshape(3, 3), d0.xpos[hb.body_id]
                mj.body(hb.body_name).add_geom(name=f"kb_col_{p_idx}", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=(r_b.T @ (c_w - p_b)).tolist(), size=[KB_BELL_RADIUS, 0.0, 0.0], contype=0, conaffinity=1, group=3)

        elif ptype == "medicine_ball":
            bmass = float(pspec.get("massKg", 6.0))
            brad = float(pspec.get("radius", MED_BALL_RADIUS))
            if bmass <= 0.0:
                continue
            d0 = mujoco.MjData(myo.model)
            d0.qpos[:] = hull_qpos[0]
            mujoco.mj_kinematics(myo.model, d0)
            c_w = med_ball_centre(myo, d0)
            for side in ("l", "r"):
                hb = myo.hand_grips[side]
                r_b, p_b = d0.xmat[hb.body_id].reshape(3, 3), d0.xpos[hb.body_id]
                _add_point_mass(mj.body(hb.body_name), 0.5 * bmass, myo.palm_point(side))
                mj.body(hb.body_name).add_site(
                    name=f"medball_{side}",
                    pos=(r_b.T @ (c_w - p_b)).tolist(),
                    quat=Rotation.from_matrix(r_b.T).as_quat(scalar_first=True).tolist(),
                )
            mj.add_equality(
                name="medball_hands",
                type=mujoco.mjtEq.mjEQ_WELD,
                objtype=mujoco.mjtObj.mjOBJ_SITE,
                name1="medball_l",
                name2="medball_r",
                solref=[0.006, 1.0],
                solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
            )
            hl = myo.hand_grips["l"]
            r_hl, p_hl = d0.xmat[hl.body_id].reshape(3, 3), d0.xpos[hl.body_id]
            mj.body(hl.body_name).add_geom(
                name=f"medball_col_{p_idx}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=(r_hl.T @ (c_w - p_hl)).tolist(),
                size=[brad, 0.0, 0.0],
                contype=0,
                conaffinity=1,
                group=3,
            )

        elif ptype == "plate":
            pmass = float(pspec.get("massKg", 15.0))
            d0 = mujoco.MjData(myo.model)
            d0.qpos[:] = hull_qpos[0]
            mujoco.mj_kinematics(myo.model, d0)
            c_r, rot_r = plate_pose_render(myo, d0)
            c_w = render_to_mj_pos(c_r)
            a_w = render_to_mj_pos(rot_r[:, 2])
            for side in ("l", "r"):
                hb = myo.hand_grips[side]
                if pmass > 0.0:
                    _add_point_mass(mj.body(hb.body_name), 0.5 * pmass, hb.local_pos)
                r_b, p_b = d0.xmat[hb.body_id].reshape(3, 3), d0.xpos[hb.body_id]
                mj.body(hb.body_name).add_site(name=f"plate_{side}", pos=(r_b.T @ (c_w - p_b)).tolist(),
                                               quat=Rotation.from_matrix(r_b.T).as_quat(scalar_first=True).tolist())
            mj.add_equality(name="plate_hands", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_SITE,
                            name1="plate_l", name2="plate_r", solref=[0.006, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2.0])
            hg = myo.hand_grips["l"]
            r_h, p_h = d0.xmat[hg.body_id].reshape(3, 3), d0.xpos[hg.body_id]
            a_loc = r_h.T @ a_w
            q_ax = Rotation.from_rotvec(np.cross([0.0, 0.0, 1.0], a_loc) / max(float(np.linalg.norm(np.cross([0.0, 0.0, 1.0], a_loc))), 1e-9)
                                        * float(np.arccos(np.clip(a_loc[2], -1.0, 1.0)))).as_quat()
            mj.body(hg.body_name).add_geom(
                name=f"plate_col_{p_idx}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=(r_h.T @ (c_w - p_h)).tolist(),
                quat=[q_ax[3], q_ax[0], q_ax[1], q_ax[2]],
                size=[float(pspec.get("headRadius", PLATE_RADIUS)), PLATE_HALF_THICK, 0.0],
                contype=0,
                conaffinity=1,
                group=3,
            )

    # A rigid lever or swinging ring keeps each handle a fixed distance from two points on its swing axis
    lever_names: list[tuple[str, str, str]] = []
    if imp.lever_pivot_r is not None or ring_swing_frame(props_list, "l") is not None:
        d0 = mujoco.MjData(myo.model)
        d0.qpos[:] = hull_qpos[0]
        mujoco.mj_kinematics(myo.model, d0)
        for sfx in active_sides(imp.sides):
            piv, axis = lever_frame(imp.lever_pivot_r, imp.lever_axis_r, sfx) if imp.lever_pivot_r is not None else ring_swing_frame(props_list, sfx)
            mid = piv + float((mj_to_render_pos(myo.grip_world(sfx, d0)[0]) - piv) @ axis) * axis
            for i, pt in enumerate((mid - LEVER_LINK_SPAN_M * axis, mid + LEVER_LINK_SPAN_M * axis)):
                site, ten = f"lever_axis_{sfx}_{i}", f"lever_link_{sfx}_{i}"
                mj.worldbody.add_site(name=site, pos=render_to_mj_pos(pt).tolist(), size=[0.01, 0.01, 0.01])
                t = mj.add_tendon(name=ten)
                t.wrap_site(site)
                t.wrap_site(f"grip_site_{sfx}")
                mj.add_equality(name=ten, type=mujoco.mjtEq.mjEQ_TENDON, name1=ten, solref=[0.006, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2.0])
                lever_names.append((ten, site, f"grip_site_{sfx}"))

    # Unified world landmark anchors (seat/backrest/ankle-roller bilateral holds)
    for lname, anc_r in world_anchor_targets:
        lm = myo.landmarks[lname]
        body_site = f"anchor_body_{lname}"
        world_site = f"anchor_world_{lname}"
        mj.body(lm.body_name).add_site(name=body_site, pos=lm.local_pos.tolist(), size=[0.012, 0.012, 0.012])
        mj.worldbody.add_site(name=world_site, pos=render_to_mj_pos(anc_r).tolist(), size=[0.012, 0.012, 0.012])
        solref, solimp = _ANCHOR_SOLREF.get(lname, ([0.012, 1.0], [0.90, 0.97, 0.002, 0.5, 2.0]))
        mj.add_equality(
            name=f"hold_{lname}",
            type=mujoco.mjtEq.mjEQ_CONNECT,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            name1=body_site,
            name2=world_site,
            solref=solref,
            solimp=solimp,
        )
        world_anchor_specs.append((lm.body_name, world_site))

    # A palm bearing the body holds where it is set: static friction pins its heel, knuckles and side (placed by plant_palms)
    palm_names: list[tuple[str, str]] = []
    for sfx in stance.hand_floor_sides:
        if getattr(recipe.start_pose, f"hand_pos_{sfx}_r") is None:
            continue
        hg = myo.hand_grips[sfx]
        palm = hg.local_pos if (imp.kind == "dumbbell" and sfx in active_sides(imp.sides)) else myo.palm_point(sfx)
        r_h, p_h = poses[0].xmat[hg.body_id].reshape(3, 3), poses[0].xpos[hg.body_id]
        for k, pt in enumerate((palm, palm + PALM_ANCHOR_SPAN_M * hg.local_rot[:, 2], palm + PALM_ANCHOR_SPAN_M * hg.local_rot[:, 0])):
            hs, ws = f"palm_{sfx}_{k}", f"palm_world_{sfx}_{k}"
            mj.body(hg.body_name).add_site(name=hs, pos=pt.tolist(), size=[0.005, 0.005, 0.005])
            mj.worldbody.add_site(name=ws, pos=(p_h + r_h @ pt).tolist(), size=[0.005, 0.005, 0.005])
            mj.add_equality(
                name=f"plant_{sfx}_{k}",
                type=mujoco.mjtEq.mjEQ_CONNECT,
                objtype=mujoco.mjtObj.mjOBJ_SITE,
                name1=hs,
                name2=ws,
                solref=[0.006, 1.0],
                solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
            )
            world_anchor_specs.append((hg.body_name, ws))
            palm_names.append((hs, ws))

    for sfx in stance.hand_anchors:
        hg = myo.hand_grips[sfx]
        r_h, p_h = poses[0].xmat[hg.body_id].reshape(3, 3), poses[0].xpos[hg.body_id]
        for k, pt in enumerate((hg.local_pos + GRIP_AXIS_SPAN_M * hg.local_rot[:, 0], hg.local_pos - GRIP_AXIS_SPAN_M * hg.local_rot[:, 0])):
            hs, ws = f"hand_anc_{sfx}_{k}", f"hand_anc_world_{sfx}_{k}"
            mj.body(hg.body_name).add_site(name=hs, pos=pt.tolist(), size=[0.005, 0.005, 0.005])
            mj.worldbody.add_site(name=ws, pos=(p_h + r_h @ pt).tolist(), size=[0.005, 0.005, 0.005])
            mj.add_equality(
                name=f"hand_anc_{sfx}_{k}",
                type=mujoco.mjtEq.mjEQ_CONNECT,
                objtype=mujoco.mjtObj.mjOBJ_SITE,
                name1=hs,
                name2=ws,
                solref=[0.006, 1.0],
                solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
            )
            world_anchor_specs.append((hg.body_name, ws))

    for sfx, landmark in stance.hand_body_holds:
        hg = myo.hand_grips[sfx]
        lm = myo.landmarks[landmark]
        target_body = myo.model.body(lm.body_id).name
        r_h, p_h = poses[0].xmat[hg.body_id].reshape(3, 3), poses[0].xpos[hg.body_id]
        r_t, p_t = poses[0].xmat[lm.body_id].reshape(3, 3), poses[0].xpos[lm.body_id]
        grip_w = p_h + r_h @ hg.local_pos
        hs, ts = f"hand_hold_{sfx}", f"body_hold_{sfx}"
        mj.body(hg.body_name).add_site(name=hs, pos=hg.local_pos.tolist(), size=[0.005, 0.005, 0.005])
        mj.body(target_body).add_site(name=ts, pos=(r_t.T @ (grip_w - p_t)).tolist(), size=[0.005, 0.005, 0.005])
        mj.add_equality(
            name=f"hand_body_hold_{sfx}",
            type=mujoco.mjtEq.mjEQ_CONNECT,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            name1=hs,
            name2=ts,
            solref=[0.015, 1.0],
            solimp=[0.90, 0.98, 0.002, 0.5, 2.0],
        )

    # Torque motors on internal human joints only
    body_act_limits_list: list[float] = []
    for jname in myo.ind_body_dof_names[6:]:
        base = jname[:-2] if jname.endswith(("_l", "_r")) else jname
        lim = JOINT_TORQUE_LIMITS_NM.get(base, 120.0)
        body_act_limits_list.append(lim)
        mj.add_actuator(name=f"tau_{jname}", target=jname, trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrllimited=True, ctrlrange=[-lim, lim])

    # Stiff position actuators on the 40 finger joints
    for jid in myo.ind_finger_jids:
        jname = mujoco.mj_id2name(myo.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        lo, hi = myo.model.jnt_range[jid]
        act = mj.add_actuator(
            name=f"fpos_{jname}",
            target=jname,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            gaintype=mujoco.mjtGain.mjGAIN_FIXED,
            biastype=mujoco.mjtBias.mjBIAS_AFFINE,
            ctrllimited=True,
            ctrlrange=[float(lo), float(hi)],
        )
        act.gainprm[0] = 6.0
        act.biasprm[1] = -6.0
        act.biasprm[2] = -0.4

    if imp.machine_kind in ("elliptical", "stationary_bike"):
        for s in ("l", "r"):
            for ax_name in ("y", "z"):
                jname = f"pedal_{s}_{ax_name}"
                act = mj.add_actuator(
                    name=f"ppos_{jname}", target=jname, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                    gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                )
                act.gainprm[0] = 400000.0
                act.biasprm[1] = -400000.0
                act.biasprm[2] = -18000.0

    if imp.machine_kind in ("rowing_erg", "rowing_cable"):
        act = mj.add_actuator(
            name="ppos_rower_seat_z", target="rower_seat_z", trntype=mujoco.mjtTrn.mjTRN_JOINT,
            gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
        )
        act.gainprm[0] = 400000.0
        act.biasprm[1] = -400000.0
        act.biasprm[2] = -18000.0

    # Physiological damping + shared hard anti-hyperextension ROM bounds (elbows, knees, lumbar)
    for b in mj.bodies:
        if b.name == "barbell" or b.name.startswith("rolling_bar_"):
            continue
        for j in b.joints:
            if j.type == mujoco.mjtJoint.mjJNT_HINGE:
                d_arr = np.asarray(j.damping, dtype=np.float64).copy()
                d_arr[0] = max(float(d_arr[0]), 1.5)
                j.damping = d_arr
                lo, hi = clamp_joint_range_rad(j.name, float(j.range[0]), float(j.range[1]))
                j.range = [lo, hi]

    model = mj.compile()
    data = mujoco.MjData(model)

    body_act_dofs = [
        int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)])
        for jname in myo.ind_body_dof_names[6:]
    ]
    finger_act_ids = [
        (
            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"fpos_{jname}")),
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)]),
        )
        for jname in (mujoco.mj_id2name(myo.model, mujoco.mjtObj.mjOBJ_JOINT, jid) for jid in myo.ind_finger_jids)
    ]

    bar_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "barbell") if has_barbell else -1
    bar_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "bar_slide" if is_smith else "bar_free") if has_barbell else -1
    bar_qadr = int(model.jnt_qposadr[bar_jid]) if bar_jid >= 0 else -1
    bar_dadr = int(model.jnt_dofadr[bar_jid]) if bar_jid >= 0 else -1
    rolling_bar_bodies: dict[str, tuple[int, int, int]] = {}
    for s in rolling_bar_names:
        rbid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"rolling_bar_{s}"))
        rjid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"rbar_slide_{s}"))
        rolling_bar_bodies[s] = (rbid, int(model.jnt_qposadr[rjid]), int(model.jnt_dofadr[rjid]))
    has_rolling_bars = bool(rolling_bar_bodies)
    bar_ndof = (2 if is_smith else 6) if has_barbell else len(rolling_bar_bodies)
    bar_shaft_gid = (
        mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "kb_handle_col"
            if is_kettlebell
            else ("ab_wheel_shaft_col" if is_ab_wheel else ("bar_ez_center_l_col" if is_ez_bar else "bar_shaft_col")),
        )
        if has_barbell
        else -1
    )
    rbar_dofs = [dadr for _, _, dadr in rolling_bar_bodies.values()]
    red_dofs = list(range(6)) + body_act_dofs + (list(range(bar_dadr, bar_dadr + bar_ndof)) if has_barbell else rbar_dofs)
    chest_bodies = {myo.body_id("torso"), myo.body_id("lumbar1")}
    thorax_gids = {
        g for g in range(model.ngeom)
        if int(model.geom_bodyid[g]) in chest_bodies and (model.geom(g).name or "").startswith("skin_")
    }
    grip_site_ids = {s: int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"grip_site_{s}")) for s in ("l", "r")}

    def sid(name: str) -> int:
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name))

    world_anchor_sites = [
        (int(myo.body_id(bname)), int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)))
        for bname, sname in world_anchor_specs
    ]

    return SimWorld(
        myo=myo,
        model=model,
        data=data,
        red_dof_adrs=np.asarray(red_dofs, dtype=np.intp),
        body_act_limits=np.asarray(body_act_limits_list, dtype=np.float64),
        finger_act_ids=finger_act_ids,
        has_barbell=has_barbell,
        is_smith=is_smith,
        is_trap_bar=is_trap_bar,
        is_ez_bar=is_ez_bar,
        is_kettlebell=is_kettlebell,
        bar_ndof=bar_ndof,
        bar_body_id=int(bar_bid),
        bar_qpos_adr=bar_qadr,
        bar_dof_adr=bar_dadr,
        bar_mass_kg=bar_mass_kg,
        bar_shaft_geom_id=int(bar_shaft_gid),
        bar_mount_pairs=[(sid(a), sid(b)) for a, b in bar_mount_names],
        grip_site_ids=grip_site_ids,
        hand_bar_site_pairs=(
            [(sid(f"grip_site_{s}_{k}"), sid(f"bar_grip_{s}_{k}")) for s in grip_pairs for k in range(len(grip_pairs[s]))]
            if has_barbell and imp.bar_mount not in ("zercher", "feet") and grip_pairs
            else ([(sid(f"grip_site_{s}_{k}"), sid(f"rbar_grip_{s}_{k}")) for s in rolling_bar_names for k in range(len(grip_pairs[s]))] if has_rolling_bars and grip_pairs else [])
        ),
        world_anchor_sites=world_anchor_sites,
        thorax_geom_ids=thorax_gids,
        n_red_dofs=myo.n_body_dofs + bar_ndof,
        external_forces=_compile_external_forces(myo, model, recipe, hull_qpos),
        palm_anchors=[(sid(hs), sid(ws)) for hs, ws in palm_names],
        pedal_body_ids=(
            {int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"pedal_{s}")) for s in ("l", "r")}
            if imp.machine_kind in ("elliptical", "stationary_bike")
            else ({int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rower_seat"))} if imp.machine_kind in ("rowing_erg", "rowing_cable") else set())
        ),
        pedal_act_ids=(
            {(s, ax): int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"ppos_pedal_{s}_{ax}")) for s in ("l", "r") for ax in ("y", "z")}
            if imp.machine_kind in ("elliptical", "stationary_bike")
            else {}
        ),
        seat_act_id=(
            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "ppos_rower_seat_z"))
            if imp.machine_kind in ("rowing_erg", "rowing_cable")
            else -1
        ),
        seat_pin_site=(
            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pelvis_seat_pin_site"))
            if imp.machine_kind in ("rowing_erg", "rowing_cable")
            else -1
        ),
        bar_top_anchors=[
            (
                int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, eqn)),
                int(myo.body_id(bname)),
                grip_site_ids[sfx],
                dz_mj,
                sid(hs),
                sid(ws),
            )
            for eqn, bname, sfx, dz_mj, hs, ws in bar_top_specs
        ],
        has_rolling_bars=has_rolling_bars,
        rolling_bar_bodies=rolling_bar_bodies,
        lever_links=[
            (
                int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, ten)),
                int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, ten)),
                sid(site),
                sid(grip),
            )
            for ten, site, grip in lever_names
        ],
        hand_bar_eq_ids=[int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, n)) for n in hand_bar_eq_names],
        start_mount_eq_ids=[int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, n)) for n in start_mount_eq_names],
        catch_mount_eq_ids=[int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, n)) for n in catch_mount_eq_names],
        catch_mount_pairs=[(sid(a), sid(b)) for a, b in catch_mount_names],
        catch_hand_pairs=[(sid(a), sid(b)) for a, b in catch_hand_names],
    )
