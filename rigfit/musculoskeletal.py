"""MyoFullBody (OpenSim Rajagopal + Holzbaur-Saul + MyoBack) MuJoCo model wrapper."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import musclemimic_models as mm
import numpy as np
from scipy.spatial.transform import Rotation

from rigfit.body_shape import (
    DEFAULT_BODY,
    BodyShape,
    compiled_base_model,
    rescale_muscle_lengths,
    scaled_spec,
    standing_data,
)
from rigfit.grip_fit import SKIN_GAP_M, fit_grip
from rigfit.skin import Skin, raycast

GRAVITY_M_S2 = 9.81
REFERENCE_STATURE_M = 1.7092  # the default body, which is MyoFullBody as published
BAR_RADIUS_M = 0.015  # barbell shafts and dumbbell handles share one grip fit
FRICTION_MU = 0.85
ARM_JOINT_PREFIXES = ("elv_angle", "shoulder_elv", "shoulder_rot", "elbow_flex", "pro_sup")
HAND_CHAIN_PREFIXES = (*ARM_JOINT_PREFIXES, "deviation", "flexion")

# Physiological anti-hyperextension joint bounds (degrees) shared across IK, MuJoCo, and tests
ANTI_HYPEREXT_BOUNDS_DEG: dict[str, tuple[float | None, float | None]] = {
    "elbow_flex_l": (2.5, None),
    "elbow_flex_r": (2.5, None),
    "knee_angle_l": (0.5, None),
    "knee_angle_r": (0.5, None),
    "flex_extension": (-28.0, 14.0),
}

# Exact proper rotation (det=+1) from MuJoCo (+X left, -Y fwd, +Z up) to Renderer (+X left, +Y up, +Z fwd)
R_MJ_TO_RENDER = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)
R_RENDER_TO_MJ = R_MJ_TO_RENDER.T

FINGER_PREFIXES = (
    "cmc_",
    "mp_",
    "ip_",
    "mcp2_",
    "mcp3_",
    "mcp4_",
    "mcp5_",
    "pm2_",
    "pm3_",
    "pm4_",
    "pm5_",
    "md2_",
    "md3_",
    "md4_",
    "md5_",
)

# Anatomical muscle-group taxonomy covering all 416 Hill-type actuators in myofullbody.xml
MUSCLE_GROUP_LABELS: dict[str, str] = {
    "glutes": "Gluteus Maximus & Medius",
    "quads": "Quadriceps",
    "hamstrings": "Hamstrings",
    "adductors": "Hip Adductors",
    "calves": "Calves (Gastrocnemius & Soleus)",
    "tibialis": "Tibialis & Peroneals",
    "hip_flexors": "Iliopsoas & Hip Flexors",
    "abs": "Rectus Abdominis",
    "obliques": "Obliques (Internal & External)",
    "erector_spinae": "Erector Spinae & Multifidus",
    "lats": "Latissimus Dorsi & Teres Major",
    "pecs": "Pectoralis Major",
    "deltoid_anterior": "Anterior Deltoid",
    "deltoid_lateral": "Lateral Deltoid",
    "deltoid_posterior": "Posterior Deltoid",
    "rotator_cuff": "Rotator Cuff",
    "biceps": "Biceps & Brachialis",
    "triceps": "Triceps Brachii",
    "forearms": "Forearm Flexors & Extensors",
    "hand_intrinsic": "Intrinsic Hand",
}

_MUSCLE_EXACT_GROUPS: dict[str, str] = {
    "DELT1": "deltoid_anterior",
    "DELT2": "deltoid_lateral",
    "DELT3": "deltoid_posterior",
}

_MUSCLE_PREFIX_GROUPS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("glmax", "glmed", "glmin", "piri"), "glutes"),
    (("vas", "recfem"), "quads"),
    (("bflh", "bfsh", "semimem", "semiten"), "hamstrings"),
    (("add", "grac"), "adductors"),
    (("gas", "soleus"), "calves"),
    (("tib", "per", "edl", "ehl", "fdl", "fhl"), "tibialis"),
    (("iliacus", "psoas", "Ps_", "sart", "tfl"), "hip_flexors"),
    (("rect_abd",), "abs"),
    (("EO", "IO"), "obliques"),
    (("IL_", "LTp", "MF_", "QL_"), "erector_spinae"),
    (("LAT", "TMAJ"), "lats"),
    (("PECM", "CORB"), "pecs"),
    (("SUPSP", "INFSP", "SUBSC", "TMIN"), "rotator_cuff"),
    (("BIC", "BRA", "BRD"), "biceps"),
    (("TRI", "ANC"), "triceps"),
    (("RI", "LU_", "UI_", "OP"), "hand_intrinsic"),
)


def unit(v: np.ndarray) -> np.ndarray:
    if v.ndim == 1 and len(v) == 3:
        x, y, z = float(v[0]), float(v[1]), float(v[2])
        n = math.sqrt(x * x + y * y + z * z)
        return np.array([x / n, y / n, z / n], dtype=np.float64) if n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def mj_to_render_pos(p: np.ndarray) -> np.ndarray:
    return np.asarray(p, dtype=np.float64) @ R_MJ_TO_RENDER.T


def render_to_mj_pos(p: np.ndarray) -> np.ndarray:
    return np.asarray(p, dtype=np.float64) @ R_RENDER_TO_MJ.T


def mj_to_render_mat(rot: np.ndarray) -> np.ndarray:
    return R_MJ_TO_RENDER @ np.asarray(rot, dtype=np.float64) @ R_RENDER_TO_MJ


def render_to_mj_mat(rot: np.ndarray) -> np.ndarray:
    return R_RENDER_TO_MJ @ np.asarray(rot, dtype=np.float64) @ R_MJ_TO_RENDER


def tangent_basis(nrm: np.ndarray) -> np.ndarray:
    """Build orthonormal basis [nrm, t1, t2] for a contact surface normal."""
    nx, ny, nz = float(nrm[0]), float(nrm[1]), float(nrm[2])
    if abs(nx) < 0.9:
        # cross(nrm, [1, 0, 0]) = (0, nz, -ny)
        l1 = math.sqrt(nz * nz + ny * ny)
        t1x, t1y, t1z = (0.0, nz / l1, -ny / l1) if l1 > 1e-12 else (0.0, 0.0, 1.0)
    else:
        # cross(nrm, [0, 1, 0]) = (-nz, 0, nx)
        l1 = math.sqrt(nz * nz + nx * nx)
        t1x, t1y, t1z = (-nz / l1, 0.0, nx / l1) if l1 > 1e-12 else (0.0, 0.0, 1.0)
    c2x, c2y, c2z = ny * t1z - nz * t1y, nz * t1x - nx * t1z, nx * t1y - ny * t1x
    l2 = math.sqrt(c2x * c2x + c2y * c2y + c2z * c2z)
    t2x, t2y, t2z = (c2x / l2, c2y / l2, c2z / l2) if l2 > 1e-12 else (0.0, 0.0, 1.0)
    return np.array([[nx, t1x, t2x], [ny, t1y, t2y], [nz, t1z, t2z]], dtype=np.float64)


def friction_pyramid_rows(
    n_var: int, c0: int, mu: float = FRICTION_MU
) -> list[np.ndarray]:
    """Return 4 linearized Coulomb friction cone rows |ft_i| <= mu * fn at column c0."""
    rows: list[np.ndarray] = []
    for sgn in (1.0, -1.0):
        for ti in (1, 2):
            row = np.zeros(n_var, dtype=np.float64)
            row[c0] = -mu
            row[c0 + ti] = sgn
            rows.append(row)
    return rows


def clamp_joint_range_rad(jname: str, lo: float, hi: float) -> tuple[float, float]:
    """Apply shared anti-hyperextension bounds to a joint's (lo, hi) radian limits."""
    if jname in ANTI_HYPEREXT_BOUNDS_DEG:
        b_lo, b_hi = ANTI_HYPEREXT_BOUNDS_DEG[jname]
        if b_lo is not None:
            lo = max(lo, float(np.deg2rad(b_lo)))
        if b_hi is not None:
            hi = min(hi, float(np.deg2rad(b_hi)))
    return lo, hi


def classify_muscle(name: str) -> str:
    """Map an OpenSim/MyoFullBody actuator name to its anatomical muscle group."""
    base = name.removesuffix("_left")
    if base.endswith(("_r", "_l")):
        base = base[:-2]
    if base in _MUSCLE_EXACT_GROUPS:
        return _MUSCLE_EXACT_GROUPS[base]
    for prefixes, group in _MUSCLE_PREFIX_GROUPS:
        if base.startswith(prefixes):
            return group
    return "forearms"


@dataclass(frozen=True)
class JointCoupling:
    dep_qadr: int
    dep_dadr: int
    ind_qadr: int
    ind_dadr: int
    poly: tuple[float, float, float, float, float]


@dataclass(frozen=True)
class BodyLandmark:
    name: str
    body_id: int
    body_name: str
    local_pos: np.ndarray  # in body local coordinates (MuJoCo frame)


@dataclass(frozen=True)
class HandGripFrame:
    side: str  # "l" or "r"
    body_id: int
    body_name: str
    local_pos: np.ndarray  # bar center in body local frame
    local_rot: np.ndarray  # cols = [bar_axis(5->2), palm_normal(out of palm), finger_dir]


class MyoBody:
    """Reduced-coordinate anatomical interface to MyoFullBody (102 bone meshes, 416 muscles)."""

    def __init__(self, body: str | Path | BodyShape = DEFAULT_BODY, freed: tuple[str, ...] = ()) -> None:
        self.xml_path = mm.get_xml_path("myofullbody")
        self.shape = body if isinstance(body, BodyShape) else BodyShape.load(body)
        self.freed = freed
        self._freed: dict[tuple[str, ...], MyoBody] = {freed: self}
        self._base_model = compiled_base_model(str(self.xml_path), freed, False)
        spec, scales = scaled_spec(self.xml_path, self.shape, self._base_model, freed)
        # Bone meshes scale uniformly per body (the geometric mean of its axis scales)
        self.mesh_scale = {b: float(np.prod(v) ** (1.0 / 3.0)) for b, v in scales.items()}
        self.model = spec.compile()
        # Muscles keep the published model's normalized fiber lengths, through the seated arms and spine as through scaling
        rescale_muscle_lengths(self.model, compiled_base_model(str(self.xml_path), freed, True), standing_data(self._base_model).qpos)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.skin = Skin(self.shape, self.model)
        # Recipes' absolute positions are written for the reference body; scale them by stature
        self.size_ratio = float(self.shape.meta["statureM"]) / REFERENCE_STATURE_M
        # Grips are set by the shoulders' width, which varies apart from stature
        self.shoulder_ratio = round(self._shoulder_width(self.model) / self._shoulder_width(self._base_model), 4)

        # Precompute body -> mesh geom IDs to avoid scanning model.ngeom repeatedly
        self.body_mesh_geoms: dict[int, list[int]] = {}
        for gid in range(self.model.ngeom):
            if self.model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
                bid = int(self.model.geom_bodyid[gid])
                self.body_mesh_geoms.setdefault(bid, []).append(gid)

        # Parse the joint-coupling polynomial constraints: 51 exact OpenSim ones, and the girdle offsets undone in its phantoms
        self.couplings: list[JointCoupling] = []
        self.dep_jids: set[int] = set()
        for e in range(self.model.neq):
            if self.model.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
                continue
            j1 = int(self.model.eq_obj1id[e])
            j2 = int(self.model.eq_obj2id[e])
            c = tuple(float(x) for x in self.model.eq_data[e][:5])
            self.couplings.append(
                JointCoupling(
                    dep_qadr=int(self.model.jnt_qposadr[j1]),
                    dep_dadr=int(self.model.jnt_dofadr[j1]),
                    ind_qadr=int(self.model.jnt_qposadr[j2]) if j2 >= 0 else -1,
                    ind_dadr=int(self.model.jnt_dofadr[j2]) if j2 >= 0 else -1,
                    poly=c,
                )
            )
            self.dep_jids.add(j1)

        # Classify independent joints into body DOFs vs articulated finger DOFs
        self.joint_ids: dict[str, int] = {}
        self.ind_body_jids: list[int] = []
        self.ind_finger_jids: list[int] = []
        for j in range(self.model.njnt):
            jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            self.joint_ids[jname] = j
            if j in self.dep_jids:
                continue
            if j == 0 or not jname.startswith(FINGER_PREFIXES):
                self.ind_body_jids.append(j)
            else:
                self.ind_finger_jids.append(j)

        # Build index list of independent body velocity DOFs (6 root + 31 hinges, plus any freed girdle offsets or neck)
        self.ind_body_dofs: list[int] = []
        self.ind_body_dof_names: list[str] = []
        self.ind_body_dof_to_col: dict[int, int] = {}
        for j in self.ind_body_jids:
            jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            dadr = int(self.model.jnt_dofadr[j])
            if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                for k, suffix in enumerate(("tx", "ty", "tz", "rx", "ry", "rz")):
                    self.ind_body_dof_to_col[dadr + k] = len(self.ind_body_dofs)
                    self.ind_body_dofs.append(dadr + k)
                    self.ind_body_dof_names.append(f"{jname}_{suffix}")
            else:
                self.ind_body_dof_to_col[dadr] = len(self.ind_body_dofs)
                self.ind_body_dofs.append(dadr)
                self.ind_body_dof_names.append(jname)
        self.n_body_dofs = len(self.ind_body_dofs)
        self.body_hinge_qadrs = np.array(
            [int(self.model.jnt_qposadr[self.joint_ids[n]]) for n in self.ind_body_dof_names[6:]],
            dtype=np.intp,
        )
        self.body_hinge_dofs = np.array(self.ind_body_dofs[6:], dtype=np.intp)
        self.body_hinge_idx: dict[str, int] = {n: i for i, n in enumerate(self.ind_body_dof_names[6:])}

        # Compute exact standing-neutral qpos0 centered on X=0, soles at Z=0
        self.qpos_stand = self.model.qpos0.copy()
        self.apply_couplings(self.qpos_stand)
        self.data.qpos[:] = self.qpos_stand
        mujoco.mj_forward(self.model, self.data)
        fl = self.data.xpos[self.body_id("femur_l")]
        fr = self.data.xpos[self.body_id("femur_r")]
        mid_x = 0.5 * (fl[0] + fr[0])
        mid_y = 0.5 * (
            self.body_mesh_world_verts("calcn_l")[:, 1].max()
            + self.body_mesh_world_verts("toes_l")[:, 1].min()
        )
        sole_z = float(self.skin.vertices(self.data)[:, 2].min())
        self.qpos_stand[0] -= mid_x
        self.qpos_stand[1] -= mid_y
        self.qpos_stand[2] -= sole_z
        self.data.qpos[:] = self.qpos_stand
        mujoco.mj_forward(self.model, self.data)

        # Standing-neutral orientation references cached directly from self.data (never mutated)
        self.bid_pelvis = self.body_id("pelvis")
        self.r_pelvis_stand = self.data.xmat[self.bid_pelvis].reshape(3, 3).copy()
        self.pelvis_left_local = self.r_pelvis_stand.T @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.calcn_up_local = {
            s: self.data.xmat[self.body_id(f"calcn_{s}")].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
            for s in ("l", "r")
        }

        self.total_mass_kg = float(self.model.body_subtreemass[1])
        self.hand_grips = self._calibrate_hand_grips()
        self.landmarks = self._build_landmarks()
        self.symmetry_pairs = self._build_symmetry_pairs()
        # Wrists stay out: each settles its own weight, and mirroring them can steer a bell into a thigh
        self.arm_symmetry_pairs = [p for p in self.symmetry_pairs[0] if self.ind_body_dof_names[p[2]].startswith(ARM_JOINT_PREFIXES)]
        self.muscle_meta = self._build_muscle_meta()
        self.muscle_group_indices: dict[str, np.ndarray] = {
            gname: np.array([m["index"] for m in self.muscle_meta if m["group"] == gname], dtype=np.intp)
            for gname in MUSCLE_GROUP_LABELS
        }
        self.bone_geoms = self._list_bone_geoms()

    def spec(self, strip_geoms: frozenset[str] | None = None) -> mujoco.MjSpec:
        """A fresh MjSpec of this body (scaled MyoFullBody) for building simulation worlds."""
        return scaled_spec(self.xml_path, self.shape, self._base_model, self.freed, strip_geoms=strip_geoms)[0]

    @staticmethod
    def _shoulder_width(model: mujoco.MjModel) -> float:
        """Distance between the humeral heads standing."""
        d = standing_data(model)
        return float(np.linalg.norm(d.xpos[model.body("humerus_l").id] - d.xpos[model.body("humerus_r").id]))

    def freeing(self, freed: tuple[str, ...]) -> MyoBody:
        """This body with the named FREEABLE_DOFS freed: girdle offsets off the humeral rhythm, or the neck (built once, then cached)."""
        if freed not in self._freed:
            self._freed[freed] = MyoBody(self.shape, freed)
        return self._freed[freed]

    def body_id(self, name: str) -> int:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise KeyError(f"Unknown body: {name}")
        return int(bid)

    def subtree_bodies(self, *root_names: str) -> set[str]:
        """Return body names for all descendants (inclusive) of root_names via model.body_parentid."""
        root_ids = {self.body_id(rn) for rn in root_names}
        out: set[str] = set()
        for bid in range(1, self.model.nbody):
            cur = bid
            while cur > 0:
                if cur in root_ids:
                    out.add(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid))
                    break
                cur = int(self.model.body_parentid[cur])
        return out

    def body_mesh_world_verts(self, body_name: str, data: mujoco.MjData | None = None) -> np.ndarray:
        d = self.data if data is None else data
        bid = self.body_id(body_name)
        gids = self.body_mesh_geoms.get(bid, ())
        if not gids:
            return np.zeros((0, 3), dtype=np.float64)
        pts: list[np.ndarray] = []
        for gid in gids:
            mid = int(self.model.geom_dataid[gid])
            vadr = int(self.model.mesh_vertadr[mid])
            vnum = int(self.model.mesh_vertnum[mid])
            v = self.model.mesh_vert[vadr : vadr + vnum]
            rot = d.geom_xmat[gid].reshape(3, 3)
            pos = d.geom_xpos[gid]
            pts.append(v @ rot.T + pos)
        return np.vstack(pts)

    def apply_couplings(self, qpos: np.ndarray) -> None:
        """Evaluate all joint-coupling polynomial constraints in-place."""
        for cp in self.couplings:
            q2 = float(qpos[cp.ind_qadr]) if cp.ind_qadr >= 0 else 0.0
            c0, c1, c2, c3, c4 = cp.poly
            qpos[cp.dep_qadr] = c0 + q2 * (c1 + q2 * (c2 + q2 * (c3 + q2 * c4)))

    def coupling_jacobian(self, qpos: np.ndarray) -> np.ndarray:
        """Return exact (nv, n_body_dofs) chain-rule matrix P = dq_full / dq_ind_body."""
        p_mat = np.zeros((self.model.nv, self.n_body_dofs), dtype=np.float64)
        for col, dadr in enumerate(self.ind_body_dofs):
            p_mat[dadr, col] = 1.0
        for cp in self.couplings:
            if cp.ind_dadr < 0 or cp.ind_dadr not in self.ind_body_dof_to_col:
                continue
            col = self.ind_body_dof_to_col[cp.ind_dadr]
            q2 = float(qpos[cp.ind_qadr])
            _, c1, c2, c3, c4 = cp.poly
            p_mat[cp.dep_dadr, col] = c1 + q2 * (2.0 * c2 + q2 * (3.0 * c3 + q2 * 4.0 * c4))
        return p_mat

    def landmark_world(self, name: str, data: mujoco.MjData | None = None) -> np.ndarray:
        d = self.data if data is None else data
        lm = self.landmarks[name]
        return d.xpos[lm.body_id] + d.xmat[lm.body_id].reshape(3, 3) @ lm.local_pos

    def landmark_jacobian(self, name: str, data: mujoco.MjData | None = None) -> np.ndarray:
        d = self.data if data is None else data
        lm = self.landmarks[name]
        wpos = self.landmark_world(name, d)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jac(self.model, d, jacp, None, wpos, lm.body_id)
        return jacp

    def grip_world(self, side: str, data: mujoco.MjData | None = None, at: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Grip frame in the world; at moves its centre to another hand-frame point (a handle seated elsewhere in the hand)."""
        d = self.data if data is None else data
        g = self.hand_grips[side]
        r_body = d.xmat[g.body_id].reshape(3, 3)
        pos = d.xpos[g.body_id] + r_body @ (g.local_pos if at is None else at)
        rot = r_body @ g.local_rot
        return pos, rot

    def front_rack_points(self, bar_mj: np.ndarray, data: mujoco.MjData | None = None) -> list[tuple[int, np.ndarray]]:
        """(scapula body, point) where a front-racked bar bears on each front delt: on the bar, over the humeral head the scapula carries."""
        d = self.data if data is None else data
        return [
            (self.body_id(f"scapula_{s}"), np.array([d.xpos[self.body_id(f"humerus_{s}")][0], bar_mj[1], bar_mj[2]])) for s in ("l", "r")
        ]

    def palm_point(self, side: str) -> np.ndarray:
        """Hand-frame point on the palm skin where a bar in the fist rests: a flat hand's floor contact, not the empty fist's centre."""
        g = self.hand_grips[side]
        return g.local_pos - g.local_rot[:, 1] * (BAR_RADIUS_M + SKIN_GAP_M)

    def finger_pad(self, side: str, style: str) -> tuple[np.ndarray, np.ndarray]:
        """Hand-frame point and outward normal of the index and middle finger pads at their DIP creases, the fingers set to style."""
        q = self.qpos_stand.copy()
        self.set_finger_grip(q, side, style)
        d = mujoco.MjData(self.model)
        d.qpos[:] = q
        mujoco.mj_kinematics(self.model, d)
        g = self.hand_grips[side]
        r_h = d.xmat[g.body_id].reshape(3, 3)
        # The grip frame's palm normal, carried by each middle phalanx from its straight-finger pose
        flat = self.qpos_stand.copy()
        self.set_finger_grip(flat, side, "open")
        d0 = mujoco.MjData(self.model)
        d0.qpos[:] = flat
        mujoco.mj_kinematics(self.model, d0)
        v = self.skin.vertices(d)
        pts, nrm = [], []
        for f in (2, 3):
            mid, dist = self.body_id(f"{f}midph_{side}"), self.body_id(f"{f}distph_{side}")
            n = d.xmat[mid].reshape(3, 3) @ d0.xmat[mid].reshape(3, 3).T @ d0.xmat[g.body_id].reshape(3, 3) @ g.local_rot[:, 1]
            near = np.isin(self.skin.owner, [mid, dist]) & (np.linalg.norm(v - d.xpos[dist], axis=1) < 0.015)
            pts.append(d.xpos[dist] + n * float(np.max((v[near] - d.xpos[dist]) @ n)))
            nrm.append(n)
        return r_h.T @ (np.mean(pts, axis=0) - d.xpos[g.body_id]), r_h.T @ unit(np.sum(nrm, axis=0))

    def grip_jacobian(self, side: str, data: mujoco.MjData | None = None, at: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        d = self.data if data is None else data
        g = self.hand_grips[side]
        wpos, _ = self.grip_world(side, d, at)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jac(self.model, d, jacp, jacr, wpos, g.body_id)
        return jacp, jacr

    def set_finger_grip(self, qpos: np.ndarray, side: str, style: str = "bar") -> None:
        """Set anatomical 20-DOF finger joint angles on left/right hand for bar, dumbbell, fist, relaxed, open, flat or rack."""
        presets: dict[str, dict[str, float]] = {
            "fist": {
                "mcp": 84.0, "pm": 88.0, "md": 65.0,
                "cmc_flexion": -8.0, "cmc_abduction": 26.0, "mp_flexion": 36.0, "ip_flexion": 25.0,
            },
            "relaxed": {
                "mcp": 18.0, "pm": 20.0, "md": 12.0,
                "cmc_flexion": 0.0, "cmc_abduction": 12.0, "mp_flexion": 8.0, "ip_flexion": 6.0,
            },
            "open": {
                "mcp": 4.0, "pm": 4.0, "md": 2.0,
                "cmc_flexion": 0.0, "cmc_abduction": 22.0, "mp_flexion": 4.0, "ip_flexion": 2.0,
            },
            # Open hand with the thumb spread in the palm's plane, so the whole palm can lie flat on a surface
            "flat": {
                "mcp": 4.0, "pm": 4.0, "md": 2.0,
                "cmc_flexion": 34.0, "cmc_abduction": -28.0, "mp_flexion": 4.0, "ip_flexion": 2.0,
            },
            # Gently curled pinch grip hugging the rim of a weight plate without piercing its flat faces
            "plate": {
                "mcp": 24.0, "pm": 28.0, "md": 18.0,
                "cmc_flexion": 26.0, "cmc_abduction": -20.0, "mp_flexion": 8.0, "ip_flexion": 6.0,
            },
            # Flat hand with the fingers bent back at the knuckles, so the finger pads face up under a front-racked bar
            "rack": {
                "mcp": -40.0, "pm": 4.0, "md": 2.0,
                "cmc_flexion": 34.0, "cmc_abduction": -28.0, "mp_flexion": 4.0, "ip_flexion": 2.0,
            },
        }
        if style in ("bar", "dumbbell"):
            for jname, rad in self.grip_angles[side].items():
                qpos[int(self.model.jnt_qposadr[self.joint_ids[jname]])] = rad
            for digit in (2, 3, 4, 5):
                qpos[int(self.model.jnt_qposadr[self.joint_ids[f"mcp{digit}_abduction_{side}"]])] = 0.0
            return
        p = presets[style]

        def set_deg(jname: str, deg: float) -> None:
            jid = self.joint_ids.get(jname)
            if jid is None:
                return
            lo, hi = self.model.jnt_range[jid]
            qpos[int(self.model.jnt_qposadr[jid])] = float(np.clip(np.deg2rad(deg), lo, hi))

        for digit in (2, 3, 4, 5):
            set_deg(f"mcp{digit}_flexion_{side}", p["mcp"])
            set_deg(f"mcp{digit}_abduction_{side}", 0.0)
            set_deg(f"pm{digit}_flexion_{side}", p["pm"])
            set_deg(f"md{digit}_flexion_{side}", p["md"])
        set_deg(f"cmc_flexion_{side}", p["cmc_flexion"])
        set_deg(f"cmc_abduction_{side}", p["cmc_abduction"])
        set_deg(f"mp_flexion_{side}", p["mp_flexion"])
        set_deg(f"ip_flexion_{side}", p["ip_flexion"])

    def _build_landmarks(self) -> dict[str, BodyLandmark]:
        """Contact landmarks on the skin in standing-neutral pose (+X left, -Y fwd, +Z up), anchored on bones."""
        lms: dict[str, BodyLandmark] = {}
        skin_v = self.skin.vertices(self.data)
        faces = self.skin.faces

        def add(name: str, body_name: str, wpos: np.ndarray) -> None:
            bid = self.body_id(body_name)
            r_body = self.data.xmat[bid].reshape(3, 3)
            loc = r_body.T @ (np.asarray(wpos, dtype=np.float64) - self.data.xpos[bid])
            lms[name] = BodyLandmark(name=name, body_id=bid, body_name=body_name, local_pos=loc)

        def owned(*bodies: str) -> set[int]:
            return {self.body_id(b) for b in bodies}

        def ray(origin: np.ndarray, direction: tuple[float, float, float], bodies: set[int], last: bool = False) -> np.ndarray:
            u = np.asarray(direction, dtype=np.float64)
            hit = raycast(skin_v, faces[self.skin.face_mask(bodies)], origin, u, last=last)
            if hit is not None:
                return hit
            # The bone pokes through thin skin here: take the skin's extreme along the ray near its line
            rel = skin_v - origin
            near = self.skin.vertex_mask(bodies) & (np.linalg.norm(rel - np.outer(rel @ u, u), axis=1) < 0.02)
            if not np.any(near):
                raise ValueError(f"No skin near the ray from {origin} along {direction}")
            return origin + float(np.max(rel[near] @ u)) * u

        def extreme(z: float, half_width: float, axis: int, sign: float, bodies: set[int], x0: float = 0.0, y0: float | None = None) -> float:
            sel = self.skin.vertex_mask(bodies) & (np.abs(skin_v[:, 0] - x0) < half_width)
            sel &= (np.abs(skin_v[:, 1] - y0) < 0.015) if y0 is not None else (np.abs(skin_v[:, 2] - z) < 0.012)
            return float(sign * np.max(sign * skin_v[sel, axis]))

        def bar_line(z: float, half_width: float, sign: float, bodies: set[int]) -> float:
            """Skin contact depth (y) for a bar across the body at height z: a bar centred one radius beyond it
            clears every vertex it spans, including the slopes above and below z."""
            reach = BAR_RADIUS_M + 0.002
            sel = self.skin.vertex_mask(bodies) & (np.abs(skin_v[:, 0]) < half_width) & (np.abs(skin_v[:, 2] - z) < reach)
            dz = skin_v[sel, 2] - z
            centre = sign * np.max(sign * skin_v[sel, 1] + np.sqrt(reach**2 - dz**2))
            return float(centre - sign * reach)

        def rel_z(body: str, dz_default: float) -> float:
            """Height of a default-body offset from the body origin, scaled with this body's segment."""
            return float(self.data.xpos[self.body_id(body)][2] + dz_default * self.shape.scales.get(body, np.ones(3))[2])

        trunk = owned("pelvis", "lumbar5", "lumbar3", "lumbar1", "torso", "head")
        sac_v = self.body_mesh_world_verts("sacrum")
        pel_v = self.body_mesh_world_verts("pelvis")

        # Supine/seated supports: the skin over the sacrum/buttocks, under the ischia, and over the scapulae
        z_sac = float(sac_v[:, 2].mean())
        add("pelvis_back", "sacrum", np.array([0.0, extreme(z_sac, 0.10, 1, 1.0, trunk), z_sac]))
        isch = np.array([0.0, float(pel_v[:, 1].mean()) + 0.015, float(pel_v[:, 2].min())])
        low = pel_v[pel_v[:, 2] < isch[2] + 0.015]
        tuber = isch + np.array([float(np.abs(low[:, 0]).mean()), 0.0, 0.0])
        hit = ray(tuber, (0.0, 0.6, -0.8), owned("pelvis", "femur_l", "femur_r"))
        # The skin doesn't deform, so the seat contact is the full tissue depth under the ischia
        add("pelvis_bottom", "pelvis", isch - np.array([0.0, 0.0, float(np.linalg.norm(hit - tuber))]))
        z_pf = float(pel_v[:, 2].mean()) + 0.02
        add("pelvis_front", "pelvis", np.array([0.0, bar_line(z_pf, 0.15, -1.0, trunk), z_pf]))
        z = rel_z("torso", 0.302)
        add("upper_back", "torso", np.array([0.0, extreme(z, 0.12, 1, 1.0, trunk), z]))
        z = float(self.data.xpos[self.body_id("lumbar3")][2])
        add("lower_back", "lumbar3", np.array([0.0, extreme(z, 0.10, 1, 1.0, trunk), z]))
        # Bar contacts are lines across the body: use the extreme skin over the bar's width
        # A high bar rests on the upper traps at T1 (Wretenberg et al. 1996), down to T2 when elbows-down fists reach no higher: forearm and hand less upper arm
        gh, elbow = (self.data.xpos[self.body_id(b)] for b in ("humerus_r", "ulna_r"))
        reach = float(np.linalg.norm(self.grip_world("r")[0] - elbow) - np.linalg.norm(elbow - gh))
        z = float(np.clip(gh[2] + reach, rel_z("torso", 0.352), rel_z("torso", 0.382)))
        add("bar_shelf", "torso", np.array([0.0, bar_line(z, 0.15, 1.0, trunk), z]))
        z = rel_z("torso", 0.272)
        add("chest_sternum", "torso", np.array([0.0, extreme(z, 0.15, 1, -1.0, trunk), z]))
        # Front rack: the deltoid shelf only forms with the arms raised, so project the chest's front up to it
        chest_front = min(bar_line(rel_z("torso", dz), 0.15, -1.0, trunk) for dz in np.linspace(0.192, 0.352, 9))
        add("front_shelf", "torso", np.array([0.0, chest_front, rel_z("torso", 0.382)]))
        hv = skin_v[self.skin.vertex_mask(owned("head"))]
        add("chin", "head", hv[int(np.argmin(hv[:, 2] + 1.4 * hv[:, 1]))])

        for side in ("l", "r"):
            cal_v = self.body_mesh_world_verts(f"calcn_{side}")
            toe_v = self.body_mesh_world_verts(f"toes_{side}")
            uln_v = self.body_mesh_world_verts(f"ulna_{side}")
            pat_v = self.body_mesh_world_verts(f"patella_{side}")
            tib_v = self.body_mesh_world_verts(f"tibia_{side}")
            fem_v = self.body_mesh_world_verts(f"femur_{side}")
            foot = owned(f"calcn_{side}", f"toes_{side}")
            leg = owned(f"tibia_{side}", f"femur_{side}", f"calcn_{side}")
            arm = owned(f"ulna_{side}", f"radius_{side}", f"humerus_{side}")

            cx, tx = float(cal_v[:, 0].mean()), float(toe_v[:, 0].mean())
            # Support points on the sole plane: the back of the heel at the heel pad's lowest height
            y_heel, y_ball = float(cal_v[:, 1].max()) - 0.025, float(cal_v[:, 1].min()) + 0.015
            z_heel = min(extreme(0.0, 0.02, 2, -1.0, foot, x0=cx, y0=y_heel - dy) for dy in (0.0, 0.015, 0.03, 0.045))
            add(f"heel_sole_{side}", f"calcn_{side}", np.array([cx, y_heel, z_heel]))
            z_ball = extreme(0.0, 0.02, 2, -1.0, foot, x0=tx, y0=y_ball)
            add(f"ball_sole_{side}", f"calcn_{side}", np.array([tx, y_ball, z_ball]))
            # Lateral foot edges for side-lying stances: outer edge ~2 cm above the sole plane
            lat_dir = (1.0 if side == "l" else -1.0, 0.0, 0.0)
            add(f"heel_lat_{side}", f"calcn_{side}", ray(np.array([cx, y_heel, z_heel + 0.02]), lat_dir, foot))
            add(f"ball_lat_{side}", f"calcn_{side}", ray(np.array([tx, y_ball, z_ball + 0.02]), lat_dir, foot))
            # Front of the sole (toe pads), where a foot up on its toes meets the floor
            fv = skin_v[self.skin.vertex_mask(foot) & (np.abs(skin_v[:, 0] - tx) < 0.03)]
            sole = fv[fv[:, 2] < float(fv[:, 2].min()) + 0.012]
            add(f"toe_tip_{side}", f"toes_{side}", np.array([tx, float(sole[:, 1].min()), float(sole[:, 2].min())]))
            y_in = float(cal_v[:, 1].min()) + 0.035
            add(f"instep_{side}", f"calcn_{side}", np.array([tx, y_in, extreme(0.0, 0.02, 2, 1.0, foot, x0=tx, y0=y_in)]))
            el_top = uln_v[uln_v[:, 2] > float(uln_v[:, 2].max()) - 0.03]
            el_bot = uln_v[uln_v[:, 2] < float(uln_v[:, 2].min()) + 0.03]
            add(f"elbow_back_{side}", f"ulna_{side}", ray(el_top.mean(0), (0.0, 1.0, 0.0), arm))
            el_cr = uln_v[uln_v[:, 2] > float(uln_v[:, 2].max()) - 0.065]
            cr_o = np.array([float(el_cr[:, 0].mean()), float(el_cr[:, 1].mean()), float(el_cr[:, 2].max()) - 0.055])
            add(f"elbow_crook_{side}", f"ulna_{side}", ray(cr_o, (0.0, -1.0, 0.0), arm))
            add(f"forearm_ulnar_{side}", f"ulna_{side}", ray(el_bot.mean(0), (0.0, 1.0, 0.0), arm))
            add(f"knee_front_{side}", f"patella_{side}", ray(pat_v.mean(0), (0.0, -1.0, 0.0), leg))
            z = rel_z(f"tibia_{side}", -0.314)
            tib_c = np.array([float(tib_v[:, 0].mean()), float(tib_v[:, 1].mean()), z])
            add(f"shin_low_{side}", f"tibia_{side}", ray(tib_c, (0.0, -1.0, 0.0), leg))
            add(f"ankle_back_{side}", f"tibia_{side}", ray(tib_c, (0.0, 1.0, 0.0), leg))
            add(f"shin_medial_{side}", f"tibia_{side}", ray(tib_c, (-1.0 if side == "l" else 1.0, 0.0, 0.0), leg))
            add(f"thigh_dist_{side}", f"femur_{side}", np.array([float(fem_v[:, 0].mean()), float(fem_v[:, 1].mean()), rel_z(f"femur_{side}", -0.298)]))

        return lms

    def _calibrate_hand_grips(self) -> dict[str, HandGripFrame]:
        """Grip frames and finger angles fitted against this body's skin (cached in the body asset)."""
        cached = self.shape.meta.get("grips")
        if cached is None:
            cached = {}
            for side in ("l", "r"):
                fit = fit_grip(self.model, self.skin, self.qpos_stand, side, BAR_RADIUS_M)
                cached[side] = {"angles": fit.angles, "center": fit.center_local.tolist(), "rot": fit.rot_local.tolist(),
                                "segmentGapsMm": fit.segment_gaps_mm, "thumbTipGapMm": fit.thumb_tip_gap_mm}
            self.shape.meta["grips"] = cached
        self.grip_angles = {side: {k: float(v) for k, v in cached[side]["angles"].items()} for side in ("l", "r")}
        return {
            side: HandGripFrame(
                side=side,
                body_id=self.body_id(f"capitate_{side}"),
                body_name=f"capitate_{side}",
                local_pos=np.asarray(cached[side]["center"], dtype=np.float64),
                local_rot=np.asarray(cached[side]["rot"], dtype=np.float64),
            )
            for side in ("l", "r")
        }

    def _build_symmetry_pairs(self) -> tuple[list[tuple[int, int, int, int, float]], list[tuple[int, int]]]:
        """Compute exact bilateral mirror signs for all independent body joints."""
        pairs: list[tuple[int, int, int, int, float]] = []
        zero_dofs: list[tuple[int, int]] = []
        for jid_l in self.ind_body_jids:
            if jid_l == 0:
                continue
            jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid_l)
            if jname.endswith("_l"):
                rname = jname[:-2] + "_r"
                if rname in self.joint_ids:
                    jid_r = self.joint_ids[rname]
                    bl = int(self.model.jnt_bodyid[jid_l])
                    br = int(self.model.jnt_bodyid[jid_r])
                    ax_l = self.data.xmat[bl].reshape(3, 3) @ self.model.jnt_axis[jid_l]
                    ax_r = self.data.xmat[br].reshape(3, 3) @ self.model.jnt_axis[jid_r]
                    ax_m = np.array([ax_l[0], -ax_l[1], -ax_l[2]], dtype=np.float64)
                    sign = 1.0 if float(np.dot(ax_m, ax_r)) >= 0.0 else -1.0
                    pairs.append(
                        (
                            int(self.model.jnt_qposadr[jid_l]),
                            int(self.model.jnt_qposadr[jid_r]),
                            self.ind_body_dof_to_col[int(self.model.jnt_dofadr[jid_l])],
                            self.ind_body_dof_to_col[int(self.model.jnt_dofadr[jid_r])],
                            sign,
                        )
                    )
            elif not jname.endswith("_r") and jname in ("lat_bending", "axial_rotation"):
                zero_dofs.append(
                    (
                        int(self.model.jnt_qposadr[jid_l]),
                        self.ind_body_dof_to_col[int(self.model.jnt_dofadr[jid_l])],
                    )
                )
        return pairs, zero_dofs

    def _build_muscle_meta(self) -> list[dict[str, Any]]:
        meta: list[dict[str, Any]] = []
        for a in range(self.model.nu):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
            tid = int(self.model.actuator_trnid[a, 0])
            fmax = float(self.model.actuator_gainprm[a, 2])
            grp = classify_muscle(name)
            base_r = float(np.clip(0.0022 + 0.00042 * np.sqrt(max(fmax, 1.0)), 0.0032, 0.0195))
            meta.append(
                {
                    "index": a,
                    "name": name,
                    "tendonId": tid,
                    "group": grp,
                    "bellyRadiusM": round(base_r, 5),
                }
            )
        return meta

    def _list_bone_geoms(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for g in range(self.model.ngeom):
            if self.model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
            bid = int(self.model.geom_bodyid[g])
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid)
            out.append(
                {
                    "geomId": g,
                    "name": gname,
                    "bodyId": bid,
                    "bodyName": bname,
                    "meshId": int(self.model.geom_dataid[g]),
                }
            )
        return out

    def extract_wrapped_muscles_render(self, data: mujoco.MjData, activations: np.ndarray) -> list[dict[str, Any]]:
        """Extract all 416 wrapped 3D muscle polylines in renderer (+X left, +Y up, +Z fwd) coords."""
        pts_3 = data.wrap_xpos.reshape(-1, 3)
        muscles_out: list[dict[str, Any]] = []
        for m in self.muscle_meta:
            tid = m["tendonId"]
            adr = int(data.ten_wrapadr[tid])
            n = int(data.ten_wrapnum[tid])
            if n < 2:
                continue
            pts_r = mj_to_render_pos(pts_3[adr : adr + n])
            muscles_out.append(
                {
                    "group": m["group"],
                    "bellyRadiusM": m["bellyRadiusM"],
                    "activation": round(float(activations[m["index"]]), 4),
                    "points": [[round(float(c), 4) for c in p] for p in pts_r],
                }
            )
        return muscles_out

    def extract_bone_transforms_render(self, data: mujoco.MjData) -> dict[str, dict[str, list[float]]]:
        """Extract exact world pos + xyzw quat for all 102 bone mesh geoms in renderer frame."""
        out: dict[str, dict[str, list[float]]] = {}
        for bg in self.bone_geoms:
            gid = bg["geomId"]
            pos_r = mj_to_render_pos(data.geom_xpos[gid])
            rot_r = mj_to_render_mat(data.geom_xmat[gid].reshape(3, 3))
            q_xyzw = Rotation.from_matrix(rot_r).as_quat()
            out[bg["name"]] = {
                "pos": [round(float(x), 5) for x in pos_r],
                "quat": [round(float(x), 5) for x in q_xyzw],
            }
            scale = self.mesh_scale.get(bg["bodyName"], 1.0)
            if abs(scale - 1.0) > 1e-6:
                out[bg["name"]]["scale"] = round(scale, 5)
        return out

    def extract_skin_transforms_render(self, data: mujoco.MjData) -> dict[str, dict[str, list[float]]]:
        """World pos + xyzw quat of every skin-influence body in renderer frame (the skinned mesh's joints)."""
        out: dict[str, dict[str, list[float]]] = {}
        for name, bid in zip(self.skin.body_names, self.skin.body_ids):
            rot_r = mj_to_render_mat(data.xmat[bid].reshape(3, 3))
            out[name] = {
                "pos": [round(float(x), 5) for x in mj_to_render_pos(data.xpos[bid])],
                "quat": [round(float(x), 6) for x in Rotation.from_matrix(rot_r).as_quat()],
            }
        return out
