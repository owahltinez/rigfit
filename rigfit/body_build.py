"""Build a BodyShape asset from an Anny parametric body: scale MyoFullBody to it and bind its skin."""

from __future__ import annotations

from typing import Any

import mujoco
import musclemimic_models as mm
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from rigfit.body_shape import (
    BODIES_DIR,
    DEFAULT_BODY,
    BodyShape,
    apply_to_spec,
    myofullbody_spec,
    standing_data,
)

SKIN_INFLUENCES = 4
TRUNK_SKIN_RATIO = 1.5  # back skin half as far again from the humerus as from the ribs or shoulder blade rides them: on the arm, its hull swings into benches
VOXEL_M = 0.005
SKULL_SLICES = (0.3, 0.75)  # skull height quantiles: the jaw and the cranium
SKULL_SCALE = 1.096  # MyoHead's skull is short of the head it fills: vertex to menton 193 mm in a 227 mm head, less scalp and chin pad
# Anny's low back is more lordotic than Myo's lumbar spine: the back fills out to keep this much tissue over the spinous processes
SPINE_BODIES = ("sacrum", "lumbar5", "lumbar4", "lumbar3", "lumbar2", "lumbar1", "torso")
SPINOUS_DEPTH_M = 0.012
MIDLINE_M = 0.02
SPINE_BIN_M = 0.005
BACK_FILL_SPAN_M = (0.05, 0.03)  # lateral and vertical spread (sd) of the fill: the erector columns either side
# Segments massive enough for a reliable skin-volume mass ratio; hands and toes scale with size
VOLUME_MASS_BODIES = frozenset(
    ["pelvis", "lumbar5", "lumbar3", "lumbar1", "torso", "head"]
    + [f"{b}_{s}" for b in ("femur", "tibia", "calcn", "humerus", "ulna", "radius", "clavicle", "scapula") for s in ("l", "r")]
)

# Anny reference phenotype fitted to MyoFullBody (1.70 m, 84 kg male); presets start from it
REFERENCE_PHENOTYPE: dict[str, float] = {
    "gender": 0.0, "age": 0.75, "height": 0.2908, "weight": 0.9935, "muscle": 0.83, "proportions": 1.0,
}
PRESETS: dict[str, dict[str, Any]] = {
    DEFAULT_BODY: {"phenotype": {}},
}


def _anny_map(side_a: str, side_m: str) -> dict[str, str]:
    m = {
        f"clavicle.{side_a}": f"clavicle_{side_m}", f"shoulder01.{side_a}": f"scapula_{side_m}",
        f"upperarm01.{side_a}": f"humerus_{side_m}", f"upperarm02.{side_a}": f"humerus_{side_m}",
        f"lowerarm01.{side_a}": f"ulna_{side_m}", f"lowerarm02.{side_a}": f"radius_{side_m}",
        f"wrist.{side_a}": f"capitate_{side_m}",
        f"finger1-1.{side_a}": f"firstmc_{side_m}", f"finger1-2.{side_a}": f"proximal_thumb_{side_m}",
        f"finger1-3.{side_a}": f"distal_thumb_{side_m}",
        f"pelvis.{side_a}": "pelvis",
        f"upperleg01.{side_a}": f"femur_{side_m}", f"upperleg02.{side_a}": f"femur_{side_m}",
        f"lowerleg01.{side_a}": f"tibia_{side_m}", f"lowerleg02.{side_a}": f"tibia_{side_m}",
        f"foot.{side_a}": f"calcn_{side_m}", f"eye.{side_a}": "head",
    }
    for n, mc in zip((2, 3, 4, 5), ("second", "third", "fourth", "fifth")):
        m[f"metacarpal{n - 1}.{side_a}"] = f"{mc}mc_{side_m}"
        for k, ph in ((1, "proxph"), (2, "midph"), (3, "distph")):
            m[f"finger{n}-{k}.{side_a}"] = f"{n}{ph}_{side_m}"
    for t in range(1, 6):
        for k in range(1, 4):
            m[f"toe{t}-{k}.{side_a}"] = f"toes_{side_m}"
    return m


ANNY_TO_MYO: dict[str, str] = {
    "root": "pelvis", "spine05": "lumbar5", "spine04": "lumbar3", "spine03": "lumbar1", "spine02": "torso",
    "spine01": "torso", "neck01": "head", "neck02": "head", "neck03": "head", "head": "head",
    **_anny_map("L", "l"), **_anny_map("R", "r"),
}

# Limb segments: Myo body -> (Myo distal body, Anny proximal bone, Anny distal bone or None for its own axis)
_SEGMENTS_L: dict[str, tuple[str, str, str | None]] = {
    "femur_l": ("tibia_l", "upperleg01.L", "lowerleg01.L"),
    "tibia_l": ("talus_l", "lowerleg01.L", "foot.L"),
    "calcn_l": ("toes_l", "foot.L", "toe3-1.L"),
    "humerus_l": ("ulna_l", "upperarm01.L", "lowerarm01.L"),
    "ulna_l": ("lunate_l", "lowerarm01.L", "wrist.L"),
    "capitate_l": ("3proxph_l", "wrist.L", "finger3-1.L"),
    "firstmc_l": ("proximal_thumb_l", "finger1-1.L", "finger1-2.L"),
    "proximal_thumb_l": ("distal_thumb_l", "finger1-2.L", "finger1-3.L"),
}
for _n, _mc in zip((2, 3, 4, 5), ("second", "third", "fourth", "fifth")):
    _SEGMENTS_L[f"{_mc}mc_l"] = (f"{_n}proxph_l", f"metacarpal{_n - 1}.L", f"finger{_n}-1.L")
    _SEGMENTS_L[f"{_n}proxph_l"] = (f"{_n}midph_l", f"finger{_n}-1.L", f"finger{_n}-2.L")
    _SEGMENTS_L[f"{_n}midph_l"] = (f"{_n}distph_l", f"finger{_n}-2.L", f"finger{_n}-3.L")
SEGMENTS = {
    **_SEGMENTS_L,
    **{k[:-1] + "r": (v[0][:-1] + "r", v[1][:-1] + "R", v[2][:-1] + "R" if v[2] else None) for k, v in _SEGMENTS_L.items()},
}
# Hand joints snapped onto Myo joint centres
SNAP: dict[str, str] = {}
for _sa, _sm in (("L", "l"), ("R", "r")):
    SNAP[f"wrist.{_sa}"] = f"lunate_{_sm}"
    SNAP[f"finger1-2.{_sa}"], SNAP[f"finger1-3.{_sa}"] = f"proximal_thumb_{_sm}", f"distal_thumb_{_sm}"
    for _n in (2, 3, 4, 5):
        for _k, _ph in ((1, "proxph"), (2, "midph"), (3, "distph")):
            SNAP[f"finger{_n}-{_k}.{_sa}"] = f"{_n}{_ph}_{_sm}"

_TRUNK = ("sacrum", "lumbar5", "Abdomen", "lumbar4", "lumbar3", "lumbar2", "lumbar1", "torso", "head_attach", "neck",
          "bimanual_attachment", "root", "thorax", "cervical_spine")
_GIRDLE = ("clavicle", "clavphant", "scapula", "scapphant", "humphant", "humphant1")


def _swing(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal rotation taking unit vector a onto unit vector b."""
    return Rotation.align_vectors([b], [a])[0].as_matrix()


def _axis_angle(axis: np.ndarray, ang: float) -> np.ndarray:
    return Rotation.from_rotvec(ang * (axis / np.linalg.norm(axis))).as_matrix()


def _twist_to(rot: np.ndarray, axis: np.ndarray, u_from: np.ndarray, u_to: np.ndarray) -> float:
    """Angle about axis taking (rot @ u_from) onto u_to, both projected perpendicular to axis."""
    a = axis / np.linalg.norm(axis)
    p = rot @ u_from
    p, q = p - a * (p @ a), u_to - a * (u_to @ a)
    return float(np.arctan2(np.cross(p, q) @ a, p @ q))


def _body_mesh_verts(model: mujoco.MjModel, d: mujoco.MjData, body: str) -> np.ndarray:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    out = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == bid and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
            out.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return np.vstack(out)


def _segment_scales(heads: dict[str, np.ndarray], top_z: float, ref: dict[str, np.ndarray], ref_top: float) -> dict[str, np.ndarray]:
    """Per-body world-axis scales: Anny segment measures relative to the reference body (which is Myo as published)."""
    def ratio(a: str, b: str) -> float:
        return float(np.linalg.norm(heads[a] - heads[b]) / np.linalg.norm(ref[a] - ref[b]))

    def ratio_x(a: str, b: str) -> float:
        return float(abs(heads[a][0] - heads[b][0]) / abs(ref[a][0] - ref[b][0]))

    def mid_z(h: dict[str, np.ndarray], a: str) -> float:
        return float(0.5 * (h[f"{a}.L"][2] + h[f"{a}.R"][2]))

    s_trunk = (mid_z(heads, "upperarm01") - mid_z(heads, "upperleg01")) / (mid_z(ref, "upperarm01") - mid_z(ref, "upperleg01"))
    s_hipw, s_shw = ratio_x("upperleg01.L", "upperleg01.R"), ratio_x("upperarm01.L", "upperarm01.R")
    out: dict[str, np.ndarray] = {b: np.array([s_shw, s_trunk, s_trunk]) for b in _TRUNK}
    out["pelvis"] = np.array([s_hipw, s_trunk, s_trunk])
    out["head"] = np.full(3, SKULL_SCALE * (top_z - heads["head"][2]) / (ref_top - ref["head"][2]))
    for sa, sm in (("L", "l"), ("R", "r")):
        for b in _GIRDLE:
            out[f"{b}_{sm}"] = np.array([s_shw, s_trunk, s_trunk])
        s_shank = ratio(f"lowerleg01.{sa}", f"foot.{sa}")
        s_fa = ratio(f"lowerarm01.{sa}", f"wrist.{sa}")
        for b, s in ((f"femur_{sm}", ratio(f"upperleg01.{sa}", f"lowerleg01.{sa}")), (f"tibia_{sm}", s_shank),
                     (f"patella_{sm}", s_shank), (f"talus_{sm}", ratio(f"foot.{sa}", f"toe3-1.{sa}")),
                     (f"humerus_{sm}", ratio(f"upperarm01.{sa}", f"lowerarm01.{sa}")), (f"ulna_{sm}", s_fa),
                     (f"radius_{sm}", s_fa), (f"lunate_{sm}", ratio(f"wrist.{sa}", f"finger3-3.{sa}"))):
            out[b] = np.full(3, s)
    return out


def _voxel_volumes(verts: np.ndarray, faces: np.ndarray, owner: np.ndarray, n_owner: int, h: float = VOXEL_M) -> np.ndarray:
    """Per-owner interior volume of a closed mesh: z-ray parity voxels assigned to the nearest vertex's owner."""
    tri = verts[faces]
    lo, hi = verts[:, :2].min(0), verts[:, :2].max(0)
    ix0 = np.floor((tri[:, :, :2].min(1) - lo) / h).astype(int)
    ix1 = np.floor((tri[:, :, :2].max(1) - lo) / h).astype(int)
    cols: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    nx = int((hi[0] - lo[0]) / h) + 2
    for dx in range(int((ix1 - ix0)[:, 0].max()) + 1):
        for dy in range(int((ix1 - ix0)[:, 1].max()) + 1):
            sel = np.flatnonzero((ix0[:, 0] + dx <= ix1[:, 0]) & (ix0[:, 1] + dy <= ix1[:, 1]))
            if not len(sel):
                continue
            gx, gy = ix0[sel, 0] + dx, ix0[sel, 1] + dy
            p = lo + (np.c_[gx, gy] + 0.5) * h
            a, b, c = tri[sel, 0], tri[sel, 1], tri[sel, 2]
            det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
            ok = np.abs(det) > 1e-14
            u = ((p[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1])) / np.where(ok, det, 1.0)
            v = ((b[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1]) - (p[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / np.where(ok, det, 1.0)
            hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
            z = a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2])
            cols.append((gy * nx + gx)[hit])
            zs.append(z[hit])
    col, z = np.concatenate(cols), np.concatenate(zs)
    order = np.lexsort((z, col))
    col, z = col[order], z[order]
    pts: list[np.ndarray] = []
    starts = np.flatnonzero(np.r_[True, col[1:] != col[:-1]])
    ends = np.r_[starts[1:], len(col)]
    for s, e in zip(starts, ends):
        if (e - s) % 2:
            continue
        gx, gy = col[s] % nx, col[s] // nx
        for z0, z1 in z[s:e].reshape(-1, 2):
            zz = np.arange(np.ceil(z0 / h), np.floor(z1 / h) + 1) * h
            if len(zz):
                pts.append(np.c_[np.full(len(zz), lo[0] + (gx + 0.5) * h), np.full(len(zz), lo[1] + (gy + 0.5) * h), zz])
    inside = np.vstack(pts)
    _, nearest = cKDTree(verts).query(inside)
    return np.bincount(owner[nearest], minlength=n_owner) * h**3


def _cover_spine(pv: np.ndarray, faces: np.ndarray, spine: np.ndarray, trunk: np.ndarray) -> np.ndarray:
    """Fill the back skin out wherever the spine's midline lies less than SPINOUS_DEPTH_M under it, fading across the back."""
    x_mid = float(np.median(spine[:, 0]))
    tips = spine[np.abs(spine[:, 0] - x_mid) < MIDLINE_M]
    fn = np.cross(pv[faces[:, 1]] - pv[faces[:, 0]], pv[faces[:, 2]] - pv[faces[:, 0]])
    ny = np.zeros(len(pv))
    for k in range(3):
        np.add.at(ny, faces[:, k], fn[:, 1])
    back = np.flatnonzero(trunk & (ny > 0.0))  # +y is back
    zs = np.arange(tips[:, 2].min(), tips[:, 2].max() + SPINE_BIN_M, SPINE_BIN_M)
    k_tip = np.rint((tips[:, 2] - zs[0]) / SPINE_BIN_M).astype(int)
    tip_y = np.full(len(zs), -np.inf)
    np.maximum.at(tip_y, k_tip, tips[:, 1])
    mid = back[(np.abs(pv[back, 0] - x_mid) < MIDLINE_M) & (pv[back, 2] >= zs[0]) & (pv[back, 2] <= zs[-1])]
    k_mid = np.rint((pv[mid, 2] - zs[0]) / SPINE_BIN_M).astype(int)
    deficit = np.zeros(len(zs))
    np.maximum.at(deficit, k_mid, tip_y[k_mid] + SPINOUS_DEPTH_M - pv[mid, 1])
    fall = (np.exp(-0.5 * ((pv[back, 2, None] - zs) / BACK_FILL_SPAN_M[1]) ** 2) * deficit).max(1)
    out = pv.copy()
    out[back, 1] += fall * np.exp(-0.5 * ((pv[back, 0] - x_mid) / BACK_FILL_SPAN_M[0]) ** 2)
    return out


def build_body(name: str, phenotype: dict[str, float], local_changes: dict[str, float] | None = None) -> BodyShape:
    """Run Anny, scale MyoFullBody to it, pose its skin into Myo's standing pose and bind it per body."""
    import anny
    import torch

    ph = {**REFERENCE_PHENOTYPE, **phenotype}
    lc = dict(local_changes or {})
    am = anny.Anny(local_changes="default").to(dtype=torch.float64)
    labels: list[str] = list(am.bone_labels)

    def run(phen: dict[str, float], changes: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            o = am(phenotype_kwargs=phen, local_changes_kwargs=changes or None)
        v, r = o["rest_vertices"][0].numpy(), o["rest_bone_poses"][0].numpy()
        z = float(v[:, 2].min())
        r[:, 2, 3] -= z
        return v - np.array([0.0, 0.0, z]), r

    rv, rest = run(ph, lc)
    rv_ref, rest_ref = run(REFERENCE_PHENOTYPE, {})
    parents = [int(p) for p in am.bone_parents]
    vidx = am.vertex_bone_indices.numpy()
    vw = am.vertex_bone_weights.numpy()
    faces = np.asarray(am.faces, dtype=np.int64)
    heads = {n: rest[i, :3, 3].copy() for i, n in enumerate(labels)}
    ref_heads = {n: rest_ref[i, :3, 3].copy() for i, n in enumerate(labels)}
    axis = {n: rest[i, :3, 1].copy() for i, n in enumerate(labels)}

    model0 = myofullbody_spec(mm.get_xml_path("myofullbody")).compile()
    names = [model0.body(i).name for i in range(model0.nbody)]
    scales = _segment_scales(heads, float(rv[:, 2].max()), ref_heads, float(rv_ref[:, 2].max()))

    spec = myofullbody_spec(mm.get_xml_path("myofullbody"))
    _ = apply_to_spec(spec, BodyShape(name, scales, {}, {}, faces, [], np.zeros((0, 1)), np.zeros((0, 1)), np.zeros((0, 1, 3)), {}), model0)
    model = spec.compile()
    d = standing_data(model)
    xpos = {n: d.xpos[i].copy() for i, n in enumerate(names)}
    xmat = {n: d.xmat[i].reshape(3, 3).copy() for i, n in enumerate(names)}

    bodies = sorted(set(ANNY_TO_MYO.values()))
    col = {b: j for j, b in enumerate(bodies)}
    wmat = np.zeros((len(rv), len(bodies)))
    bone_col = np.array([col[ANNY_TO_MYO[n]] for n in labels])
    np.add.at(wmat, (np.repeat(np.arange(len(rv)), vidx.shape[1]), bone_col[vidx].ravel()), vw.ravel())
    owner = np.argmax(wmat, axis=1)

    hip_a = 0.5 * (heads["upperleg01.L"] + heads["upperleg01.R"])
    hip_m = 0.5 * (xpos["femur_l"] + xpos["femur_r"])
    ank_m = 0.5 * (xpos["talus_l"] + xpos["talus_r"])
    shift = np.array([hip_m[0] - hip_a[0], 0.0, 0.0])
    foot_pitch = {"l": 0.0, "r": 0.0}

    def pose(params: np.ndarray) -> np.ndarray:
        """Posed Anny bone transforms: trunk pitched by params, limbs aimed at Myo's next joint centre."""
        ty, *pitch = params
        trunk = dict(zip(("lumbar", "thorax", "head"), (_axis_angle(np.array([1.0, 0.0, 0.0]), a) for a in pitch)))
        trunk["pelvis"] = np.eye(3)
        posed = np.zeros_like(rest)
        rot: dict[str, np.ndarray] = {}
        for i, n in enumerate(labels):
            b, p = ANNY_TO_MYO[n], parents[i]
            head = heads[n] + shift + np.array([0.0, ty, 0.0]) if p < 0 else (posed[p] @ np.linalg.inv(rest[p]) @ np.r_[heads[n], 1.0])[:3]
            if n in SNAP:
                head = xpos[SNAP[n]].copy()  # hand skin must hinge on the hand bones for grip fitting
            if b not in rot:
                parent_rot = np.eye(3) if p < 0 else posed[p, :3, :3] @ rest[p, :3, :3].T
                if b in SEGMENTS and b.startswith(("ulna", "radius")):
                    sm, sa = b[-1], b[-1].upper()
                    r_fa = _swing(parent_rot @ (heads[f"wrist.{sa}"] - heads[n]), xpos[f"lunate_{sm}"] - head) @ parent_rot
                    wrist = head + r_fa @ (heads[f"wrist.{sa}"] - heads[n])
                    r_hand = _swing(r_fa @ (heads[f"finger3-1.{sa}"] - heads[f"wrist.{sa}"]), xpos[f"3proxph_{sm}"] - wrist) @ r_fa
                    d_hand = xpos[f"3proxph_{sm}"] - wrist
                    u_a = heads[f"finger5-1.{sa}"] - heads[f"finger2-1.{sa}"]
                    u_m = xpos[f"5proxph_{sm}"] - xpos[f"2proxph_{sm}"]
                    r_hand = _axis_angle(d_hand, _twist_to(r_hand, d_hand, u_a, u_m)) @ r_hand
                    d_fa = xpos[f"lunate_{sm}"] - head
                    ref_v = np.cross(d_fa, [0.0, 1.0, 0.0])
                    tw = _twist_to(r_hand @ r_fa.T, d_fa, ref_v, ref_v)
                    rot[f"ulna_{sm}"] = _axis_angle(d_fa, -0.5 * tw) @ r_fa
                    rot[f"radius_{sm}"] = _axis_angle(d_fa, -tw) @ r_fa
                    rot[f"capitate_{sm}"] = r_hand
                elif b in SEGMENTS:
                    distal, a0, a1 = SEGMENTS[b]
                    a = (heads[a1] - heads[a0]) if a1 else axis[a0]
                    rot[b] = _swing(parent_rot @ a, xpos[distal] - head) @ parent_rot
                    if b.startswith("calcn"):
                        rot[b] = _axis_angle(np.array([1.0, 0.0, 0.0]), foot_pitch[b[-1]]) @ rot[b]
                elif b.endswith(("distph_l", "distph_r", "thumb_l", "thumb_r", "toes_l", "toes_r")):
                    rot[b] = parent_rot
                elif b == "pelvis":
                    rot[b] = trunk["pelvis"]
                elif b in ("lumbar5", "lumbar3"):
                    rot[b] = trunk["lumbar"]
                elif b == "head":
                    rot[b] = trunk["head"]
                else:
                    rot[b] = trunk["thorax"]
            posed[i, :3, :3] = rot[b] @ rest[i, :3, :3]
            posed[i, :3, 3] = head
            posed[i, 3, 3] = 1.0
        return posed

    def skin_of(posed: np.ndarray) -> np.ndarray:
        return np.einsum("vk,vkij,vj->vi", vw, (posed @ np.linalg.inv(rest))[vidx], np.c_[rv, np.ones(len(rv))])[:, :3]

    # Fit trunk pitch so ribcage, pelvis and skull centre in their skin; lumbar spinous processes 12 mm under it
    bone_v = {b: _body_mesh_verts(model, d, b) for b in ("pelvis", "lumbar3", "torso", "head")}
    trunk_owner = np.isin(owner, [col[b] for b in ("pelvis", "lumbar5", "lumbar3", "lumbar1", "torso", "head")])

    # The skull centres at cranium and jaw heights, which sets its pitch in the head's skin, not just its depth
    slices = [(b, float(np.median(bv[:, 2])), bv) for b, bv in bone_v.items() if b != "head"]
    slices += [("head", z, bone_v["head"][np.abs(bone_v["head"][:, 2] - z) < 0.012]) for z in np.quantile(bone_v["head"][:, 2], SKULL_SLICES)]

    def trunk_cost(params: np.ndarray) -> float:
        pv = skin_of(pose(params))
        cost = 0.0
        for b, zc, bv in slices:
            sv = pv[trunk_owner & (np.abs(pv[:, 2] - zc) < 0.012) & (np.abs(pv[:, 0]) < np.abs(bv[:, 0]).max())]
            if len(sv) == 0:
                cost += 1e6
                continue
            if b == "lumbar3":
                err = sv[:, 1].max() - bv[:, 1].max() - 0.012
            else:
                err = 0.5 * (sv[:, 1].min() + sv[:, 1].max()) - 0.5 * (bv[:, 1].min() + bv[:, 1].max())
            cost += (err / 0.005) ** 2
        return cost + float(np.sum((np.asarray(params[1:]) / 0.2) ** 2))

    # Height by the ankles: the aimed legs land the ankles, so iterate the root height with the trunk fit
    x0 = np.array([hip_m[1] - hip_a[1], 0.0, 0.0, 0.0])
    posed = pose(x0)
    shift[2] += ank_m[2] - 0.5 * (posed[labels.index("foot.L"), 2, 3] + posed[labels.index("foot.R"), 2, 3])
    for _ in range(3):
        fit = minimize(trunk_cost, x0, method="Nelder-Mead", options={"maxiter": 1500, "xatol": 1e-4, "fatol": 1e-3})
        posed = pose(fit.x)
        ank_a = 0.5 * (posed[labels.index("foot.L"), :3, 3] + posed[labels.index("foot.R"), :3, 3])
        shift[2] += ank_m[2] - ank_a[2]
        x0 = fit.x
    # Level each sole so the foot stands flat on heel and ball
    for _ in range(3):
        pv = skin_of(pose(fit.x))
        for sm in ("l", "r"):
            foot = pv[np.isin(owner, [col[f"calcn_{sm}"], col[f"toes_{sm}"]])]
            ank_y = xpos[f"talus_{sm}"][1]
            heel, ball = foot[foot[:, 1] > ank_y + 0.02], foot[foot[:, 1] < ank_y - 0.10]
            h, b = heel[np.argmin(heel[:, 2])], ball[np.argmin(ball[:, 2])]
            foot_pitch[sm] += float(np.arctan2(b[2] - h[2], h[1] - b[1]))
    posed = pose(fit.x)
    pv = skin_of(posed)
    pv = _cover_spine(pv, faces, np.vstack([_body_mesh_verts(model, d, b) for b in SPINE_BODIES]), trunk_owner)

    # Anny's A-pose rig hangs back skin on the upper arm: only upper-arm back skin above the humeral midpoint rides the thorax
    for sm in ("l", "r"):
        hum = col[f"humerus_{sm}"]
        hv = _body_mesh_verts(model, d, f"humerus_{sm}")
        trees = [cKDTree(hv), cKDTree(_body_mesh_verts(model, d, f"scapula_{sm}")), cKDTree(_body_mesh_verts(model, d, "torso"))]
        mid_z = 0.5 * (float(hv[:, 2].min()) + float(hv[:, 2].max()))
        sel = np.flatnonzero((owner == hum) & (pv[:, 1] > xpos[f"humerus_{sm}"][1]) & (pv[:, 2] >= mid_z))  # behind shoulder, proximal half
        dist = np.stack([t.query(pv[sel])[0] for t in trees], axis=1)
        sel = sel[dist[:, 0] > TRUNK_SKIN_RATIO * dist[:, 1:].min(1)]
        wmat[sel, col["torso"]] += wmat[sel, hum]
        wmat[sel, hum] = 0.0

    # Bind: aggregate Anny bone weights per Myo body, keep the strongest influences
    top = np.argsort(-wmat, axis=1)[:, :SKIN_INFLUENCES]
    tw = np.take_along_axis(wmat, top, axis=1)
    tw /= tw.sum(1, keepdims=True)
    local = np.zeros((len(pv), SKIN_INFLUENCES, 3))
    for k in range(SKIN_INFLUENCES):
        for j, b in enumerate(bodies):
            sel = top[:, k] == j
            local[sel, k] = (pv[sel] - xpos[b]) @ xmat[b]

    vol = _voxel_volumes(pv, faces, top[:, 0], len(bodies))
    volumes = {b: float(vol[j]) for j, b in enumerate(bodies)}
    ref_path = BODIES_DIR / f"{DEFAULT_BODY}.npz"
    ref_vol = volumes if name == DEFAULT_BODY or not ref_path.exists() else BodyShape.load(ref_path).volumes
    masses: dict[str, float] = {}
    for i, n in enumerate(names):
        if i == 0:
            continue
        m0 = float(model0.body_mass[i])
        if n in VOLUME_MASS_BODIES and ref_vol.get(n, 0.0) > 0.0:
            masses[n] = m0 * volumes[n] / ref_vol[n]
        else:
            masses[n] = m0 * float(np.prod(scales.get(n, np.ones(3))))

    meta = {
        "phenotype": ph,
        "localChanges": lc,
        "statureM": round(float(pv[:, 2].max() - pv[:, 2].min()), 4),
        "massKg": round(sum(masses.values()), 3),
        "skinVolumeM3": round(float(vol.sum()), 5),
        "trunkPitchDeg": [round(float(np.degrees(a)), 2) for a in fit.x[1:]],
        "footPitchDeg": {k: round(float(np.degrees(v)), 2) for k, v in foot_pitch.items()},
        "source": f"anny {getattr(anny, '__version__', '')} (Apache-2.0; MakeHuman/MPFB2 assets CC0-1.0)",
    }
    return BodyShape(name, scales, masses, volumes, faces.astype(np.int32), bodies, top, tw, local, meta)
