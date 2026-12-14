"""Body shape assets: per-segment skeleton scales, segment masses, and a skin bound to MyoFullBody bodies."""

from __future__ import annotations

import functools
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial import cKDTree

BODIES_DIR = Path(__file__).resolve().parent.parent / "assets" / "bodies"
DEFAULT_BODY = "default"

# Normal adult active ROM (AAOS, Greene & Heckman 1994) where MyoFullBody is tighter, degrees, both sides
ROM_OVERRIDES_DEG: dict[str, tuple[float, float]] = {
    "elbow_flex": (0.0, 150.0),  # flexion 150
    # Wrist extension 90, its passive end (active 70), where a palm bearing the body or a front rack presses it; flexion stays 45 (AAOS 80): FCR/FCU/PL turn extensor past ~60
    "flexion": (-90.0, 45.0),
    # +deviation is radial here (ECRL/EPB shorten, ECU/FCU lengthen): the axis is flipped from OpenSim, the range was not
    "deviation": (-30.0, 20.0),  # ulnar 30, radial 20
    **{f"pm{n}_flexion": (0.0, 100.0) for n in (2, 3, 4, 5)},  # finger PIP flexion 100
    # Hip flexion 130 with the knee flexed, its passive end (CDC Joint ROM Study, Soucie 2011: men 20-44), where a loaded trunk folds onto the thighs; active 120
    "hip_flexion": (-30.0, 130.0),
    "mtp_angle": (-40.0, 30.0),  # -mtp is extension here: toe MTP extension 40 (lesser toes), so up on the ball the toes lie flat
}
# Shoulder-girdle protraction and elevation past the humeral rhythm, about their SC axes: the rhythm only retracts, so the total stays inside
# SC protraction 15-20, elevation ~25 active shrug (Neumann, Kinesiology of the Musculoskeletal System, 3rd ed., ch. 5)
GIRDLE_OFFSETS_DEG: dict[str, tuple[str, tuple[float, float]]] = {
    "girdle_protraction": ("sternoclavicular_r2", (0.0, 20.0)),
    "girdle_elevation": ("sternoclavicular_r3", (-3.0, 25.0)),
}
# Cervical flexion (+) and extension, locked in MyoFullBody's rigid head chain: AAOS flexion 45, extension 45 (Greene & Heckman 1994)
NECK_FLEXION_DEG = (-45.0, 45.0)
FREEABLE_DOFS = (*GIRDLE_OFFSETS_DEG, "neck_flexion")
# Finger MCP hyperextension 45 (AAOS), freed only for hands that rest a load on bent-back fingers
MCP_HYPEREXTENSION_DEG = (-45.0, 90.0)
# Shoulder blades squeezed back under a back-racked bar past the rhythm, carrying the arms: SC retraction 15-30 with the rhythm's ~5-9 (Neumann, ch. 5)
GIRDLE_RETRACTION_DEG = -20.0
# MyoFullBody mounts its arm model 4.5 cm high (clavicle heads 3 cm over the manubrium, scapulae on T1-T6) and 1 cm ahead of the skin's shoulders (torso frame, x fwd, y up)
ARM_MOUNT_SHIFT_M = (-0.01, -0.045, 0.0)
# MyoTorso seats sacrum and spine 2.5 cm high on the pelvis (S1 14 cm over the hip axis, norm ~12; iliac crest at L5, not L4-L5); its iliac and pubic muscle anchors stay (sacrum frame, y up)
SPINE_DROP_M = (0.0, -0.025, 0.0)


@dataclass(frozen=True)
class BodyShape:
    """Everything rigfit needs at runtime to simulate and render one body; built offline by body_build."""

    name: str
    # Per-body world-axis (x lateral, y fore-aft, z up) scale applied in the standing pose
    scales: dict[str, np.ndarray]
    masses: dict[str, float]
    volumes: dict[str, float]
    faces: np.ndarray  # (F, 3) int32
    bodies: list[str]  # skin influence body names
    index: np.ndarray  # (V, K) int16 into bodies
    weight: np.ndarray  # (V, K) float32, rows sum to 1
    local: np.ndarray  # (V, K, 3) float32 vertex position in each influence body's frame
    meta: dict[str, Any]

    @classmethod
    def load(cls, name_or_path: str | Path = DEFAULT_BODY) -> BodyShape:
        p = Path(name_or_path)
        if not p.suffix:
            p = BODIES_DIR / f"{p}.npz"
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        return cls(
            name=meta["name"],
            scales={b: np.asarray(s, dtype=np.float64) for b, s in meta["scales"].items()},
            masses={b: float(m) for b, m in meta["masses"].items()},
            volumes={b: float(v) for b, v in meta["volumes"].items()},
            faces=z["faces"].astype(np.int32),
            bodies=list(meta["bodies"]),
            index=z["index"].astype(np.intp),
            weight=z["weight"].astype(np.float64),
            local=z["local"].astype(np.float64),
            meta=meta,
        )

    def save(self, path: Path) -> None:
        meta = {
            **self.meta,
            "name": self.name,
            "scales": {b: [float(x) for x in s] for b, s in self.scales.items()},
            "masses": {b: float(m) for b, m in self.masses.items()},
            "volumes": {b: float(v) for b, v in self.volumes.items()},
            "bodies": self.bodies,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            meta=np.array(json.dumps(meta)),
            faces=self.faces.astype(np.int32),
            index=self.index.astype(np.int16),
            weight=self.weight.astype(np.float32),
            local=self.local.astype(np.float32),
        )


def _local_scale(rot: np.ndarray, s_world: np.ndarray) -> np.ndarray:
    return rot.T @ np.diag(s_world) @ rot


def apply_to_spec(spec: mujoco.MjSpec, shape: BodyShape, base: mujoco.MjModel) -> dict[str, np.ndarray]:
    """Scale a MyoFullBody spec in place and return each body's world-axis scale; base is the unscaled model."""
    d0 = standing_data(base)
    xmat0 = {base.body(i).name: d0.xmat[i].reshape(3, 3).copy() for i in range(base.nbody)}
    parent_scale: dict[str, np.ndarray] = {}
    for body in spec.bodies:
        name = body.name
        if name == "world":
            continue
        if not body.explicitinertial:
            # Freeze geom-derived inertia so it survives scaling and the sim's collision-geom swap
            b = base.body(name)
            body.explicitinertial = True
            body.mass, body.ipos, body.iquat, body.inertia = float(b.mass[0]), b.ipos.copy(), b.iquat.copy(), b.inertia.copy()
        parent = body.parent.name
        s_w = shape.scales.get(name, parent_scale.get(parent, np.ones(3)))
        parent_scale[name] = s_w
        rot = xmat0[name]
        s_loc = _local_scale(rot, s_w)
        s_mean = float(np.prod(s_w) ** (1.0 / 3.0))
        if parent != "world":
            p_loc = _local_scale(xmat0[parent], parent_scale[parent])
            body.pos = p_loc @ np.asarray(body.pos)
        m0 = float(body.mass)
        m1 = shape.masses.get(name, m0 * float(np.prod(s_w)))
        body.ipos = s_loc @ np.asarray(body.ipos)
        if m0 > 0.0:
            body.inertia = np.asarray(body.inertia) * (m1 / m0) * s_mean**2
        body.mass = m1
        for g in body.geoms:
            g.pos = s_loc @ np.asarray(g.pos)
            if not np.isnan(g.fromto[0]):
                g.fromto = np.r_[s_loc @ np.asarray(g.fromto[:3]), s_loc @ np.asarray(g.fromto[3:])]
            if g.type == mujoco.mjtGeom.mjGEOM_MESH:
                spec.mesh(g.meshname).scale = np.asarray(spec.mesh(g.meshname).scale) * s_mean
            else:
                g.size = np.asarray(g.size) * s_mean
        for s in body.sites:
            s.pos = s_loc @ np.asarray(s.pos)
            s.size = np.asarray(s.size) * s_mean
        for j in body.joints:
            j.pos = s_loc @ np.asarray(j.pos)

    # Slide-joint couplings (knee translations) output metres in the parent frame
    joint_body = {j.name: j.parent.name for j in spec.joints}
    slide = {j.name for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_SLIDE}
    for eq in spec.equalities:
        if eq.type == mujoco.mjtEq.mjEQ_JOINT and eq.name1 in slide:
            parent = spec.body(joint_body[eq.name1]).parent.name
            k = float(np.prod(parent_scale.get(parent, np.ones(3))) ** (1.0 / 3.0))
            data = np.asarray(eq.data).copy()
            data[:5] *= k
            eq.data = data
    return parent_scale


def standing_data(model: mujoco.MjModel) -> mujoco.MjData:
    """qpos0 with the joint-coupling polynomials applied, forward kinematics done."""
    d = mujoco.MjData(model)
    d.qpos[:] = model.qpos0
    for e in range(model.neq):
        if model.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        j1, j2 = int(model.eq_obj1id[e]), int(model.eq_obj2id[e])
        q2 = float(d.qpos[model.jnt_qposadr[j2]]) if j2 >= 0 else 0.0
        c = model.eq_data[e][:5]
        d.qpos[model.jnt_qposadr[j1]] = c[0] + q2 * (c[1] + q2 * (c[2] + q2 * (c[3] + q2 * c[4])))
    mujoco.mj_forward(model, d)
    return d


def _free_shoulder_girdle(spec: mujoco.MjSpec, offsets: tuple[str, ...]) -> None:
    """Add the offsets' joints thorax-side of the SC rhythm joints, undone like the rhythm in the clavicle phantom."""
    rhythm_con = spec.equality("sternoclavicular_r2_con_l")
    for s in ("l", "r"):
        clav, phant = spec.body(f"clavicle_{s}"), spec.body(f"clavphant_{s}")
        # MjSpec only appends joints: lift the rhythm joints off and put them back after the offsets
        attrs = ("name", "axis", "pos", "range", "limited", "damping", "stiffness", "armature")
        rhythm = [{a: getattr(j, a) for a in attrs} for j in clav.joints]
        for j in list(clav.joints):
            spec.delete(j)
        axes = {r["name"].removesuffix(f"_{s}"): r["axis"] for r in rhythm}
        for name in offsets:
            sc, lim = GIRDLE_OFFSETS_DEG[name]
            clav.add_joint(name=f"{name}_{s}", axis=axes[sc], range=np.deg2rad(lim), limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                           damping=rhythm[0]["damping"], armature=rhythm[0]["armature"])
        for r in rhythm:
            clav.add_joint(**r)
        for name in reversed(offsets):
            sc, lim = GIRDLE_OFFSETS_DEG[name]
            phant.add_joint(name=f"unrot_{name}_{s}", axis=axes[sc], range=-np.deg2rad(lim[::-1]), limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                            damping=rhythm[0]["damping"], armature=rhythm[0]["armature"])
            spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name=f"unrot_{name}_con_{s}", name1=f"unrot_{name}_{s}", name2=f"{name}_{s}",
                              data=np.r_[0.0, -1.0, np.zeros(10)], solref=rhythm_con.solref, solimp=rhythm_con.solimp)


def _free_neck(spec: mujoco.MjSpec) -> None:
    """Hinge the neck and head on the thorax at MyoHead's cervical joint centre (its commented-out neck_rotation's)."""
    lumbar = spec.joint("flex_extension")
    spec.body("neck").add_joint(name="neck_flexion", axis=[0.0, 0.0, -1.0], pos=[-0.02, 0.4, 0.0], range=np.deg2rad(NECK_FLEXION_DEG),
                                limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=lumbar.damping, armature=lumbar.armature)


@functools.cache
def _sacral_sites(xml_path: str) -> frozenset[str]:
    """MyoTorso's sacrum-body muscle sites on the sacrum itself, not on the ilium or pubis its other pelvic anchors stand for."""
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = standing_data(m)

    def bone(body: str) -> cKDTree:
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(body).id and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        adr = [(m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]) for g in gs]
        return cKDTree(np.vstack([m.mesh_vert[a : a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, (a, n) in zip(gs, adr)]))

    sacrum, pelvis = bone("sacrum"), bone("pelvis")
    sites = [s for s in range(m.nsite) if m.site_bodyid[s] == m.body("sacrum").id]
    return frozenset(m.site(s).name for s in sites if sacrum.query(d.site_xpos[s])[0] < pelvis.query(d.site_xpos[s])[0])


def _inline_includes(elem: ET.Element, base_dir: Path) -> None:
    """Recursively inline MuJoCo <include> tags, resolving local texture files along the way."""
    out: list[ET.Element] = []
    for ch in list(elem):
        if ch.tag == "include":
            inc_path = (base_dir / ch.attrib["file"]).resolve()
            inc_root = ET.parse(inc_path).getroot()
            _inline_includes(inc_root, inc_path.parent)
            out.extend(list(inc_root))
        else:
            if ch.tag == "texture" and "file" in ch.attrib and (base_dir / ch.attrib["file"]).exists():
                ch.set("file", str((base_dir / ch.attrib["file"]).resolve()))
            _inline_includes(ch, base_dir)
            out.append(ch)
    elem[:] = out


@functools.cache
def _stripped_xml(xml_path_str: str, skip_geoms: frozenset[str]) -> str:
    """Flattened XML minus actuators, tendons, contact pairs, and named collision geoms (avoids O(n^2) MjSpec.delete)."""
    xml_path = Path(xml_path_str)
    root = ET.parse(xml_path).getroot()
    _inline_includes(root, xml_path.parent)
    for comp in root.findall("compiler"):
        if "meshdir" in comp.attrib:
            comp.set("meshdir", str((xml_path.parent / comp.attrib["meshdir"]).resolve()))
        if "texturedir" in comp.attrib:
            comp.set("texturedir", str((xml_path.parent / comp.attrib["texturedir"]).resolve()))
    for tag in ("actuator", "tendon"):
        for el in list(root.findall(tag)):
            root.remove(el)
    for contact in list(root.findall("contact")):
        for pair in list(contact.findall("pair")):
            contact.remove(pair)
    if skip_geoms:
        for parent in root.iter():
            for ch in list(parent):
                if ch.tag == "geom" and ch.attrib.get("name") in skip_geoms:
                    parent.remove(ch)
    return ET.tostring(root, encoding="unicode")


def myofullbody_spec(
    xml_path: Path,
    freed: tuple[str, ...] = (),
    as_published: bool = False,
    strip_geoms: frozenset[str] | None = None,
) -> mujoco.MjSpec:
    """MyoFullBody with rigfit's ROM overrides and, unless as_published, seated arms and spine; freed names FREEABLE_DOFS, girdle_retraction or mcp_hyperextension."""
    spec = mujoco.MjSpec.from_string(_stripped_xml(str(xml_path), strip_geoms)) if strip_geoms is not None else mujoco.MjSpec.from_file(str(xml_path))
    if not as_published:
        sacral = [s for s in spec.body("sacrum").sites if s.name in _sacral_sites(str(xml_path))]
        for part, shift in ((spec.body("bimanual_attachment"), ARM_MOUNT_SHIFT_M), (spec.body("lumbar5"), SPINE_DROP_M), (spec.geom("sacrum_geom_1"), SPINE_DROP_M)):
            part.pos = np.asarray(part.pos) + shift
        for site in sacral:
            site.pos = np.asarray(site.pos) + SPINE_DROP_M
    for j in spec.joints:
        lim = ROM_OVERRIDES_DEG.get(j.name.removesuffix("_l").removesuffix("_r"))
        if lim is not None:
            j.range = np.deg2rad(lim)
    if girdle := tuple(n for n in freed if n in GIRDLE_OFFSETS_DEG):
        _free_shoulder_girdle(spec, girdle)
    if "neck_flexion" in freed:
        _free_neck(spec)
    if "girdle_retraction" in freed:
        for s in ("l", "r"):
            clav, turn = spec.body(f"clavicle_{s}"), np.zeros(4)
            mujoco.mju_axisAngle2Quat(turn, spec.joint(f"sternoclavicular_r2_{s}").axis, np.deg2rad(GIRDLE_RETRACTION_DEG))
            quat = np.zeros(4)
            mujoco.mju_mulQuat(quat, clav.quat, turn)
            clav.quat = quat
    if "mcp_hyperextension" in freed:
        for n in (2, 3, 4, 5):
            for s in ("l", "r"):
                spec.joint(f"mcp{n}_flexion_{s}").range = np.deg2rad(MCP_HYPEREXTENSION_DEG)
    return spec


def scaled_spec(
    xml_path: Path,
    shape: BodyShape,
    base: mujoco.MjModel,
    freed: tuple[str, ...] = (),
    strip_geoms: frozenset[str] | None = None,
) -> tuple[mujoco.MjSpec, dict[str, np.ndarray]]:
    """A fresh MyoFullBody spec scaled to shape, and each body's scale; base is the unscaled compiled model."""
    spec = myofullbody_spec(xml_path, freed, strip_geoms=strip_geoms)
    return spec, apply_to_spec(spec, shape, base)


@functools.cache
def compiled_base_model(xml_path_str: str, freed: tuple[str, ...] = (), as_published: bool = False) -> mujoco.MjModel:
    """Cached compiled unscaled MyoFullBody model for a given freed-DOF tuple."""
    return myofullbody_spec(Path(xml_path_str), freed, as_published=as_published).compile()


def rescale_muscle_lengths(model: mujoco.MjModel, base: mujoco.MjModel, qpos: np.ndarray) -> None:
    """Keep normalized fiber lengths: scale each muscle's length range by its path-length ratio at qpos."""
    d0, d1 = mujoco.MjData(base), mujoco.MjData(model)
    d0.qpos[:] = qpos
    d1.qpos[:] = qpos
    mujoco.mj_forward(base, d0)
    mujoco.mj_forward(model, d1)
    ratio = d1.actuator_length / np.maximum(d0.actuator_length, 1e-9)
    model.actuator_lengthrange[:] = base.actuator_lengthrange * ratio[:, None]
