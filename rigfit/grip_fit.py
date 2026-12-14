"""Fit a power grip around a cylindrical handle by closing the fingers against the skin."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import mujoco
import numpy as np

from rigfit.skin import Skin, capsule_clearance

SKIN_GAP_M = 0.0015
FINGER_RATIO = (0.8, 1.0, 0.65)  # mcp : pm : md flexion synergy while closing
STEP_DEG = 1.5
_FINGERS = (2, 3, 4, 5)
_THUMB = ("cmc_flexion", "cmc_abduction", "mp_flexion", "ip_flexion")


@dataclass(frozen=True)
class GripFit:
    angles: dict[str, float]  # joint name -> radians
    center_local: np.ndarray  # handle axis point in the hand (capitate) frame
    rot_local: np.ndarray  # columns [handle axis, palmar normal, third] in the hand frame
    segment_gaps_mm: dict[str, float]
    thumb_tip_gap_mm: float


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def fit_grip(model: mujoco.MjModel, skin: Skin, qpos_stand: np.ndarray, side: str, radius: float) -> GripFit:
    """Close side's hand around a handle of radius, seating it where the fingers wrap tightest."""
    d = mujoco.MjData(model)
    q = qpos_stand.copy()
    bid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{n}_{side}")
    jadr = lambda n: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_{side}")])
    jrange = lambda n: model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_{side}")]

    hand_ids = np.array([b for b in range(model.nbody) if _in_subtree(model, b, bid("lunate"))])
    hand_v = skin.vertex_mask(hand_ids)
    vidx = np.flatnonzero(hand_v)
    remap = np.full(len(skin.owner), -1)
    remap[vidx] = np.arange(len(vidx))
    hand_f = skin.faces[np.all(hand_v[skin.faces], axis=1)]
    hand_f_owner = skin.face_owner[np.all(hand_v[skin.faces], axis=1)]
    local_f = remap[hand_f]
    thumb_ids = [bid(b) for b in ("firstmc", "proximal_thumb", "distal_thumb")]

    def verts(qq: np.ndarray) -> np.ndarray:
        d.qpos[:] = qq
        mujoco.mj_kinematics(model, d)
        return skin.vertices(d, vidx)

    def gap(v: np.ndarray, faces: np.ndarray, c: np.ndarray, axis: np.ndarray) -> float:
        return capsule_clearance(v, faces, c - 0.06 * axis, c + 0.06 * axis, radius)[0]

    # Fingers straight; a load along the hand's long axis (third metacarpal) hooks them square to it, not along the knuckles
    verts(q)
    p2, p5, p3 = d.xpos[bid("2proxph")].copy(), d.xpos[bid("5proxph")].copy(), d.xpos[bid("3proxph")].copy()
    fdir = _unit(p3 - d.xpos[bid("thirdmc")])
    axis = _unit((p2 - p5) - fdir * ((p2 - p5) @ fdir))
    q_bent = q.copy()
    for j in ("mcp3_flexion", "pm3_flexion", "md3_flexion"):
        q_bent[jadr(j)] = np.deg2rad(60.0)
    verts(q_bent)
    palm = d.xpos[bid("3distph")] - p3
    palm = _unit(palm - axis * (palm @ axis) - fdir * (palm @ fdir))

    finger_faces = {n: [local_f[hand_f_owner == bid(f"{n}{s}")] for s in ("proxph", "midph", "distph")] for n in _FINGERS}
    palm_faces = local_f[~np.isin(hand_f_owner, thumb_ids)]

    def seat(dx: float) -> np.ndarray | None:
        v = verts(q)
        c0 = p3 + fdir * dx
        for dn in np.arange(0.0, 0.08, 0.001):
            if gap(v, palm_faces, c0 + palm * dn, axis) >= SKIN_GAP_M:
                return c0 + palm * dn
        return None

    def close(c: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        qq = q.copy()
        gaps: dict[str, float] = {}
        for n in _FINGERS:
            joints = [jadr(f"{j}{n}_flexion") for j in ("mcp", "pm", "md")]
            top = [jrange(f"{j}{n}_flexion")[1] for j in ("mcp", "pm", "md")]
            frozen = [False, False, False]
            k = 0.0
            while not all(frozen) and k < 120.0:
                k += STEP_DEG
                prev = qq[joints].copy()
                for i, ja in enumerate(joints):
                    if not frozen[i]:
                        qq[ja] = min(np.deg2rad(k * FINGER_RATIO[i]), top[i])
                v = verts(qq)
                touched = [i for i, fc in enumerate(finger_faces[n]) if gap(v, fc, c, axis) < SKIN_GAP_M]
                if touched:
                    qq[joints] = prev
                    for i in range(max(touched) + 1):
                        frozen[i] = True
            v = verts(qq)
            for s, fc in zip(("proxph", "midph", "distph"), finger_faces[n]):
                gaps[f"{n}{s}"] = gap(v, fc, c, axis)
        return qq, gaps

    best: tuple[float, float, np.ndarray, np.ndarray, dict[str, float]] | None = None
    for dx in np.arange(-0.03, 0.0301, 0.005):
        c = seat(float(dx))
        if c is None:
            continue
        qq, gaps = close(c)
        score = float(sum(gaps.values()))
        if best is None or score < best[0]:
            best = (score, float(dx), c, qq, gaps)
    if best is None:
        raise RuntimeError(f"No grip seat found for side {side}")
    _, _, center, q_fit, gaps = best

    # Thumb: wrap the far side of the handle, tip as close to the index middle phalanx as clearance allows
    thumb_faces = local_f[np.isin(hand_f_owner, thumb_ids)]
    tip_i = remap[np.flatnonzero(skin.owner == bid("distal_thumb"))]
    v0 = verts(q_fit)
    tip_i = tip_i[np.argmax(np.linalg.norm(v0[tip_i] - d.xpos[bid("distal_thumb")], axis=1))]
    t_adr = [jadr(j) for j in _THUMB]
    # Flexion side only: abduct and flex the thumb across the handle, never hyperextend it
    lo = np.array([jrange(j)[0] if j == "cmc_flexion" else 0.0 for j in _THUMB])
    hi = np.array([jrange(j)[1] for j in _THUMB])

    def thumb_cost(x: np.ndarray) -> float:
        qq = q_fit.copy()
        qq[t_adr] = x
        v = verts(qq)
        if gap(v, thumb_faces, center, axis) < SKIN_GAP_M:
            return np.inf
        target = 0.5 * (d.xpos[bid("2midph")] + d.xpos[bid("2distph")])
        return float(np.linalg.norm(v[tip_i] - target))

    grid = [np.linspace(lo[i], hi[i], 7) for i in range(4)]
    x_best = min((np.array(x) for x in itertools.product(*grid)), key=thumb_cost)
    for step in np.deg2rad([8.0, 4.0, 2.0, 1.0]):
        improved = True
        while improved:
            improved = False
            for i in range(4):
                for sgn in (-1.0, 1.0):
                    x = x_best.copy()
                    x[i] = np.clip(x[i] + sgn * step, lo[i], hi[i])
                    if thumb_cost(x) < thumb_cost(x_best) - 1e-6:
                        x_best, improved = x, True
    q_fit[t_adr] = x_best
    thumb_gap = thumb_cost(x_best)

    verts(q_fit)
    cap = bid("capitate")
    r_cap = d.xmat[cap].reshape(3, 3)
    names = [f"{j}{n}_flexion" for n in _FINGERS for j in ("mcp", "pm", "md")] + list(_THUMB)
    return GripFit(
        angles={f"{n}_{side}": float(q_fit[jadr(n)]) for n in names},
        center_local=r_cap.T @ (center - d.xpos[cap]),
        rot_local=r_cap.T @ np.column_stack([axis, palm, np.cross(axis, palm)]),
        segment_gaps_mm={k: round(v * 1000.0, 2) for k, v in gaps.items()},
        thumb_tip_gap_mm=round(thumb_gap * 1000.0, 1),
    )


def _in_subtree(model: mujoco.MjModel, body: int, root: int) -> bool:
    while body > 0:
        if body == root:
            return True
        body = int(model.body_parentid[body])
    return False
