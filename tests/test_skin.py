"""Exact capsule-vs-triangle clearance used by the skin audits and grip fitting."""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from rigfit.equipment import PropOBB, obb_signed_distance
from rigfit.musculoskeletal import MyoBody
from rigfit.sim_world import hull_box_depth, skin_hulls, split_clear_of_box
from rigfit.skin import capsule_clearance


def _sampled_distance(tri: np.ndarray, a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> float:
    seg = a + np.outer(np.linspace(0.0, 1.0, 600), b - a)
    uv = rng.random((40000, 2))
    uv = np.where(uv.sum(1, keepdims=True) > 1.0, 1.0 - uv, uv)
    pts = tri[0] + uv[:, :1] * (tri[1] - tri[0]) + uv[:, 1:] * (tri[2] - tri[0])
    return float(np.linalg.norm(seg[:, None] - pts[None], axis=2).min())


def test_capsule_clearance_matches_dense_sampling() -> None:
    rng = np.random.default_rng(0)
    for _ in range(40):
        tri = rng.normal(size=(3, 3))
        a, b = rng.normal(size=3) * 1.5, rng.normal(size=3) * 1.5
        exact, _ = capsule_clearance(tri, np.array([[0, 1, 2]]), a, b, 0.0)
        sampled = _sampled_distance(tri, a, b, rng)
        assert exact <= sampled + 1e-9
        assert sampled - exact < 0.02


def test_capsule_clearance_pierced_and_endpoint_cases() -> None:
    tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    f = np.array([[0, 1, 2]])
    # Axis through the triangle interior with all vertices outside the capsule
    pierced, _ = capsule_clearance(tri, f, np.array([0.2, 0.2, -1.0]), np.array([0.2, 0.2, 1.0]), 0.014)
    assert pierced == -0.014
    # Endpoint hovering over the interior: distance is the height, not an edge distance
    hover, _ = capsule_clearance(tri, f, np.array([0.25, 0.25, 0.05]), np.array([0.25, 0.25, 2.0]), 0.0)
    assert abs(hover - 0.05) < 1e-12


def test_capsule_clearance_of_a_point() -> None:
    tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    p = np.array([2.0, 0.0, 0.0])
    clearance, _ = capsule_clearance(tri, np.array([[0, 1, 2]]), p, p, 0.0)
    assert abs(clearance - 1.0) < 1e-12


def test_skin_fast_paths_match_reference() -> None:
    myo = MyoBody()
    sk, d = myo.skin, mujoco.MjData(myo.model)
    d.qpos[:] = myo.qpos_stand + 0.3 * np.random.default_rng(0).standard_normal(myo.model.nq) * (np.arange(myo.model.nq) >= 7)
    mujoco.mj_kinematics(myo.model, d)
    v = sk.vertices(d)
    # Normals summed face by face, in the order the cached incidence must reproduce bit for bit
    tri = v[sk.faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = np.zeros_like(v)
    for c in range(3):
        np.add.at(n, sk.faces[:, c], fn)
    assert np.array_equal(sk.normals(v), n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12))
    bids = {int(sk.body_ids[3]), int(sk.body_ids[7])}
    mask = sk.vertex_mask(bids)
    assert np.array_equal(mask, np.isin(sk.owner, list(bids))) and not mask.flags.writeable
    assert np.array_equal(sk.vertices(d, mask), v[mask])


def _thigh_over_edge(rng: np.random.Generator) -> tuple[np.ndarray, PropOBB]:
    """Points of a limb draped over a tilted box's edge: all outside the box, their hull cutting its corner."""
    box = PropOBB("pad", np.array([0.1, 0.2, -0.3]), np.array([0.15, 0.05, 0.4]), Rotation.from_euler("xyz", [8.0, 20.0, -5.0], degrees=True).as_matrix())
    loc = rng.uniform(-1.0, 1.0, (400, 3)) * np.array([0.08, 0.06, 0.08]) + np.array([0.15, 0.05, 0.1])
    keep = np.any(np.abs(loc) > box.half_size, axis=1)
    return box.center + loc[keep] @ box.rot.T, box


def test_hull_box_depth_sees_a_hull_cutting_a_corner() -> None:
    pts, box = _thigh_over_edge(np.random.default_rng(0))
    assert obb_signed_distance(pts, box.center, box.half_size, box.rot).min() >= 0.0
    assert hull_box_depth(pts, box) > 0.01
    # Lifted clear of the box along its up axis, the same hull is apart from it
    assert hull_box_depth(pts + 0.2 * box.rot[:, 1], box) < 0.0


def test_split_clear_of_box_leaves_no_hull_in_the_box() -> None:
    rng = np.random.default_rng(1)
    for _ in range(5):
        pts, box = _thigh_over_edge(rng)
        groups = split_clear_of_box(pts, box)
        assert len(groups) > 1 and sorted(np.concatenate(groups).tolist()) == list(range(len(pts)))
        assert all(hull_box_depth(pts[g], box) <= 1e-9 for g in groups if len(g) >= 4)
    clear = pts + 0.2 * box.rot[:, 1]
    assert [g.tolist() for g in split_clear_of_box(clear, box)] == [list(range(len(clear)))]


def test_skin_hulls_cover_every_vertex_of_a_hulled_body() -> None:
    myo = MyoBody()
    sk, d = myo.skin, myo.data
    hulls = skin_hulls(myo)
    v = sk.vertices(d)
    for bid, bname in zip(sk.body_ids, sk.body_names):
        n = int((sk.owner == bid).sum())
        if n < 12:
            continue
        # Sparse slabs (a wide pelvis sliced across its few vertices) join their neighbours instead of dropping out
        assert all(len(c) >= 12 for c in hulls[bname]), bname
        local = {tuple(p) for p in ((v[sk.owner == bid] - d.xpos[bid]) @ d.xmat[bid].reshape(3, 3)).round(9)}
        assert local <= {tuple(p) for c in hulls[bname] for p in c.round(9)}, bname


def test_skin_hulls_hold_the_skin_between_vertex_rings() -> None:
    # A coarse mesh's vertex rings can lie a slab apart: hulls of the rings alone leave notches between them that a bar sinks into
    myo = MyoBody()
    sk, d = myo.skin, myo.data
    hulls = skin_hulls(myo)
    v = sk.vertices(d)
    bary = np.array([[1, 1, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]], dtype=np.float64)
    bary /= bary.sum(1, keepdims=True)
    for bid, bname in zip(sk.body_ids, sk.body_names):
        if bname not in hulls:
            continue
        local = (v - d.xpos[bid]) @ d.xmat[bid].reshape(3, 3)
        pts = np.einsum("sk,fkj->fsj", bary, local[sk.faces[np.all(sk.owner[sk.faces] == bid, axis=1)]]).reshape(-1, 3)
        eqs = [ConvexHull(c).equations for c in hulls[bname]]
        inside = np.any([np.all(pts @ e[:, :3].T + e[:, 3] <= 1e-7, axis=1) for e in eqs], axis=0)
        assert inside.all(), f"{bname}: {int((~inside).sum())} of {len(pts)} skin points outside every hull"
