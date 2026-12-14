"""Skinned body surface on MyoFullBody: linear blend skinning and exact distance queries against props."""

from __future__ import annotations

import mujoco
import numpy as np
import scipy.sparse

from rigfit.body_shape import BodyShape


class Skin:
    """A BodyShape skin bound to a compiled model's bodies."""

    def __init__(self, shape: BodyShape, model: mujoco.MjModel) -> None:
        self.faces = shape.faces
        self.body_names = shape.bodies
        self.body_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in shape.bodies], dtype=np.intp)
        if np.any(self.body_ids < 0):
            raise KeyError(f"Skin bodies missing from model: {[b for b, i in zip(shape.bodies, self.body_ids) if i < 0]}")
        self.index = shape.index
        self.weight = shape.weight
        self.local = shape.local
        # Dominant body per vertex and per face (majority of its vertices' dominant bodies)
        self.owner = self.body_ids[self.index[:, 0]]
        fo = self.owner[self.faces]
        self.face_owner = np.where(fo[:, 1] == fo[:, 2], fo[:, 1], fo[:, 0])
        self.body_verts = {int(b): np.flatnonzero(self.owner == b) for b in self.body_ids}
        # Vertex-face incidence, each row's faces in (corner, face) order so normals sum in a fixed order
        rows, nf = self.faces.T.ravel(), len(self.faces)
        indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=len(self.owner)))])
        cols = np.tile(np.arange(nf), 3)[np.argsort(rows, kind="stable")]
        self._incidence = scipy.sparse.csr_matrix((np.ones(3 * nf), cols, indptr), shape=(len(self.owner), nf))
        self._masks: dict[frozenset[int], np.ndarray] = {}
        self._subsets: dict[int, tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], int]] = {}
        self._spread: dict[float, np.ndarray] = {}
        self._f0 = self.faces[:, 0]
        self._f1 = self.faces[:, 1]
        self._f2 = self.faces[:, 2]
        self._full_slots = self._build_slots(self.index, self.weight, self.local)
        self._body_edges: dict[int, np.ndarray] = {}

    def _build_slots(
        self, idx: np.ndarray, w: np.ndarray, loc: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Per-influence active-vertex tuples (nz_idx, body_ids, weight, local) skipping zero weights."""
        slots: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for k in range(idx.shape[1]):
            nz = np.arange(len(w), dtype=np.intp) if k == 0 else np.flatnonzero(w[:, k] > 0.0)
            if len(nz):
                slots.append((nz, self.body_ids[idx[nz, k]], np.ascontiguousarray(w[nz, k]), np.ascontiguousarray(loc[nz, k])))
        return slots

    def body_edges(self, bid: int) -> np.ndarray:
        """Cached unique local vertex-index edge pairs for triangles owned by bid."""
        if (edges := self._body_edges.get(bid)) is None:
            sel = self.owner == bid
            loc = np.cumsum(sel) - 1
            tri = loc[self.faces[np.all(sel[self.faces], axis=1)]]
            if len(tri):
                edges = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
            else:
                edges = np.zeros((0, 2), dtype=np.intp)
            self._body_edges[bid] = edges
        return edges

    def vertices(self, data: mujoco.MjData, sel: np.ndarray | None = None) -> np.ndarray:
        """World (MuJoCo frame) skin vertex positions; sel restricts to a vertex subset."""
        if sel is None:
            slots, n_v = self._full_slots, len(self.owner)
        elif (sub := self._subsets.get(id(sel))) is not None and sub[0] is sel:
            slots, n_v = sub[1], sub[2]
        else:
            idx, w, loc = self.index[sel], self.weight[sel], self.local[sel]
            slots, n_v = self._build_slots(idx, w, loc), len(idx)
        out = np.empty((n_v, 3), dtype=np.float64)
        if n_v == 0:
            return out
        xm, xp = data.xmat, data.xpos
        _, b0, w0, l0 = slots[0]
        m, p = xm[b0], xp[b0]
        lx, ly, lz = l0[:, 0], l0[:, 1], l0[:, 2]
        out[:, 0] = w0 * (m[:, 0] * lx + m[:, 1] * ly + m[:, 2] * lz + p[:, 0])
        out[:, 1] = w0 * (m[:, 3] * lx + m[:, 4] * ly + m[:, 5] * lz + p[:, 1])
        out[:, 2] = w0 * (m[:, 6] * lx + m[:, 7] * ly + m[:, 8] * lz + p[:, 2])
        for nz, b, wk, lk in slots[1:]:
            m, p = xm[b], xp[b]
            lx, ly, lz = lk[:, 0], lk[:, 1], lk[:, 2]
            out[nz, 0] += wk * (m[:, 0] * lx + m[:, 1] * ly + m[:, 2] * lz + p[:, 0])
            out[nz, 1] += wk * (m[:, 3] * lx + m[:, 4] * ly + m[:, 5] * lz + p[:, 1])
            out[nz, 2] += wk * (m[:, 6] * lx + m[:, 7] * ly + m[:, 8] * lz + p[:, 2])
        return out

    def spread(self, spacing: float) -> np.ndarray:
        """Vertices about spacing apart over each body, picked in the body's own frame so the pick never depends on the pose."""
        if (out := self._spread.get(spacing)) is None:
            picks = []
            for vi in self.body_verts.values():
                p = self.local[vi, 0]
                d = np.full(len(vi), np.inf)
                k = 0
                while d[k] >= spacing:
                    picks.append(vi[k])
                    d = np.minimum(d, np.linalg.norm(p - p[k], axis=1))
                    k = int(np.argmax(d))
            out = self._spread[spacing] = np.sort(np.asarray(picks, dtype=np.intp))
        return out

    def normals(self, verts: np.ndarray) -> np.ndarray:
        """Outward unit vertex normals (area-weighted) for posed vertices."""
        v0 = verts[self._f0]
        e1 = verts[self._f1] - v0
        e2 = verts[self._f2] - v0
        fn = np.empty_like(e1)
        fn[:, 0] = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
        fn[:, 1] = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
        fn[:, 2] = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        n = self._incidence @ fn
        return n / np.maximum(np.sqrt(n[:, 0] * n[:, 0] + n[:, 1] * n[:, 1] + n[:, 2] * n[:, 2])[:, None], 1e-12)

    def vertex_mask(self, body_ids: set[int] | np.ndarray) -> np.ndarray:
        """Read-only mask of the vertices owned by body_ids, cached with its subset's skinning data."""
        key = frozenset(int(b) for b in body_ids)
        if (mask := self._masks.get(key)) is None:
            mask = np.isin(self.owner, np.fromiter(key, dtype=np.intp, count=len(key)))
            mask.flags.writeable = False
            self._masks[key] = mask
            idx, w, loc = self.index[mask], self.weight[mask], self.local[mask]
            self._subsets[id(mask)] = (mask, self._build_slots(idx, w, loc), len(idx))
        return mask

    def face_mask(self, body_ids: set[int] | np.ndarray) -> np.ndarray:
        return np.isin(self.face_owner, np.fromiter(body_ids, dtype=np.intp) if isinstance(body_ids, set) else body_ids)


def segment_segment_dist(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    """Distance between segments p0p1 (N, 3) and the single segment q0q1 (3,), vectorized over N."""
    d1, d2 = p1 - p0, q1 - q0
    r = p0 - q0
    a = np.einsum("ij,ij->i", d1, d1)
    e = float(d2 @ d2)
    f = r @ d2
    c = np.einsum("ij,ij->i", d1, r)
    b = d1 @ d2
    den = a * e - b * b
    s = np.where(den > 1e-18, np.clip((b * f - c * e) / np.where(den > 1e-18, den, 1.0), 0.0, 1.0), 0.0)
    t = (b * s + f) / e if e > 1e-18 else np.zeros_like(s)
    if e <= 1e-18:  # q0q1 is a point: plain point-to-segment distance
        s = np.clip(-c / np.where(a > 1e-18, a, 1.0), 0.0, 1.0)
    t_c = np.clip(t, 0.0, 1.0)
    s = np.where(t != t_c, np.clip((b * t_c - c) / np.where(a > 1e-18, a, 1.0), 0.0, 1.0), s)
    diff = p0 + d1 * s[:, None] - (q0 + np.outer(t_c, d2))
    return np.linalg.norm(diff, axis=1)


def segment_triangle_t(tri: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    """Möller-Trumbore: parameter t in [0, 1] where segment q0q1 crosses each triangle (N, 3, 3), else NaN."""
    d = q1 - q0
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-15
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = q0 - tri[:, 0]
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)
    return np.where(hit, t, np.nan)


def raycast(
    verts: np.ndarray, faces: np.ndarray, origin: np.ndarray, direction: np.ndarray, max_dist: float = 0.5, last: bool = False
) -> np.ndarray | None:
    """First (or last) point where a ray from origin meets the triangle set, or None."""
    d = np.asarray(direction, dtype=np.float64)
    d = max_dist * d / np.linalg.norm(d)
    t = segment_triangle_t(verts[faces], origin, origin + d)
    if np.all(np.isnan(t)):
        return None
    return origin + (np.nanmax(t) if last else np.nanmin(t)) * d


def capsule_clearance(verts: np.ndarray, faces: np.ndarray, a: np.ndarray, b: np.ndarray, radius: float) -> tuple[float, int]:
    """Signed clearance (m) from capsule a-b to a triangle set, and the closest face; exact, -radius if pierced."""
    if len(faces) == 0:
        return float("inf"), -1
    tri = verts[faces]
    dist = np.min(np.stack([segment_segment_dist(tri[:, i], tri[:, (i + 1) % 3], a, b) for i in range(3)]), axis=0)
    # Segment endpoints facing a triangle's interior
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    n = np.cross(e1, e2)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)
    for p in (a, b):
        h = np.einsum("ij,ij->i", p - tri[:, 0], n)
        q = p - h[:, None] * n
        c0 = np.einsum("ij,ij->i", np.cross(tri[:, 1] - tri[:, 0], q - tri[:, 0]), n)
        c1 = np.einsum("ij,ij->i", np.cross(tri[:, 2] - tri[:, 1], q - tri[:, 1]), n)
        c2 = np.einsum("ij,ij->i", np.cross(tri[:, 0] - tri[:, 2], q - tri[:, 2]), n)
        inside = (c0 >= 0) & (c1 >= 0) & (c2 >= 0)
        dist = np.where(inside, np.minimum(dist, np.abs(h)), dist)
    dist = np.where(np.isnan(segment_triangle_t(tri, a, b)), dist, 0.0)
    k = int(np.argmin(dist))
    return float(dist[k]) - radius, k
