"""Export MyoFullBody's 102 anatomical bone meshes into assets/skeleton.glb and skin GLBs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pygltflib

from rigfit.musculoskeletal import (
    MyoBody,
    mj_to_render_mat,
    mj_to_render_pos,
)

SKELETON_COPYRIGHT = "Built locally from musclemimic_models / OpenSim meshes"
SKIN_COPYRIGHT = "MakeHuman / MPFB2 (CC0-1.0) via Anny"


def _append_buffer_view(blob: bytearray, views: list[pygltflib.BufferView], data: bytes, target: int | None = None) -> int:
    while len(blob) % 4 != 0:
        blob.append(0)
    offset = len(blob)
    blob.extend(data)
    views.append(pygltflib.BufferView(buffer=0, byteOffset=offset, byteLength=len(data), target=target))
    return len(views) - 1


def _decimate_bone_mesh(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vertex-cluster oversized bone meshes (e.g. 7k-tri wrist bones) while preserving exact AABB extents."""
    # Weld STL duplicate vertices first (0.05 mm)
    q = np.round(verts * 20000.0).astype(np.int64)
    _, uniq_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    v = verts[uniq_idx]
    f = inv[faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    vmin, vmax = v.min(axis=0), v.max(axis=0)
    diag = float(np.linalg.norm(vmax - vmin))
    max_tris = int(np.clip(diag * 8000.0, 220, 4000))
    if len(f) <= max_tris:
        return v, f

    lo, hi = 1e-4, diag * 0.25
    best_v, best_f = v, f
    for _ in range(10):
        cell = 0.5 * (lo + hi)
        grid = np.floor((v - vmin) / cell).astype(np.int64)
        _, g_inv = np.unique(grid, axis=0, return_inverse=True)
        n_c = int(g_inv.max()) + 1
        fc = g_inv[f]
        fc = fc[(fc[:, 0] != fc[:, 1]) & (fc[:, 1] != fc[:, 2]) & (fc[:, 2] != fc[:, 0])]
        if len(fc) == 0:
            hi = cell
            continue
        m = np.argmin(fc, axis=1)
        fc_canon = np.where((m == 1)[:, None], fc[:, [1, 2, 0]], np.where((m == 2)[:, None], fc[:, [2, 0, 1]], fc))
        fc = np.unique(fc_canon, axis=0)
        if len(fc) > max_tris:
            lo = cell
        else:
            cnt = np.bincount(g_inv, minlength=n_c).astype(np.float64)[:, None]
            vc = np.zeros((n_c, 3), dtype=np.float64)
            np.add.at(vc, g_inv, v)
            vc /= cnt
            used, remap = np.unique(fc, return_inverse=True)
            best_v, best_f = vc[used], remap.reshape(-1, 3)
            for a in range(3):
                best_v[int(np.argmin(best_v[:, a])), a] = vmin[a]
                best_v[int(np.argmax(best_v[:, a])), a] = vmax[a]
            hi = cell
    return best_v, best_f


def _compute_welded_smooth_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth vertex normals on an already-welded mesh."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)

    acc = np.zeros((len(verts), 3), dtype=np.float64)
    for c in range(3):
        np.add.at(acc, faces[:, c], fn)
    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    acc /= np.maximum(norms, 1e-12)
    return acc.astype(np.float32)


def build_skeleton_glb(myo: MyoBody, out_glb: Path) -> dict:
    """Pack all 102 anatomical bone mesh geoms into a clean Y-up Z-forward glTF 2.0 binary."""
    # The published meshes: each exported frame scales its bones to its body
    model = myo._base_model
    blob = bytearray()
    buffer_views: list[pygltflib.BufferView] = []
    accessors: list[pygltflib.Accessor] = []
    meshes: list[pygltflib.Mesh] = []
    nodes: list[pygltflib.Node] = []

    def append_bytes(data: bytes, target: int | None = None) -> int:
        return _append_buffer_view(blob, buffer_views, data, target)

    mesh_id_to_gltf_mesh: dict[int, int] = {}
    total_verts = 0
    total_tris = 0

    for bg in myo.bone_geoms:
        mid = bg["meshId"]
        if mid not in mesh_id_to_gltf_mesh:
            vadr = int(model.mesh_vertadr[mid])
            vnum = int(model.mesh_vertnum[mid])
            fadr = int(model.mesh_faceadr[mid])
            fnum = int(model.mesh_facenum[mid])

            # Convert local bone vertices into renderer (+X left, +Y up, +Z fwd) basis
            verts_mj = model.mesh_vert[vadr : vadr + vnum].astype(np.float64)
            verts_r64 = mj_to_render_pos(verts_mj)
            faces = model.mesh_face[fadr : fadr + fnum].astype(np.int32)
            verts_r64, faces = _decimate_bone_mesh(verts_r64, faces)
            verts_r = verts_r64.astype(np.float32)
            normals_r = _compute_welded_smooth_normals(verts_r64, faces)

            pos_acc = len(accessors)
            accessors.append(
                pygltflib.Accessor(
                    bufferView=append_bytes(verts_r.tobytes(), pygltflib.ARRAY_BUFFER),
                    componentType=pygltflib.FLOAT,
                    count=len(verts_r),
                    type=pygltflib.VEC3,
                    min=verts_r.min(axis=0).tolist(),
                    max=verts_r.max(axis=0).tolist(),
                )
            )
            norm_acc = len(accessors)
            accessors.append(
                pygltflib.Accessor(
                    bufferView=append_bytes(normals_r.tobytes(), pygltflib.ARRAY_BUFFER),
                    componentType=pygltflib.FLOAT,
                    count=len(normals_r),
                    type=pygltflib.VEC3,
                )
            )
            flat_idx = faces.reshape(-1)
            use_u16 = len(verts_r) < 65536
            idx_arr = flat_idx.astype(np.uint16 if use_u16 else np.uint32)
            idx_acc = len(accessors)
            accessors.append(
                pygltflib.Accessor(
                    bufferView=append_bytes(idx_arr.tobytes(), pygltflib.ELEMENT_ARRAY_BUFFER),
                    componentType=(
                        pygltflib.UNSIGNED_SHORT if use_u16 else pygltflib.UNSIGNED_INT
                    ),
                    count=len(idx_arr),
                    type=pygltflib.SCALAR,
                    min=[0],
                    max=[int(idx_arr.max())],
                )
            )

            gltf_mesh_idx = len(meshes)
            meshes.append(
                pygltflib.Mesh(
                    name=f"mesh_{mid}",
                    primitives=[
                        pygltflib.Primitive(
                            attributes=pygltflib.Attributes(
                                POSITION=pos_acc, NORMAL=norm_acc
                            ),
                            indices=idx_acc,
                            material=0,
                            mode=pygltflib.TRIANGLES,
                        )
                    ],
                )
            )
            mesh_id_to_gltf_mesh[mid] = gltf_mesh_idx
            total_verts += len(verts_r)
            total_tris += len(faces)

        nodes.append(
            pygltflib.Node(
                name=bg["name"],
                mesh=mesh_id_to_gltf_mesh[mid],
                translation=[0.0, 0.0, 0.0],
                rotation=[0.0, 0.0, 0.0, 1.0],
            )
        )

    while len(blob) % 4 != 0:
        blob.append(0)

    gltf = pygltflib.GLTF2(
        asset=pygltflib.Asset(
            version="2.0",
            generator="rigfit/build_assets.py (MyoFullBody OpenSim Skeleton)",
            copyright=SKELETON_COPYRIGHT,
        ),
        scene=0,
        scenes=[pygltflib.Scene(name="Skeleton", nodes=list(range(len(nodes))))],
        nodes=nodes,
        meshes=meshes,
        materials=[
            pygltflib.Material(
                name="anatomical_bone",
                pbrMetallicRoughness=pygltflib.PbrMetallicRoughness(
                    baseColorFactor=[0.91, 0.89, 0.84, 1.0],
                    metallicFactor=0.02,
                    roughnessFactor=0.52,
                ),
                doubleSided=True,
            )
        ],
        accessors=accessors,
        bufferViews=buffer_views,
        buffers=[pygltflib.Buffer(byteLength=len(blob))],
    )
    gltf.set_binary_blob(bytes(blob))
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    gltf.save_binary(str(out_glb))

    return {
        "boneNodes": len(nodes),
        "uniqueMeshes": len(meshes),
        "verts": total_verts,
        "tris": total_tris,
        "bytes": out_glb.stat().st_size,
    }


def build_skin_glb(myo: MyoBody, out_glb: Path) -> dict:
    """Export the body's skin as a glTF skinned mesh whose joints are the skin-influence bodies (standing bind)."""
    data = myo.data
    skin = myo.skin
    verts = mj_to_render_pos(skin.vertices(data)).astype(np.float32)
    faces = skin.faces.astype(np.uint32)
    joints = skin.index.astype(np.uint8)
    weights = skin.weight.astype(np.float32)
    binds = []
    for bid in skin.body_ids:
        m = np.eye(4)
        m[:3, :3] = mj_to_render_mat(data.xmat[bid].reshape(3, 3))
        m[:3, 3] = mj_to_render_pos(data.xpos[bid])
        binds.append(np.linalg.inv(m).T.astype(np.float32))  # glTF matrices are column-major

    blob = bytearray()
    views: list[pygltflib.BufferView] = []

    def add(arr: np.ndarray, target: int | None) -> int:
        return _append_buffer_view(blob, views, arr.tobytes(), target)

    acc = [
        pygltflib.Accessor(bufferView=add(verts, pygltflib.ARRAY_BUFFER), componentType=pygltflib.FLOAT, count=len(verts),
                           type=pygltflib.VEC3, min=verts.min(0).tolist(), max=verts.max(0).tolist()),
        pygltflib.Accessor(bufferView=add(joints, pygltflib.ARRAY_BUFFER), componentType=pygltflib.UNSIGNED_BYTE, count=len(joints), type=pygltflib.VEC4),
        pygltflib.Accessor(bufferView=add(weights, pygltflib.ARRAY_BUFFER), componentType=pygltflib.FLOAT, count=len(weights), type=pygltflib.VEC4),
        pygltflib.Accessor(bufferView=add(faces.ravel(), pygltflib.ELEMENT_ARRAY_BUFFER), componentType=pygltflib.UNSIGNED_INT,
                           count=faces.size, type=pygltflib.SCALAR),
        pygltflib.Accessor(bufferView=add(np.stack(binds), None), componentType=pygltflib.FLOAT, count=len(binds), type=pygltflib.MAT4),
    ]
    joint_nodes = [pygltflib.Node(name=n) for n in skin.body_names]
    mesh_node = pygltflib.Node(name="skin", mesh=0, skin=0)
    gltf = pygltflib.GLTF2(
        asset=pygltflib.Asset(
            version="2.0",
            generator="rigfit/build_assets.py (Anny skin on MyoFullBody)",
            copyright=SKIN_COPYRIGHT,
        ),
        scene=0,
        scenes=[pygltflib.Scene(name="Body", nodes=list(range(len(joint_nodes) + 1)))],
        nodes=[*joint_nodes, mesh_node],
        meshes=[pygltflib.Mesh(name="skin", primitives=[pygltflib.Primitive(
            attributes=pygltflib.Attributes(POSITION=0, JOINTS_0=1, WEIGHTS_0=2), indices=3, mode=pygltflib.TRIANGLES)])],
        skins=[pygltflib.Skin(name="skin", joints=list(range(len(joint_nodes))), inverseBindMatrices=4)],
        accessors=acc,
        bufferViews=views,
        buffers=[pygltflib.Buffer(byteLength=len(blob))],
    )
    gltf.set_binary_blob(bytes(blob))
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    gltf.save_binary(str(out_glb))
    return {"verts": len(verts), "tris": len(faces), "bytes": out_glb.stat().st_size}


def build_all_assets(out_dir: Path = Path("assets"), skins: bool = True) -> dict:
    """Build the gitignored skeleton.glb and, with `skins`, rewrite every committed body skin GLB."""
    myo = MyoBody()
    out_dir.mkdir(parents=True, exist_ok=True)
    glb_stats = build_skeleton_glb(myo, out_dir / "skeleton.glb")
    for body_npz in sorted((out_dir / "bodies").glob("*.npz")) if skins else ():
        build_skin_glb(MyoBody(body_npz.stem), body_npz.with_suffix(".glb"))
    return {**glb_stats, "muscles": len(myo.muscle_meta), "massKg": round(myo.total_mass_kg, 2)}
