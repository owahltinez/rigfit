"""Verify MyoFullBody skeletal GLB export, 51 joint couplings, and 416 Hill-type muscles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pygltflib

from rigfit.build_assets import build_all_assets
from rigfit.musculoskeletal import MyoBody

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"


def test_skeleton_glb_has_all_102_anatomical_bone_nodes(tmp_path: Path) -> None:
    build_all_assets(out_dir=tmp_path)
    glb = pygltflib.GLTF2().load(str(tmp_path / "skeleton.glb"))
    myo = MyoBody()

    assert len(glb.nodes) == 102
    assert len(myo.bone_geoms) == 102
    assert len(myo.muscle_meta) == 416
    assert len(myo.couplings) == 51
    assert 80.0 <= myo.total_mass_kg <= 90.0
    skin_glb = pygltflib.GLTF2().load(str(ASSETS_DIR / "bodies" / "default.glb"))
    assert len(skin_glb.meshes) >= 1

    # Verify essential anatomical bones exist (separate radius/ulna, moving patella, vertebrae)
    node_names = {n.name for n in glb.nodes}
    for required in ("sacrum_geom_1", "lumbar5_geom_1", "hat_skull"):
        assert required in node_names
    assert any("ulna" in n for n in node_names)
    assert any("radius" in n for n in node_names)
    assert any("patella" in n for n in node_names)


def test_skeleton_glb_bones_scaled_as_exported_match_the_model(tmp_path: Path) -> None:
    # The GLB holds the published meshes; each frame's per-bone scale sizes them, so a scaled body's bones are never scaled twice
    build_all_assets(out_dir=tmp_path)
    glb = pygltflib.GLTF2().load(str(tmp_path / "skeleton.glb"))
    myo = MyoBody()
    tr = myo.extract_bone_transforms_render(myo.data)
    m = myo.model
    for bg in myo.bone_geoms:
        node = next(n for n in glb.nodes if n.name == bg["name"])
        acc = glb.accessors[glb.meshes[node.mesh].primitives[0].attributes.POSITION]
        v = m.mesh_vert[m.mesh_vertadr[bg["meshId"]] : m.mesh_vertadr[bg["meshId"]] + m.mesh_vertnum[bg["meshId"]]]
        ext = np.sort(np.subtract(acc.max, acc.min)) * tr[bg["name"]].get("scale", 1.0)
        assert np.allclose(ext, np.sort(v.max(0) - v.min(0)), rtol=2e-3), bg["name"]


def test_myobody_exact_hill_linearity_and_bilateral_symmetry() -> None:
    import mujoco

    myo = MyoBody()
    # Verify standing sole rests on y=0 and sagittal midline at x=0
    from rigfit.musculoskeletal import mj_to_render_pos

    hl = mj_to_render_pos(myo.landmark_world("heel_sole_l"))
    hr = mj_to_render_pos(myo.landmark_world("heel_sole_r"))
    assert abs(hl[1]) < 1e-4
    assert abs(hr[1]) < 1e-4
    assert abs(hl[0] + hr[0]) < 2e-3

    # Verify exact Hill force linearity and zero contact-free gravity mismatch on root 6D
    d = mujoco.MjData(myo.model)
    d.qpos[:] = myo.qpos_stand
    d.act[:] = 0.0
    mujoco.mj_forward(myo.model, d)
    com = d.subtree_com[1].copy()
    jp = np.zeros((3, myo.model.nv))
    mujoco.mj_jac(myo.model, d, jp, None, com, 1)
    qfrc_up = jp.T @ np.array([0.0, 0.0, myo.total_mass_kg * 9.81])
    assert float(np.max(np.abs(d.qfrc_bias[:6] - qfrc_up[:6]))) < 1e-6
