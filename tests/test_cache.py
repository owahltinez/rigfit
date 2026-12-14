"""Tests for content-addressed solve caching, pruning, and atomic CLI render behavior."""

from __future__ import annotations

import dataclasses
import os
import shutil
import time
from pathlib import Path

from click.testing import CliRunner

from rigfit import cache
from rigfit.catalog import all_recipes
from rigfit.cli import cli


def test_cache_dir_respects_xdg(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert cache.cache_dir() == tmp_path / "rigfit"


def test_solve_cache_key_changes_with_recipe_body_and_draft(monkeypatch) -> None:
    rec = next(r for r in all_recipes() if r.id == "squat_barbell")
    k_base = cache.solve_cache_key(rec, "default", draft=False)
    k_draft = cache.solve_cache_key(rec, "default", draft=True)
    monkeypatch.setattr(cache, "body_asset_hash", lambda b: "alt" if b == "alt" else "base")
    k_body = cache.solve_cache_key(rec, "alt", draft=False)
    tweaked = dataclasses.replace(rec, implement=dataclasses.replace(rec.implement, mass_kg=rec.implement.mass_kg + 1.0))
    k_tweaked = cache.solve_cache_key(tweaked, "default", draft=False)
    assert len({k_base, k_draft, k_body, k_tweaked}) == 4
    assert cache.solve_cache_key(rec, "default", draft=False) == cache.solve_cache_key(rec, "default", draft=False)


def test_solve_cache_roundtrip_and_lru_prune(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert cache.read_cached_solve("missing") is None

    for i in range(5):
        cache.write_cached_solve(f"k{i}", f'{{"i":{i}}}\n'.encode())
        p = tmp_path / "rigfit" / "solved" / f"k{i}.json"
        t = time.time() - 100 + i * 10
        os.utime(p, (t, t))

    # Reading k0 bumps its mtime so k1 becomes the oldest evicted entry
    assert cache.read_cached_solve("k0") == b'{"i":0}\n'
    cache.prune_solve_cache(max_files=3)
    remaining = {p.stem for p in (tmp_path / "rigfit" / "solved").glob("*.json")}
    assert remaining == {"k0", "k3", "k4"}


# Stands in for _solve: one failing result without running MuJoCo or Chrome
def fake_solve(recipes, out, workers, body, draft=False, use_cache=True, on_ready=None):
    p = out / f"{recipes[0].id}.json"
    res = {"id": recipes[0].id, "version": 0}
    p.write_text('{"id":"squat_barbell","version":0}\n', encoding="utf-8")
    if on_ready:
        on_ready(recipes[0].id, res, p)
    return [(recipes[0].id, res)]


def test_render_writes_nothing_when_checks_fail(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    out_dir = tmp_path / "out"
    monkeypatch.setattr("rigfit.cli._solve", fake_solve)
    monkeypatch.setattr("rigfit.cli._bun_exe", lambda: "nonexistent-bun-binary")
    res = CliRunner().invoke(cli, ["render", "squat_barbell", "--out", str(out_dir), "--no-cache"])
    assert res.exit_code != 0
    assert "failing checks" in res.output
    assert not out_dir.exists() or not list(out_dir.glob("*.png"))


def test_render_builds_a_missing_skeleton_without_rewriting_committed_skins(monkeypatch, tmp_path: Path) -> None:
    # A fresh clone: committed body skins, no gitignored skeleton.glb
    root = tmp_path / "repo"
    bodies = root / "assets" / "bodies"
    bodies.mkdir(parents=True)
    shutil.copy(cache.BODIES_DIR / "default.npz", bodies / "default.npz")
    (bodies / "default.glb").write_bytes(b"committed skin")
    monkeypatch.setattr("rigfit.cli.__file__", str(root / "rigfit" / "cli.py"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr("rigfit.cli._solve", fake_solve)
    monkeypatch.setattr("rigfit.cli._bun_exe", lambda: "nonexistent-bun-binary")
    CliRunner().invoke(cli, ["render", "squat_barbell", "--out", str(tmp_path / "out"), "--no-cache"])
    assert (root / "assets" / "skeleton.glb").exists()
    assert (bodies / "default.glb").read_bytes() == b"committed skin"
