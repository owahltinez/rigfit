"""Content-addressed solve cache in ~/.cache/rigfit/solved (respecting $XDG_CACHE_HOME)."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import qpsolvers
import scipy

from rigfit.body_shape import BODIES_DIR
from rigfit.recipes import ExerciseRecipe
from rigfit.stances import STANCES

PKG_DIR = Path(__file__).resolve().parent
MAX_SOLVE_CACHE_FILES = 1200
_IGNORED_FILES = frozenset({"cli.py", "build_assets.py", "body_build.py"})


def cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "rigfit"


@functools.cache
def solver_code_hash() -> str:
    """Hash of all solver/engine Python modules and physics library versions."""
    h = hashlib.sha256()
    mm_ver = importlib.metadata.version("musclemimic-models")
    daqp_ver = importlib.metadata.version("daqp")
    h.update(
        f"mj={mujoco.__version__};mm={mm_ver};np={np.__version__};sp={scipy.__version__};qp={qpsolvers.__version__};daqp={daqp_ver}\n".encode()
    )
    for p in sorted(PKG_DIR.glob("*.py")):
        if p.name in _IGNORED_FILES:
            continue
        h.update(p.name.encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


@functools.cache
def body_asset_hash(body: str) -> str:
    return hashlib.sha256((BODIES_DIR / f"{body}.npz").read_bytes()).hexdigest()


def solve_cache_key(recipe: ExerciseRecipe, body: str, draft: bool = False) -> str:
    """Deterministic content key covering solver code, body asset, recipe, stance, and draft flag."""
    payload = {
        "code": solver_code_hash(),
        "body": body_asset_hash(body),
        "draft": draft,
        "recipe": dataclasses.asdict(recipe),
        "stance": dataclasses.asdict(STANCES[recipe.stance]),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def read_cached_solve(key: str) -> bytes | None:
    p = cache_dir() / "solved" / f"{key}.json"
    if not p.exists():
        return None
    try:
        data = p.read_bytes()
    except OSError:
        return None
    try:
        os.utime(p, None)
    except OSError:
        pass
    return data


def write_cached_solve(key: str, raw: bytes) -> None:
    solved_dir = cache_dir() / "solved"
    solved_dir.mkdir(parents=True, exist_ok=True)
    target = solved_dir / f"{key}.json"
    tmp = solved_dir / f".{key}.{os.getpid()}.tmp"
    tmp.write_bytes(raw)
    os.replace(tmp, target)


def prune_solve_cache(max_files: int = MAX_SOLVE_CACHE_FILES) -> None:
    solved_dir = cache_dir() / "solved"
    if not solved_dir.exists():
        return
    for stale_tmp in solved_dir.glob("*.tmp"):
        try:
            stale_tmp.unlink()
        except OSError:
            pass
    files = list(solved_dir.glob("*.json"))
    if len(files) <= max_files:
        return
    with_mtime: list[tuple[float, Path]] = []
    for f in files:
        try:
            with_mtime.append((f.stat().st_mtime, f))
        except OSError:
            pass
    with_mtime.sort()
    for _, old in with_mtime[: max(0, len(with_mtime) - max_files)]:
        try:
            old.unlink()
        except OSError:
            pass
