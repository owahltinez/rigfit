"""A solve must not hinge on float noise: CI (Linux x86) and macOS arm64 have to agree, and the images reproduce."""

from __future__ import annotations

import dataclasses
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from rigfit.catalog import SHIPPED, all_recipes
from rigfit.engine import simulate_recipe
from rigfit.musculoskeletal import MyoBody
from rigfit.recipes import ExerciseRecipe
from rigfit.solved_checks import check_solved
from rigfit.wbc import WholeBodyController

# Rounding-level nudges and larger ones, either way: none may tip a solve onto another branch
NUDGES = (1e-12, -1e-12, 1e-4, -1e-4)
ANGLE_TOL_DEG = 0.2  # how far a joint angle or the form excess may move: macOS arm64 noise reaches 0.11 deg, a branch flip moves degrees

_MYO: MyoBody | None = None
_RECIPES: dict[str, ExerciseRecipe] | None = None


def _recipe(rid: str) -> ExerciseRecipe:
    global _RECIPES
    if _RECIPES is None:
        _RECIPES = {r.id: r for r in all_recipes()}
    return _RECIPES[rid]


def _nudged(recipe: ExerciseRecipe, eps: float) -> ExerciseRecipe:
    """The recipe with its load scaled by 1 + eps, or for a bodyweight one its authored start angles."""
    if recipe.implement.mass_kg > 0.0:
        return dataclasses.replace(recipe, implement=dataclasses.replace(recipe.implement, mass_kg=recipe.implement.mass_kg * (1.0 + eps)))
    pose = recipe.start_pose
    return dataclasses.replace(recipe, start_pose=dataclasses.replace(pose, joints={k: v * (1.0 + eps) for k, v in pose.joints.items()}))


def _solve_with(rid: str, eps: float, myo: MyoBody) -> tuple[str | None, np.ndarray, float]:
    res = simulate_recipe(_nudged(_recipe(rid), eps), myo)
    angles = np.array([list(fr["jointAnglesDeg"].values()) for fr in res["trajectory"]])
    return check_solved(res), angles, res["simulationMetrics"]["maxFormExcessDeg"]


def _solve(job: tuple[str, float]) -> tuple[str | None, np.ndarray, float]:
    global _MYO
    _MYO = _MYO or MyoBody()
    return _solve_with(job[0], job[1], _MYO)


def _solve_nudged(ids: list[str]) -> dict[tuple[str, float], tuple[str | None, np.ndarray, float]]:
    jobs = [(rid, eps) for rid in ids for eps in NUDGES]
    with ProcessPoolExecutor() as pool:
        return dict(zip(jobs, pool.map(_solve, jobs), strict=True))


def test_controller_contacts_do_not_hinge_on_their_listed_order() -> None:
    """One geom pair's contacts come in an order float noise can flip: the controller keeps the same one either way."""
    # A small tilted box's four corners touch the floor in one 2.5 cm cell, of which the controller keeps one
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="plane" size="1 1 0.1"/><body pos="0 0 0.0075" euler="3 5 0"><freejoint/>'
        '<geom type="box" size="0.008 0.008 0.008" margin="0.01"/></body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ctrl = SimpleNamespace(world=SimpleNamespace(model=model, data=data, world_anchor_sites=[], has_barbell=False))

    def kept() -> list[list[float]]:
        return [pos.tolist() for _, pos, _, _ in WholeBodyController._collect_active_contacts(ctrl, ())[0]]

    assert data.ncon == 4
    first = kept()
    for field in ("pos", "frame", "dist"):
        arr = getattr(data.contact, field)
        arr[:] = arr[::-1].copy()
    assert kept() == first


# One test per exercise, so `-k <id>` checks just it and pytest-xdist spreads the catalog over cores and CI shards
@pytest.mark.parametrize("rid", SHIPPED)
def test_shipped_solves_do_not_hinge_on_float_noise(myo_body: MyoBody, rid: str) -> None:
    out = {eps: _solve_with(rid, eps, myo_body) for eps in NUDGES}
    _, angles0, form0 = out[NUDGES[0]]
    for eps in NUDGES:
        failure, angles, form = out[eps]
        assert failure is None, f"nudged by {eps:g}: {failure}"
        moved = float(np.abs(angles - angles0).max())
        assert moved <= ANGLE_TOL_DEG, f"{rid} nudged by {eps:g} moves a joint {moved:.2f} deg"
        assert abs(form - form0) <= ANGLE_TOL_DEG, f"{rid} nudged by {eps:g} moves its form excess {form0:.2f} -> {form:.2f} deg"


@pytest.mark.slow
def test_catalog_solves_pass_their_checks_when_nudged() -> None:
    failures = [f"{rid} nudged by {eps:g}: {f}" for (rid, eps), (f, _, _) in _solve_nudged([r.id for r in all_recipes()]).items() if f]
    assert not failures, "\n".join(failures)
