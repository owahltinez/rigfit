"""Modular ezworkout-compatible exercise catalog built from composable MovementTemplates."""

from __future__ import annotations

from rigfit.catalog.arms import ARM_TEMPLATES
from rigfit.catalog.back import BACK_TEMPLATES
from rigfit.catalog.cables_bands import CABLE_BAND_TEMPLATES
from rigfit.catalog.chest import CHEST_TEMPLATES
from rigfit.catalog.conditioning import CONDITIONING_TEMPLATES
from rigfit.catalog.core import CORE_TEMPLATES
from rigfit.catalog.hinge_glutes import HINGE_GLUTE_TEMPLATES
from rigfit.catalog.machines import MACHINE_TEMPLATES
from rigfit.catalog.shoulders import SHOULDER_TEMPLATES
from rigfit.catalog.squats import SQUAT_TEMPLATES
from rigfit.catalog.unilateral import build_unilateral_templates
from rigfit.recipes import ExerciseRecipe, MovementTemplate

TEMPLATES: list[MovementTemplate] = [
    *SQUAT_TEMPLATES,
    *HINGE_GLUTE_TEMPLATES,
    *CHEST_TEMPLATES,
    *SHOULDER_TEMPLATES,
    *BACK_TEMPLATES,
    *ARM_TEMPLATES,
    *CORE_TEMPLATES,
    *CABLE_BAND_TEMPLATES,
    *MACHINE_TEMPLATES,
    *CONDITIONING_TEMPLATES,
]
TEMPLATES.extend(build_unilateral_templates(TEMPLATES))


def all_recipes() -> list[ExerciseRecipe]:
    """Expand every declarative MovementTemplate into validated unique ExerciseRecipes."""
    recipes: list[ExerciseRecipe] = []
    seen: set[str] = set()
    for tmpl in TEMPLATES:
        for rec in tmpl.expand():
            if rec.id in seen:
                raise ValueError(f"Duplicate recipe id: {rec.id}")
            seen.add(rec.id)
            recipes.append(rec)
    return recipes


SHIPPED: tuple[str, ...] = tuple(r.id for r in all_recipes())


def get_recipes(pattern: str = "") -> list[ExerciseRecipe]:
    """Filter recipes by comma-separated substring tokens matching id or category."""
    all_r = all_recipes()
    if not pattern:
        return all_r
    toks = [t.strip().lower() for t in pattern.split(",") if t.strip()]
    return [r for r in all_r if any(tok in r.id or tok in r.category for tok in toks)]
