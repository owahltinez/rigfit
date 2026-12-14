"""Unit tests for canonical recipe slugging, unilateral derivation, and unilateral machine loads."""

from __future__ import annotations

from rigfit.catalog import all_recipes
from rigfit.recipes import ImplementSpec, recipe_slug
from rigfit.sim_world import machine_loads


def test_recipe_slug_is_order_independent_and_normalized() -> None:
    assert recipe_slug("Leg Extension", "leverage machine") == "legextension_leveragemachine"
    assert recipe_slug("Leg Extension", "leverage machine", ("unilateral",)) == "legextension_leveragemachine_unilateral"
    assert recipe_slug("Glute Bridge", "bodyweight", ("unilateral", "bench")) == "glutebridge_bodyweight_bench_unilateral"
    assert recipe_slug("Glute Bridge", "bodyweight", ("bench", "unilateral", "Bench")) == "glutebridge_bodyweight_bench_unilateral"
    assert recipe_slug("Bench Press", "barbell", ("close-grip", "", "unilateral")) == "benchpress_barbell_closegrip_unilateral"


def test_catalog_ids_match_recipe_slug_with_no_legacy_unilateral_prefixes() -> None:
    recipes = all_recipes()
    for r in recipes:
        assert r.id == recipe_slug(r.ez_id, r.equipment, r.modifiers)
        assert not r.id.startswith(("singleleg", "isolateral"))
        assert "onearm" not in r.id


def test_machine_loads_respect_unilateral_sides() -> None:
    bi = machine_loads(ImplementSpec(kind="machine", machine_kind="leg_extension", mass_kg=20.0, load_target="shins", sides="both"))
    uni = machine_loads(ImplementSpec(kind="machine", machine_kind="leg_extension", mass_kg=20.0, load_target="shins", sides="right"))
    assert [n for n, _, _ in bi] == ["shin_low_l", "shin_low_r"]
    assert [n for n, _, _ in uni] == ["shin_low_r"]
    assert abs(uni[0][1] - 2.0 * bi[0][1]) < 1e-6

    feet_uni = machine_loads(ImplementSpec(kind="machine", machine_kind="leg_press", mass_kg=20.0, load_target="feet", sides="right"))
    assert [n for n, _, _ in feet_uni] == ["heel_sole_r", "ball_sole_r"]
    calf_uni = machine_loads(ImplementSpec(kind="machine", machine_kind="seated_calf", mass_kg=20.0, load_target="knees", sides="right"))
    assert [n for n, _, _ in calf_uni] == ["knee_front_r"]
