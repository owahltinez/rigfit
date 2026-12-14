"""CLI entrypoints for rigfit musculoskeletal asset export, recipe solving, and cataloging."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import click

from rigfit.biomechanics import frame_clips
from rigfit.body_build import PRESETS, REFERENCE_PHENOTYPE, build_body
from rigfit.body_shape import BODIES_DIR, DEFAULT_BODY
from rigfit.build_assets import build_all_assets, build_skin_glb
from rigfit.cache import (
    prune_solve_cache,
    read_cached_solve,
    solve_cache_key,
    write_cached_solve,
)
from rigfit.catalog import SHIPPED, all_recipes, get_recipes
from rigfit.engine import simulate_recipe
from rigfit.musculoskeletal import MyoBody
from rigfit.recipes import ExerciseRecipe
from rigfit.solved_checks import check_solved
from rigfit.stances import STANCES

_WORKER_MYO: MyoBody | None = None


def _solve_one_worker(
    recipe: ExerciseRecipe,
    out_dir: Path,
    body: str = DEFAULT_BODY,
    draft: bool = False,
    cache_key: str | None = None,
) -> tuple[str, dict[str, Any]]:
    global _WORKER_MYO
    if _WORKER_MYO is None or _WORKER_MYO.shape.name != body:
        _WORKER_MYO = MyoBody(body)
    solved = simulate_recipe(recipe, _WORKER_MYO, draft=draft)
    raw = (json.dumps(solved, indent=None) + "\n").encode("utf-8")
    (out_dir / f"{recipe.id}.json").write_bytes(raw)
    if cache_key is not None:
        write_cached_solve(cache_key, raw)
    return recipe.id, solved


def _solve_priority(recipe: ExerciseRecipe) -> tuple[int, float, int, int]:
    """Longest-processing-time-first sort key to avoid tail stragglers across worker cores."""
    stance = STANCES[recipe.stance]
    return (
        1 if recipe.motion.mode == "bench_touch" else 0,
        recipe.motion.duration_s,
        1 if any("adjustAxis" in p for p in stance.static_props) else 0,
        1 if recipe.implement.kind in ("barbell", "machine") else 0,
    )


def _bun_exe() -> str:
    if found := shutil.which("bun"):
        return found
    fallback = Path.home() / ".bun" / "bin" / "bun"
    return str(fallback) if fallback.exists() else "bun"


@click.group()
def cli() -> None:
    """rigfit: MyoFullBody musculoskeletal forward-dynamics weightlifting simulator."""


def _available_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return os.cpu_count() or 1


def _solve(
    recipes: list[ExerciseRecipe],
    out_dir: Path,
    workers: int,
    body: str,
    draft: bool = False,
    use_cache: bool = True,
    on_ready: Callable[[str, dict[str, Any], Path], None] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    results: list[tuple[str, dict[str, Any]]] = []
    misses: list[tuple[ExerciseRecipe, str | None]] = []

    for r in recipes:
        key = solve_cache_key(r, body, draft=draft) if use_cache else None
        if key is not None and (cached := read_cached_solve(key)) is not None:
            dest = out_dir / f"{r.id}.json"
            dest.write_bytes(cached)
            solved = json.loads(cached.decode("utf-8"))
            results.append((r.id, solved))
            if on_ready is not None:
                on_ready(r.id, solved, dest)
        else:
            misses.append((r, key))

    if not misses:
        return results

    misses.sort(key=lambda item: _solve_priority(item[0]), reverse=True)
    n_workers = workers if workers > 0 else min(_available_cpus(), len(misses))
    if n_workers <= 1:
        for r, key in misses:
            rid, solved = _solve_one_worker(r, out_dir, body, draft, key)
            results.append((rid, solved))
            if on_ready is not None:
                on_ready(rid, solved, out_dir / f"{rid}.json")
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_solve_one_worker, r, out_dir, body, draft, key) for r, key in misses]
            for fut in as_completed(futs):
                rid, solved = fut.result()
                results.append((rid, solved))
                if on_ready is not None:
                    on_ready(rid, solved, out_dir / f"{rid}.json")
    if use_cache:
        prune_solve_cache()
    return results


def _bodies() -> list[str]:
    return sorted(p.stem for p in BODIES_DIR.glob("*.npz"))


@cli.command("build-assets", hidden=True)
@click.option("--out-dir", type=click.Path(path_type=Path), default=Path("assets"))
@click.option("--skins/--no-skins", default=True, help="Also rewrite the committed body skin GLBs.")
def cmd_build_assets(out_dir: Path, skins: bool) -> None:
    stats = build_all_assets(out_dir=out_dir, skins=skins)
    click.echo(
        f"Built {stats['boneNodes']} bone nodes ({stats['verts']} verts, {stats['tris']} tris, "
        f"{stats['bytes'] / 1e6:.2f} MB), {stats['muscles']} Hill-type muscles ({stats['massKg']} kg)"
    )


@cli.command("build-body", hidden=True)
@click.argument("name")
@click.option("--preset", default=None, help=f"Start from a preset: {', '.join(PRESETS)} (default: NAME if it is one).")
@click.option("--set", "values", multiple=True, metavar="KEY=VALUE",
              help="Anny phenotype (gender, age, muscle, weight, height, proportions in [0, 1]) or local change "
                   "(e.g. stomach-pregnant-incr in [-1, 1]).")
def cmd_build_body(name: str, preset: str | None, values: tuple[str, ...]) -> None:
    """Build assets/bodies/NAME.npz and .glb from an Anny body (needs the 'body' extra: uv sync --extra body)."""
    base = PRESETS.get(preset or name, {})
    phenotype, local = dict(base.get("phenotype", {})), dict(base.get("local_changes", {}))
    for kv in values:
        key, _, val = kv.partition("=")
        (phenotype if key in REFERENCE_PHENOTYPE else local)[key] = float(val)
    shape = build_body(name, phenotype, local)
    myo = MyoBody(shape)  # fits and caches the grips
    shape.save(BODIES_DIR / f"{name}.npz")
    build_skin_glb(MyoBody(name), BODIES_DIR / f"{name}.glb")
    m = shape.meta
    click.echo(f"{name}: {m['statureM']:.2f} m, {m['massKg']:.1f} kg, {len(myo.skin.faces)} skin triangles")


@cli.command("list")
@click.option("--only", default="", help="Optional comma-separated id/category filter.")
def cmd_list(only: str) -> None:
    """List exercise ids (ezworkout id + equipment) and the bodies they can be rendered on."""
    recipes = get_recipes(only)
    for r in recipes:
        click.echo(f"{r.id:42s} {'shipped' if r.id in SHIPPED else '':8s} {r.category:12s} {r.implement.kind}:{r.implement.mass_kg:g}kg")
    click.echo(f"Total: {len(recipes)} / {len(all_recipes())} recipes, {len(SHIPPED)} shipped")
    click.echo(f"Bodies: {', '.join(_bodies())} ({DEFAULT_BODY} is the only one every exercise is verified on)")


def _stop_proc(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    if proc.stdin and not proc.stdin.closed:
        proc.stdin.close()
    if proc.poll() is not None:
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.terminate()
        proc.wait()


@cli.command("render")
@click.argument("ids", nargs=-1)
@click.option("--out", "out_dir", type=click.Path(path_type=Path), default=Path("out"), help="Directory for <id>.png (or frames/<id>.webp with --frames).")
@click.option("--body", default=DEFAULT_BODY, help="Body from `rigfit list`.")
@click.option("--style", type=click.Choice(["xray", "skin"]), default="xray")
@click.option("--frames", is_flag=True, help="Render 5-frame animated WebP strips into OUT/frames/<id>.webp.")
@click.option("--draft", is_flag=True, help="Fast preview: skip mid-rep biomechanics/checks and 2x supersampling.")
@click.option("--no-cache", is_flag=True, help="Bypass ~/.cache/rigfit solve and render caches.")
def cmd_render(ids: tuple[str, ...], out_dir: Path, body: str, style: str, frames: bool, draft: bool, no_cache: bool) -> None:
    """Solve and render IDS (default: the shipped ones) as OUT/<id>.png or OUT/frames/<id>.webp, ezworkout's naming."""
    if body not in _bodies():
        raise click.BadParameter(f"{body!r} is not one of {', '.join(_bodies())}", param_hint="--body")
    by_id = {r.id: r for r in all_recipes()}
    if unknown := [i for i in ids if i not in by_id]:
        raise click.BadParameter(f"unknown exercise(s) {', '.join(unknown)}; see `rigfit list`", param_hint="IDS")
    recipes = [by_id[i] for i in (dict.fromkeys(ids) if ids else SHIPPED)]
    repo_root = Path(__file__).resolve().parent.parent
    if not (repo_root / "assets" / "skeleton.glb").exists():
        build_all_assets(out_dir=repo_root / "assets", skins=False)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_solved = Path(tmp) / "solved"
        tmp_out = Path(tmp) / "out"
        tmp_solved.mkdir()
        tmp_out.mkdir()
        cmd = [
            _bun_exe(), "run", "src/render.ts", "--stream",
            "--out", str(tmp_out), "--style", style, "--expected", str(len(recipes)),
        ]
        if frames:
            cmd.append("--frames")
        if draft:
            cmd.append("--draft")
        if no_cache:
            cmd.append("--no-cache")
        render_proc: subprocess.Popen[str] | None = None
        failures: list[str] = []

        def on_ready(_rid: str, res: dict[str, Any], json_path: Path) -> None:
            nonlocal render_proc
            if not draft and (fail := check_solved(res)):
                failures.append(fail)
                _stop_proc(render_proc)
                return
            if failures:
                return
            if render_proc is None:
                render_proc = subprocess.Popen(cmd, cwd=repo_root, stdin=subprocess.PIPE, text=True)
            if render_proc.stdin is not None and render_proc.poll() is None:
                try:
                    render_proc.stdin.write(f"{json_path}\n")
                    render_proc.stdin.flush()
                except BrokenPipeError:
                    pass

        try:
            # An image ships only if its solve passes every check: no clips, slides, form or reach faults
            _solve(recipes, tmp_solved, 0, body, draft=draft, use_cache=not no_cache, on_ready=on_ready)
            if failures:
                _stop_proc(render_proc)
                raise click.ClickException("not rendered, failing checks:\n" + "\n".join(failures))
            if render_proc is not None:
                if render_proc.stdin:
                    render_proc.stdin.close()
                if (rc := render_proc.wait()) != 0:
                    raise subprocess.CalledProcessError(rc, cmd)
            if frames:
                dest_dir = out_dir / "frames"
                dest_dir.mkdir(parents=True, exist_ok=True)
                for webp in (tmp_out / "frames").glob("*.webp"):
                    shutil.move(str(webp), str(dest_dir / webp.name))
            else:
                out_dir.mkdir(parents=True, exist_ok=True)
                for png in tmp_out.glob("*.png"):
                    shutil.move(str(png), str(out_dir / png.name))
        except BaseException:
            _stop_proc(render_proc)
            raise


@cli.command("solve", hidden=True)
@click.option("--out-dir", type=click.Path(path_type=Path), default=Path("solved"))
@click.option("--only", default="", help="Optional comma-separated substring/category filter.")
@click.option("--workers", type=int, default=0, help="Parallel worker processes (default 0=one per CPU core).")
@click.option("--clean", is_flag=True, help="Remove stale solved JSON files not in current catalog.")
@click.option("--body", default=DEFAULT_BODY, help="Body asset name in assets/bodies (see build-body).")
@click.option("--no-cache", is_flag=True, help="Bypass ~/.cache/rigfit solve cache.")
def cmd_solve(out_dir: Path, only: str, workers: int, clean: bool, body: str, no_cache: bool) -> None:
    if body not in _bodies():
        raise click.BadParameter(f"{body!r} is not one of {', '.join(_bodies())}", param_hint="--body")
    out_dir.mkdir(parents=True, exist_ok=True)
    recipes = get_recipes(only)
    if not recipes:
        raise click.ClickException(f"No recipes matched filter: {only!r}")

    if clean and not only:
        valid_ids = {r.id for r in recipes}
        for stale in out_dir.glob("*.json"):
            if stale.stem not in valid_ids:
                stale.unlink()

    results = _solve(recipes, out_dir, workers, body, use_cache=not no_cache)

    clipped: list[str] = []
    for rid, solved in sorted(results, key=lambda x: x[0]):
        st = solved["trajectory"][0]
        en = solved["trajectory"][-1]
        b_st, b_en = st["biomechanics"], en["biomechanics"]
        sm = solved["simulationMetrics"]
        clips = sorted({c for fr in solved["trajectory"] for c in frame_clips(fr["biomechanics"]["collisionAudit"])})
        if clips:
            clipped.append(rid)
        top_en = ",".join(f"{g['group']}({int(g['peakActivation']*100)}%)" for g in b_en["topActivatedGroups"][:3])
        click.echo(
            f"{rid:42s} eq=({b_st['staticEquilibriumFeasible']},{b_en['staticEquilibriumFeasible']}) "
            f"vel=({sm['startHoldVelMs']:.3f},{sm['endHoldVelMs']:.3f}) "
            f"elb={st['jointAnglesDeg']['elbow_l']:4.0f}->{en['jointAnglesDeg']['elbow_l']:4.0f} "
            f"kn={st['jointAnglesDeg']['knee_l']:4.0f}->{en['jointAnglesDeg']['knee_l']:4.0f} "
            f"clips={clips} end=[{top_en}]"
        )
    if clipped:
        raise click.ClickException(f"Penetrations in {len(clipped)} exercise(s): {', '.join(clipped)}")


if __name__ == "__main__":
    cli()
