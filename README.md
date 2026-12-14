# rigfit

Physically simulated exercise visuals for [ezworkout](https://github.com/owahltinez/ezworkout): a MuJoCo
musculoskeletal body performs each exercise with hard form rules, exported as transparent 2-panel PNGs or 5-frame
WebP strips.

## Setup

Needs [uv](https://docs.astral.sh/uv/), [bun](https://bun.sh/) and Google Chrome.

```sh
uv sync && bun install
```

## Use

```sh
uv run rigfit list                                  # exercise ids and available bodies
uv run rigfit render                                # all exercises into out/<id>.png (800x600)
uv run rigfit render --frames                       # 5-frame WebP strips into out/frames/<id>.webp (2000x600)
uv run rigfit render squat_barbell --style skin     # one exercise, opaque skin instead of x-ray
uv run rigfit render --draft                        # fast preview: skips mid-rep checks and 2x supersampling
```

Assets are named `<exercise>_<equipment>[_<sorted_modifiers>].{png,webp}` using lowercase alphanumeric tokens
(`squat_barbell`, `legextension_leveragemachine_unilateral`, `glutebridge_bodyweight_bench_unilateral`), omitting
default modifiers so callers can derive any slug from the exercise name, equipment, and variant tags alone.

`render` builds `assets/skeleton.glb` automatically if missing, writes nothing if any exercise fails
`rigfit/solved_checks.py` (balance, clips, slides, grip, form and reach on every frame), and names the failures.
Solved trajectories and rendered images are content-addressed in `~/.cache/rigfit` (respecting `$XDG_CACHE_HOME`);
pass `--no-cache` to force a fresh solve/render.

- The exercise catalog is closed: each exercise lives in `rigfit/catalog` with its poses and form rules, and is tuned
  and verified against the solver. There is no user-facing exercise format.
- `default` is the verified body model shipped in `assets/bodies/default.{glb,npz}`.

## Development

```sh
uv run rigfit build-assets          # generate gitignored assets/skeleton.glb from musclemimic_models
uv run rigfit solve                 # solve the catalog into solved/ across all cores (hidden command)
bun run render                      # render solved/ into out/<id>.png
bun run render -- --frames          # render solved/ into out/frames/<id>.webp
bun run publish-pages -- --dry-run  # stage manifest.json + 5-frame WebPs for GitHub Pages
uv run pytest && bun test
uv run pytest -k <id>               # one exercise's float-noise check; tests run on every core (pytest-xdist)
```

`rigfit build-body NAME --set key=value` builds a custom body from an Anny phenotype (`uv sync --extra body`).

## License

[MIT](LICENSE). Musculoskeletal simulation models use [MuscleMimic](https://github.com/amathislab/musclemimic_models) /
OpenSim; default skin geometry uses [MakeHuman](http://www.makehumancommunity.org/) / MPFB2 (CC0) via
[Anny](https://github.com/naver/anny).
