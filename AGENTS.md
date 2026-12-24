# Agent Instructions

## Repo Map

This repository is the ab-initio LiF polaron engine (`rmc-ab-initio`) plus its research artifacts. It builds on the IronMC framework, a public repository checked out beside this one as `../ironmc`. `Cargo.toml` reaches `rmc-core`, `rmc-diagmc`, and `rmc-frohlich` there through path dependencies, and `build.rs` embeds both repositories' commits in the binary (`<this>[-dirty]+ironmc-<framework>[-dirty]`).

- `src/`, `tests/`, `examples/`, `build.rs` - the `rmc-ab-initio` crate (CPU slotmap, batched flat, and CubeCL GPU engines; vertex tables; EPW readers).
- `configs/` - run config templates (`lif-slotmap`, `lif-flat`, `lif-gpu`), see `configs/README.md`. Configs are YAML; unknown keys are an error.
- `datasets/LiF/` - QE/EPW inputs and outputs, and the vertex tables (`*.rmcvtab`, gitignored).
- `nu/ironmc` - nushell CLI: run targets (`cpu`/`gpu run`), tables, dispersion sweeps, the calculation tracker (`calc`), and the slurm engine behind it.
- `calcs/` - every calculation, inputs and outputs: `calcs/<group>/…/<name>/` with `calc.yaml`, `config.yaml`, `jobs/<stamp>/` and `results/`. Tracked in git except the big outputs (`*.h5`, `*.bin`, `*.out`). Everything submitted to the cluster is a calculation (`ironmc calc new` / `calc start`). Read [docs/calculations.md](docs/calculations.md) before touching calculations, configs, submission, or the cluster workflow.
- `runs/` (gitignored) - results of calculations made before `calcs/` held outputs (index: `runs/calcs.yaml`). Nothing writes there.
- `notebooks/` - analysis runbooks (E₀ extrapolation, dispersion/mass, run statistics); their Python environment is `pyproject.toml` + `uv.lock` (`uv sync`, `uv run …`).
- `docs/` - `calculations.md` (the calculation workflow), `journal.md` (implementation and results log), `latex/` (methodology notes, glossary, symmetry-paths note; one directory per document).
- `vsc5/` - cluster installation.
- `replica/` - the same for the group's cluster `replica`: environment, setup, queue script (docs/calculations.md, "The cluster `replica`").

## Framework changes

Changes to `rmc-core`/`rmc-diagmc`/`rmc-frohlich` belong in the `../ironmc` repository. Commit them there, keeping ab-initio specifics (LiF, datasets, cluster workflow) out of that repo's code and docs, since it is public. A binary built against a dirty framework checkout records `-dirty` for it.

Before planning or implementing any new feature or change, decide explicitly whether it belongs in `../ironmc` instead of here, and say which in the plan. It belongs in the framework if it works on framework types and nothing ab-initio, for example statistics and error analysis (`rmc-stats`), measurement and estimator logic (`rmc-diagmc`), the MC driver and its hooks (`rmc-core`), or generic IO (`rmc-io`). It stays here if it needs the ab-initio model, vertex tables, EPW data, the flat or GPU engines, the rank-dump/checkpoint formats, configs, or the cluster workflow. When a feature spans both, put the generic part in the framework and the wiring here. A framework feature should come with a test on a framework model (e.g. Fröhlich), so it is checked where it lives.

## Build & Test

- Never run the full test suite yourself. When full-suite verification is needed, give the user the exact `rtk cargo test --release` command and wait for their results.
- The debug profile is off limits by default. Run Cargo builds, checks, tests, and applications with `--release`. Use debug only after a concrete problem requires it, and state that reason first.
- Run only the smallest relevant release-mode test/check target yourself.
- gpu-cuda builds use their own target dir (`target-cuda/`, `CUDA_TARGET_DIR` in `nu/ironmc/common.nu`); never build the gpu-cuda feature set into `target/`.

## VSC-5 devel QoS — do not underestimate it

Both devel QoS are full production nodes, only walltime-capped (10 min). Measured: one zen3_0512_devel node builds the n=65 rmcvtab table in 5m21s.

- `zen3_0512_devel`: 5 nodes, each 128 cores + 512 GB RAM.
- `zen3_0512_a100x2_devel`: 2 nodes, each 512 GB RAM + 2× A100 (4 GPUs total).

Sizing that fits comfortably on one 512 GB node is devel-viable if it finishes (or checkpoints) within 10 minutes — don't route work to the normal QoS queue just because it "sounds big". On the cluster this repo lives at `$DATA/ironmc-ab-initio`, next to the framework at `$DATA/ironmc`.

## Shell

Prefix shell commands with `rtk`.

Examples:

```bash
rtk git status
rtk cargo test --release --test datasets_lif
```

## Benchmarks and cluster jobs

Do not run benchmarks or submit cluster jobs yourself. Benchmark commands may require `sudo` to isolate a CPU core. When benchmark or cluster verification is needed, tell the user exactly which command to run and wait for their results.

Instructions for the user must be unambiguous: a numbered list of steps, each stating the machine (local or cluster login node), the exact command to paste, and what marks the step as finished. Never refer to a step by description only ("after a GPU submit", "rebuild the binary", "the way you ran it before") — write the command out again.

## Conventions

- Plan files live in `plans/{open,active,done}/*.md` (gitignored, local), sorted by status: `open` = not started, `active` = partly done, `done` = implemented.
- Prefer existing `type: summary` commit subjects such as `feat:`, `fix:`, `chore:`, `refactor:`, and `docs:`.
- Document implementation chunks in docs/journal.md and physics notes and methodology in the LaTeX notes under ./docs/latex/, one standalone document per directory (`<name>/<name>.tex`): `ab-initio-diagmc` (scope, goals, validation stages, data-preparation pitfalls), `discretization` (grid ladder, thermodynamic limit), `performance` (vertex table layout, CPU engine speed), `gpu-sampling` (GPU engine), `error-analysis` (warmup, blocking, R-hat), `estimators` (energy estimator, dispersion and mass, AHC). The notes must not `\ref` each other; refer to another note by name. A topic that fits none of them gets a new directory.
- Project terminology is defined in ./docs/latex/glossary/glossary.tex — keep it current when new terms appear.
- docs/calculations.md describes the calculation machinery as it is. Keep it current with every change to it, and keep history out of it (history goes in docs/journal.md).
- Do not put plan checkpoint names (A1, B3, etc.) anywhere else. Plan files are ephemeral and may not exist at a later point.
- NEVER edit notes.md. It is my personal notebook for keeping track of work.
