# ironmc-ab-initio

First-principles diagrammatic Monte Carlo for the LiF electron polaron, built on the [IronMC](https://github.com/samox73/ironmc) framework. The engine replaces the analytic Fröhlich vertex with electron–phonon matrix elements from DFPT + Wannier interpolation (Quantum ESPRESSO + EPW), compresses them by SVD into vertex tables on an n³ grid, and samples the zero-temperature imaginary-time Green's function with CPU and CUDA engines. The reproduction target is Luo, Park, Bernardi, Nat. Phys. 21, 1275 (2025).

Methodology, validation, and error budgets are in [`docs/latex/ab-initio-diagmc/`](docs/latex/ab-initio-diagmc/ab-initio-diagmc.tex); the implementation and results log is [`journal.md`](journal.md).

## Layout and the framework dependency

The framework must be checked out beside this repository:

```
repositories/
├── ironmc/             # framework (rmc-core, rmc-diagmc, rmc-frohlich, …)
└── ironmc-ab-initio/   # this repo; Cargo.toml path-depends on ../ironmc
```

`build.rs` embeds both commits in the binary, e.g. `655222999+ironmc-6f743f75f` (with `-dirty` for uncommitted changes), and every dump, checkpoint, and result JSON records it.

| Path | Contents |
|---|---|
| `src/`, `tests/`, `examples/` | the `rmc-ab-initio` crate |
| `configs/` | run configs, see [`configs/README.md`](configs/README.md) |
| `datasets/LiF/` | QE/EPW inputs, outputs, and vertex tables (large files gitignored), see [`datasets/LiF/README.md`](datasets/LiF/README.md) |
| `nu/ironmc/` | nushell CLI: runs, tables, dispersion sweeps, VSC-5 slurm dispatch, calculation tracker |
| `calcs/` | every calculation, inputs and outputs (`calc.yaml`, `config.yaml`, `jobs/`, `results/`); see [`docs/calculations.md`](docs/calculations.md) |
| `notebooks/` | analysis runbooks; Python environment in `pyproject.toml` (`uv sync`) |
| `docs/` | [`calculations.md`](docs/calculations.md) (workflow), `journal.md` (log), `latex/` (methodology note, glossary, symmetry-paths note) |
| `runs/` | results of calculations made before `calcs/` held outputs (gitignored) |

## Build and run

```nu
cargo build --release
cargo test --release --test datasets_lif        # dataset sanity
use nu/ironmc; ironmc configs list; ironmc results   # configs side by side; finished runs
```

GPU builds use `--features gpu-cuda` and their own target dir; the `ironmc gpu …` targets handle both.

## Error analysis

Every leg of every rank writes `diagnostics-rank{r}[-leg{k}].h5` next to its batch dump: a log-binned trace over all cycles (warmup included) and Flyvbjerg–Petersen blocking moments over the measured ones, per chain (GPU engine: the first 1024 chains per rank). `rmc-ab-initio export --out batches.h5 batches-rank*.bin` converts the batch dumps to HDF5. `notebooks/statistics.ipynb` reads both and gives a warmup verdict, split-R̂, blocking errors with autocorrelation times, and a cross-check against the batch jackknife.

```nu
uv sync; uv run jupyter lab notebooks/statistics.ipynb
```

For the one-screen verdict without the plots (estimates with chain-level errors, late − early drift, blocking against the jackknife, cycles still needed for a target error): `ironmc calc diagnostics <id> [--target <eV>]`, or `uv run python notebooks/runstats.py <results dir>`. The notebook is the same analysis (`notebooks/runstats.py`) plus plots. `ironmc calc list` shows the config each entry's `run` resolves to.

## Cluster workflow

Everything submitted to VSC-5 is a calculation: a directory `calcs/<group>/…/<name>/` with its `calc.yaml`, its own `config.yaml`, and its outputs (`jobs/`, `results/`). `ironmc calc new <id> --config <template> --run "ironmc cpu run 40"` creates one, `ironmc calc start <id>` submits it on the cluster (again = resume), and `ironmc calc list / show / note / close` do the bookkeeping. The config is checked before anything is queued and each job runs from its own copy of it. Code and `calcs/` move between the machines by git; `make download` fetches the big output files git ignores, and `make upload-epw` sends the EPW tensor. [`docs/calculations.md`](docs/calculations.md) describes all of it; `vsc5/README.md` covers the installation. On the cluster the two repositories sit at `$DATA/ironmc-ab-initio` and `$DATA/ironmc`.
