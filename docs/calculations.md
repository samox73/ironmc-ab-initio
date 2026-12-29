# Calculations

Everything that is submitted to the cluster is a calculation. A calculation is one directory under `calcs/` that holds its inputs and its outputs, and `ironmc calc` is the only interface to it.

## Layout

```
calcs/<group>/…/<name>/
  calc.yaml       why it exists, how it is submitted, what it concluded
  config.yaml     its run config (run targets only)
  jobs/<stamp>/   one directory per submission
    job.sh, task.sh     the batch script(s)
    config.yaml         the config this submission runs
    submission.json     job id, time, code commit, dirty flag, config sha256, body, array points
    job-<id>.out        log (gitignored)
  results/        what the jobs produce
    merged.json, run-metadata.json, result-rank<r>-leg<l>.json
    batches.h5, diagnostics-rank<r>-leg<l>.h5      (gitignored)
    batches-rank<r>-leg<l>.bin, checkpoint-rank<r>.bin, blocking-rank<r>.bin   (gitignored, stay on the cluster)
```

The id is the path with dots: `guards.n40-free` is `calcs/guards/n40-free`. Groups nest to any depth (`e0-fit.tau240.n80`). A directory is either a group or a calculation. `jobs` and `results` are reserved names. Name a calculation after the question it answers; the engine is not part of the id (`calc list` shows it).

An array job is one calculation. Its points are `slurm.array_dirs` in `calc.yaml`, and each point has its own subdirectory `results/<label>/`.

## `calc.yaml`

| Field | Meaning |
|---|---|
| `title`, `question` | what the calculation is for |
| `run` | the in-job command, e.g. `ironmc cpu run 40`. No `--config`: the config is the file beside it. |
| `slurm` | submission options: `partition`, `devel`, `ranks`, `time`, `cpus`, `array_dirs`, `commit_hash`, `rounds`. `cpus` defaults to the cores of a node of the partition. Omitted ones take the defaults in `nu/ironmc/slurm.nu` (`SUBMIT_DEFAULTS`). |
| `status` | `open` or `closed`. "active" (open with at least one submission) is derived, not stored. |
| `blocked_by` | ids that should be closed first (`calc start` warns) |
| `derived_from` | the calculation this one was forked from |
| `notes`, `outcome`, `opened_at`, `closed_at` | the log and the conclusion |

`calc.yaml` is written only through `ironmc calc` commands, which rewrite the file (comments in it are lost). `config.yaml` is edited by hand and keeps its comments.

## Configs

`configs/` holds the templates: `lif-slotmap` (`cpu run`), `lif-flat` (`cpu flat`), `lif-gpu` (`gpu run`). A calculation gets its own copy and changes it there, so there is no template per variant.

Configs are YAML. Unknown keys are an error. `rmc-ab-initio check-config --config <file> --engine cpu|flat|gpu` says whether a config is acceptable; `ironmc calc check <id>` runs it for a calculation.

A run target takes its config from, in this order: `$IRONMC_CONFIG` (set only inside a job, see below), `--config <template|path>`, `./config.yaml`.

## Commands

```nu
ironmc calc new <id> --config <template> [--set {max_tau: 60.0, tau_fit: 30.0}] --run "ironmc cpu run 40" [--question "…"] [--partition … --devel --ranks 5 --rounds 3 …]
ironmc calc new <id> --from <other-id>      # fork: same run, slurm fields and config
ironmc dispersion sweep <id> <grid> [--config …] [--set {…}] [--x-js […]] [--l-js […]] [--cpu]   # a sweep as one array calculation
ironmc calc edit <id>                       # config.yaml in $EDITOR
ironmc calc check <id>                      # would the config be accepted?
ironmc calc start <id> [--only [x2 x4]] [--override {time: "08:00:00"}] [--run "…"] [--dry-run]
ironmc calc list [prefix] [--all]
ironmc calc show <id>
ironmc calc note <id> "…"
ironmc calc close <id> --outcome "…"
ironmc calc diagnostics <id> [--target <eV>]
ironmc results [<id>|<dir>…]                # one row per merged.json
```

A calculation without a config is allowed for targets that take none, e.g. a table build: `ironmc calc new tables.n120 --run "ironmc tables shard 120" --devel --ranks 5`. `calc start --run "…"` submits a different command into the same results directory for one submission (`ironmc tables merge-shards 120` after the shard legs).

## What `calc start` does

It runs on the cluster. In order:

1. Checks that `run` parses and calls only `ironmc` commands.
2. Builds the code in release mode (the gpu-cuda feature set into `target-cuda/` on GPU partitions).
3. For a run target, has that binary check the config: unknown keys, the engine's rules, a pinned `chains` for multi-rank runs, `p_ext` on the grid, and, if the calculation already has results, that the config continues them. A rejected config stops here: no job directory, nothing queued.
4. Creates `jobs/<stamp>/`, writes the scripts, and copies the config there.
5. Calls `sbatch` and writes `submission.json`.

The job exports `$IRONMC_OUT_DIR` (`results/`, or `results/<label>/` in an array task) and `$IRONMC_CONFIG` (the copy in the job directory). Run targets read both, so a job runs the config that was checked at submission, whatever is edited or pulled while it waits in the queue.

For CPU runs with MCP, `run-metadata.json` records the factor file relative to the data root, or its absolute path outside that root. A continuation without `--mcp` reuses that path. If the metadata has only a filename, the CLI looks in `datasets/LiF`. For a custom file in that case, pass the original `--mcp` path once to record it.

An interrupted `ironmc tables mcp` build resumes from its `.partial` file only with matching fit, grid and electron subgrid (`--k-grid`). If the subgrid is missing or differs, keep the partial file separate and use a new output path for the new build.

Starting a calculation again resumes it from its checkpoint. `slurm.rounds: N` queues N submissions at once, each chained behind the previous. A second submission while one is queued is refused unless it chains.

`calc check` runs step 3 without a queue, on either machine. It is optional: `calc start` always runs it.

## One results directory, one config

Once a calculation has a result (`result-rank*-leg*.json`), its config may change only in `max_steps`: raising it extends the same trajectories. The check compares against the config copy of the newest submission. Anything else is a different calculation: `ironmc calc new <new-id> --from <id>`, then edit. Submissions that died before their first leg do not pin the config.

## Git and the cluster

`calcs/` is tracked in git, outputs included, except what `.gitignore` excludes under it: `*.h5`, `*.bin`, `*.out`, `*.rmcvtab*`.

Both machines are git checkouts of the same repository (and of the framework beside it), and everything tracked moves by git only:

- Local to cluster: commit, `git push`, then `git pull` on the cluster. This is how code, templates and new calculations arrive.
- Cluster to local: commit the new files under `calcs/` on the cluster, `git push`, then `git pull` locally. This is how submission records and small results come back.
- A calculation can also be created or edited directly on the cluster and committed there.

A submission from a checkout with uncommitted changes to tracked files is allowed (provisional runs while prototyping). `submission.json` then has `dirty: true` and the binary's version string ends in `-dirty`.

Make targets move what git ignores:

- `make download` fetches `*.h5`, `*.npz` and `*.out` under `calcs/` from the cluster. It never transfers a tracked file.
- `make upload-epw` sends `datasets/LiF/out/*.epmatwp` to the cluster, the one input the table builds need that git does not carry.
- `make upload-compare` sends the 12³ vertices of `calcs/systematics/compare` (tables and fitted vertices, all gitignored) and the vertex dump that `ironmc fits compare` reads. That command needs a Python environment on the cluster at `$DATA/fit-env` with torch, numpy and numba.
- `make upload-compare-replica` and `make download-replica` do the same for `replica`.
- Groups of the compression study: `systematics.compare*` (energies), `systematics.green` (G(τ), τ sampled), `systematics.z-tau` (Z against τ), `perf.kernels-*` (kernel rates) and `perf.cost-n120` (step rates; names ending in `-demand-a` have no tables).
- `notebooks/vertex-compression-report.ipynb` shows the results of these groups; its G(τ) section needs the `*.h5` files from `make download-replica`.
- `python3 notebooks/bias.py <group>…` prints the bias of every vertex against the uncompressed one, per grid (groups `systematics.compare*`).

## The cluster `replica`

The nodes of the group (login `replica`) run the same calculations with the same commands. Differences to VSC-5:

- Both checkouts sit in `/data/recker/rmc/` (large directories do not belong in home), and `$env.DATA` is that directory. In every new shell: `source-env /data/recker/rmc/ironmc-ab-initio/replica/env.nu`, then `use /data/recker/rmc/ironmc-ab-initio/nu/ironmc`. `replica/queue.nu <calculation or group>…` queues calculations, each behind the ones it is blocked by. `replica/setup.nu` makes a fresh clone ready (Python environment, build); the tensor and the vertex files come with `make upload-compare-replica`.
- `partition` is one of `replica-epyc` (24 cores), `replica-xeon` (32) and `spoodie05` (40), see `ironmc slurm partitions`. The first two stand for several equal nodes. There is no QoS (`devel` is refused) and no walltime limit.
- Runs have `chains` equal to the cores of the node. With more chains than cores the extra ones start only when others have finished, so a job that stops at its walltime would leave them empty.
- Checkpoints are written at the end of a leg. A node that reboots loses the running leg.
- A calculation belongs to one cluster, because its results directory is continued from there. The same run on the other cluster is a calculation of its own, with another seed.
- GitHub cannot be pushed to from there. Commit the results on `replica` and pull them on the laptop: `git pull recker@replica.mpi.univie.ac.at:/data/recker/rmc/ironmc-ab-initio <branch>`, then `git push`.

## `runs/`

`runs/` (gitignored) holds the results of calculations made before `calcs/` held outputs, with `runs/calcs.yaml` as their index. Nothing writes there. To continue one of them as a calculation, move its `jobs/` and `results/` into the calculation's directory on the cluster first. `ironmc results` and `ironmc ladder fit` read `runs/` paths like any other directory.
