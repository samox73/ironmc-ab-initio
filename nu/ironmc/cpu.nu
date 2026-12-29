# CPU (slotmap engine, rayon) targets — the fast CPU production path and the
# CPU twin of `gpu run`.
#
#   ironmc cpu run 20 --config lif-slotmap --out-dir scratch/n20        # direct, local
#   ironmc calc new e0-fit.n50 --config lif-slotmap --run "ironmc cpu run 50" --devel --ranks 5
#
# Same RankDump/Checkpoint/merge machinery as `gpu run`: running again into the
# same --out-dir resumes the run bit-identically, and independent --rank ranks
# across nodes merge offline. This uses the slotmap engine (O(1) diagram updates,
# ~20× the per-core throughput of the batched `FlatDiagram` engine). The batched
# engine remains available as the `run-flat` subcommand — the GPU-parity
# reference — but is not exposed here.

use common.nu [ROOT mcp-table-name config-names resolve-config run-dirs run-dumps]

# CPU run of a DiagConfig on this node's cores; writes a RankDump + Checkpoint
# into --out-dir for resume and `merge`. The short-range vertex is the standard
# MCP table of the grid (datasets/LiF/table-n{n}-mcp-s24-r32-k{m}.rmcmcp, built by
# `tables mcp` and `tables promote --mcp`); the SVD arrays of the table file
# are then not read. --svd selects the SVD tables. A run dir keeps the
# representation it was started with: a dir with SVD results continues as SVD, one with an MCP table with that table. The config is the job's snapshot
# ($IRONMC_CONFIG) inside a job, else --config (a path or a template name from
# configs/, e.g. lif-slotmap), else ./config.yaml. lif-slotmap and lif-flat are
# kept identical for a clean 1:1 engine comparison.
export def run [
    grid: int = 20                # table grid n → datasets/LiF/table-n{n}-r{rank}-f32.rmcvtab
    --config: string@config-names # template name or path; default ./config.yaml
    --rank: int                   # chain-offset rank; defaults to $SLURM_PROCID (multi-rank srun)
    --rank-table: int = 800       # table rank in the artifact filename
    --table: string               # table file instead of the one named by grid and --rank-table
                                  # (path relative to the repo root); its grid must be `grid`
    --mcp: string                 # MCP factor file instead of the standard one of the grid (path
                                  # relative to the repo root); also a raw fit (*.rmcraw), whose
                                  # table is made at the start of the run
    --fitted: string              # table of a fitted SVD or Tucker form (`tables mcp` with such a
                                  # fit; path relative to the repo root); needs --svd
    --svd                         # short-range vertex from the table's SVD arrays, not from MCP
    --lookup                      # tabulate g(k,q,ν) of the chosen vertex first and read from that
                                  # (same trajectory; 96·n⁶ bytes, so n ≤ 20 or so)
    --vertex: string              # short-range vertex g(k,q,ν) from this file (path relative to the
                                  # repo root; notebooks/shared_fit.py apply writes it); implies
                                  # --lookup, needs --svd so that no MCP table is looked for
    --tucker: string              # Tucker factors (notebooks/tucker.py export; path relative to the
                                  # repo root), core contracted beforehand; needs --svd
    --native                      # evaluate the factors as they are, eigenvectors applied per
                                  # evaluation: those of --tucker or the table's SVD (needs --svd),
                                  # or those of a raw MCP fit (--mcp *.rmcraw)
    --on-demand                   # the same factors as --native without tables: the Fourier sums
                                  # over the lattice vectors are done again for every evaluation
    --slices: int                 # with --native or --on-demand on a table of `tables build
                                  # --slices`: its rank per slice
    --p-ext: list<float>          # external momentum in fractional coords, e.g. [0.5 0.0 0.5] = X;
                                  # must be a grid point. Overrides the config's p_ext and becomes
                                  # part of the run's config — resubmit legs with the same value
    --out-dir: string@run-dirs    # run directory: holds dumps + checkpoints; running again
                                  # with the same dir resumes the run (bit-identical to an
                                  # uninterrupted one). Defaults to $IRONMC_OUT_DIR (a
                                  # calculation's results dir, set in its jobs); REQUIRED otherwise.
] {
    let out_dir = ($out_dir | default $env.IRONMC_OUT_DIR?)
    if $out_dir == null {
        error make {msg: "every run needs a directory: pass --out-dir <dir>, or run it as a calculation (`ironmc calc start`)"}
    }
    let config_path = (resolve-config $config)
    cd $ROOT
    # Code runs from $ROOT (a pinned worktree when the submission sets
    # commit_hash); data — tables, run dirs — always lives in the main
    # repo, which pinned jobs pass via $IRONMC_DATA_ROOT.
    let data_root = ($env.IRONMC_DATA_ROOT? | default ($ROOT | path expand))
    let rank = ($rank | default ($env.SLURM_PROCID? | default 0 | into int))
    let table = if $table != null {
        $data_root | path join $table
    } else {
        $data_root | path join datasets LiF $"table-n($grid)-r($rank_table)-f32.rmcvtab"
    }
    let out_dir = if ($out_dir | str starts-with "/") {
        $out_dir
    } else {
        $data_root | path join $out_dir
    }
    if ($vertex != null or $tucker != null or $fitted != null or (($native or $on_demand) and $mcp == null)) and not $svd {
        error make {msg: "--vertex, --tucker, --fitted, --native and --on-demand replace the short-range vertex of the table: pass --svd with them"}
    }
    if $svd and $mcp != null {
        error make {msg: "--svd and --mcp exclude each other"}
    }
    # A run dir that was started with the SVD tables has no `mcp` entry.
    let recorded = ($out_dir | path join run-metadata.json)
    let started = if ($recorded | path exists) { open $recorded }
    let started_svd = $started != null and $started.mcp? == null
    let mcp_file = if $svd or ($mcp == null and $started_svd) {
        null
    } else if $mcp != null {
        $data_root | path join $mcp
    } else if $started.mcp?.path? != null {
        $data_root | path join $started.mcp.path
    } else {
        $data_root | path join datasets LiF ($started.mcp?.file? | default (mcp-table-name $grid))
    }
    if $mcp_file != null and not ($mcp_file | path exists) {
        error make {msg: $"no MCP table at ($mcp_file): build it \(`ironmc tables mcp ($grid)`, then `ironmc tables promote ($grid) --mcp`\), or pass --svd for the SVD tables"}
    }
    let mcp_args = if $mcp_file != null { [--mcp $mcp_file] } else { [] }
    let lookup_args = if $vertex != null {
        [--vertex ($data_root | path join $vertex)]
    } else if $lookup { [--lookup "true"] } else { [] }
    let factor_args = ([]
        | append (if $tucker != null { [--tucker ($data_root | path join $tucker)] } else { [] })
        | append (if $fitted != null { [--fitted ($data_root | path join $fitted)] } else { [] })
        | append (if $native { [--native "true"] } else { [] })
        | append (if $on_demand { [--on-demand "true"] } else { [] })
        | append (if $slices != null { [--slices $slices] } else { [] })
        | append [--dataset ($data_root | path join datasets LiF)])
    (cargo run --release -p rmc-ab-initio --
        run-cpu --table $table --config $config_path --rank $rank
        --p-ext ($p_ext | default [] | str join ",")
        --out-dir $out_dir ...$mcp_args ...$lookup_args ...$factor_args)
}

# Batched FlatDiagram CPU run (`run-flat` subcommand) — the GPU-parity reference
# engine, exposed here only to benchmark it head-to-head against `cpu run`
# (slotmap) at the same --ranks. Same RankDump/merge, but a batched checkpoint
# (not interchangeable with `cpu run`'s — use a separate --out-dir).
export def flat [
    grid: int = 20                # table grid n → datasets/LiF/table-n{n}-r{rank}-f32.rmcvtab
    --config: string@config-names # template name or path; default ./config.yaml
    --rank: int                   # chain-offset rank; defaults to $SLURM_PROCID
    --rank-table: int = 800       # table rank in the artifact filename
    --max-order-gpu: int = 256    # FlatDiagram capacity = 2·N+2
    --leg-cycles: int = 0         # cap this leg at N cycles (0 = run to completion/deadline)
    --out-dir: string@run-dirs    # run directory (holds dumps + a batched checkpoint); defaults
                                  # to $IRONMC_OUT_DIR (a calculation's results dir, set in its jobs)
] {
    let out_dir = ($out_dir | default $env.IRONMC_OUT_DIR?)
    if $out_dir == null {
        error make {msg: "every run needs a directory: pass --out-dir <dir>, or run it as a calculation (`ironmc calc start`)"}
    }
    let config_path = (resolve-config $config)
    cd $ROOT
    let data_root = ($env.IRONMC_DATA_ROOT? | default ($ROOT | path expand))
    let rank = ($rank | default ($env.SLURM_PROCID? | default 0 | into int))
    let table = ($data_root | path join datasets LiF $"table-n($grid)-r($rank_table)-f32.rmcvtab")
    let out_dir = if ($out_dir | str starts-with "/") {
        $out_dir
    } else {
        $data_root | path join $out_dir
    }
    (cargo run --release -p rmc-ab-initio --
        run-flat --table $table --config $config_path --rank $rank
         --max-order-gpu $max_order_gpu
        --leg-cycles $leg_cycles --out-dir $out_dir)
}

# Merge every RankDump (all ranks, all legs) in a run dir into one report —
# engine-agnostic (CPU and GPU dumps share the format). The cumulative
# statistics of a checkpointed/multi-rank run.
export def merge [
    dir: string@run-dirs          # e.g. calcs/e0-fit/n50/results
    --out: string                 # merged report path (default <dir>/merged.json)
] {
    cd $ROOT
    let run = (run-dumps $dir)
    let out = ($out | default ($run.dir | path join "merged.json"))
    (^target/release/rmc-ab-initio merge --out $out ...$run.dumps)
}

# Export every RankDump in a run dir to one HDF5 file of raw batches (row = one
# batch), the input of notebooks/statistics.ipynb. Same dir resolution as merge.
export def export-h5 [
    dir: string@run-dirs          # e.g. calcs/e0-fit/n50/results
    --out: string                 # HDF5 path (default <dir>/batches.h5)
] {
    cd $ROOT
    let run = (run-dumps $dir)
    let out = ($out | default ($run.dir | path join "batches.h5"))
    (^target/release/rmc-ab-initio export --out $out ...$run.dumps)
}
