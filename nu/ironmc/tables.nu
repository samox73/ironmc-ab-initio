# Vertex-table generation: CLI wrappers around the table-build subcommands.
#
# Sharded builds (large n within a 10-min devel leg). The n³ grid splits into S
# balanced slabs, one per rank; each rank fills its slab, shards resume across
# legs, and `merge-shards` reassembles the final .rmcvtab (applying the global
# band-edge shift once). In a job the shards and the merged table are written
# to the calculation's results dir ($IRONMC_OUT_DIR), NOT datasets/ — so a build
# can't clobber a canonical table. Once validated, `ironmc tables promote <n>`
# copies the finished .rmcvtab into datasets/LiF.
#
# A grid's build is one calculation; the merge is a second kind of submission
# into the same results dir (`calc start --run`).
#
# CPU-fill recipe — zen3_0512_devel has 5 nodes, so use all 5; --shards
# auto-matches the ranks, and merge discovers the count on disk:
#
#   ironmc calc new tables.n120 --run "ironmc tables shard 120" --partition zen3_0512 --devel --ranks 5
#   ironmc calc start tables.n120
#   # start again until every shard reports "already built" (resume), then:
#   ironmc calc start tables.n120 --run "ironmc tables merge-shards 120" --override {ranks: 1}
#   # → calcs/tables/n120/results/table-n120-r800-f32.rmcvtab
#
# GPU fill — one shard per A100 (4 GPUs across the 2 devel nodes). `--device gpu`
# runs the gpu-cuda binary (the Fourier fill on the A100s; base data stays CPU),
# which is exactly what a GPU-partition submission prebuilds — no in-job rebuild:
#
#   ironmc calc new tables.n120-gpu --run "ironmc tables shard 120 --device gpu" --partition zen3_0512_a100x2 --devel --ranks 4
#
# Lower $env.RMC_GPU_CHUNK (default 16384 points/launch) if a shard OOMs the GPU.
# CPU fill (--device cpu, the default) still runs best on zen3_0512's 5 nodes: a
# GPU-partition submission prebuilds only gpu-cuda, so a CPU `cargo run` there
# would recompile in-job.
#
# Validate a merge without clobbering an existing table by directing it elsewhere:
#   ironmc tables build 65 --out /tmp/ref.rmcvtab   # single-node reference
#   ironmc tables merge-shards 65 --out /tmp/merged.rmcvtab
#   (open --raw /tmp/ref.rmcvtab | hash sha256) == (open --raw /tmp/merged.rmcvtab | hash sha256)

use common.nu [ROOT CUDA_TARGET_DIR DATASET MCP_FIT table-path mcp-k-grid mcp-table-name]
use cuda.nu

# Where sharded builds read/write their table files: the calculation's results
# dir ($IRONMC_OUT_DIR) when in a job, else datasets/LiF for a local build.
# Keeps job output out of datasets/, so a build can't accidentally overwrite a
# canonical table — promote
# the finished .rmcvtab into datasets/LiF (`tables promote`) once validated.
#
# A local build from another dataset dir (--dataset) stays in that dir: its
# table has the same name as one of the canonical tensor.
def out-base [dataset?: string] {
    $env.IRONMC_OUT_DIR? | default ($dataset | default $DATASET | path expand)
}

# File name of an SVD table; the same rule as `VertexTable::cache_filename`: a
# per-pair cap other than the production one (100) is part of the name.
def table-name [grid: int, rank: int, max_rank: int, precision: string] {
    let cap = if $max_rank == 100 { "" } else { $"-cap($max_rank)" }
    $"table-n($grid)-r($rank)($cap)-($precision).rmcvtab"
}

# Build one vertex table. Defaults are the certified production settings.
#
# Uncompressed: `--rank 9872 --max-rank 617` (617 electron lattice vectors x 16
# orbital pairs; the 8192 components above the tolerance remain).
# Another tensor: `--dataset <dir>`, a directory with epwdata.fmt, crystal.fmt,
# wigner.fmt (links are fine) and the tensor as out/LiF.epmatwp.
export def build [
    grid: int              # q/k grid size n (table covers n³ points)
    --rank: int = 800      # global SVD budget over all orbital pairs
    --max-rank: int = 100  # cap per orbital pair, applied before the budget
    --slices: int          # instead of --rank: one SVD per orbital pair and displacement,
                           # this many components each (96 slices for LiF)
    --dataset: string      # dataset dir, relative to the repo root (default: datasets/LiF)
    --precision: string = "f32"
    --max-gib: int         # override the memory guard (deliberate decision!)
    --out: string          # output path (default: <results-or-datasets>/table-...rmcvtab,
                           # like shard/merge-shards); pass a temp path for a
                           # no-clobber reference build
] {
    # Same out-base as shard/merge-shards: under slurm the table lands in the
    # run's results dir, never straight onto the canonical one in datasets/
    # (`tables promote` moves it there once validated).
    cd $ROOT
    let base = (out-base $dataset)
    mkdir $base
    let name = if $slices == null {
        table-name $grid $rank $max_rank $precision
    } else {
        $"table-n($grid)-slice($slices)-($precision).rmcvtab"
    }
    let out = ($out | default ($base | path join $name))
    let max_args = if $max_gib == null { [] } else { [--max-gib $max_gib] }
    let data_args = if $dataset == null { [] } else { [--dataset $dataset] }
    let rank_args = if $slices == null { [--total-rank $rank --max-rank $max_rank] } else { [--slice-rank $slices] }
    (cargo run --release -p rmc-ab-initio --
        table --grid $grid ...$rank_args --precision $precision
        --out $out ...$data_args ...$max_args)
    $out
}

# Build one shard of a table's grid. --shards and --rank default to the srun
# environment ($SLURM_NTASKS / $SLURM_PROCID), so `--ranks S` fills all S shards
# in one job with no explicit counts. An already-built shard is a no-op — resubmit
# the same line to resume across devel legs.
export def shard [
    grid: int                     # q/k grid size n (table covers n³ points)
    --shards: int                 # number of slabs; defaults to $SLURM_NTASKS (auto-matches --ranks)
    --rank: int                   # shard index; defaults to $SLURM_PROCID (multi-rank srun)
    --rank-table: int = 800       # global SVD budget (in the artifact filename)
    --max-rank: int = 100         # cap per orbital pair, applied before the budget
    --dataset: string             # dataset dir, relative to the repo root (default: datasets/LiF)
    --precision: string = "f32"
    --device: string = "cpu"      # "gpu" moves the Fourier fill to the A100s (needs a GPU partition)
    --max-gib: int                # override the per-shard memory guard
] {
    let shards = ($shards | default ($env.SLURM_NTASKS? | default 4 | into int))
    let rank = ($rank | default ($env.SLURM_PROCID? | default 0 | into int))
    cd $ROOT
    let base = (out-base $dataset)
    mkdir $base
    let out = ($base | path join (table-name $grid $rank_table $max_rank $precision))
    let max_args = if $max_gib == null { [] } else { [--max-gib $max_gib] }
    let data_args = if $dataset == null { [] } else { [--dataset $dataset] }
    # A GPU fill needs the gpu-cuda binary — build/run that exact feature set so it
    # matches what a GPU-partition submission prebuilds (no in-job rebuild).
    # `cuda load` first: libnvrtc is dlopened at run time and cudarc reads
    # $CUDA_PATH, neither of which the batch script provides on its own.
    let feat_args = if $device == "gpu" { cuda load; [--features gpu-cuda --target-dir $CUDA_TARGET_DIR] } else { [] }
    (cargo run --release -p rmc-ab-initio ...$feat_args --
        table --grid $grid --total-rank $rank_table --max-rank $max_rank --precision $precision
        --device $device --shard $rank --shards $shards --out $out ...$data_args ...$max_args)
    $"($out).shard-($rank)-of-($shards)"
}

# MCP factor table of a fit on the grid of a production table (`mcp-table`
# subcommand; the formulas are in src/mcp.rs). One node: the electron factors
# come from the fit, the phonon factors are solved per q against the
# uncompressed vertex. It logs its progress with the time left. A job that hits
# the walltime leaves `<out>.partial`; start the calculation again and it
# continues. Use the table with `ironmc cpu run <grid> --mcp <path>`.
#
# --fit also takes the parameters of a fitted SVD or Tucker form
# (`shared_fit.py`); the table is then named *.rmcfitted and used with
# `ironmc cpu run <grid> --svd --fitted <path>`. A *.npz of either script is
# exported first (needs $DATA/fit-env, or --python).
#
#   ironmc calc new tables.mcp-n120-r32 --run "ironmc tables mcp 120" --devel
#   # → calcs/tables/mcp-n120-r32/results/table-n120-mcp-s24-r32-k10.rmcmcp
export def mcp [
    grid: int                     # grid n of the base table and of the result
    --fit: string                 # fit parameters (*.rmcfit, *.rmcsfit or *.npz), relative to the repo root
                                  # (default: the standard fit, datasets/LiF/mcp-s24-r32.rmcfit)
    --rank-table: int = 800       # rank in the base table's filename
    --k-grid: int                 # electron momenta per axis in the solve (default: the smallest
                                  # divisor of the grid that is at least 10)
    --out: string                 # default: <results-or-datasets>/table-n{n}-<fit name>-k{m}.rmcmcp (or .rmcfitted)
    --python: string              # for a *.npz; default: $DATA/fit-env/bin/python
] {
    let fit = ($fit | default $"datasets/LiF/($MCP_FIT).rmcfit")
    let base = (out-base)
    mkdir $base
    let data_root = ($env.IRONMC_DATA_ROOT? | default ($ROOT | path expand))
    let fit = ($data_root | path join $fit)
    # The names of `fits compare`: svd-*, tucker-* and mcp-*.
    let stem = ($fit | path parse | get stem)
    let shared = ($fit ends-with ".rmcsfit") or ($stem =~ '^(svd|tucker)-')
    let fit = if ($fit ends-with ".npz") {
        let python = ($python | default ($env.DATA? | default "" | path join fit-env bin python))
        let script = if $shared { "shared_fit.py" } else { "mcp_fit.py" }
        let to = ($base | path join $"($stem).(if $shared { 'rmcsfit' } else { 'rmcfit' })")
        ^$python ($ROOT | path join notebooks $script) export $fit $to
        $to
    } else { $fit }
    let k_grid = ($k_grid | default (mcp-k-grid $grid))
    let out = ($out | default ($base | path join $"table-n($grid)-($stem)-k($k_grid).(if $shared { 'rmcfitted' } else { 'rmcmcp' })"))
    let table = ($data_root | path join datasets LiF $"table-n($grid)-r($rank_table)-f32.rmcvtab")
    cd $ROOT
    # stdout (build time, error against the direct vertex) becomes the
    # result; the progress lines are on stderr and stay in the job log.
    let report = (cargo run --release -p rmc-ab-initio --
        mcp-table --table $table --fit $fit --out $out --k-grid $k_grid | lines)
    # The binary prints to stdout only after the table is complete.
    if ($report | is-empty) {
        error make {msg: $"mcp-table did not finish; if it ran out of walltime, start again and it continues from ($out | path parse | get stem).partial"}
    }
    {table: $out, report: $report}
}

# Reassemble a full table from its shards. The shard count is discovered from the
# files on disk (no --shards to keep in sync with the fill job — the merge runs as
# a single task, so $SLURM_NTASKS would be 1 there). The Rust side still refuses a
# set that isn't the complete contiguous partition.
export def merge-shards [
    grid: int
    --rank-table: int = 800
    --max-rank: int = 100         # as in the shard job (part of the file name)
    --dataset: string             # as in the shard job (local builds: the shards are in it)
    --precision: string = "f32"
    --out: string                 # output path (default: <results-or-datasets>/table-...rmcvtab);
                                  # pass a temp path to merge without clobbering an existing table
] {
    # Read the shards from — and write the merged table into — the same dir the
    # shard job used (the run's results/ under slurm, else datasets/LiF), so a
    # merge job with the SAME --out-dir as its shard job finds them.
    cd $ROOT
    let base = (out-base $dataset)
    let table = ($base | path join (table-name $grid $rank_table $max_rank $precision))
    let shard_files = (glob $"($table).shard-*-of-*")
    if ($shard_files | is-empty) {
        error make {msg: $"no shard files matching ($table).shard-*-of-*"}
    }
    # One shard set only: mixed -of-N (e.g. a stale of-4 beside a fresh of-5) would
    # be a confusing partial-set error downstream — catch it here with a clear msg.
    let sets = ($shard_files | each {|f| $f | parse --regex 'of-(?<n>\d+)$' | get -o 0.n } | uniq)
    if ($sets | length) > 1 {
        error make {msg: $"multiple shard sets present \(of-($sets | str join ', ')\); remove the stale one"}
    }
    let out = ($out | default $table)
    cargo run --release -p rmc-ab-initio -- table-merge --out $out ...$shard_files

    $out
}

# Build every missing production ladder table (20³..50³ at rank 800/f32).
export def ladder [--rank: int = 800] {
    [20 32 40 50] | each {|n|
        # Same path build resolves to, so the existed-check matches what a
        # rerun would actually write (results dir under slurm, else datasets).
        let out = ((out-base) | path join $"table-n($n)-r($rank)-f32.rmcvtab")
        let existed = ($out | path exists)
        if not $existed { build $n --rank $rank }
        {grid: $n, table: $out, built: (not $existed)}
    }
}

# The rank-1600 reference table of the old rank guards: 100 components in every
# orbital pair, not the uncompressed tensor (see `build`).
export def reference [grid: int = 20] {
    build $grid --rank 1600
}

# Promote a validated table from its run's results dir into datasets/LiF, where
# `cpu run`/`gpu run` look for it (they hardcode the canonical table-path). The
# source defaults to the results dir of the calculation tables.n<grid>, with
# --mcp to that of tables.mcp-n<grid>-r32 (the standard MCP table).
export def promote [
    grid: int
    --rank-table: int = 800
    --precision: string = "f32"
    --mcp                         # the standard MCP table of the grid, not the SVD table
    --from: string                # source dir (default calcs/tables/n<grid>/results,
                                  # with --mcp calcs/tables/mcp-n<grid>-r32/results)
    --force                       # overwrite an existing canonical table
] {
    let data_root = ($env.IRONMC_DATA_ROOT? | default ($ROOT | path expand))
    let calc = if $mcp { $"mcp-n($grid)-r32" } else { $"n($grid)" }
    let from = ($from | default ($data_root | path join calcs tables $calc results))
    let name = if $mcp {
        mcp-table-name $grid
    } else {
        $"table-n($grid)-r($rank_table)-($precision).rmcvtab"
    }
    let src = ($from | path join $name)
    if not ($src | path exists) {
        error make {msg: $"no table at ($src) — build it first \(`tables merge-shards ($grid)`, or `tables mcp ($grid)` with --mcp\)"}
    }
    let dest = ($DATASET | path join $name)
    if ($dest | path exists) and not $force {
        error make {msg: $"($dest) already exists — pass --force to replace the canonical table"}
    }
    cp $src $dest
    print $"promoted ($src) → ($dest)"
    $dest
}

# List built table artifacts with sizes.
export def list [] {
    ls $DATASET | where name =~ '\.(rmcvtab|rmcmcp)$' | select name size modified
}
