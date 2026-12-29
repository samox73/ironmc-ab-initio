# Shared paths and helpers for the ironmc developer module.

export const ROOT = (path self | path dirname --num-levels 3)
export const DATASET = ($ROOT | path join datasets LiF)
export const CONFIGS = ($ROOT | path join configs)
# The standard MCP fit: datasets/LiF/<name>.rmcfit holds its parameters, and
# table-n{n}-<name>-k{m}.rmcmcp is its factor table on the n³ grid.
export const MCP_FIT = "mcp-s24-r32"
export const CALCS = ($ROOT | path join calcs)
# Every gpu-cuda cargo invocation builds into its own target dir. Cargo keeps
# ONE uplifted binary per target dir (target/release/rmc-ab-initio), so a
# gpu-cuda `cargo run` and a no-feature one sharing `target/` swap that file
# under each other — on shared GPFS, jobs on other nodes then exec a binary
# mid-swap (observed 2026-09-25: CPU run steps exiting 0 in 1 s, silently).
export const CUDA_TARGET_DIR = ($ROOT | path join target-cuda)

# Canonical table artifact path (the name the ladder and run targets expect).
export def table-path [grid: int, rank: int = 800, precision: string = "f32"] {
    $DATASET | path join $"table-n($grid)-r($rank)-($precision).rmcvtab"
}

# Electron momenta per axis, m, on which the phonon factors of an MCP table are
# solved: the smallest divisor of the grid that is at least 10. The bias of E₀
# is converged there; with 8 it is −0.6 to −0.8 meV (docs/latex/performance).
export def mcp-k-grid [grid: int] {
    seq ([10 $grid] | math min) $grid | where {|m| $grid mod $m == 0 } | first
}

# File name of the standard MCP table of a grid.
export def mcp-table-name [grid: int] { $"table-n($grid)-($MCP_FIT)-k(mcp-k-grid $grid).rmcmcp" }

# One summary row per merged.json found at or below each argument (the engine
# behind `ironmc results` and `ironmc ladder fit`). An argument is a
# calculation id (guards.n40-free), or a dir or glob (*, **, {a,b}) relative to
# the repo root; default: every calculation. grid comes from the sibling
# run-metadata.json (written by the binary); null when that file is missing.
export def run-results [...runs: string] {
    let patterns = if ($runs | is-empty) { ["calcs"] } else { $runs }
    let files = $patterns | each {|p|
        let p = if ($p | str contains "/") { $p } else { ["calcs"] | append ($p | split row ".") | str join "/" }
        # wax's ** needs ≥1 path segment and rejects an adjacent **/**, so strip a
        # trailing ** and re-append the deep-find tail ourselves.
        let base = ($p | str trim --right --char '/' | str replace --regex '\*\*$' '' | str trim --right --char '/')
        let root = (if ($base | str starts-with '/') { $base } else { $ROOT | path join $base })
        glob ($root | path join "**" merged.json)
    } | flatten | uniq | sort
    $files | each {|f|
        let r = (open $f)
        let meta = ($f | path dirname | path join run-metadata.json)
        {
            run: ($f | path dirname | path relative-to $ROOT | str replace "/results" "")
            grid: (if ($meta | path exists) { open $meta | get -o grid } else { null })
            e0: $r.e0_thermo.mean
            e0_err: $r.e0_thermo.stderr
            sign: $r.sign.mean
            sign_err: $r.sign.stderr
            order: $r.mean_order.mean
            order_err: $r.mean_order.stderr
            z: ($r | get -o z.mean)
            z_err: ($r | get -o z.stderr)
            steps: $r.steps_done
        }
    } | sort-by run
}

# Existing results dirs (relative to the repo root) for `--out-dir:
# string@run-dirs` completion — resume, merge, and export targets.
export def run-dirs [] {
    [calcs runs] | each {|tree| glob --no-file ($ROOT | path join $tree "**" results) }
        | flatten
        | each {|d| $d | path relative-to $ROOT }
        | sort
}

# Resolve a run dir (relative dirs live in the data root) and glob its rank
# dumps, for the commands that consume a whole run (merge, export-h5).
export def run-dumps [dir: string] {
    let data_root = ($env.IRONMC_DATA_ROOT? | default ($ROOT | path expand))
    let dir = if ($dir | str starts-with "/") { $dir } else { $data_root | path join $dir }
    let dumps = (glob ($dir | path join "batches-rank*.bin"))
    if ($dumps | is-empty) {
        error make {msg: $"no batches-rank*.bin in ($dir)"}
    }
    {dir: $dir, dumps: $dumps}
}

# Config template names from configs/, for `--config: string@config-names`.
export def config-names [] {
    ls $CONFIGS | get name | path basename
        | where {|file| $file | str ends-with ".yaml" }
        | each {|file| $file | str replace ".yaml" "" }
}

# A config given as a path or as a template name (configs/<name>.yaml under
# `root`) → its absolute path.
export def config-path [config: string, root: string = $ROOT] {
    if ($config | path exists) { return ($config | path expand) }
    let template = ($root | path join configs $"($config).yaml")
    if ($template | path exists) { return $template }
    error make {msg: $"no config ($config): neither a file nor a template in ($root | path join configs) — see `ironmc configs list`"}
}

# The config a run target runs with. Inside a job the submission's snapshot
# ($IRONMC_CONFIG, exported only in a calculation's jobs) always wins, so what runs
# is what was checked and recorded at submission; otherwise --config, then
# ./config.yaml. Call it before any `cd`: relative paths are the caller's.
export def resolve-config [config?: string] {
    if ($env.IRONMC_CONFIG? | is-not-empty) { return $env.IRONMC_CONFIG }
    if $config != null { return (config-path $config) }
    let local = ("config.yaml" | path expand)
    if ($local | path exists) { return $local }
    error make {msg: "no config: pass --config <template|path>, or run from a directory holding config.yaml"}
}
