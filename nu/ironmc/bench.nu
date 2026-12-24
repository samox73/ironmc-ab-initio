# Benchmarks (run these yourself; agents must not — see AGENTS.md).

use common.nu [ROOT]

# Hot-path vertex evaluation throughput.
export def vertex [] {
    cd $ROOT
    cargo run --release --example vertex_bench -p rmc-ab-initio
}

# Vertex evaluations per second of every kernel of the compression comparison, at
# random momenta on tables of the real size with random entries
# (examples/kernel_bench.rs explains the names). Returns the lines it prints.
# On n = 120 the largest table (tucker:512) takes 171 GiB; about 4 min on a node.
export def kernels [
    grid: int = 120                 # grid n
    --threads: string = "1,128"     # thread counts to measure
    --only: list<string>            # kernels, default: all of the comparison
    --seconds: int = 3              # per measurement
] {
    cd $ROOT
    let kernels = ($only | default [
        svd:800 svd-native:800
        tucker:75 tucker:100 tucker:200 tucker:512
        tucker-native:50:50 tucker-native:100:100 tucker-native:200:200
        mcp:32 mcp-native:32 mcp:64 mcp-native:64 shared:64 shared:128 wannier-native
    ])
    let run = (with-env {SECONDS: ($seconds | into string)} {
        ^cargo run --release --example kernel_bench -- time $grid $threads ...$kernels | complete
    })
    if $run.exit_code != 0 {
        error make {msg: $"kernel_bench failed with exit code ($run.exit_code):\n($run.stderr)"}
    }
    $run.stdout | lines
}

# MCP factors against the SVD tables on a real table: bytes of both, cost of one
# short-range evaluation, and the step rate of the arms `real`, `mcp`, `both`
# (examples/mcp_bench.rs; the MCP factors are synthetic). Returns the lines the
# example prints. Defaults are sized for one zen3 node inside a devel job:
# 17 legs, about 4 minutes at the n = 120 step rate of 4.3e7 steps/s.
export def mcp [
    grid: int = 120          # table grid n → datasets/LiF/table-n{n}-r800-f32.rmcvtab
    rank: int = 32           # MCP rank
    --chains: int = 128
    --steps: int = 3000000   # per chain and leg
    --reps: int = 5          # repetitions of the three arms
] {
    cd $ROOT
    let table = $"datasets/LiF/table-n($grid)-r800-f32.rmcvtab"
    let run = (^cargo run --release --example mcp_bench -- $table $rank $chains $steps $reps | complete)
    if $run.exit_code != 0 {
        error make {msg: $"mcp_bench failed with exit code ($run.exit_code):\n($run.stderr)"}
    }
    $run.stdout | lines
}
