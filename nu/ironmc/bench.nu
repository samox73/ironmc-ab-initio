# Benchmarks (run these yourself; agents must not — see AGENTS.md).

use common.nu [ROOT]

# Hot-path vertex evaluation throughput.
export def vertex [] {
    cd $ROOT
    cargo run --release --example vertex_bench -p rmc-ab-initio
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
