# The E₀ grid ladder: acceptance checks on finished calculations and the
# 1/n → 0 extrapolation. Nothing here runs Monte Carlo — the points are
# calculations (`ironmc calc`), and these commands read their merged results.
#
# Every command returns structured records — pipe them, don't parse them:
#   ironmc ladder checkpoint e0-fit.tau240.n20
#   ironmc ladder guard-tau guards.n120-tau240 guards.n120-tau480
#   ironmc ladder guard-rank guards.n20-r800 guards.n20-r1600
#   ironmc ladder fit calcs/e0-fit/tau240

use common.nu [run-results]

# FEP-DMC's LiF(e) 20³ reference binding (Etrue − Ep, their example output).
export const FEPDMC_20 = -0.2479

# The one merged result of a calculation (id) or run dir.
def result [run: string] {
    let rows = (run-results $run)
    if ($rows | length) != 1 {
        error make {msg: $"($run): expected one merged.json, found ($rows | length)"}
    }
    $rows | first
}

# |a − b| against max(2σ of the difference, floor): the gate shared by the guards.
def compare [a: record, b: record, floor: float] {
    let shift = (($a.e0 - $b.e0) | math abs)
    let tolerance = ([(2 * ($a.e0_err ** 2 + $b.e0_err ** 2 | math sqrt)) $floor] | math max)
    {shift_mev: ($shift * 1000), tolerance_mev: ($tolerance * 1000), pass: ($shift < $tolerance)}
}

# Stage-2 checkpoint: E₀(20³) of a finished calculation vs FEP-DMC, ±30 meV band.
export def checkpoint [run: string] {
    let r = (result $run)
    let diff_mev = (($r.e0 - $FEPDMC_20) * 1000)
    {run: $r.run, e0: $r.e0, fepdmc: $FEPDMC_20, diff_mev: $diff_mev, pass: (($diff_mev | math abs) < 30)}
}

# Guard A: τ convergence — the same grid at two τ must agree within 2σ.
export def guard-tau [shorter: string, longer: string] {
    let a = (result $shorter)
    let b = (result $longer)
    {shorter: $a.e0, longer: $b.e0} | merge (compare $a $b 0.0)
}

# Guard B: Δ_rank — the production table (rank 800) against the untruncated
# reference (rank 1600) at one grid. The difference is the quoted compression
# systematic for the whole ladder (gate: max(2σ, 3 meV)).
export def guard-rank [production: string, reference: string] {
    let a = (result $production)
    let b = (result $reference)
    {e0_800: $a.e0, e0_1600: $b.e0} | merge (compare $a $b 0.003)
}

# Linear fit of E₀ against 1/n over finished ladder points.
# The intercept is the thermodynamic-limit estimate (FEP-DMC: ≈ −0.408 eV).
#
# Point the fit at results — the grid n comes from each run's run-metadata.json:
#   ironmc ladder fit calcs/e0-fit/tau240
#   ironmc ladder fit e0-fit.tau240.n40 e0-fit.tau240.n60 e0-fit.tau240.n80   # a subset of points
#
# Piped input works too: `ironmc results ...` rows, or bare {grid, e0} records:
#   ironmc results calcs/e0-fit/tau240 | where e0_err < 0.001 | ironmc ladder fit
export def fit [
    ...runs: string   # calculation ids, or dirs/globs relative to the repo root; when given, piped input is ignored
] {
    let rows = if ($runs | is-empty) { $in } else { run-results ...$runs }
    let pts = (
        $rows | each {|r|
            if ($r | get -o grid) == null {
                error make {msg: $"no grid for ($r | get -o run | default ($r | to nuon)): the run has no run-metadata.json"}
            }
            { grid: $r.grid, e0: $r.e0 }
        } | sort-by grid | insert x {|r| 1.0 / $r.grid }
    )
    let xm = ($pts.x | math avg)
    let ym = ($pts.e0 | math avg)
    let slope = (
        ($pts | each {|p| ($p.x - $xm) * ($p.e0 - $ym) } | math sum)
        / ($pts | each {|p| ($p.x - $xm) ** 2 } | math sum)
    )
    {
        slope: $slope
        intercept: ($ym - $slope * $xm)
        points: ($pts | select grid x e0)
    }
}
