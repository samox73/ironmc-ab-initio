# Polaron dispersion E₀(p) sweeps along the Γ→X and Γ→L legs (see
# docs/latex/symmetry-paths/symmetry-paths.tex for why these two directions).
#
#   ironmc dispersion sweep dispersion.tau240.n40 40 --config lif-gpu --x-js [1 2 3 4 5 6]
#   ironmc dispersion sweep scout.n20 20 --config lif-gpu --set {max_tau: 60.0, tau_fit: 30.0, warmup_steps: 300000} --l-js [1 2 3]
#   ironmc calc start dispersion.tau240.n40              # submit; again = resume
#   ironmc dispersion points 20                          # inspect the point list
#   ironmc results dispersion.tau240.n40                 # tabulate finished points
#
# A sweep is one calculation: a slurm array with one task per k-point. Each
# task gets one a100 node (2 GPUs = 2 ranks on the same point) and its own
# results subdir calcs/<id path>/results/<label>, so merge never sees mixed
# ε(p_ext) and checkpoint/resume works per point. The label encodes the point
# (x<j> = (j/n, 0, j/n), l<j> = (j/n, j/n, j/n)); the grid is the in-job
# target's argument (`dispersion point <grid>`), and τ lives in the
# calculation's config.yaml.
# Γ (j = 0) is deliberately absent: it is the E₀ ladder's point at that grid.
#
# Start the calculation again until every point's merged.json says complete —
# finished points no-op in seconds and free their node for pending tasks.

use common.nu [config-names]
use gpu.nu
use cpu.nu
use calc.nu

# label ("x3" / "l2") → fractional p on the n³ grid. Γ→X is a Cartesian
# ⟨100⟩ axis (|p| = 2j/n · 2π/a), Γ→L the ⟨111⟩ diagonal (|p| = √3·j/n · 2π/a).
def decode [label: string, n: int] {
    let m = ($label | parse --regex '^(?<leg>[xl])(?<j>\d+)$')
    if ($m | is-empty) {
        error make {msg: $"bad point label ($label): expected x<j> \(Γ→X\) or l<j> \(Γ→L\)"}
    }
    let j = ($m.0.j | into int)
    if $j < 1 or $j > ($n // 2) {
        error make {msg: $"point ($label) is off the leg on the ($n)³ grid: need 1 ≤ j ≤ (($n // 2)) — j = 0 is the Γ point, which the E₀ ladder covers"}
    }
    let f = ($j / $n)
    if $m.0.leg == "x" { [$f, 0.0, $f] } else { [$f, $f, $f] }
}

# The point list a sweep would run: label, leg, fractional p, and |p| in
# units of 2π/a — pipe this into the fit runbook or eyeball it before a sweep.
export def points [
    grid: int
    --x-js: list<int>       # Γ→X indices (default 1..min(10, n/2))
    --l-js: list<int> = []  # Γ→L indices (default none — scout passes [1 2 3])
] {
    let x_js = ($x_js | default (1..([10 ($grid // 2)] | math min) | each {|j| $j }))
    let pts = (
        ($x_js | each {|j| {label: $"x($j)", leg: "Γ→X", j: $j} })
        | append ($l_js | each {|j| {label: $"l($j)", leg: "Γ→L", j: $j} })
    )
    $pts | each {|pt|
        let p = (decode $pt.label $grid)
        $pt | insert p $p | insert p_2pi_a (
            if $pt.leg == "Γ→X" { 2 * $pt.j / $grid } else { 1.7320508075688772 * $pt.j / $grid }
        )
    }
}

# Create the sweep as calculation <id> (calcs/<id path>/): one slurm array task
# per k-point on the devel QoS — 1 a100 node (2 GPUs = 2 ranks) by default, or
# with --cpu 5 zen3 nodes (5 slotmap ranks) per point for grids whose vtab
# plane exceeds the GPU's per-allocation cap (n = 120 needs 33 GB vs the A100's
# 10.6 GB). Pick the engine once per sweep: the two checkpoint formats are not
# interchangeable mid-run. Submit with `ironmc calc start <id>`.
export def sweep [
    id: string                    # the calculation to create, e.g. dispersion.tau240.n40
    grid: int
    --config: string@config-names # template copied to the calculation's config.yaml (lif-gpu, or lif-slotmap with --cpu)
    --set: record                 # fields to change in that copy, e.g. {max_tau: 60.0, tau_fit: 30.0}
    --x-js: list<int>             # Γ→X indices (default 1..min(10, n/2))
    --l-js: list<int> = []        # Γ→L indices (default none)
    --cpu                         # slotmap engine on zen3 nodes instead of the GPU
    --ranks: int                  # MC ranks per point (default: 2 = both GPUs, or 5 CPU nodes)
    --rounds: int = 1             # resubmission rounds queued per `calc start`, each chained behind
                                  # the previous (a GPU τ240 point needs ~6-8 devel legs; completed
                                  # points no-op, so overshooting costs only short tasks)
    --question: string            # what the sweep is meant to answer
] {
    let pts = if $x_js == null { points $grid --l-js $l_js } else { points $grid --x-js $x_js --l-js $l_js }
    (calc add {
        id: $id, title: $"Dispersion sweep ($grid)³", question: $question
        run: $"ironmc dispersion point ($grid)(if $cpu { ' --cpu' } else { '' })"
        config: ($config | default (if $cpu { "lif-slotmap" } else { "lif-gpu" })), set: $set
        slurm: {
            array_dirs: ($pts | get label)
            partition: (if $cpu { "zen3_0512" } else { "zen3_0512_a100x2" })
            devel: true
            ranks: ($ranks | default (if $cpu { 5 } else { 2 }))
            rounds: $rounds
        }
    })
}

# In-job target for one array task: the point is the task's results subdir
# ($IRONMC_OUT_DIR = …/results/<label>, task-specific in an array job), the
# config the submission's snapshot ($IRONMC_CONFIG).
export def point [
    grid: int   # table grid n the labels are decoded on
    --cpu       # slotmap engine (must match the sweep that created the experiment)
] {
    let out_dir = $env.IRONMC_OUT_DIR?
    if $out_dir == null {
        error make {msg: "dispersion point runs inside a sweep calculation's array job ($IRONMC_OUT_DIR is unset)"}
    }
    let label = ($out_dir | path basename)
    let p = (decode $label $grid)
    print $"dispersion point ($label) on ($grid)³: p_ext = ($p)"
    if $cpu {
        cpu run $grid --p-ext $p
    } else {
        gpu run $grid --p-ext $p
    }
}
