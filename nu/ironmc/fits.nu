# Least-squares fits of the short-range vertex on the 12³ grid, for the
# comparison of SVD, Tucker and MCP (calcs/systematics/compare).

use common.nu [ROOT]

# The fits and the cores each one gets; together one 128-core node.
const FITS = [
    [form, rank, seed, cores];
    [svd, 16, 0, 4]
    [svd, 32, 0, 6]
    [svd, 64, 0, 8]
    [svd, 128, 0, 18]
    [tucker, 6, 0, 4]
    [tucker, 12, 0, 8]
    [tucker, 25, 0, 14]
    [tucker, 49, 0, 36]
    [mcp, 16, 0, 6]
    [mcp, 16, 1, 6]
    [mcp, 16, 2, 6]
    [mcp, 64, 0, 12]
]

def fit-names [] {
    $FITS | each {|f| $"($f.form)-r($f.rank)-seed($f.seed)" }
}

# Run all fits side by side on this node: notebooks/shared_fit.py for the SVD
# and the Tucker form, notebooks/mcp_fit.py for MCP, all with 249 lattice
# vectors. Per fit it writes the parameters <name>.npz and a log <name>.log to
# the results dir, and the vertex for the sampler to datasets/LiF/shared-fits/
# (SVD, Tucker) or datasets/LiF/mcp-fits/ (MCP). Finished fits are skipped and
# killed SVD and Tucker fits continue, so the calculation can be started again.
#
#   ironmc calc new fits.compare-n12 --run "ironmc fits compare"
export def compare [
    --only: list<string>@fit-names # just these fits
    --python: string               # default: $DATA/fit-env/bin/python (torch, numpy, numba)
    --iters: int                   # L-BFGS iterations (default 300 for SVD and Tucker, 400 for MCP)
] {
    let python = ($python | default ($env.DATA? | default "" | path join fit-env bin python))
    if not ($python | path exists) {
        error make {msg: $"no Python environment at ($python): create it on the login node with `uv venv` and install torch, numpy and numba"}
    }
    let data = ($env.IRONMC_DATA_ROOT? | default ($ROOT | path expand) | path join datasets LiF)
    let out = ($env.IRONMC_OUT_DIR? | default ($data | path join shared-fits))
    mkdir $out ($data | path join shared-fits)
    let inputs = ([g evec phonon] | each {|x| $data | path join mcp-fits $"($x)-n12.bin" })
    let missing = ($inputs | where {|f| not ($f | path exists) })
    if ($missing | is-not-empty) {
        error make {msg: $"missing ($missing | str join ', '): run `make upload-compare` locally or `ironmc fits prepare` here"}
    }
    let fits = ($FITS | insert name {|f| $"($f.form)-r($f.rank)-seed($f.seed)" }
        | where {|f| $only == null or $f.name in $only })
    let firsts = ($fits | get cores | enumerate | each {|c| $fits | first $c.index | get cores | append 0 | math sum })
    cd $ROOT
    let done = ($fits | merge ($firsts | wrap first) | par-each --threads ($fits | length) {|f|
        let npz = ($out | path join $"($f.name).npz")
        let log = ($out | path join $"($f.name).log")
        let pin = [taskset -c $"($f.first)-($f.first + $f.cores - 1)" $python]
        let threads = ($f.cores | into string)
        with-env {
            OMP_NUM_THREADS: $threads, MKL_NUM_THREADS: $threads, NUMBA_NUM_THREADS: $threads
            MALLOC_MMAP_THRESHOLD_: "4294967296", MALLOC_TRIM_THRESHOLD_: "17179869184", MALLOC_TOP_PAD_: "268435456"
            SHELLS: "24", SEED: ($f.seed | into string)
            ITERS: ($iters | default (if $f.form == "mcp" { 400 } else { 300 }) | into string)
        } {
            try {
                if $f.form == "mcp" {
                    let vertex = ($data | path join mcp-fits $"at12-fitn12-s24-r($f.rank)-seed($f.seed).bin")
                    let two = ($inputs | first 2)
                    if not ($npz | path exists) { ^($pin.0) ...($pin | skip 1) notebooks/mcp_fit.py fit ...$two $npz $f.rank out+err>> $log }
                    ^($pin.0) ...($pin | skip 1) notebooks/mcp_fit.py apply $npz ...$two $vertex out+err>> $log
                } else {
                    let vertex = ($data | path join shared-fits $"($f.form)-n12-s24-r($f.rank)-g12.bin")
                    if not ($npz | path exists) { ^($pin.0) ...($pin | skip 1) notebooks/shared_fit.py fit $f.form ...$inputs $npz $f.rank out+err>> $log }
                    ^($pin.0) ...($pin | skip 1) notebooks/shared_fit.py apply $npz ...$inputs $vertex out+err>> $log
                }
                print $"($f.name): (open --raw $log | lines | last)"
                {fit: $f.name, ok: true, result: (open --raw $log | lines | last)}
            } catch {
                {fit: $f.name, ok: false, result: (if ($log | path exists) { open --raw $log | lines | last } else { "" })}
            }
        }
    })
    let failed = ($done | where not ok)
    if ($failed | is-not-empty) {
        error make {msg: $"failed: ($failed | get fit | str join ', '); see the logs in ($out)"}
    }
    $done | sort-by fit
}

# The fits of the uncompressed tensor (notebooks/mcp_raw.py). Two fits of rank 16
# with other random starts differ, hence three starts there and at rank 8.
const RAW_MCP = [
    [rank, seed];
    [8, 0] [8, 1] [8, 2] [8, 3] [8, 4] [16, 0] [16, 1] [16, 2] [16, 3] [16, 4]
    [32, 0] [32, 1] [32, 2] [32, 3] [32, 4] [64, 0] [64, 1] [64, 2] [64, 3] [64, 4] [128, 0] [128, 1] [128, 2]
]

def raw-names [] { $RAW_MCP | each {|f| $"r($f.rank)-seed($f.seed)" } }

# Fit MCP to the uncompressed tensor on 8³ (all orbitals and displacements,
# notebooks/mcp_raw.py), one fit after the other on all cores of this node.
# Writes the parameters raw-<name>.npz and a log to the results dir, and the
# fit to datasets/LiF/mcp-fits/raw-<name>.rmcraw, which `ironmc cpu run <n>
# --mcp` takes on any grid. The log has the error on 8³ and 12³. Finished fits
# are skipped.
export def raw-mcp [
    --only: list<string>@raw-names # just these fits
    --python: string               # default: $DATA/fit-env/bin/python (torch, numpy, numba)
    --iters: int = 1500            # L-BFGS iterations; at 400 the error of rank 32 still falls
    --longer                       # continue the finished fits of calcs/fits/raw-mcp for --iters more
                                   # iterations; the results are named raw-<name>-long
    --penalty: string              # λ, e.g. 1e-6: adds λ·Σ|term|²/|g|² to the loss, against large terms
                                   # that cancel; the results are named raw-<name>-p<λ>
] {
    let python = ($python | default ($env.DATA? | default "" | path join fit-env bin python))
    if not ($python | path exists) { error make {msg: $"no Python environment at ($python)"} }
    let data = ($env.IRONMC_DATA_ROOT? | default ($ROOT | path expand) | path join datasets LiF)
    let fits = ($data | path join mcp-fits)
    let out = ($env.IRONMC_OUT_DIR? | default $fits)
    mkdir $out
    let missing = ([out/LiF.epmatwp] | append ([8 12] | each {|n| [g evec phonon] | each {|x| $"mcp-fits/($x)-n($n).bin" } } | flatten)
        | where {|f| not ($data | path join $f | path exists) })
    if ($missing | is-not-empty) { error make {msg: $"missing in ($data): ($missing | str join ', ')"} }
    cd $ROOT
    for f in ($RAW_MCP | insert name {|f| $"r($f.rank)-seed($f.seed)" } | where {|f| $only == null or $f.name in $only }) {
        let start = if $longer {
            let old = (glob ($data | path dirname --num-levels 2 | path join calcs fits raw-mcp "*" results $"raw-($f.name).npz"))
            if ($old | length) != 1 { error make {msg: $"($old | length) finished fits ($f.name), expected one"} }
            {START: $old.0}
        } else { {} }
        let f = if $longer { $f | update name $"($f.name)-long" } else { $f }
        let f = if $penalty != null { $f | update name $"($f.name)-p($penalty)" } else { $f }
        let npz = ($out | path join $"raw-($f.name).npz")
        let log = ($out | path join $"raw-($f.name).log")
        with-env {SEED: ($f.seed | into string), ITERS: ($iters | into string), PENALTY: ($penalty | default "0"), MALLOC_MMAP_THRESHOLD_: "4294967296", MALLOC_TRIM_THRESHOLD_: "17179869184", ...$start} {
            if not ($npz | path exists) {
                ^$python notebooks/mcp_raw.py fit $data $"($npz).tmp.npz" $f.rank out+err>> $log
                mv $"($npz).tmp.npz" $npz
            }
            for n in [8 12] {
                ^$python notebooks/mcp_raw.py apply $npz $data $n out+err>> $log
            }
            ^$python notebooks/mcp_raw.py export $npz ($fits | path join $"raw-($f.name).rmcraw") out+err>> $log
        }
        print $"($f.name): (open --raw $log | lines | where $it =~ '^(squared error|frobenius)' | last 3 | str join '; ')"
    }
}

# Tucker tables of the comparison: ranks of the two lattice-vector axes, and the
# largest rank an orbital pair of the rebuilt tensor can have.
const TUCKER = [
    [re, rp, cap];
    [19, 19, 19] [31, 31, 31] [53, 53, 53] [75, 75, 75] [96, 96, 96] [150, 150, 150] [200, 200, 200]
    [512, 19, 114] [512, 31, 186] [512, 53, 318] [512, 75, 450] [512, 96, 512] [512, 150, 512] [512, 200, 512]
]

# Make the 12³ vertices of the comparison from the Wannier tensor, instead of
# uploading them: the vertex dump `compare` reads, the raw Tucker tables
# (notebooks/tucker.py fit and rebuild, then the table) and the SVD tables of
# budget 200, 400, 1600, all side by side on this node. Files go to datasets/LiF/;
# finished ones are skipped. Needs target/release/rmc-ab-initio and
# `cargo build --release --example mcp_accuracy`, both built before.
export def prepare [
    --only: list<string> # just these: dump, e<re>-p<rp>, svd<budget>
    --python: string     # default: $DATA/fit-env/bin/python
] {
    let python = ($python | default ($env.DATA? | default "" | path join fit-env bin python))
    let root = ($env.IRONMC_DATA_ROOT? | default ($ROOT | path expand))
    let data = ($root | path join datasets LiF)
    let table = ($root | path join target release rmc-ab-initio)
    let dump = ($root | path join target release examples mcp_accuracy)
    for f in [$python $table $dump] { if not ($f | path exists) { error make {msg: $"($f) is missing"} } }
    let logs = ($env.IRONMC_OUT_DIR? | default ($data | path join tucker logs))
    mkdir $logs ($data | path join tucker) ($data | path join mcp-fits)
    cd $ROOT
    let tasks = ([{name: dump}]
        | append ($TUCKER | each {|t| {name: $"e($t.re)-p($t.rp)", re: $t.re, rp: $t.rp, cap: $t.cap} })
        | append ([200 400 1600] | each {|b| {name: $"svd($b)", budget: $b} })
        | where {|t| $only == null or $t.name in $only })
    let done = ($tasks | par-each --threads ($tasks | length) {|t|
        let log = ($logs | path join $"($t.name).log")
        with-env {OMP_NUM_THREADS: "7", OPENBLAS_NUM_THREADS: "7", RAYON_NUM_THREADS: (if $t.name == dump { "32" } else { "7" }), GRID_N: "12"} {
            try {
                if $t.name == dump {
                    let files = ([g evec phonon] | each {|x| $data | path join mcp-fits $"($x)-n12.bin" })
                    if not ($files | all {|f| $f | path exists }) {
                        ^$dump dump ...($files | each {|f| $"($f).tmp" }) out+err>> $log
                        for f in $files { mv -f $"($f).tmp" $f }
                    }
                } else {
                    let job = if $t.budget? != null {
                        {dataset: $data, rank: $t.budget, cap: 617, out: ($data | path join tucker $"svd-n12-r($t.budget)-cap617-f32.rmcvtab")}
                    } else {
                        let dir = ($data | path join tucker $t.name)
                        {dataset: $dir, rank: (16 * $t.cap), cap: $t.cap, out: ($dir | path join $"table-n12-r(16 * $t.cap)-cap($t.cap)-f32.rmcvtab")}
                    }
                    if not ($job.out | path exists) {
                        if $t.budget? == null {
                            let npz = ($data | path join tucker $"LiF-tucker-($t.name).npz")
                            if not ($npz | path exists) {
                                ^$python notebooks/tucker.py fit $data $"($npz).tmp.npz" $t.re $t.rp out+err>> $log
                                mv -f $"($npz).tmp.npz" $npz
                            }
                            ^$python notebooks/tucker.py rebuild $npz $data $job.dataset out+err>> $log
                        }
                        ^$table table --dataset $job.dataset --grid 12 --total-rank $job.rank --max-rank $job.cap --out $"($job.out).tmp" out+err>> $log
                        mv -f $"($job.out).tmp" $job.out
                    }
                }
                {task: $t.name, ok: true}
            } catch {|e|
                {task: $t.name, ok: false, error: $e.msg}
            }
        }
    })
    let failed = ($done | where not ok)
    if ($failed | is-not-empty) {
        error make {msg: $"failed: ($failed | get task | str join ', '); see the logs in ($logs)"}
    }
    $done | sort-by task
}
