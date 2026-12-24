#!/usr/bin/env nu
# One-time setup on `replica`, run in a fresh clone (~/rmc/ironmc-ab-initio beside
# ~/rmc/ironmc): the inputs git does not carry, the Python environment of
# `ironmc fits`, and the release build. Finished parts are skipped.
source-env env.nu

const ROOT = (path self | path dirname --num-levels 2)

def main [
    --old: path = ~/ironmc-ab-initio # earlier checkout to take the tensor and SVD tables from
] {
    cd $ROOT
    if not ("../ironmc/Cargo.toml" | path exists) {
        error make {msg: $"the framework is missing: git clone https://github.com/samox73/ironmc.git ($env.DATA)/ironmc"}
    }
    # Commits of results are made here; same author as the checked out commit.
    git config user.name (git log -1 --format=%an | str trim)
    git config user.email (git log -1 --format=%ae | str trim)

    mkdir datasets/LiF/out
    let old = ($old | path expand | path join datasets LiF)
    # Hard links: same filesystem, nothing is copied. These files are never edited.
    for f in ([out/LiF.epmatwp] | append ([20 32 40 50] | each {|n| $"table-n($n)-r800-f32.rmcvtab" })) {
        let to = ("datasets/LiF" | path join $f)
        if not ($to | path exists) { ^ln ($old | path join $f) $to }
    }

    let python = ($env.DATA | path join fit-env bin python)
    if not ($python | path exists) {
        let uv = ($env.DATA | path join uv-env)
        python3 -m venv $uv
        ^($uv | path join bin pip) install --quiet uv
        let uv = ($uv | path join bin uv)
        ^$uv venv --python 3.14 ($env.DATA | path join fit-env)
        ^$uv pip install --python $python torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
        ^$uv pip install --python $python numpy==2.5.5 numba==0.68.1
    }
    ^$python notebooks/shared_fit.py check
    ^$python -c "import torch, numba, numpy; print('python', torch.__version__, numba.__version__, numpy.__version__)"

    cargo build --release
    cargo build --release --example mcp_accuracy --example kernel_bench
    print "setup done"
}
