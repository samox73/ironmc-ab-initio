#!/usr/bin/env nu
# Source archives of this repository and of the framework for a citable
# snapshot, with a manifest, the code version of every calculation, checksums
# and the reproduction guide. Uploads nothing.
#
#   nu zenodo/build.nu --app HEAD --framework main --out ~/zenodo-lif
#   nu zenodo/build.nu check ~/zenodo-lif      # checksums, build and tests from the archives alone
#
# git archive takes committed files only: uncommitted changes are not in it.
const ROOT = (path self | path dirname --num-levels 2)
const REPOS = [
    [name, dir, url];
    ["ironmc-ab-initio", ".", "https://github.com/samox73/ironmc-ab-initio"]
    ["ironmc", "../ironmc", "https://github.com/samox73/ironmc"]
]

# Every calculation with results: its directory, the commits compiled into the
# binary (application+framework, "-dirty" for uncommitted files) and the steps.
def code-versions [app: string] {
    git -C $ROOT ls-tree -r --name-only $app calcs | lines
        | where $it =~ '/results/result-rank\d+-leg\d+\.json$'
        | each {|f| let r = (git -C $ROOT show $"($app):($f)" | from json); {
            result: $f, code: ($r.code? | default "not recorded"), steps: ($r.steps_done? | default 0)
        } }
}

def main [
    --app: string = "HEAD"        # commit of this repository
    --framework: string = "main"  # commit of ../ironmc
    --out: string                 # new directory for the files
] {
    if $out == null { error make {msg: "--out <new directory>"} }
    let out = ($out | path expand)
    if ($out | path exists) { error make {msg: $"($out) exists; name a new directory"} }
    let repos = ($REPOS | each {|r|
        let dir = ($ROOT | path join $r.dir | path expand)
        let commit = (git -C $dir rev-parse --verify $"(if $r.name == 'ironmc' { $framework } else { $app })^{commit}" | str trim)
        if (git -C $dir branch --remotes --contains $commit | is-empty) { print $"warning: ($r.name) ($commit) is not on GitHub yet" }
        $r | merge {dir: $dir, commit: $commit, date: (git -C $dir show -s --format=%cI $commit | str trim)}
    })
    mkdir $out
    for r in $repos {
        # COMMIT stands in for the missing git history; build.rs reads it.
        (git -C $r.dir archive --format=tar.gz $"--prefix=($r.name)/" $"--add-virtual-file=($r.name)/COMMIT:($r.commit)"
            -o ($out | path join $"($r.name).tar.gz") $r.commit)
    }
    let app = ($repos | where name == "ironmc-ab-initio" | first)
    code-versions $app.commit | to tsv | save ($out | path join calculations.tsv)
    git -C $ROOT show $"($app.commit):zenodo/REPRODUCE.md" | save ($out | path join REPRODUCE.md)
    {
        layout: "extract both archives side by side: ironmc/ and ironmc-ab-initio/"
        rustc: (rustc --version | str trim)
        repositories: ($repos | select name url commit date)
    } | to json | save ($out | path join MANIFEST.json)
    cd $out
    ls | get name | sort | each {|f| $"(open --raw $f | hash sha256)  ($f)" } | str join "\n" | $"($in)\n" | save SHA256SUMS
    ls $out | select name size
}

# Test the files of `main` in a temporary directory, away from the checkouts:
# checksums, release build, the tests that need no large input, and the bias
# table from the stored results.
def "main check" [dir: string] {
    let dir = ($dir | path expand)
    cd $dir; ^sha256sum --check --quiet SHA256SUMS
    let tmp = (mktemp --directory)
    for name in $REPOS.name { ^tar -xzf ($dir | path join $"($name).tar.gz") -C $tmp }
    cd ($tmp | path join ironmc-ab-initio)
    ^cargo build --release --locked
    ^cargo test --release --locked --lib
    ^cargo test --release --locked --test datasets_lif
    let version = (^strings target/release/rmc-ab-initio | lines | where $it =~ '\+ironmc-[0-9a-f]{9}' | parse --regex '(?<v>[0-9a-f]{9}\+ironmc-[0-9a-f]{9})' | get v | first)
    let manifest = (open ($dir | path join MANIFEST.json) | get repositories)
    let expected = $"($manifest | where name == ironmc-ab-initio | get commit.0 | str substring 0..8)+ironmc-($manifest | where name == ironmc | get commit.0 | str substring 0..8)"
    if $version != $expected { error make {msg: $"the binary records ($version), expected ($expected)"} }
    ^python3 notebooks/bias.py calcs/systematics/compare-grid | lines | where $it =~ '^n = 120|slice20|tucker-e200' | print
    cd $dir; rm --recursive $tmp
    print $"ok: ($version)"
}
