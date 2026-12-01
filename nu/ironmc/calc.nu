# Calculations: everything that is submitted is a calculation, and a
# calculation is one directory under calcs/ holding its inputs and its outputs:
#
#   calcs/<group>/…/<name>/
#     calc.yaml      why it exists, how it is submitted, what it concluded
#     config.yaml    its run config (run targets only): edit freely before the first submission
#     jobs/<stamp>/  one dir per submission: job.sh, the config it ran, submission.json, logs
#     results/       what the jobs produce: merged.json, run-metadata.json, per-leg files, dumps
#
# The id is the path with dots: guards.n40-free ↔ calcs/guards/n40-free. Groups
# nest to any depth (e0-fit.tau240.n80 ↔ calcs/e0-fit/tau240/n80). `jobs` and
# `results` are reserved names. The engine is not part of the id (`calc list`
# shows it); name a calculation after the question it answers.
#
#   ironmc calc list                                   # open + active calculations
#   ironmc calc new guards.n40-free --config lif-slotmap --set {fixed_tau: false} \
#       --run "ironmc cpu run 40" --question "where is the E(τ) plateau?" --devel --ranks 5
#   ironmc calc new guards.n40-free-b --from guards.n40-free   # fork: same run + config, to be edited
#   ironmc calc edit guards.n40-free                   # config.yaml in $EDITOR
#   ironmc calc check guards.n40-free                  # would the config be accepted? (no queue)
#   ironmc calc start guards.n40-free                  # submit (again = resume)
#   ironmc calc start dispersion.n80 --only [x2 x4]
#   ironmc calc note guards.n40-free "leg 3 hit the deadline in warmup"
#   ironmc calc close guards.n40-free --outcome "plateau from τ ≈ 150"
#   ironmc calc show guards.n40-free                   # entry + config + submissions + results
#   ironmc calc diagnostics guards.n40-free            # does the run need more cycles?
#
# calc.yaml is the bare in-job command (`run`, without --config: the config is
# the file beside it) plus the submission options as fields (`slurm`, see
# slurm.nu SUBMIT_DEFAULTS, plus `rounds`). One calculation answers one
# question; an array job is one calculation, its points `array_dirs`. calc.yaml
# is written only through these commands (which drop any comments in it);
# config.yaml is yours to edit.
#
# Versioning: git tracks calcs/ except the big outputs (*.h5, *.bin, *.out,
# see .gitignore). Every submission copies the config it runs into its job
# dir, with its sha256 and the code commit in submission.json. Once a
# calculation has results its config may only grow max_steps — anything else is
# a new calculation (`calc new --from`), so a results dir never mixes configs.
#
# "active" is derived — an open calculation with job dirs — never stored.
# docs/calculations.md has the whole workflow, including how calcs/ moves
# between this machine and the cluster.

use common.nu [ROOT CALCS config-names config-path run-results]

const RESERVED = [jobs results]
use slurm.nu
use slurm.nu SUBMIT_DEFAULTS

const MODULE = (path self | path dirname)

def calc-dir [id: string] { $CALCS | path join ...($id | split row ".") }

# A calculation's directory relative to the repo root (inputs, jobs/, results/).
def out-dir [c: record] {
    ["calcs"] | append ($c.id | split row ".") | str join "/"
}

def config-file [id: string] { calc-dir $id | path join config.yaml }

def load [] {
    # jobs/ and results/ hold outputs, never calculations.
    glob ($CALCS | path join "**" calc.yaml) --exclude ["**/jobs/**" "**/results/**"] | sort | each {|f|
        let id = ($f | path dirname | path relative-to $CALCS | path split | str join ".")
        open $f | insert id $id | move id --first
    }
}

def store-one []: record -> nothing {
    let c = $in
    mkdir (calc-dir $c.id)
    $c | reject id | to yaml | save -f (calc-dir $c.id | path join calc.yaml)
}

def now [] { date now | format date "%Y-%m-%dT%H:%M:%S%:z" }

def entry [id: string] {
    let f = (calc-dir $id | path join calc.yaml)
    if not ($f | path exists) {
        error make {msg: $"no calculation ($id) under calcs/ — see `ironmc calc list --all`"}
    }
    open $f | insert id $id | move id --first
}

def modify [id: string, change: closure] {
    do $change (entry $id) | store-one
}

def open-ids [] { load | where status != "closed" | get id }
def all-ids [] { load | get id }

# Check `run` against the module without running it. A function body is parsed
# at definition time, which catches a bad flag or type; a misspelled command is
# not a parse error (nu takes an unknown name for an external program), so any
# external call in the body is refused too.
def check-run [run: string] {
    let script = $"use ($MODULE); use ($MODULE) *; def __check [] { ($run) }; ast --flatten ($run | to nuon) | where shape == shape_external | get content | to json --raw"
    let r = (^$nu.current-exe --no-config-file -c $script | complete)
    if $r.exit_code != 0 {
        error make {msg: $"run command does not parse: ($run)\n($r.stderr)"}
    }
    let unknown = ($r.stdout | from json)
    if ($unknown | is-not-empty) {
        error make {msg: $"run command calls ($unknown | str join ', '), which is not an ironmc command \(misspelled?\): ($run) — see `ironmc slurm targets`"}
    }
}

# Every submission of the calculation, oldest first.
def submissions [c: record] {
    let dir = ($ROOT | path join (out-dir $c) jobs)
    if not ($dir | path exists) { return [] }
    ls $dir | where type == dir | get name | sort | each {|d|
        let f = ($d | path join submission.json)
        {job_id: null, submitted_at: null, commit: null, config_sha256: null, points: null}
            | merge (if ($f | path exists) { open $f | select -o job_id submitted_at commit config_sha256 points } else { {} })
            | insert jobdir ($d | path basename)
    }
}

def status-of [c: record, subs: list] {
    if $c.status == "closed" { "closed" } else if ($subs | is-not-empty) { "active" } else { "open" }
}

# Calculations with their derived status. Closed ones are hidden by default.
export def list [
    prefix: string = ""   # only ids starting with this (e.g. a group: `dispersion.`)
    --status: string      # open | active | closed
    --all                 # include closed entries
] {
    load | where {|c| $c.id | str starts-with $prefix } | each {|c|
        let subs = (submissions $c)
        {
            id: $c.id
            status: (status-of $c $subs)
            engine: (slurm run-target $c.run | get -o engine)
            title: $c.title
            submissions: ($subs | length)
            opened: ($c.opened_at | into datetime | date humanize)
        }
    } | where {|r| if $status != null { $r.status == $status } else { $all or $r.status != "closed" } }
}

# Create a calculation from a record (the engine behind `new` and
# `dispersion sweep`):
# {id, run, slurm: {…}, config?: <template|path>, set?: {…}, from?: <id>, title?, question?, blocked_by?}.
export def add [entry: record] {
    let id = ($entry.id? | default "")
    if not ($id =~ '^[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*$') {
        error make {msg: $"id must be dot-separated names using [A-Za-z0-9_-] \(<group>.<name>, groups may nest\); got: ($id)"}
    }
    let reserved = ($id | split row "." | where {|part| $part in $RESERVED })
    if ($reserved | is-not-empty) {
        error make {msg: $"($reserved | first) is a reserved name \(a calculation's outputs live in jobs/ and results/\); got: ($id)"}
    }
    # A directory is a group or a calculation, never both.
    let dir = (calc-dir $id)
    if ($dir | path exists) {
        error make {msg: $"($id) already exists \(as a calculation or as a group\): ($dir)"}
    }
    let parts = ($id | split row ".")
    let inside = (1..<($parts | length) | each {|n| $parts | take $n | str join "." }
        | where {|parent| calc-dir $parent | path join calc.yaml | path exists })
    if ($inside | is-not-empty) {
        error make {msg: $"($inside | first) is a calculation, not a group — ($id) cannot live inside it"}
    }
    if $entry.config? != null and $entry.from? != null {
        error make {msg: "give --config or --from, not both"}
    }
    let source = if $entry.from? != null { entry $entry.from }
    let run = ($entry.run? | default $source.run?)
    if ($run | is-empty) {
        error make {msg: "a calculation needs --run (the in-job command)"}
    }
    if ($run =~ '--config\b') {
        error make {msg: "drop --config from --run: a calculation runs its own config.yaml — choose the template with `calc new --config`"}
    }
    let fields = ($source.slurm? | default {} | merge ($entry.slurm? | default {}))
    # after/chain/dry_run describe one submission; out_dir and config follow from the id.
    let known = ($SUBMIT_DEFAULTS | columns | where {|k| $k not-in [after chain dry_run out_dir config] } | append rounds)
    let unknown = ($fields | columns | where {|k| $k not-in $known })
    if ($unknown | is-not-empty) {
        error make {msg: $"unknown slurm field\(s\): ($unknown | str join ', ') — known: ($known | str join ', ')"}
    }
    check-run $run
    let template = if $source != null {
        let f = (config-file $source.id)
        if ($f | path exists) { $f }
    } else if $entry.config? != null { config-path $entry.config }
    let set = ($entry.set? | default {})
    if $template == null and ($set | is-not-empty) {
        error make {msg: "--set needs a config to change: pass --config or --from"}
    }
    let full = {
        id: $id
        title: ($entry.title? | default "")
        status: "open"
        question: ($entry.question? | default "")
        run: $run
        slurm: $fields
        blocked_by: ($entry.blocked_by? | default [])
        derived_from: $entry.from?
        opened_at: (now)
        closed_at: null
        outcome: null
        notes: []
    }
    $full | store-one
    if $template != null {
        if ($set | is-empty) {
            # A plain copy keeps the template's comments.
            cp $template (config-file $id)
        } else {
            # A misspelled key lands in the file and is refused by `calc check`/`start`.
            open $template | merge $set | to yaml | save (config-file $id)
        }
    }
    $full
}

# Add a calculation: calcs/<id path>/ with calc.yaml and a copy of the chosen
# config, which is then yours to edit (`calc edit`) until the first submission.
# Submission options given here become the calculation's slurm fields; omitted
# ones keep their defaults (slurm.nu SUBMIT_DEFAULTS) at submission time.
export def new [
    id: string                    # <group>.<name>, groups may nest: guards.n40-free, e0-fit.tau240.n80
    --run: string                 # the in-job command, e.g. "ironmc cpu run 40" (no --config)
    --config: string@config-names # template from configs/ (or a path) copied to config.yaml
    --set: record                 # fields to change in that copy, e.g. {max_tau: 60.0, tau_fit: 30.0}
    --from: string@all-ids        # fork another calculation: its config.yaml, and its run and
                                  # slurm fields unless given here
    --title: string
    --question: string            # what the calculation is meant to answer
    --partition: string
    --devel
    --ranks: int
    --time: string
    --cpus: int
    --array-dirs: list<string>
    --rounds: int                 # chained resubmission rounds per `calc start`
    --commit-hash: string
    --blocked-by: list<string>    # ids that must be closed first
] {
    let fields = ({
        partition: $partition, devel: (if $devel { true }), ranks: $ranks,
        time: $time, cpus: $cpus, array_dirs: $array_dirs, rounds: $rounds, commit_hash: $commit_hash
    } | items {|k, v| if $v != null { {$k: $v} } } | compact | into record)
    (add {
        id: $id, run: $run, config: $config, set: $set, from: $from
        title: $title, question: $question, slurm: $fields, blocked_by: $blocked_by
    })
}

# Open a calculation's config.yaml in $EDITOR.
export def edit [id: string@open-ids] {
    let f = (config-file $id)
    if not ($f | path exists) {
        error make {msg: $"($id) has no config.yaml"}
    }
    let editor = ($env.config.buffer_editor? | default $env.EDITOR? | default "vi" | split row " ")
    run-external ($editor | first) ...($editor | skip 1) $f
}

# What `calc start` hands to the submission's pre-flight check: the config, the
# run target it is checked for, and the ranks. null when the calculation has
# no config or its `run` is not a run target (then there is nothing to check).
def preflight [c: record] {
    let f = (config-file $c.id)
    let target = (slurm run-target $c.run)
    if $target == null or not ($f | path exists) { return null }
    {target: $target, config: $f, ranks: ($c.slurm.ranks? | default $SUBMIT_DEFAULTS.ranks)}
}

# Would this calculation's config be accepted? `calc start` runs this check
# itself before queueing, so this is only for an early answer: unknown keys,
# the engine's rules, the grid, and — once the calculation has results — that
# the config still continues them. Builds the binary if needed.
export def check [id: string@open-ids] {
    let c = (entry $id)
    let p = (preflight $c)
    if $p == null {
        print $"($id): nothing to check \(no config.yaml, or `run` is not a run target\)"
        return
    }
    cd $ROOT
    cargo run --quiet --release -p rmc-ab-initio -- ...(slurm check-args $p.target $p.config $p.ranks ($ROOT | path join (out-dir $c)))
}

# Submit a calculation. Repeatable: submitting again resumes the checkpointed
# run. Cluster only. Before anything is queued the code is built and a run
# target's config is checked (`calc check`); a rejected config submits nothing.
export def start [
    id: string@open-ids
    --run: string             # a different in-job command for this submission only, into the same
                              # results dir (e.g. "ironmc tables merge-shards 120" after the shard legs)
    --only: list<string>      # submit just these of the entry's array_dirs (the entry is unchanged)
    --override: record = {}   # slurm fields for this submission only, e.g. {time: "08:00:00", rounds: 2}
    --dry-run                 # print the batch script instead of submitting (single round)
] {
    let c = (entry $id)
    if $c.status == "closed" {
        error make {msg: $"($id) is closed: ($c.outcome)"}
    }
    let blockers = (load | where {|b| $b.id in $c.blocked_by and $b.status != "closed" } | get id)
    if ($blockers | is-not-empty) {
        print $"warning: ($id) is blocked by open calculation\(s\): ($blockers | str join ', ')"
    }
    let body = ($run | default $c.run)
    check-run $body
    let merged = ($c.slurm | merge $override)
    let rounds = ($merged.rounds? | default 1)
    let opts = ($merged | reject -o rounds | upsert out_dir (out-dir $c))
    let config = (config-file $id)
    let opts = if ($config | path exists) { $opts | upsert config $config } else { $opts }
    let opts = if $only == null { $opts } else {
        let all = ($opts.array_dirs? | default [])
        let bad = ($only | where {|label| $label not-in $all })
        if ($bad | is-not-empty) {
            error make {msg: $"--only ($bad | str join ', ') not in ($id)'s array_dirs: ($all | str join ' ')"}
        }
        $opts | upsert array_dirs $only
    }
    if $dry_run {
        return (slurm submit-text $body ($opts | upsert dry_run true))
    }
    if $rounds < 1 { error make {msg: "rounds must be ≥ 1"} }
    mut dep = ""
    mut submitted = []
    for round in 1..$rounds {
        # First round: --chain appends behind rounds still queued from an earlier
        # start instead of refusing; later rounds chain behind the previous one.
        let o = if $dep == "" { $opts | upsert chain true } else { $opts | upsert after $dep }
        let r = (slurm submit-text $body $o)
        if $r.job_id == null {
            error make {msg: $"round ($round): sbatch returned no job id — cannot chain the remaining rounds"}
        }
        $dep = $r.job_id
        $submitted = ($submitted | append {round: $round, job_id: $r.job_id, jobdir: $r.jobdir})
        # jobdir names are stamped to the second; don't let two rounds collide.
        if $round < $rounds { sleep 1sec }
    }
    $submitted
}

# Append a dated note to a calculation.
export def note [id: string@all-ids, text: string] {
    modify $id {|c| $c | upsert notes ($c.notes | append {noted_at: (now), text: $text}) }
}

# Close a calculation with its one-line outcome (the number, or "dropped: reason").
export def close [id: string@open-ids, --outcome: string] {
    if ($outcome | is-empty) {
        error make {msg: "closing needs --outcome \"…\""}
    }
    modify $id {|c| $c | merge {status: "closed", closed_at: (now), outcome: $outcome} }
}

# One calculation in full: the entry, its config, its submissions, and its results so far.
export def show [id: string@all-ids] {
    let c = (entry $id)
    let subs = (submissions $c)
    $c | upsert status (status-of $c $subs)
        | insert dir (out-dir $c)
        | insert config (if (config-file $id | path exists) { open (config-file $id) })
        | insert submissions $subs
        | insert results (try { run-results (out-dir $c) } catch { [] })
}

# One screen per run: estimates with chain-level errors, drift, blocking, and
# whether the run needs more cycles (notebooks/runstats.py; the plots are in
# notebooks/statistics.ipynb). Reads batches.h5, merged.json and the
# diagnostics files — `make download` brings the big ones back, so this runs where
# the Python environment is (`uv sync` once).
export def diagnostics [
    id: string@all-ids
    --target: float           # wanted E₀ error in eV: reports the factor of cycles still needed
] {
    let c = (entry $id)
    let results = ($ROOT | path join (out-dir $c) results)
    let dirs = ($c.slurm.array_dirs? | default [] | each {|label| $results | path join $label })
    for dir in (if ($dirs | is-empty) { [$results] } else { $dirs }) {
        if not ($dir | path join batches.h5 | path exists) {
            print $"($dir): no batches.h5 — the run has not measured yet, or `make download` has not fetched it"
            continue
        }
        cd $ROOT
        ^uv run python notebooks/runstats.py $dir ...(if $target != null { [--target $target] } else { [] })
        print ""
    }
}
