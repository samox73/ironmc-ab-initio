# Slurm on VSC-5 and on the group's cluster `replica`: the queue map, job
# inspection, and the engine that turns a calculation into a batch job.
#
#   ironmc slurm targets        # what can be a calculation's `run`
#   ironmc slurm queue          # your queued/running jobs
#   ironmc slurm logs --tail    # follow the newest job
#   ironmc slurm cancel <id>
#
# Jobs are submitted through calculations (`ironmc calc start <id>`, see
# calc.nu); `submit-text` below is what that calls. A submission of
# calculation <id> writes its scripts, logs and records to
# calcs/<id path>/jobs/<stamp>/ and exports $IRONMC_OUT_DIR =
# calcs/<id path>/results/, where run targets keep their cumulative dumps and
# checkpoint (submitting again resumes).
#
# The job body is nu text replayed inside sbatch, so it must be
# self-contained. Any pipeline works: "ironmc tables shard 80 | ignore".
#
# submit-text prebuilds in release mode before calling sbatch (jobs share
# $DATA, so compiled artifacts carry over and the job never spends walltime
# compiling). On GPU partitions it builds only the gpu-cuda feature set, into
# target-cuda/ (common.nu CUDA_TARGET_DIR): gpu-cuda and no-feature builds never
# share a target dir, so neither can overwrite the other's uplifted binary while
# jobs on other nodes are exec'ing it. dry_run skips the build.
#
# A run target's config is fixed at submission: the freshly built binary checks
# it (`check-config`: unknown keys, the engine's rules, the grid, and that it
# continues the calculation's existing results) BEFORE anything is queued; it
# is then copied to <jobdir>/config.yaml and that copy exported as
# $IRONMC_CONFIG, which the run targets take over any --config. So the job runs
# exactly the config that was checked and recorded, whatever is edited or
# pulled while it waits in the queue.

use common.nu [ROOT config-path]
use cuda.nu

# Queue map. `partition` is the name used in calculations, `nodes` what sbatch
# gets as --partition (a list: slurm takes whichever is free). `cores` is the
# default of `cpus`; `threads` is how many CPUs slurm counts per core.
#
# VSC-5 (zen*): gitlab.tuwien.ac.at vsc5_queues.md, fetched 2026-09-07. replica:
# `scontrol show partition` and `lscpu`, 2026-12-24; no QoS, no walltime limit.
# Its nodes differ, so an entry holds nodes of one kind only: a run has one chain
# per core. There $env.DATA is set by replica/env.nu.
export const PARTITIONS = [
    [partition, nodes, default_qos, devel_qos, max_walltime, gpus, cores, threads, description];
    [zen3_0512, zen3_0512, zen3_0512, zen3_0512_devel, "72:00:00", 0, 128, 2, "VSC-5 default, 512 GB"]
    [zen3_1024, zen3_1024, zen3_1024, null, "72:00:00", 0, 128, 2, "VSC-5 high memory, 1 TB"]
    [zen3_2048, zen3_2048, zen3_2048, null, "72:00:00", 0, 128, 2, "VSC-5 higher memory, 2 TB"]
    [zen2_0256_a40x2, zen2_0256_a40x2, zen2_0256_a40x2, null, "72:00:00", 2, 128, 2, "VSC-5 GPU, 2× A40"]
    [zen3_0512_a100x2, zen3_0512_a100x2, zen3_0512_a100x2, zen3_0512_a100x2_devel, "72:00:00", 2, 128, 2, "VSC-5 GPU, 2× A100"]
    [replica-epyc, "na,mg,cl,s,si", null, null, null, 0, 24, 2, "replica: na, mg, cl, s, si (not p); EPYC 7402P, 24 cores, 500 GB"]
    [replica-xeon, "ipa,spoodie02,spoodie04", null, null, null, 0, 32, 1, "replica: ipa, spoodie02, spoodie04; 2× Xeon Gold 6130, 32 cores, 375 GB"]
    [spoodie05, spoodie05, null, null, null, 0, 40, 1, "replica: 2× Xeon Gold 6248, 40 cores, 750 GB"]
]

const DEVEL_WALLTIME = "00:10:00"

# A submission's options and their defaults: the record `submit-text` takes,
# and (minus the per-submission keys) the `slurm:` block of a calc.yaml. `cpus`
# null means the cores of one node of the partition.
export const SUBMIT_DEFAULTS = {
    time: "04:00:00", partition: "zen3_0512", devel: false, cpus: null, ranks: 1,
    job_name: null, commit_hash: null, out_dir: null, array_dirs: null,
    config: null, after: null, chain: false, dry_run: false
}

# Partition names from the queue map, with their properties as menu hints.
def partition-completions [] {
    $PARTITIONS | each {|row|
        {
            value: $row.partition
            description: ([
                $row.description
                (if $row.devel_qos != null { "devel QoS" })
            ] | compact | str join " — ")
        }
    }
}

# Namespaces whose commands can be dispatched as jobs.
const NAMESPACES = [tables ladder gates test bench qe cpu gpu dispersion fits]

# Dispatchable targets, discovered from scope with their signatures, so the
# list stays current automatically.
def dispatchable [] {
    let pattern = ('^(ironmc )?(' + ($NAMESPACES | str join "|") + ') ')
    scope commands
        | where name =~ $pattern
        | each {|cmd|
            {
                name: ($cmd.name | str replace "ironmc " "")
                description: $cmd.description
                params: ($cmd.signatures | values | get -o 0 | default []
                    | where {|p| $p.parameter_type not-in ["input", "output"] })
            }
        }
        | uniq-by name
}

# The config a job body names itself: `--config <template|path>` in the body
# (resolved under `code_root`), or null. The `config` submit option is the
# other way to give one, and what a calculation's config.yaml arrives as.
export def config-for-body [body: string, code_root: string] {
    let explicit = ($body | parse --regex '--config\s+(?<c>\S+)' | get -o 0.c)
    if $explicit == null { null } else { config-path $explicit $code_root }
}

# What a job body runs, as far as the pre-flight config check needs it: the
# engine whose rules apply, plus the grid and --p-ext when the body states
# them. null for bodies that are not run targets.
# ponytail: sniffed from the body text, like `is_run` in submit-text — a new
# run-like target must be added here too.
export def run-target [body: string] {
    let direct = ($body | parse --regex '\b(?<ns>gpu|cpu) (?<cmd>run|flat)\b(?:\s+(?<grid>\d+))?')
    if ($direct | is-not-empty) {
        let m = ($direct | first)
        let p = ($body | parse --regex '--p-ext\s+\[(?<p>[^\]]*)\]' | get -o 0.p)
        return {
            engine: (if $m.ns == "gpu" { "gpu" } else if $m.cmd == "flat" { "flat" } else { "cpu" })
            grid: (if ($m.grid | is-empty) { 20 } else { $m.grid | into int })
            p_ext: (if $p == null { null } else {
                $p | split row --regex '[\s,]+' | where {|x| $x != "" } | str join ","
            })
        }
    }
    if ($body =~ '\bdispersion point\b') {
        # Its points are grid points by construction (dispersion.nu `decode`).
        return {engine: (if ($body =~ '--cpu\b') { "cpu" } else { "gpu" }), grid: null, p_ext: null}
    }
    null
}

# The config a calculation's results were built with: the newest submission's
# snapshot, once any leg has written a result. null while there are no results
# (any config may start the calculation — also after submissions that died
# before their first leg).
def previous-config [exp_dir: string] {
    if (glob ($exp_dir | path join results "**" "result-rank*-leg*.json") | is-empty) { return null }
    glob ($exp_dir | path join jobs "*" submission.json) | sort | reverse
        | each {|f|
            let name = (open $f | get -o config)
            if $name != null { $f | path dirname | path join $name }
        }
        | where {|snapshot| $snapshot | path exists }
        | get -o 0
}

# The binary's `check-config` arguments for one submission of `target` (a
# `run-target` record) into the calculation dir `exp_dir` (absolute). Shared by
# `submit-text` and `calc check`, so both apply the same rule.
export def check-args [target: record, config: string, ranks: int, exp_dir: string] {
    let previous = (previous-config $exp_dir)
    [check-config --config $config --engine $target.engine --ranks $ranks]
        | append (if $target.grid != null { [--grid $target.grid] } else { [] })
        | append (if $target.p_ext != null { [--p-ext $target.p_ext] } else { [] })
        | append (if $previous != null { [--against $previous] } else { [] })
}

# Every dispatchable target with its arguments and defaults — the catalog of
# what can be a calculation's `run`.
export def targets [] {
    dispatchable | each {|cmd|
        {
            target: $cmd.name
            args: ($cmd.params | each {|p|
                let default = (if $p.parameter_default != null { $"=($p.parameter_default)" } else { "" })
                match $p.parameter_type {
                    "positional" => $"<($p.parameter_name)($default)>"
                    "rest" => $"<($p.parameter_name)...>"
                    "switch" => $"--($p.parameter_name)"
                    "named" => $"--($p.parameter_name)($default)"
                    _ => ""
                }
            } | str join " ")
            description: $cmd.description
        }
    }
}

# Show the encoded queue map.
export def partitions [] { $PARTITIONS }

# Your queued/running jobs.
export def queue [] { squeue --me --format "%.18i %.30j %.18P %.24q %.10T %.19S %.10M %R" }

# Finished jobs from slurm accounting, newest first (running/pending live in
# `queue`). --since takes sacct time syntax: now-2days, 2026-09-01, …
export def history [
    --since: string = "now-7days"
    --all (-a)          # include still-running/pending jobs too
] {
    let rows = (sacct -X --noheader --parsable2 --starttime $since
        --format JobID,JobName,Partition,State,Elapsed,End,ExitCode
        | lines
        | where {|line| $line != "" }
        | each {|line|
            let cols = ($line | split row "|")
            {
                job_id: ($cols | get 0)
                name: ($cols | get 1)
                partition: ($cols | get 2)
                state: ($cols | get 3)
                elapsed: ($cols | get 4)
                end: ($cols | get 5)
                exit_code: ($cols | get 6)
            }
        })
    let rows = if $all { $rows } else {
        $rows | where {|row| not ($row.state in ["RUNNING", "PENDING"]) }
    }
    # sacct returns ascending job order; newest on top reads better.
    $rows | reverse
}

def slurm-logdir [] { $env.DATA | path join ironmc slurm }

# A job's .out file(s): under its calculation, calcs/**/jobs/<stamp>/, or in
# the archive trees runs/**/jobs/ and slurm/. `filename` is a glob (e.g.
# job-123.out, *.out).
def job-log-search [filename: string] {
    [
        ($ROOT | path join calcs "**" jobs "*" $filename)
        ($ROOT | path join runs "**" jobs "*" $filename)
        (slurm-logdir | path join "*" $filename)
    ] | each {|p| try { ls ($p | into glob) } catch { [] } } | flatten
}

# Newest job id in your queue (by submission time), or null when nothing is queued.
def newest-job-id [] {
    if (which squeue | is-empty) { return null }
    let ids = (squeue --me --noheader --sort=-V --format "%i" | lines | str trim | where {|l| $l != "" })
    if ($ids | is-empty) { null } else { $ids | first }
}

# A job's stdout path: from scontrol while slurm still knows the job, else from
# the submit log dir (`<name>-<jobid>.out`).
def stdout-path [job_id: string] {
    let info = (try { do { scontrol show job $job_id } | complete } catch { {exit_code: 127, stdout: ""} })
    if $info.exit_code == 0 {
        let parsed = ($info.stdout | parse -r 'StdOut=(?<path>\S+)')
        if ($parsed | is-not-empty) { return ($parsed | first | get path) }
    }
    let hits = (job-log-search $"job-($job_id).out")
    if ($hits | is-empty) {
        error make {msg: $"cannot resolve stdout of job ($job_id): not in scontrol, no job-($job_id).out under ($ROOT)/calcs, ($ROOT)/runs or (slurm-logdir)"}
    }
    $hits | first | get name
}

# Completion menu for queued/running job ids: `<id>   <name> [<state>]`, newest
# first; the name/state column is a visual guide — selecting inserts only the id.
def queued-job-completions [] {
    if (which squeue | is-empty) { return [] }
    squeue --me --noheader --sort=-V --format "%i\t%j\t%T"
        | lines
        | str trim
        | where {|line| $line != "" }
        | each {|line|
            let cols = ($line | split row "\t")
            {
                value: ($cols | get 0)
                description: $"($cols | get -o 1 | default '')  [($cols | get -o 2 | default '?')]"
            }
        }
}

# The queue plus the finished jobs of `history` (last 7 days), for `logs`.
def job-id-completions [] {
    let finished = (try { history } catch { [] }
        | each {|j| {value: $j.job_id, description: $"($j.name)  [($j.state)]"} })
    {
        options: {sort: false}
        completions: (queued-job-completions | append $finished)
    }
}

# Print a job's stdout log. Defaults to your newest queued/running job (or, with
# an empty queue, the newest log file). --tail keeps watching (Ctrl-C to stop);
# it also waits for the file when the job is still pending.
export def logs [
    job_id?: string@job-id-completions  # slurm job id; any job, not only a calculation's
    --tail (-t)             # follow live via tail -F instead of a one-shot cat
    --lines (-n): int = 50  # trailing lines to show when following
] {
    let id = ($job_id | default (newest-job-id))
    let path = if $id != null {
        stdout-path $id
    } else {
        let logs = (job-log-search "*.out" | sort-by modified)
        if ($logs | is-empty) {
            error make {msg: $"no job id given, queue is empty, and no logs under calcs/, runs/ or (slurm-logdir)"}
        }
        $logs | last | get name
    }

    if $tail {
        print $"following ($path) — Ctrl-C to stop"
        tail -n $lines -F $path
    } else if ($path | path exists) {
        open --raw $path
    } else {
        print $"($path) does not exist yet — job still pending? try --tail to wait for it"
    }
}

# Cancel queued/running jobs. Requires explicit ids (no "newest" default —
# cancelling shouldn't guess); tab completes them from your queue.
export def cancel [
    ...job_ids: string@queued-job-completions  # one or more job ids
] {
    if ($job_ids | is-empty) {
        error make {msg: "no job id given; try `ironmc slurm cancel <tab>`"}
    }
    scancel ...$job_ids
    print $"cancelled: ($job_ids | str join ', ')"
    queue
}

# Submit one job: the body as text, the options as a record (missing keys take
# $SUBMIT_DEFAULTS). Called by `ironmc calc start`, which checks that the body
# parses. Option notes:
#   out_dir     calcs/<id path>: scripts/logs/records go to <out_dir>/jobs/<stamp>/,
#               and the job sees $IRONMC_OUT_DIR = <out_dir>/results
#   config      the config a run target runs with (template name or path)
#   ranks       independent MC ranks (each reads $SLURM_PROCID): GPU partitions
#               pack one per GPU, CPU partitions give each a whole node
#   array_dirs  slurm job array: one task per entry, each with its own
#               $IRONMC_OUT_DIR = <out_dir>/results/<entry>; the body is the same
#               for every task — anything task-specific is decoded from the subdir
#   commit_hash pin the job's code: build in a detached worktree of this commit;
#               the job runs that tree (data paths stay in the main checkout via
#               $IRONMC_DATA_ROOT) and removes the worktree when it finishes
#   after       chain behind this job id (--dependency=afterany)
#   chain       if jobs of this calculation are already queued, chain behind the
#               newest of them instead of refusing
#   devel       devel QoS: walltime capped at 10 minutes
#   dry_run     print the batch script instead of submitting
export def submit-text [
    body: string        # e.g. "ironmc cpu run 40"
    opts: record = {}   # e.g. {out_dir: calcs/guards/n40, devel: true, ranks: 5}
] {
    let unknown = ($opts | columns | where {|k| $k not-in ($SUBMIT_DEFAULTS | columns) })
    if ($unknown | is-not-empty) {
        error make {msg: $"unknown submit option\(s\): ($unknown | str join ', ') — known: ($SUBMIT_DEFAULTS | columns | str join ', ')"}
    }
    let o = ($SUBMIT_DEFAULTS | merge $opts)
    let time = $o.time
    let partition = $o.partition
    let devel = $o.devel
    let ranks = $o.ranks
    let job_name = $o.job_name
    let commit_hash = $o.commit_hash
    let out_dir = $o.out_dir
    let array_dirs = $o.array_dirs
    let config = $o.config
    let after = $o.after
    let chain = $o.chain
    let dry_run = $o.dry_run
    let body = ($body | str trim)
    if ($body | is-empty) {
        error make {msg: "empty job"}
    }
    # job.sh replays the body inside a single-quoted bash string; a ' in the
    # body would end that string early and run the rest as shell.
    if ($body | str contains "'") {
        error make {msg: "the job must not contain single quotes — nu string literals can use double quotes instead"}
    }
    if ($env.DATA? | is-empty) {
        error make {msg: "submit needs $env.DATA (the directory that holds both checkouts) — run it on the cluster; on replica first `source-env replica/env.nu`"}
    }
    # The charset keeps the path safe to embed unquoted in job.sh and #SBATCH
    # directives.
    if ($out_dir == null) or (not ($out_dir =~ '^calcs/[A-Za-z0-9_/-]+$')) {
        error make {msg: $"out_dir must be a calculation dir, calcs/<group>/…/<name>; got: ($out_dir)"}
    }
    if ($body =~ '--out-dir[=\s]+\S+') {
        error make {msg: "drop --out-dir from the job: a calculation's outputs go to its own results dir"}
    }
    # A run target never starts on whatever config happens to be on disk when
    # the job leaves the queue: its config is named here and fixed below.
    let target = (run-target $body)
    let body_config = ($body =~ '--config\s+\S+')
    if $config != null and $body_config {
        error make {msg: "the config is given twice: as a submit option and as `--config` inside the job — keep one"}
    }
    let has_config = ($config != null or $body_config)
    if $target != null and not $has_config {
        error make {msg: "a run target needs a config: the calculation has no config.yaml (templates: `ironmc configs list`)"}
    }
    # Array entries become results/ subdirs and are spliced unquoted into a bash
    # array literal — same charset discipline as out_dir, no separators.
    if $array_dirs != null {
        if ($array_dirs | is-empty) {
            error make {msg: "array_dirs needs at least one entry"}
        }
        let bad = ($array_dirs | where {|d| not ($d =~ '^[A-Za-z0-9._-]+$') })
        if ($bad | is-not-empty) {
            error make {msg: $"array_dirs entries must be plain dir names using [A-Za-z0-9._-]; got: ($bad | str join ', ')"}
        }
        if ($array_dirs | uniq | length) != ($array_dirs | length) {
            error make {msg: "array_dirs entries must be unique — duplicate tasks would race on one results subdir"}
        }
    }
    let row = ($PARTITIONS | where partition == $partition)
    if ($row | is-empty) {
        error make {msg: $"unknown partition ($partition); see `ironmc slurm partitions`"}
    }
    let row = ($row | first)
    let cpus = ($o.cpus | default $row.cores)

    # The QoS is partition-determined (default QoS = partition name), so
    # there is no separate --qos knob; --devel picks the devel variant. replica
    # has none (null).
    let qos = if $devel {
        if $row.devel_qos == null {
            error make {msg: $"partition ($partition) has no devel QoS — only zen3_0512 and zen3_0512_a100x2 do"}
        }
        $row.devel_qos
    } else { $row.default_qos }

    if not ($time =~ '^\d{1,3}:\d{2}:\d{2}$') {
        error make {msg: $"walltime ($time) is not HH:mm:ss"}
    }
    let parts = ($time | split row ":" | each {|part| $part | into int })
    let requested_secs = ($parts.0 * 3600 + $parts.1 * 60 + $parts.2)
    # The devel QoS caps walltime at 10 minutes; a shorter --time is honored.
    let capped = ($devel and $requested_secs > 600)
    let walltime_secs = if $capped { 600 } else { $requested_secs }
    let time = if $capped { $DEVEL_WALLTIME } else { $time }

    let name = ($job_name | default (
        $body | str replace --regex '^ironmc\s+' ''
              | str replace --all --regex '[^A-Za-z0-9._]+' '-'
              | str trim --char "-"
    ))
    # Fold the calculation into the default name: distinct calculations with
    # the same body must stay tellable-apart in squeue/history/completions,
    # and the still-queued guard below matches jobs by name.
    let name = if $job_name == null {
        $"($name)-($out_dir | str replace --regex '^calcs/' '' | str replace --all --regex '[^A-Za-z0-9._]+' '-')"
    } else { $name }
    # --chain: resolve the newest queued job of this calculation into an afterany
    # dependency (ArrayJobID = the base id for array jobs, ids monotone in
    # submission time = the chain tail). Setting $after here also skips the
    # still-queued guard below, which matches by the same name rule.
    let after = if $after == null and $chain and (which squeue | is-not-empty) {
        let exp = ($out_dir | str replace --regex '^calcs/' ''
            | str replace --all --regex '[^A-Za-z0-9._]+' '-')
        let clash = (squeue --me --noheader --Format "ArrayJobID:20,Name:256" | lines
            | each {|line| $line | str trim | split row --regex '\s+' }
            | where {|cols| ($cols | length) >= 2 }
            | where {|cols| ($cols.1 == $name) or ($cols.1 | str ends-with $"-($exp)") })
        if ($clash | is-empty) { null } else {
            let tail = ($clash | each {|cols| $cols.0 | into int } | math max | into string)
            print $"--chain: queued ($clash | length) job\(s\) of this calculation — chaining afterany:($tail)"
            $tail
        }
    } else { $after }
    let stamp = (date now | format date "%Y%m%d-%H%M%S")
    let root = ($env.DATA | path join ironmc-ab-initio)
    # Run targets (cpu/gpu run|flat) accumulate dumps in the run dir and resume
    # from a checkpoint there; every other target just returns a value. The run
    # dir reaches the job as $IRONMC_OUT_DIR (run targets read it as their
    # --out-dir default) — never by editing the body text, so any body shape
    # works. ponytail: run-ness is sniffed from the body text — a new run-like
    # target must be added to this regex; misclassification is benign
    # ($IRONMC_OUT_DIR is exported regardless; only merge/stdout capture differ).
    let is_run = ($body =~ '\b(gpu|cpu) (run|flat)\b|\bdispersion point\b')
    # A calculation dir holds jobs/ (one dir per submission: scripts, logs,
    # records) beside results/ (the single dump set they build). The stamp makes
    # lexicographic order = submission order = job-id order (ids are monotone in
    # time), and the dir is known before sbatch, so scripts, output, and
    # results are born in their final place.
    let jobdir = ($root | path join $out_dir jobs $stamp)
    # Where a run target's cumulative dumps land (absolute): exported as
    # $IRONMC_OUT_DIR and merged all-ranks/all-legs at the end of the job.
    let run_dir = ($root | path join $out_dir results)
    let script = ($jobdir | path join "job.sh")
    # Pinned jobs run the code of a detached worktree (unique per submission,
    # so cleanup by one job can never yank another's tree); data paths keep
    # resolving into the main repo through $IRONMC_DATA_ROOT.
    let pinned = if $commit_hash != null {
        let hash = (git -C $root rev-parse --verify --short=9 $commit_hash | str trim)
        $root | path join ".worktrees" $"($hash)-($stamp)"
    } else { null }
    let code_root = ($pinned | default $root)
    let modpath = ($code_root | path join nu ironmc)
    let nu_exe = $nu.current-exe
    # Resolve cargo NOW and embed its directory: the batch shell on the compute
    # node does not reliably inherit the login PATH (fail here, not in-queue).
    let cargo_dir = (which cargo | get -o 0.path | default "" | path dirname)
    if $cargo_dir == "" {
        error make {msg: "cargo not found in PATH at submit time — load/install the rust toolchain first"}
    }

    # --ranks = independent MC ranks (each its own $SLURM_PROCID + RankDump). A
    # GPU partition packs ranks onto GPUs (≤ gpus/node, or a multiple → several
    # nodes); a CPU partition gives each rank a whole node (1 rank/node, all
    # cores) — this is how the devel QoS's 5 zen3 nodes become one 640-core run.
    if $ranks < 1 {
        error make {msg: "--ranks must be ≥ 1"}
    }
    if $row.gpus > 0 and $ranks > $row.gpus and $ranks mod $row.gpus != 0 {
        error make {msg: $"($partition) has ($row.gpus) GPUs per node; --ranks must be ≤ ($row.gpus) or a multiple of it"}
    }
    let nodes = if $row.gpus > 0 {
        if $ranks > $row.gpus { $ranks // $row.gpus } else { 1 }
    } else {
        $ranks
    }
    let ranks_per_node = if $ranks > 1 { ($ranks // $nodes) } else { 1 }
    let ntasks = $ranks
    # Slurm counts hardware threads, two per core on VSC-5: --cpus-per-task=128 is
    # 64 cores, and an srun step cannot leave them. A CPU task therefore requests
    # all threads of its `cpus` cores, and rayon runs one thread per core.
    # Measured 2026-12-16 (n = 120, one node, 128 chains): 5.09e6 steps/s on 128
    # threads, 6.09e6 on 256; 256 chains on 256 threads are slower (4.62e6).
    let cpus_per_task = if $row.gpus == 0 {
        $row.threads * $cpus
    } else if $ranks > 1 { $cpus // $ranks_per_node } else { $cpus }
    let rayon_threads = if $row.gpus == 0 { $cpus | into string } else { "${SLURM_CPUS_PER_TASK:-128}" }
    # The GPU count is a per-partition constant (queue map above). VSC-5's
    # submit filter would default to all node GPUs anyway, but it only parses
    # --gres=gpu:N — never use --gpus-per-task (jobs pend forever); the
    # per-task device split happens via CUDA_VISIBLE_DEVICES in the task
    # script instead.
    let gpu_directives = if $row.gpus > 0 {
        [$"#SBATCH --gres=gpu:($row.gpus)"]
    } else {
        []
    }
    # A job array: every #SBATCH directive above applies to EACH task (an
    # 11-entry array on a 2-GPU partition with --ranks 2 = 11 tasks × 1 node ×
    # 2 ranks, scheduled as nodes free up). %A/%a keep per-task logs apart.
    let array_directives = if $array_dirs != null {
        [$"#SBATCH --array=0-(($array_dirs | length) - 1)"]
    } else { [] }
    # afterany (not afterok): a walltime-killed or failed round must not block
    # the next one — the checkpointed resume picks up whatever state exists.
    let array_directives = if $after != null {
        $array_directives | append $"#SBATCH --dependency=afterany:($after)"
    } else { $array_directives }
    let output_file = if $array_dirs != null { "job-%A-%a.out" } else { "job-%j.out" }
    let lines = ([
        "#!/bin/bash"
        $"#SBATCH --job-name=($name)"
        $"#SBATCH --partition=($row.nodes)"
        (if $qos != null { $"#SBATCH --qos=($qos)" })
        $"#SBATCH --time=($time)"
        $"#SBATCH --nodes=($nodes)"
        $"#SBATCH --ntasks=($ntasks)"
        $"#SBATCH --cpus-per-task=($cpus_per_task)"
    ] | compact | append $gpu_directives
      | append $array_directives
      | append [
        $"#SBATCH --output=($jobdir)/($output_file)"
        ""
        $"export PATH=\"($cargo_dir):$HOME/.cargo/bin:$PATH\""
        "# Explicit rayon pool size; falls back to cgroup autodetection otherwise."
        $"export RAYON_NUM_THREADS=\"($rayon_threads)\""
        $"export IRONMC_DATA_ROOT=\"($root)\""
        "# VSC-5's slurm does not export the job end time, so ask for it. Start of"
        "# this script + walltime is only the fallback: when the filesystem hangs the"
        "# script starts late (5 min on 2026-12-23) and that end lies after the real one."
        "JOB_START=$(date +%s)"
        "JOB_END=$(timeout 30 squeue --noheader --jobs \"$SLURM_JOB_ID\" --format %e 2>/dev/null)"
        "JOB_END=$([ -n \"$JOB_END\" ] && date -d \"$JOB_END\" +%s 2>/dev/null)"
        "echo \"slurm-provided SLURM_JOB_END_TIME: ${SLURM_JOB_END_TIME:-unset}\""
        ("export SLURM_JOB_END_TIME=\"${SLURM_JOB_END_TIME:-${JOB_END:-$((JOB_START + " + ($walltime_secs | into string) + "))}}\"")
        $"export IRONMC_OUT_DIR=\"($run_dir)\""
    ] | append (if $has_config {
        # The snapshot written below: run targets take it over any --config.
        [$"export IRONMC_CONFIG=\"($jobdir)/config.yaml\""]
    } else { [] })
      | append (if $array_dirs != null {
        # Each array task narrows the run dir to its own subdir: run targets,
        # checkpoints, and the merge below all follow $IRONMC_OUT_DIR, so the
        # tasks stay fully disjoint on disk.
        [
            $"ARRAY_DIRS=\(($array_dirs | str join ' ')\)"
            "export IRONMC_OUT_DIR=\"$IRONMC_OUT_DIR/${ARRAY_DIRS[$SLURM_ARRAY_TASK_ID]}\""
            "echo \"array task ${SLURM_ARRAY_TASK_ID}: IRONMC_OUT_DIR=$IRONMC_OUT_DIR\""
        ]
    } else { [] }))
    # `cpu run`/`gpu run` write their own result files into the run dir, so their
    # stdout is purely a log; every other target's return value is captured into
    # the job dir (`save` picks the format from the .json extension). Import both
    # prefixed and flat so the body works however the module was loaded.
    # A failed step must fail the job: without these checks the script's exit
    # status is that of its last line (the merge guard below), so a dead run
    # showed up as COMPLETED and chained legs kept firing. The step status is
    # not enough on its own — on 2026-09-25 every CPU rank exited 0 after 1 s
    # without running — so a run target must also have written one
    # result-rank*-leg*.json per rank during this job.
    let step_check = [
        "status=$?"
        "if [ $status -ne 0 ]; then echo \"job step failed with exit status $status\" >&2; exit $status; fi"
    ]
    let result_check = if $is_run {
        [
            ("written=$(find \"$IRONMC_OUT_DIR\" -maxdepth 1 -name 'result-rank*-leg*.json' -newermt \"@$((JOB_START - 60))\" 2>/dev/null | wc -l)")
            $"if [ \"$written\" -lt ($ranks) ]; then echo \"run step exited 0 but only $written of ($ranks) ranks wrote a result-rank*-leg*.json into $IRONMC_OUT_DIR — the run did not happen\" >&2; exit 3; fi"
        ]
    } else { [] }
    let invoke_lines = if $is_run {
        [$"'($nu_exe)' -c 'use ($modpath); use ($modpath) *; \(($body)\)'"] | append $step_check | append $result_check
    } else {
        [
            $"RESULT=\"($jobdir)/result-${SLURM_JOB_ID}.json\""
            $"'($nu_exe)' -c 'use ($modpath); use ($modpath) *; \(($body)\) | save -f '\"$RESULT\""
        ] | append $step_check | append [
            "echo; echo '=== result ==='; cat \"$RESULT\""
        ]
    }
    let lines = ($lines | append $invoke_lines)
    # `run_dir` is where a run target's
    # cumulative dumps land; merge them all-ranks/all-legs at the end of the job.
    # For non-run targets the compgen guard makes this a no-op.
    # The merge runs the binary this partition's submit prebuilt (target-cuda
    # on GPU partitions, target on CPU ones) — never the other build's.
    let bin = if $row.gpus > 0 {
        $code_root | path join target-cuda release rmc-ab-initio
    } else {
        $code_root | path join target release rmc-ab-initio
    }
    let merge_lines = [
        # $IRONMC_OUT_DIR = run_dir, narrowed per-task in array jobs — merging
        # only this task's own subdir keeps concurrent tasks race-free.
        'DUMPS="$IRONMC_OUT_DIR"'
        "if compgen -G \"$DUMPS/batches-rank*.bin\" > /dev/null; then"
        $"    '($bin)' merge --out \"$DUMPS/merged.json\" \"$DUMPS\"/batches-rank*.bin || exit $?"
        "    echo; echo '=== merged report (all ranks, all legs) ==='; cat \"$DUMPS/merged.json\""
        # The batch dumps stay on the cluster (`make download` skips them), so the
        # notebook's batches.h5 is made here, where they are.
        $"    '($bin)' export --out \"$DUMPS/batches.h5\" \"$DUMPS\"/batches-rank*.bin || exit $?"
        "fi"
    ]
    # Multi-rank jobs: each srun task runs the target with its own $SLURM_PROCID
    # (rank) and result file. GPU tasks bind one device each; CPU tasks take a
    # whole node. Rank-aware targets (cpu run / gpu run) read $SLURM_PROCID.
    let task_script = ($jobdir | path join "task.sh")
    let task_text = if $ranks > 1 {
        let cuda_bind = if $row.gpus > 0 {
            [
                "# One GPU per task: bind by node-local task id unless slurm already"
                "# restricted this task to a single device."
                "if [ -z \"${CUDA_VISIBLE_DEVICES:-}\" ] || [[ \"$CUDA_VISIBLE_DEVICES\" == *,* ]]; then"
                "    export CUDA_VISIBLE_DEVICES=${SLURM_LOCALID:-0}"
                "fi"
            ]
        } else { [] }
        let task_body = if $is_run {
            [$"'($nu_exe)' -c 'use ($modpath); use ($modpath) *; \(($body)\)'"]
        } else {
            [
                $"RESULT=\"($jobdir)/result-${SLURM_JOB_ID}-rank${SLURM_PROCID}.json\""
                $"'($nu_exe)' -c 'use ($modpath); use ($modpath) *; \(($body)\) | save -f '\"$RESULT\""
                "status=$?"
                "echo; echo \"=== result rank ${SLURM_PROCID} ===\"; cat \"$RESULT\""
                "exit $status"
            ]
        }
        # Print each task's actual core count — the first thing to check if a CPU
        # multi-rank run is slow (rayon can only use what srun binds to the task).
        let diag = ["echo \"rank ${SLURM_PROCID}: nproc=$(nproc) cpus-per-task=${SLURM_CPUS_PER_TASK} rayon=${RAYON_NUM_THREADS}\""]
        (["#!/bin/bash"] | append $cuda_bind | append $diag | append $task_body | str join "\n")
    } else { null }
    let lines = if $ranks > 1 {
        # srun (slurm ≥ 22.05) no longer inherits --cpus-per-task from the batch
        # allocation, so each task would be pinned to a single CPU and rayon would
        # run on a ~1-core cpuset (measured: ~25× slowdown). Pass it explicitly so
        # every task gets its full node's cores.
        ($lines | drop ($invoke_lines | length) | append [$"srun --cpus-per-task=($cpus_per_task) bash '($task_script)'"] | append $step_check | append $result_check | append $merge_lines)
    } else {
        ($lines | append $merge_lines)
    }
    # A pinned job removes its private worktree when it finishes, so target/
    # dirs don't accumulate (a killed job leaves one; `git worktree remove`).
    let lines = if $pinned != null {
        ($lines | append [$"git -C '($root)' worktree remove --force '($pinned)' || true"])
    } else { $lines }
    let script_text = ($lines | str join "\n")

    if $dry_run {
        # Nothing is written on a dry run — no stray <stamp> dirs in the tree.
        print $script_text
        if $task_text != null { print $"\n# --- task.sh ---\n($task_text)" }
        return {script: null, submitted: false}
    }
    # A second job writing the same <out-dir>/results mid-run corrupts the
    # checkpointed resume, so refuse while any job of this calculation is still
    # in the queue. Default names end in the folded calculation dir, so matching
    # that suffix also catches a *different* body into the same dir (e.g.
    # merge-shards submitted while the shard legs are still running). Explicit
    # --job-name jobs are only caught on an exact name match.
    if $after == null and (which squeue | is-not-empty) {
        # (An --after submission is exempt: the dependency itself serializes
        # writes against the queued rounds it chains behind.)
        # --Format with an explicit width: the default %j column truncates
        # long names, and ours carry the whole body + calculation path.
        let queued = (squeue --me --noheader --Format "Name:256" | lines | str trim)
        let exp = ($out_dir | str replace --regex '^calcs/' ''
            | str replace --all --regex '[^A-Za-z0-9._]+' '-')
        let clash = ($queued | where {|q| $q == $name or ($q | str ends-with $"-($exp)") })
        if ($clash | is-not-empty) {
            error make {msg: $"($clash | first) is already queued/running — wait or `ironmc slurm cancel` it before submitting another job into ($run_dir)"}
        }
    }
    # Build everything the target might run, so `cargo run` inside the job is
    # a no-op exec instead of eating walltime (a failed build aborts here,
    # before anything is queued). A pinned job builds in its own detached
    # worktree; the main checkout is untouched.
    if $pinned != null {
        git -C $root worktree add --detach $pinned $commit_hash
        # Cargo.toml reaches the framework as ../ironmc; from a worktree under
        # .worktrees/ that is .worktrees/ironmc, so point it at the real sibling
        # checkout. Only this repo's code is pinned — the framework is whatever
        # that checkout holds (build.rs records its commit in the binary).
        let fw_link = ($root | path join .worktrees ironmc)
        if not ($fw_link | path exists) {
            ^ln -s ($root | path dirname | path join ironmc) $fw_link
        }
    }
    cd $code_root
    # A template name resolves under $code_root, so a pinned job takes that
    # commit's template; a path (a calculation's config.yaml) is used as given.
    let cfg_src = if $config != null { config-path $config $code_root } else { config-for-body $body $code_root }
    if $row.gpus > 0 {
        # GPU jobs run the gpu-cuda binary (`cargo run --features gpu-cuda`), so
        # build exactly that feature set — and ONLY it. A plain `--workspace`
        # build compiles cubecl/rmc-ab-initio *without* gpu-cuda; the lines below
        # then build them *with* it. Cargo keeps one feature variant per target
        # dir, so having both toggles the `cubecl/cuda` feature off then on and
        # recompiles cubecl + rmc-ab-initio on every submit.
        # Building only the gpu-cuda set keeps the cache warm across submits.
        # cudarc pins the CUDA version via CUDA_PATH at build time; match the
        # toolkit the in-job `ironmc cuda load` will point at.
        cuda load
        # --quiet: hide the status/"Executable ..." listings (repeated N times by
        # chained --rounds submissions); warnings and errors still print.
        # Into target-cuda (CUDA_TARGET_DIR in common.nu), never target/: the
        # in-job gpu-cuda `cargo run`s use that dir, so gpu-cuda and no-feature
        # binaries can never overwrite each other's uplifted executable.
        let cuda_target = ($code_root | path join target-cuda)
        cargo build --quiet --release -p rmc-ab-initio --features gpu-cuda --target-dir $cuda_target
        # `gpu parity` runs cargo test in-job; precompile the test binaries.
        cargo test --quiet --release -p rmc-ab-initio --features gpu-cuda --target-dir $cuda_target --no-run
    } else {
        cargo build --quiet --release
        # ponytail: `bench mcp` runs an example, which the build above skips;
        # sniffed from the body so the job does not compile it on walltime. A
        # general rule (build the examples a body names) when a second one comes.
        if ($body =~ '\bbench mcp\b') { cargo build --quiet --release --example mcp_bench }
    }
    # Pre-flight, with the binary just built: a config the run would reject —
    # or one that does not continue the results already in this calculation —
    # fails here, before a job dir exists and before anything waits in the queue.
    if $target != null {
        ^$bin ...(check-args $target $cfg_src $ranks ($root | path join $out_dir))
    }
    mkdir $jobdir
    $script_text | save -f $script
    if $task_text != null { $task_text | save -f $task_script }
    # The job runs this copy ($IRONMC_CONFIG), not the file it was made from.
    if $cfg_src != null {
        cp $cfg_src ($jobdir | path join config.yaml)
    }
    let out = (sbatch $script | str trim)
    print $out
    let id = ($out | parse "Submitted batch job {id}" | get -o 0.id)
    # The submission's own record, beside its scripts: where `ironmc calc`
    # reads a calculation's submissions from.
    {
        job_id: $id
        submitted_at: (date now | format date "%Y-%m-%dT%H:%M:%S%:z")
        commit: (try { git -C $code_root rev-parse --short HEAD | str trim } catch { null })
        # Tracked files differ from that commit (the binary records the same).
        dirty: (try { git -C $code_root status --porcelain --untracked-files=no | str trim | is-not-empty } catch { null })
        config: (if $cfg_src != null { "config.yaml" })
        config_sha256: (if $cfg_src != null { open --raw $cfg_src | hash sha256 })
        body: $body
        points: $array_dirs
        after: $after
    } | save -f ($jobdir | path join submission.json)
    {
        jobdir: $jobdir
        run_dir: $run_dir
        # Only single-rank non-run targets save a return value; a run target's
        # data is run_dir, multi-rank results are result-<id>-rank<r>.json.
        result: (if $id != null and not $is_run and $ranks == 1 { $jobdir | path join $"result-($id).json" } else { null })
        job_id: $id
        partition: $partition
        qos: $qos
        time: $time
        submitted: true
    }
}
