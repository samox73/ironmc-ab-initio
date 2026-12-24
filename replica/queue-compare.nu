#!/usr/bin/env nu
# Queue the 12³ comparison on `replica` (calcs/fits/compare-n12-replica and
# calcs/systematics/compare-replica): the fits first, then the runs whose vertex
# exists, then the runs that wait for a fit. Calculations that already have a
# submission are skipped, so it can be started again.
source-env env.nu
use ../nu/ironmc

const ROOT = (path self | path dirname --num-levels 2)

def calc-dir [id: string] { $ROOT | path join calcs ...($id | split row ".") }

# Submit `id` behind the job `after` (null: at once) and return its job id.
def queue [id: string, after?: string] {
    let old = (glob (calc-dir $id | path join jobs "*" submission.json) | sort)
    if ($old | is-not-empty) {
        let job = ($old | last | open $in | get job_id | into string)
        print $"($id): already submitted as ($job)"
        return $job
    }
    let r = try {
        ironmc calc start $id --override (if $after == null { {} } else { {after: $after} })
    } catch {|e|
        print $"($id): NOT SUBMITTED: ($e.msg)"
        return null
    }
    let job = ($r | last | get job_id | into string)
    print $"($id): job ($job)"
    $job
}

# The files a run or fit reads, taken from its command.
def inputs [run: string] {
    let named = ($run | parse --regex '(?<f>datasets/LiF/\S+)' | get f)
    if ($run starts-with "ironmc fits") { [g evec phonon] | each {|x| $"datasets/LiF/mcp-fits/($x)-n12.bin" } } else { $named }
}

def main [] {
    cd $ROOT
    let runs = (ls calcs/systematics/compare-replica | get name | path basename
        | each {|n| open $"calcs/systematics/compare-replica/($n)/calc.yaml" | insert id $"systematics.compare-replica.($n)" }
        | where status != "closed")
    let fits = (ls calcs/fits/compare-n12-replica | get name | path basename
        | each {|n| open $"calcs/fits/compare-n12-replica/($n)/calc.yaml" | insert id $"fits.compare-n12-replica.($n)" })
    let ready = ($runs | where {|c| $c.blocked_by | is-empty })
    # Runs behind a fit read a vertex that does not exist yet, but also the table.
    let missing = ($fits | append $runs | each {|c|
        let files = (inputs $c.run)
        if ($c.blocked_by | is-empty) { $files } else { $files | where $it =~ '-full-f32.rmcvtab$' }
    } | flatten | append datasets/LiF/out/LiF.epmatwp | uniq | where {|f| not ($f | path exists) })
    if ($missing | is-not-empty) {
        error make {msg: $"nothing queued, missing: ($missing | str join ', '): run `make upload-compare-replica` on the laptop"}
    }
    let jobs = ($fits | each {|f| {id: $f.id, job: (queue $f.id)} })
    for c in $ready { queue $c.id }
    for c in ($runs | where {|c| $c.blocked_by | is-not-empty }) {
        let job = ($jobs | where id == ($c.blocked_by | first) | get -o 0.job)
        if $job == null { print $"($c.id): NOT SUBMITTED, its fit is not queued" } else { queue $c.id $job }
    }
    print "all done; see `ironmc slurm queue`"
}
