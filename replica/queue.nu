#!/usr/bin/env nu
# Queue calculations on `replica`, in the order given, each behind the open
# calculations it is blocked by:
#
#   nu replica/queue.nu tables.replica systematics.compare-grid.n20-full
#
# An argument is a calculation, a group, or the start of names up to a dot or a
# dash (tables.replica.n20): all open calculations it stands for.
# Calculations that already have a submission are skipped, so the same line can
# be started again. Nothing is queued if an input file is missing that no blocker makes.
source-env env.nu
use ../nu/ironmc

const ROOT = (path self | path dirname --num-levels 2)

def calc-dir [id: string] { $ROOT | path join calcs ...($id | split row ".") }

# Job id of the last submission of a calculation, or null.
def submitted [id: string] {
    let old = (glob (calc-dir $id | path join jobs "*" submission.json) | sort)
    if ($old | is-empty) { null } else { $old | last | open $in | get job_id | into string }
}

# Files a calculation reads that its command does not show, and those it names.
def inputs [run: string] {
    let named = ($run | parse --regex '(?<f>datasets/LiF/\S+)' | get f)
    let hidden = if ($run starts-with "ironmc fits compare") {
        [g evec phonon] | each {|x| $"datasets/LiF/mcp-fits/($x)-n12.bin" }
    } else if ($run starts-with "ironmc fits raw-mcp") {
        [8 12] | each {|n| [g evec phonon] | each {|x| $"datasets/LiF/mcp-fits/($x)-n($n).bin" } } | flatten
    } else { [] }
    $named | append $hidden | append datasets/LiF/out/LiF.epmatwp
}

def main [...ids: string] {
    cd $ROOT
    if ($ids | is-empty) { error make {msg: "name the calculations or groups to queue"} }
    let all = (ironmc calc list --all)
    let calcs = ($ids | each {|arg|
        let found = if $arg in ($all | get id) { [$arg] } else {
            $all | where {|c| $c.id starts-with $"($arg)." or $c.id starts-with $"($arg)-" } | get id
        }
        if ($found | is-empty) { error make {msg: $"no calculation or group ($arg)"} }
        $found
    } | flatten | uniq | each {|id| open (calc-dir $id | path join calc.yaml) | insert id $id } | where status != "closed")
    # A named output of a build (`--out`) does not exist yet.
    let missing = ($calcs | where {|c| $c.blocked_by | is-empty }
        | each {|c| inputs ($c.run | str replace --regex '--out \S+' '') } | flatten | uniq
        | where {|f| not ($f | path exists) })
    if ($missing | is-not-empty) {
        error make {msg: $"nothing queued, missing: ($missing | str join ', '): run `make upload-compare-replica` on the laptop"}
    }
    # Slurm forgets finished jobs, so only jobs still in the queue can be waited for.
    mut active = (squeue --me --noheader --format "%i" | lines | str trim)
    mut waiting = $calcs
    while ($waiting | is-not-empty) {
        # The first calculation whose blockers are not waiting themselves.
        let names = ($waiting | get id)
        let ready = ($waiting | where {|c| $c.blocked_by | all {|b| $b not-in $names } })
        if ($ready | is-empty) { error make {msg: $"these block each other: ($names | str join ', ')"} }
        let c = ($ready | first)
        $waiting = ($waiting | where id != $c.id)
        let old = (submitted $c.id)
        if $old != null {
            print $"($c.id): already submitted as ($old)"
            continue
        }
        let blockers = ($c.blocked_by | each {|b| {id: $b, job: (submitted $b)} })
        let absent = ($blockers | where job == null | get id)
        if ($absent | is-not-empty) {
            print $"($c.id): NOT SUBMITTED, waits for ($absent | str join ', '), which is not queued"
            continue
        }
        let seen = $active
        let after = ($blockers | get job | where {|j| $j in $seen } | str join ":")
        let r = try {
            ironmc calc start $c.id --override (if $after == "" { {} } else { {after: $after} })
        } catch {|e|
            print $"($c.id): NOT SUBMITTED: ($e.msg)"
            continue
        }
        let job = ($r | last | get job_id | into string)
        $active = ($active | append $job)
        print $"($c.id): job ($job)(if $after == '' { '' } else { $' after ($after)' })"
    }
    print "all done; see `ironmc slurm queue`"
}
