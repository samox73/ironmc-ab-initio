#!/usr/bin/env nu
# Queue the whole 12³ comparison of SVD, Tucker and MCP on the cluster at once:
# build the vertices, then the fits, then one accuracy run per vertex, chained by
# job dependencies. Calculations that already have a submission are skipped, so
# it can be started again.
use ../nu/ironmc

def jobs-of [id: string] {
    glob ($env.FILE_PWD | path join .. calcs ...($id | split row ".") jobs "*" submission.json)
}

# Submit `id` behind job `after`; devel QoS first, the normal one if that is refused.
def queue [id: string, after: any, override: record = {}] {
    let old = (jobs-of $id)
    if ($old | is-not-empty) {
        let job = ($old | sort | last | open $in | get job_id)
        print $"($id): already submitted as ($job)"
        return $job
    }
    let o = if $after == null { $override } else { $override | upsert after $after }
    let r = try { ironmc calc start $id --override $o } catch {|e|
        print $"($id): ($e.msg) — trying the normal QoS"
        try { ironmc calc start $id --override ($o | merge {devel: false, time: "00:20:00"}) } catch {|e2|
            print $"($id): NOT SUBMITTED: ($e2.msg)"
            return null
        }
    }
    let job = ($r | last | get job_id)
    print $"($id): job ($job)"
    $job
}

def main [] {
    cd ($env.FILE_PWD | path join ..)
    cargo build --release --example mcp_accuracy
    let vertices = (queue tables.compare-n12 null)
    if $vertices == null { error make {msg: "the vertex job was not submitted; nothing else queued"} }
    let fits = (queue fits.compare-n12 $vertices)
    for dir in (glob calcs/systematics/compare/* | sort) {
        let c = (open ($dir | path join calc.yaml))
        if $c.status == "closed" { continue }
        let after = if ($c.blocked_by | is-empty) { $vertices } else { $fits }
        if $after == null { continue }
        queue $"systematics.compare.($dir | path basename)" $after
        sleep 1sec
    }
    print "all submitted"
}
