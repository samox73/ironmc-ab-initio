# ironmc-ab-initio developer commands — a nushell module instead of a Makefile.
#
# Load (from the repo root):        use nu/ironmc
# or globally in your config.nu:    use /home/samox/studies/phd/repositories/ironmc-ab-initio/nu/ironmc
# Flat names instead of prefixed:   use nu/ironmc *
#
# Everyday flow for the LiF results (docs/calculations.md has the details):
#   ironmc status                       # what exists, where things stand
#   ironmc test lif                     # dataset validation ladder
#   ironmc gates e2; ironmc gates dmc   # compression gates
#   ironmc tables ladder                # build missing production tables
#   ironmc calc new <id> --config lif-slotmap --run "ironmc cpu run 40"
#   ironmc calc start <id>              # on the cluster; again = resume
#   ironmc calc list                    # tracked calculations (calcs/<group>/<name>/)
#   ironmc results                      # e0/sign/order table of finished runs
#   ironmc ladder fit calcs/e0-fit/tau240

use common.nu [ROOT DATASET run-results]
export use tables.nu
export use fits.nu
export use ladder.nu
export use gates.nu
export use test.nu
export use bench.nu
export use qe.nu
export use slurm.nu
export use cuda.nu
export use configs.nu
export use cpu.nu
export use gpu.nu
export use dispersion.nu
export use calc.nu

# Result summaries of finished runs: one row per merged.json — the grid n
# (from the run's run-metadata.json), e0_thermo, sign, and mean order with
# stderrs, plus the decay-fit e0/z when the run produced them (free-τ mode
# only; fixed-τ runs omit those fields).
#
# Each argument is a calculation id, or a dir or glob relative to the repo
# root; every merged.json at or below it is found — so all of these work:
#   ironmc results                              # every calculation
#   ironmc results guards.n20-tau240            # one calculation
#   ironmc results calcs/guards                 # a group
#   ironmc results calcs/guards/{n20-r1600,n20-tau240}   # brace alternation
#   ironmc results runs/e0-fit/tau240           # the archive tree works the same
export def results [
    ...runs: string   # calculation ids, or dirs/globs relative to the repo root; default: all under calcs/
] {
    run-results ...$runs
}

# One-screen overview: built tables and the latest journal entries.
export def status [] {
    {
        tables: (ls $DATASET | where name =~ '\.rmcvtab$' | select name size)
        journal: (
            open --raw ($ROOT | path join docs journal.md) | lines
                | where {|line| $line | str starts-with "## " } | last 4
        )
    }
}
