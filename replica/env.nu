# Environment for submitting on the cluster `replica`; its nu shell does not load
# the slurm module. In every new shell there:
#
#   source-env /data/recker/rmc/ironmc-ab-initio/replica/env.nu
#   use /data/recker/rmc/ironmc-ab-initio/nu/ironmc
#
# $env.DATA is the directory with both checkouts, as on VSC-5. Values of
# `module show slurm/23.11.4`, 2026-12-24.
const DATA = (path self | path dirname --num-levels 3)
export-env {
    $env.DATA = $DATA
    $env.SLURM_CONF = "/opt/share/install/slurm/etc/slurm.conf"
    $env.PATH = ($env.PATH | prepend [/opt/share/install/slurm/bin ($nu.home-dir | path join .cargo bin)] | uniq)
}
