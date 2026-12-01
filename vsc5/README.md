# VSC5 setup

From the local ironmc-ab-initio checkout (with the framework checked out beside it as `../ironmc`), upload both repositories and the dataset, install Nushell/Rust/fd/rg under the VSC storage directories, and prebuild the workspace:

```nu
nu vsc5/install-on-vsc5.nu
```

Code and calculations reach the cluster by git from then on (`git pull` in `$DATA/ironmc-ab-initio` and `$DATA/ironmc`). Log in and submit calculations through the ironmc module:

```nu
ssh samuel_soap@vsc5.vsc.ac.at
cd $"($env.DATA)/ironmc-ab-initio"
use nu/ironmc
ironmc calc start <id>
```

Monitor and inspect jobs:

```nu
ironmc slurm queue
ironmc slurm logs --tail
seff JOB_ID
```

Each submission gets its own job dir `calcs/<id path>/jobs/<stamp>/` with `job.sh`, `job-<job-id>.out`, and (for non-run targets) `result-<job-id>.json`, with the calculation's cumulative outputs beside it in `calcs/<id path>/results/`. See [`docs/calculations.md`](../docs/calculations.md).
