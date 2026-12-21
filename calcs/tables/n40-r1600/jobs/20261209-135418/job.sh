#!/bin/bash
#SBATCH --job-name=tables-build-40-rank-1600-tables-n40-r1600
#SBATCH --partition=zen3_0512
#SBATCH --qos=zen3_0512_devel
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --output=/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/calcs/tables/n40-r1600/jobs/20261209-135418/job-%j.out

export PATH="/home/fs72870/samuel_soap/.cargo/bin:$HOME/.cargo/bin:$PATH"
# Explicit rayon pool size; falls back to cgroup autodetection otherwise.
export RAYON_NUM_THREADS="${SLURM_CPUS_PER_TASK:-128}"
export IRONMC_DATA_ROOT="/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio"
# VSC-5's slurm does not export the job end time; synthesize it from
# start time + walltime so the in-run deadline stop arms either way.
JOB_START=$(date +%s)
echo "slurm-provided SLURM_JOB_END_TIME: ${SLURM_JOB_END_TIME:-unset}"
export SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-$(($(date +%s) + 600))}"
export IRONMC_OUT_DIR="/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/calcs/tables/n40-r1600/results"
RESULT="/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/calcs/tables/n40-r1600/jobs/20261209-135418/result-${SLURM_JOB_ID}.json"
'/home/fs72870/samuel_soap/.local/bin/nu' -c 'use /gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/nu/ironmc; use /gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/nu/ironmc *; (ironmc tables build 40 --rank 1600) | save -f '"$RESULT"
status=$?
if [ $status -ne 0 ]; then echo "job step failed with exit status $status" >&2; exit $status; fi
echo; echo '=== result ==='; cat "$RESULT"
DUMPS="$IRONMC_OUT_DIR"
if compgen -G "$DUMPS/batches-rank*.bin" > /dev/null; then
    '/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/target/release/rmc-ab-initio' merge --out "$DUMPS/merged.json" "$DUMPS"/batches-rank*.bin || exit $?
    echo; echo '=== merged report (all ranks, all legs) ==='; cat "$DUMPS/merged.json"
    '/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/target/release/rmc-ab-initio' export --out "$DUMPS/batches.h5" "$DUMPS"/batches-rank*.bin || exit $?
fi