#!/bin/bash
#SBATCH --job-name=tables-mcp-20-fit-calcs-fits-compare-n12-replica-svd-r32-r64-tucker-r12-results-tucker-r12-seed0.npz-out-datasets-LiF-table-n20-fitted-tucker-r12.rmcfitted-tables-compare-n20-fitted-tucker-r12
#SBATCH --partition=ipa,spoodie02,spoodie04
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --output=/data/recker/rmc/ironmc-ab-initio/calcs/tables/compare/n20-fitted-tucker-r12/jobs/20261225-110532/job-%j.out

export PATH="/fs/home/recker/.cargo/bin:$HOME/.cargo/bin:$PATH"
# Explicit rayon pool size; falls back to cgroup autodetection otherwise.
export RAYON_NUM_THREADS="32"
export IRONMC_DATA_ROOT="/data/recker/rmc/ironmc-ab-initio"
# VSC-5's slurm does not export the job end time, so ask for it. Start of
# this script + walltime is only the fallback: when the filesystem hangs the
# script starts late (5 min on 2026-12-23) and that end lies after the real one.
JOB_START=$(date +%s)
JOB_END=$(timeout 30 squeue --noheader --jobs "$SLURM_JOB_ID" --format %e 2>/dev/null)
JOB_END=$([ -n "$JOB_END" ] && date -d "$JOB_END" +%s 2>/dev/null)
echo "slurm-provided SLURM_JOB_END_TIME: ${SLURM_JOB_END_TIME:-unset}"
export SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-${JOB_END:-$((JOB_START + 86400))}}"
export IRONMC_OUT_DIR="/data/recker/rmc/ironmc-ab-initio/calcs/tables/compare/n20-fitted-tucker-r12/results"
RESULT="/data/recker/rmc/ironmc-ab-initio/calcs/tables/compare/n20-fitted-tucker-r12/jobs/20261225-110532/result-${SLURM_JOB_ID}.json"
'/fs/home/recker/.cargo/bin/nu' -c 'use /data/recker/rmc/ironmc-ab-initio/nu/ironmc; use /data/recker/rmc/ironmc-ab-initio/nu/ironmc *; (ironmc tables mcp 20 --fit calcs/fits/compare-n12-replica/svd-r32-r64-tucker-r12/results/tucker-r12-seed0.npz --out datasets/LiF/table-n20-fitted-tucker-r12.rmcfitted) | save -f '"$RESULT"
status=$?
if [ $status -ne 0 ]; then echo "job step failed with exit status $status" >&2; exit $status; fi
echo; echo '=== result ==='; cat "$RESULT"
DUMPS="$IRONMC_OUT_DIR"
if compgen -G "$DUMPS/batches-rank*.bin" > /dev/null; then
    '/data/recker/rmc/ironmc-ab-initio/target/release/rmc-ab-initio' merge --out "$DUMPS/merged.json" "$DUMPS"/batches-rank*.bin || exit $?
    echo; echo '=== merged report (all ranks, all legs) ==='; cat "$DUMPS/merged.json"
    '/data/recker/rmc/ironmc-ab-initio/target/release/rmc-ab-initio' export --out "$DUMPS/batches.h5" "$DUMPS"/batches-rank*.bin || exit $?
fi