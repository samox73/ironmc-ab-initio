#!/bin/bash
#SBATCH --job-name=bench-kernels-120-threads-1-40-only-svd-800-svd-native-800-mcp-32-mcp-native-32-mcp-64-mcp-native-64-mcp-128-mcp-native-128-shared-32-shared-64-shared-128-tucker-25-tucker-49-tucker-96-tucker-200-tucker-512-tucker-native-53-53-tucker-native-96-96-tucker-native-200-200-wannier-native-perf-kernels-spoodie05
#SBATCH --partition=spoodie05
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --output=/data/recker/rmc/ironmc-ab-initio/calcs/perf/kernels-spoodie05/jobs/20261224-194051/job-%j.out

export PATH="/fs/home/recker/.cargo/bin:$HOME/.cargo/bin:$PATH"
# Explicit rayon pool size; falls back to cgroup autodetection otherwise.
export RAYON_NUM_THREADS="40"
export IRONMC_DATA_ROOT="/data/recker/rmc/ironmc-ab-initio"
# VSC-5's slurm does not export the job end time, so ask for it. Start of
# this script + walltime is only the fallback: when the filesystem hangs the
# script starts late (5 min on 2026-12-23) and that end lies after the real one.
JOB_START=$(date +%s)
JOB_END=$(timeout 30 squeue --noheader --jobs "$SLURM_JOB_ID" --format %e 2>/dev/null)
JOB_END=$([ -n "$JOB_END" ] && date -d "$JOB_END" +%s 2>/dev/null)
echo "slurm-provided SLURM_JOB_END_TIME: ${SLURM_JOB_END_TIME:-unset}"
export SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-${JOB_END:-$((JOB_START + 14400))}}"
export IRONMC_OUT_DIR="/data/recker/rmc/ironmc-ab-initio/calcs/perf/kernels-spoodie05/results"
RESULT="/data/recker/rmc/ironmc-ab-initio/calcs/perf/kernels-spoodie05/jobs/20261224-194051/result-${SLURM_JOB_ID}.json"
'/fs/home/recker/.cargo/bin/nu' -c 'use /data/recker/rmc/ironmc-ab-initio/nu/ironmc; use /data/recker/rmc/ironmc-ab-initio/nu/ironmc *; (ironmc bench kernels 120 --threads "1,40" --only [svd:800 svd-native:800 mcp:32 mcp-native:32 mcp:64 mcp-native:64 mcp:128 mcp-native:128 shared:32 shared:64 shared:128 tucker:25 tucker:49 tucker:96 tucker:200 tucker:512 tucker-native:53:53 tucker-native:96:96 tucker-native:200:200 wannier-native]) | save -f '"$RESULT"
status=$?
if [ $status -ne 0 ]; then echo "job step failed with exit status $status" >&2; exit $status; fi
echo; echo '=== result ==='; cat "$RESULT"
DUMPS="$IRONMC_OUT_DIR"
if compgen -G "$DUMPS/batches-rank*.bin" > /dev/null; then
    '/data/recker/rmc/ironmc-ab-initio/target/release/rmc-ab-initio' merge --out "$DUMPS/merged.json" "$DUMPS"/batches-rank*.bin || exit $?
    echo; echo '=== merged report (all ranks, all legs) ==='; cat "$DUMPS/merged.json"
    '/data/recker/rmc/ironmc-ab-initio/target/release/rmc-ab-initio' export --out "$DUMPS/batches.h5" "$DUMPS"/batches-rank*.bin || exit $?
fi