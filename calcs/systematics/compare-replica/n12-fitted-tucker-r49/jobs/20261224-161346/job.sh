#!/bin/bash
#SBATCH --job-name=cpu-run-12-svd-vertex-datasets-LiF-shared-fits-tucker-n12-s24-r49-g12.bin-table-datasets-LiF-mcp-accuracy-n12-full-f32.rmcvtab-systematics-compare-replica-n12-fitted-tucker-r49
#SBATCH --partition=ipa,spoodie02,spoodie04
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --dependency=afterany:18068
#SBATCH --output=/data/recker/rmc/ironmc-ab-initio/calcs/systematics/compare-replica/n12-fitted-tucker-r49/jobs/20261224-161346/job-%j.out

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
export SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-${JOB_END:-$((JOB_START + 14400))}}"
export IRONMC_OUT_DIR="/data/recker/rmc/ironmc-ab-initio/calcs/systematics/compare-replica/n12-fitted-tucker-r49/results"
export IRONMC_CONFIG="/data/recker/rmc/ironmc-ab-initio/calcs/systematics/compare-replica/n12-fitted-tucker-r49/jobs/20261224-161346/config.yaml"
'/fs/home/recker/.cargo/bin/nu' -c 'use /data/recker/rmc/ironmc-ab-initio/nu/ironmc; use /data/recker/rmc/ironmc-ab-initio/nu/ironmc *; (ironmc cpu run 12 --svd --vertex datasets/LiF/shared-fits/tucker-n12-s24-r49-g12.bin --table datasets/LiF/mcp-accuracy-n12-full-f32.rmcvtab)'
status=$?
if [ $status -ne 0 ]; then echo "job step failed with exit status $status" >&2; exit $status; fi
written=$(find "$IRONMC_OUT_DIR" -maxdepth 1 -name 'result-rank*-leg*.json' -newermt "@$((JOB_START - 60))" 2>/dev/null | wc -l)
if [ "$written" -lt 1 ]; then echo "run step exited 0 but only $written of 1 ranks wrote a result-rank*-leg*.json into $IRONMC_OUT_DIR — the run did not happen" >&2; exit 3; fi
DUMPS="$IRONMC_OUT_DIR"
if compgen -G "$DUMPS/batches-rank*.bin" > /dev/null; then
    '/data/recker/rmc/ironmc-ab-initio/target/release/rmc-ab-initio' merge --out "$DUMPS/merged.json" "$DUMPS"/batches-rank*.bin || exit $?
    echo; echo '=== merged report (all ranks, all legs) ==='; cat "$DUMPS/merged.json"
    '/data/recker/rmc/ironmc-ab-initio/target/release/rmc-ab-initio' export --out "$DUMPS/batches.h5" "$DUMPS"/batches-rank*.bin || exit $?
fi