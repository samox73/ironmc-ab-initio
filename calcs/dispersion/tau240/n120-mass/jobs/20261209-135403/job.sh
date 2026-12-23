#!/bin/bash
#SBATCH --job-name=dispersion-point-120-cpu-dispersion-tau240-n120-mass
#SBATCH --partition=zen3_0512
#SBATCH --qos=zen3_0512_devel
#SBATCH --time=00:10:00
#SBATCH --nodes=5
#SBATCH --ntasks=5
#SBATCH --cpus-per-task=128
#SBATCH --array=0-2
#SBATCH --dependency=afterany:9045002
#SBATCH --output=/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/calcs/dispersion/tau240/n120-mass/jobs/20261209-135403/job-%A-%a.out

export PATH="/home/fs72870/samuel_soap/.cargo/bin:$HOME/.cargo/bin:$PATH"
# Explicit rayon pool size; falls back to cgroup autodetection otherwise.
export RAYON_NUM_THREADS="${SLURM_CPUS_PER_TASK:-128}"
export IRONMC_DATA_ROOT="/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio"
# VSC-5's slurm does not export the job end time; synthesize it from
# start time + walltime so the in-run deadline stop arms either way.
JOB_START=$(date +%s)
echo "slurm-provided SLURM_JOB_END_TIME: ${SLURM_JOB_END_TIME:-unset}"
export SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-$(($(date +%s) + 600))}"
export IRONMC_OUT_DIR="/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/calcs/dispersion/tau240/n120-mass/results"
export IRONMC_CONFIG="/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/calcs/dispersion/tau240/n120-mass/jobs/20261209-135403/config.yaml"
ARRAY_DIRS=(l3 x2 l2)
export IRONMC_OUT_DIR="$IRONMC_OUT_DIR/${ARRAY_DIRS[$SLURM_ARRAY_TASK_ID]}"
echo "array task ${SLURM_ARRAY_TASK_ID}: IRONMC_OUT_DIR=$IRONMC_OUT_DIR"
srun --cpus-per-task=128 bash '/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/calcs/dispersion/tau240/n120-mass/jobs/20261209-135403/task.sh'
status=$?
if [ $status -ne 0 ]; then echo "job step failed with exit status $status" >&2; exit $status; fi
written=$(find "$IRONMC_OUT_DIR" -maxdepth 1 -name 'result-rank*-leg*.json' -newermt "@$((JOB_START - 60))" 2>/dev/null | wc -l)
if [ "$written" -lt 5 ]; then echo "run step exited 0 but only $written of 5 ranks wrote a result-rank*-leg*.json into $IRONMC_OUT_DIR — the run did not happen" >&2; exit 3; fi
DUMPS="$IRONMC_OUT_DIR"
if compgen -G "$DUMPS/batches-rank*.bin" > /dev/null; then
    '/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/target/release/rmc-ab-initio' merge --out "$DUMPS/merged.json" "$DUMPS"/batches-rank*.bin || exit $?
    echo; echo '=== merged report (all ranks, all legs) ==='; cat "$DUMPS/merged.json"
    '/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/target/release/rmc-ab-initio' export --out "$DUMPS/batches.h5" "$DUMPS"/batches-rank*.bin || exit $?
fi