#!/bin/bash
#SBATCH --job-name=cpu-run-12-table-datasets-LiF-mcp-accuracy-n12-full-f32.rmcvtab-mcp-datasets-LiF-mcp-fits-at12-fitn12-s24-r32.bin-systematics-mcp-n12-r32
#SBATCH --partition=zen3_0512
#SBATCH --qos=zen3_0512_devel
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --output=/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/calcs/systematics/mcp/n12-r32/jobs/20261221-112938/job-%j.out

export PATH="/home/fs72870/samuel_soap/.cargo/bin:$HOME/.cargo/bin:$PATH"
# Explicit rayon pool size; falls back to cgroup autodetection otherwise.
export RAYON_NUM_THREADS="128"
export IRONMC_DATA_ROOT="/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio"
# VSC-5's slurm does not export the job end time; synthesize it from
# start time + walltime so the in-run deadline stop arms either way.
JOB_START=$(date +%s)
echo "slurm-provided SLURM_JOB_END_TIME: ${SLURM_JOB_END_TIME:-unset}"
export SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-$(($(date +%s) + 600))}"
export IRONMC_OUT_DIR="/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/calcs/systematics/mcp/n12-r32/results"
export IRONMC_CONFIG="/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/calcs/systematics/mcp/n12-r32/jobs/20261221-112938/config.yaml"
'/home/fs72870/samuel_soap/.local/bin/nu' -c 'use /gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/nu/ironmc; use /gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/nu/ironmc *; (ironmc cpu run 12 --table datasets/LiF/mcp-accuracy-n12-full-f32.rmcvtab --mcp datasets/LiF/mcp-fits/at12-fitn12-s24-r32.bin)'
status=$?
if [ $status -ne 0 ]; then echo "job step failed with exit status $status" >&2; exit $status; fi
written=$(find "$IRONMC_OUT_DIR" -maxdepth 1 -name 'result-rank*-leg*.json' -newermt "@$((JOB_START - 60))" 2>/dev/null | wc -l)
if [ "$written" -lt 1 ]; then echo "run step exited 0 but only $written of 1 ranks wrote a result-rank*-leg*.json into $IRONMC_OUT_DIR — the run did not happen" >&2; exit 3; fi
DUMPS="$IRONMC_OUT_DIR"
if compgen -G "$DUMPS/batches-rank*.bin" > /dev/null; then
    '/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/target/release/rmc-ab-initio' merge --out "$DUMPS/merged.json" "$DUMPS"/batches-rank*.bin || exit $?
    echo; echo '=== merged report (all ranks, all legs) ==='; cat "$DUMPS/merged.json"
    '/gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/target/release/rmc-ab-initio' export --out "$DUMPS/batches.h5" "$DUMPS"/batches-rank*.bin || exit $?
fi