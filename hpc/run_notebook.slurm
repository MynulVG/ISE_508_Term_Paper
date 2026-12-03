#!/bin/bash
# Runs one notebook headless on a compute node and saves the executed copy (with all outputs)
# to notebooks/executed/. Settings come from environment variables passed with --export, e.g.
#   sbatch --export=ALL,NB=03_full_run hpc/run_notebook.slurm
# See hpc/HPC_GUIDE.md for the full workflow.
#SBATCH --job-name=m5nb
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err

set -euo pipefail
ENV=${ENV:-/project/$USER/envs/lab}            # your JupyterLab environment (see the cheat sheet)
NB=${NB:?set NB, e.g. --export=ALL,NB=03_full_run}
cd "$SLURM_SUBMIT_DIR"                         # submit from the project folder
mkdir -p hpc/logs notebooks/executed

# keep every library single-threaded inside the parallel workers of notebook 03;
# LightGBM (notebook 04) sets its own thread count from SLURM_CPUS_PER_TASK
if [[ "$NB" != 04_* && "${M5_FM_STAGE:-}" != forecast ]]; then   # LightGBM and foundation-model forecasting use all cores themselves
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
fi
export NUMBA_CACHE_DIR=${NUMBA_CACHE_DIR:-/scratch/$USER/numba_cache}
mkdir -p "$NUMBA_CACHE_DIR"

TAG=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_task$SLURM_ARRAY_TASK_ID}
echo "[$(date)] node $(hostname), $SLURM_CPUS_PER_TASK cores, notebook $NB, tag $TAG"
env | grep -E '^M5_' || true

"$ENV/bin/jupyter" nbconvert --to notebook --execute "notebooks/$NB.ipynb" \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
    --output-dir notebooks/executed --output "${NB}_job${TAG}.ipynb"

echo "[$(date)] done -> notebooks/executed/${NB}_job${TAG}.ipynb"
