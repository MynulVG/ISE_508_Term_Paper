#!/bin/bash
# Submits the whole replication in one go (run on the login node, from the project folder):
#   bash hpc/submit_all.sh            # full run
#   bash hpc/submit_all.sh test       # quick end-to-end check on 40 series (about 20 minutes)
# Notebooks 03 (statistical methods) and 04 (LightGBM) run at the same time;
# 05 (tables and figures) starts automatically when both have finished successfully.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p hpc/logs

if [[ "${1:-}" == "test" ]]; then
  T="M5_TEST=1"
  J03=$(sbatch --parsable --job-name=m5_03_test --cpus-per-task=8  --mem=16G --time=01:00:00 --export=ALL,NB=03_full_run,$T hpc/run_notebook.slurm)
  J04=$(sbatch --parsable --job-name=m5_04_test --cpus-per-task=8  --mem=16G --time=01:00:00 --export=ALL,NB=04_lgbm,$T hpc/run_notebook.slurm)
  J05=$(sbatch --parsable --job-name=m5_05_test --cpus-per-task=2  --mem=8G  --time=00:30:00 --dependency=afterok:$J03:$J04 --export=ALL,NB=05_results,$T hpc/run_notebook.slurm)
else
  # 03: ~220 CPU-hours, almost all of it ARIMA -> 64 cores, about 4-5 hours
  J03=$(sbatch --parsable --job-name=m5_03 --cpus-per-task=64 --mem=128G --time=24:00:00 --export=ALL,NB=03_full_run hpc/run_notebook.slurm)
  # 04: LightGBM retrained every 28 days (28 models) -> 32 cores, about 2-3 hours
  J04=$(sbatch --parsable --job-name=m5_04 --cpus-per-task=32 --mem=96G  --time=24:00:00 --export=ALL,NB=04_lgbm,M5_LGBM_EVERY=28 hpc/run_notebook.slurm)
  J05=$(sbatch --parsable --job-name=m5_05 --cpus-per-task=4  --mem=32G  --time=02:00:00 --dependency=afterok:$J03:$J04 --export=ALL,NB=05_results,M5_LGBM_EVERY=28 hpc/run_notebook.slurm)
fi
echo "submitted: 03 -> $J03 | 04 -> $J04 | 05 -> $J05 (waits for the other two)"
echo "watch with: squeue --me     progress: tail -f outputs/full*/progress_*.log"
