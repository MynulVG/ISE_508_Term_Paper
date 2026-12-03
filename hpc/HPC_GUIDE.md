# Running the replication on the KFUPM HPC

Written for the KFUPM HPC (Slurm), but it works on any Slurm cluster. The commands assume a project space `/project/<your-id>`, a Python environment `/project/<your-id>/envs/lab` and an SSH alias `hpc` for the login node. Change `ENV` at the top of `hpc/run_notebook.slurm` to your own environment.

Two facts drive the workflow:

* **Compute nodes have no internet.** Packages are installed once from the login node, and the M5 data is uploaded, not downloaded.
* **JupyterLab sessions last 8 hours at most.** The long parts (ARIMA, LightGBM) therefore run as **batch jobs**, which can use a full 64-core node and keep running after the session is closed. Notebooks 03 and 04 save their work in chunks, so a job that stops early continues where it left off when you submit it again.

## Step 1: get the project and the data (login node)

```bash
ssh hpc
cd /project/<your-id>
git clone https://github.com/MynulVG/ISE_508_Term_Paper.git M5-inventory-replication
```

Then copy the three M5 files, or a zip file of them named `m5.zip`, into `M5-inventory-replication/data/` (for example with `scp` from a local computer). Compute nodes have no internet, so the data must be in place before the notebooks run.

## Step 2: install the packages (login node, once)

```bash
/project/<your-id>/envs/lab/bin/pip install numba statsforecast lightgbm pyarrow joblib scipy matplotlib nbconvert nbformat
```

If pip fails on one of them: `module load conda/25.08` then `conda install -p /project/<your-id>/envs/lab -c conda-forge <package>`.

## Step 3: notebooks 00, 01, 02 in JupyterLab (about 15 minutes)

Start a JupyterLab session on a compute node (4 CPUs are enough), open `M5-inventory-replication/notebooks/`, and run `00_data`, `01_methods` and `02_simulator` in order (Run > Run All Cells). Notebook 00 unpacks `data/m5.zip`. Notebook 02 contains the 600-series pilot (about 10 minutes on 4 cores; the cached result in `outputs/` is reused if you keep it).

## Step 4: quick end-to-end test (batch, about 20 minutes)

Checks that notebooks 03, 04 and 05 run on the cluster before you spend hours of compute. On the login node:

```bash
cd /project/<your-id>/M5-inventory-replication
bash hpc/submit_all.sh test
squeue --me
```

When the jobs have finished, `notebooks/executed/` holds three `*_test` notebooks. Open them in JupyterLab and check that the last cells show no errors. Test results go to `outputs/full_test/` and never mix with the real run.

## Step 5: the full run (batch)

```bash
bash hpc/submit_all.sh
```

This submits three jobs:

| job | what | resources | expected time |
|---|---|---|---|
| `m5_03` | 12 statistical methods × 7,906 series × 24 setups × 2 safety-stock rules | 64 cores, 128 GB | 4–5 h (ARIMA is ~95% of it) |
| `m5_04` | LightGBM, 28 models (retrained every 28 days), then simulation | 32 cores, 96 GB | 2–3 h |
| `m5_05` | tables, figures, comparison with the paper, share pack | 4 cores | ~5 min; starts automatically after the other two |

03 and 04 run at the same time. Everything goes on partition `all` (48-hour limit), which usually starts fastest.

**Watching progress**

```bash
squeue --me                                        # job states
tail -f outputs/full/progress_arima.log            # ARIMA chunks with an ETA
tail -f outputs/full/lgbm_every28_onehot/progress_task0.log
tail -f hpc/logs/m5_03_<jobid>.out                 # job log
```

**If a job stops early** (time limit, node failure): submit the same job again, e.g. `sbatch --job-name=m5_03 --cpus-per-task=64 --mem=128G --time=24:00:00 --export=ALL,NB=03_full_run hpc/run_notebook.slurm`. Finished chunks and models are skipped. Then submit 05 by hand: `sbatch --export=ALL,NB=05_results hpc/run_notebook.slurm`.

## Optional: LightGBM retrained daily, as the authors did

The authors trained a new LightGBM model for every forecast origin. Here that means 325 models, about 20 hours on 32 cores. With a job array the models train in parallel:

```bash
A=$(sbatch --parsable --array=0-7 --cpus-per-task=16 --mem=64G --time=24:00:00 \
     --export=ALL,NB=04_lgbm,M5_LGBM_EVERY=1,M5_LGBM_STAGE=train,M5_LGBM_NTASKS=8 hpc/run_notebook.slurm)
sbatch --dependency=afterok:$A --cpus-per-task=32 --mem=96G --time=04:00:00 \
     --export=ALL,NB=04_lgbm,M5_LGBM_EVERY=1,M5_LGBM_STAGE=simulate hpc/run_notebook.slurm
```

Then rerun 05 with `--export=ALL,NB=05_results,M5_LGBM_EVERY=1`. Comparing `EVERY=28` with `EVERY=1` shows how much the retraining frequency matters.

## Step 6: collect the results

1. `outputs/share_<date>.zip`: all tables, figures, logs and run information (a few MB)
2. `notebooks/executed/03_full_run_job*.ipynb`, `04_lgbm_job*.ipynb`, `05_results_job*.ipynb`
3. The per-series results stay in `outputs/full/` (a few hundred MB). The extension notebooks read them from there.

Download with the JupyterLab file panel (right-click > Download), or from a local computer: `scp hpc:/project/<your-id>/M5-inventory-replication/outputs/share_*.zip .`

## Settings reference

| variable | used by | default | meaning |
|---|---|---|---|
| `M5_TEST` | 03, 04, 05 | `0` | `1` = 40-series test run, written to `outputs/full_test/` |
| `M5_STAGES` | 03 | `fast,es,arima` | stages to run |
| `M5_ARIMA_N` | 03 | `all` | number of series for ARIMA (stratified subsample) |
| `M5_LGBM_EVERY` | 04, 05 | `28` | retrain LightGBM every N days (1 = authors) |
| `M5_LGBM_STAGE` | 04 | `all` | `features`, `train`, `simulate` or `all` |
| `M5_LGBM_NTASKS`, `M5_LGBM_TASK` | 04 | `1`, array index | split the training over a job array |
| `M5_LGBM_TREES` | 04 | `1000` | number of trees |
| `M5_LGBM_MODE` | 04, 05 | `onehot` | `onehot` (authors' encoding) or `native` (faster) |
| `ENV` | slurm script | `/project/$USER/envs/lab` | Python environment |

## Step 8: foundation models (notebook 08, GPU or CPU)

**8a. One-time setup on the login node** (internet needed): installs PyTorch for CUDA 12.8 plus `chronos-forecasting`, `tirex-ts` and `timesfm` into your environment, and downloads the three models' weights (about 1.5 GB) to `/project/$USER/hf_cache`:

```bash
cd /project/<your-id>/ISE508/M5-inventory-replication
bash hpc/setup_foundation_models.sh
```

**8b. Quick GPU test** (40 series, about 5–10 minutes): checks that the GPU, the weights and all four model variants work:

```bash
sbatch --job-name=m5_08_test --partition=gpu_x450 --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=01:00:00 \
       --export=ALL,NB=08_foundation_models,M5_TEST=1 hpc/run_notebook.slurm
```

**8c. Full run** (7,906 series × 325 origins per model, then the simulations). Resumable, so if it stops, resubmit the same command:

```bash
sbatch --job-name=m5_08 --partition=gpu_x450 --gres=gpu:1 --cpus-per-task=16 --mem=96G --time=12:00:00 \
       --export=ALL,NB=08_foundation_models hpc/run_notebook.slurm
```

Progress: `tail -f hpc/logs/m5_08_<jobid>.err` (the notebook prints one line every 25 origins, with the time left). To run only some models, add e.g. `M5_FM_MODELS=chronos2,tirex` to `--export`.

**8d. CPU route (when the GPU queue is full).** One job per model on a whole CPU node, all four in parallel, then one job that runs the simulations once all four have finished. Each forecast job uses every allocated core. In this project the models took 11 to 40 hours each on 32 cores (Chronos-2 with covariates was the slowest). Forecast jobs are resumable: if one hits its time limit, resubmit just that line.

```bash
cd /project/<your-id>/ISE508/M5-inventory-replication
J=""
for M in chronos2 chronos2_cov timesfm25 tirex; do
  id=$(sbatch --parsable --job-name=m5_08_$M --partition=all,cpu_x440 --cpus-per-task=64 --mem=128G --time=24:00:00 \
       --export=ALL,NB=08_foundation_models,M5_FM_STAGE=forecast,M5_FM_MODELS=$M hpc/run_notebook.slurm)
  echo "$M -> job $id"; J="$J:$id"
done
sbatch --job-name=m5_08_sim --partition=all,cpu_x440 --cpus-per-task=64 --mem=128G --time=06:00:00 \
       --dependency=afterok$J --export=ALL,NB=08_foundation_models,M5_FM_STAGE=simulate hpc/run_notebook.slurm
```

The simulate job only uses models whose 325 origins are all done, so if one model fails you can still run `M5_FM_STAGE=simulate` by hand without it (with `afterok` it would otherwise wait forever: cancel it with `scancel` and resubmit without `--dependency`).

## Step 9: Extension E and statistical tests (notebook 09, CPU)

Needs the outputs of notebooks 03, 04 and 07 in `outputs/full` (already there). It reuses the saved forecasts, so no new forecasting is done. About 2 CPU-seconds per series: roughly 20–30 minutes on 16 cores. Resumable: if it stops, submit the same command again.

```bash
cd /project/<your-id>/ISE508/M5-inventory-replication
sbatch --job-name=m5_09 --partition=all,cpu_x440 --cpus-per-task=16 --mem=48G --time=03:00:00 \
       --export=ALL,NB=09_optimized_policy hpc/run_notebook.slurm
```

Progress: `tail -f hpc/logs/m5_09_<jobid>.err` (one line per chunk of 256 series, 31 chunks, with the time left).

Results: `outputs/ext09_share_<date>.zip` (a few MB) and `notebooks/executed/09_optimized_policy_job*.ipynb`.
