# Forecast accuracy and inventory cost: Python replication and extensions (M5)

Independent Python replication and extension of

> Theodorou, E., Spiliotis, E., & Assimakopoulos, V. (2025). Forecast accuracy and inventory performance: Insights on their relationship from the M5 competition data. *European Journal of Operational Research, 322*(2), 414-426. https://doi.org/10.1016/j.ejor.2024.12.033

Term project of ISE 508 (Advanced Production Systems and Inventory Control), King Fahd University of Petroleum and Minerals, Term 261.

## What this repository does

7,906 product-state series of the M5 data are forecast with 13 methods and simulated for one year under a periodic-review inventory policy with lost sales. The safety stock is the empirical quantile of each method's own past forecast errors.

| Part | Notebook | Question |
|---|---|---|
| Replication | 00–06 | Can the published results be reproduced in Python? |
| Extension A | 07 | What if the target service level is derived from the costs (newsvendor critical ratio)? |
| Extension B | 07 | What if the order-up-to policy is replaced by an (R, s, S) policy with the EOQ? |
| Extension C | 07b | What if the annual holding charge is 10% or 25% instead of 1%? |
| Extension D | 08 | How do time-series foundation models (Chronos-2, TimesFM-2.5, TiRex) perform? |
| Extension E | 09 | What if the target and the order quantity of the (R, s, S) policy are tuned on past data? |
| Statistical tests | 09 | Friedman tests, Kendall's W and bootstrap confidence intervals of cost differences |

## Main results

| Result | Value |
|---|---|
| Correlation of the reproduced and published values (312 combinations of setup and method) | SPL 0.999, stock on hand 0.998, lost sales 0.987, total cost 0.998 |
| Cheapest method under the order-up-to policy (h = 1%) | Naive in all 24 setups, as published (bootstrap: Naive cheaper than SES in 23 of 24 setups at the 5% level) |
| Extension A, cost-based target | Total cost −15%, Naive still cheapest |
| Extension B, (R, s, S) with the EOQ | Total cost −56%, Naive becomes the most expensive method |
| Extension C, h = 25% | Accurate methods about 20% cheaper than Naive under order-up-to, 34% under (R, s, S) |
| Extension D, foundation models | TimesFM-2.5 most accurate in 19 of 24 setups (SPL −2.9% vs SES); cheapest in 17 of 24 setups only at h = 25% |
| Extension E, tuned (R, s, S) | Tuning per product overfits at h = 1%; one setting per method is 2–9% cheaper than the untuned policy for all 13 methods |

## Folder layout

```
M5-inventory-replication/
├── notebooks/            00–09, Replication.ipynb and Extensions.ipynb (summaries)
│   └── executed/         the final batch runs of notebooks 03–09, with outputs
├── src/                  Python modules (written by the notebooks)
├── hpc/                  Slurm scripts and HPC_GUIDE.md (step-by-step guide for a Slurm cluster)
├── tests/                outputs of the authors' R code used to check the Python port
├── data/                 appendixB.csv (published results); the M5 files go here (not included)
├── results/              final result tables and figures of every notebook (CSV, PNG)
├── DISCREPANCIES.md      differences found between the paper and the authors' code
└── requirements.txt
```

| Notebook | Content |
|---|---|
| 00_data | M5 to product-state series, demand classes, prices, Tables 1–2 |
| 01_methods | 12 statistical forecasting methods, checked against the authors' R functions |
| 02_simulator | order-up-to simulator with lost sales, checked against the authors' R code |
| 03_full_run | all series × 24 setups × statistical methods (resumable) |
| 04_lgbm | LightGBM, retrained daily (resumable) |
| 05_results | comparison with the published results, figures, share pack |
| 06_closing_gaps | tests of possible causes of the remaining differences |
| 07_policy_extensions | Extensions A and B |
| 07b_holding_cost_sensitivity | Extension C |
| 08_foundation_models | Extension D (needs PyTorch and the model packages, see `hpc/setup_foundation_models.sh`) |
| 09_optimized_policy | Extension E and the statistical tests |
| Replication | summary of the replication results |
| Extensions | summary of Extensions A–D |

## Data

The M5 data are not redistributed here. Download `sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv` from the [M5 Forecasting – Accuracy competition on Kaggle](https://www.kaggle.com/c/m5-forecasting-accuracy/data) and put them, or a zip file of them named `m5.zip`, in `data/`. Notebook 00 can also download a public copy when internet access is available.

## How to run

```bash
pip install -r requirements.txt
```

* **Quick test:** set `M5_TEST=1` and run the notebooks in order. Each notebook then uses 40 test series and finishes in minutes.
* **Full run on a Slurm cluster:** follow `hpc/HPC_GUIDE.md`. Notebooks 03, 04 and 07–09 are submitted as batch jobs with `hpc/run_notebook.slurm`.

Approximate full-scale run times:

| Step | Resources | Time |
|---|---|---|
| Replication (03–05) | 64 CPU cores | about 3 h |
| Extensions A–C (07, 07b) | 16 CPU cores | under 1 h |
| Extension D (08), per model | 32 CPU cores | 11–40 h (360–1,270 core-hours) |
| Extension E and tests (09) | 16 CPU cores | 15 min |

The large intermediate files (`processed/`, `outputs/full/`) are not included. They are recreated by running the notebooks.

## Citation

If you use this code, please cite Theodorou et al. (2025) above and refer to this repository.
