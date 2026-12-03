# Forecast accuracy and inventory cost: Python replication and extensions (M5)

![Python](https://img.shields.io/badge/python-3.12-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green) ![Data: M5](https://img.shields.io/badge/data-M5%20(Walmart)-orange)

An independent Python replication and extension of

> Theodorou, E., Spiliotis, E., & Assimakopoulos, V. (2025). Forecast accuracy and inventory performance: Insights on their relationship from the M5 competition data. *European Journal of Operational Research, 322*(2), 414-426. https://doi.org/10.1016/j.ejor.2024.12.033

Theodorou et al. (2025) found that the least accurate forecasting method, Naive, gave the lowest inventory cost on the M5 data. This repository reproduces that study in Python and tests whether the finding survives other service targets, ordering policies, holding charges and forecasting models.

Term project of ISE 508 (Advanced Production Systems and Inventory Control), King Fahd University of Petroleum and Minerals, Term 261.

## Contents

* [Main results](#main-results)
* [Quick start](#quick-start)
* [Repository layout](#repository-layout)
* [Notebooks](#notebooks)
* [Full run](#full-run)
* [Differences between the paper and the authors' code](#differences-between-the-paper-and-the-authors-code)
* [Citation and license](#citation-and-license)

## Main results

7,906 product-state series, 13 forecasting methods, a one-year simulation with lost sales, and an annual holding charge *h* of 1% unless stated otherwise.

| Part | Finding | Results |
|---|---|---|
| Replication | Reproduced and published values agree closely: correlation 0.999 for SPL, 0.998 for stock on hand, 0.987 for lost sales and 0.998 for total cost. Naive is the cheapest method in all 24 setups, as published. | [`replication/`](results/replication/) |
| A. Cost-based target service level | Total cost −15%, but Naive stays the cheapest method. | [`ext_A_B…`](results/ext_A_B_target_and_policy/) |
| B. (R, s, S) policy with the EOQ | Total cost −56%, and Naive becomes the most expensive method. | [`ext_A_B…`](results/ext_A_B_target_and_policy/) |
| C. Holding charge of 10% and 25% | At 25%, the accurate methods are about 20% cheaper than Naive under the order-up-to policy and 34% under (R, s, S). | [`ext_C…`](results/ext_C_holding_charge/) |
| D. Time-series foundation models | TimesFM-2.5 is the most accurate method in 19 of 24 setups (SPL −2.9% against SES), but it is among the cheapest only at *h* = 25%. | [`ext_D…`](results/ext_D_foundation_models/) |
| E. Tuned (R, s, S) policy | Tuning each product separately overfits at *h* = 1%. One setting per method is 2–9% cheaper than the untuned policy for all 13 methods. | [`ext_E…`](results/ext_E_optimized_policy_and_tests/) |
| Statistical tests | The Friedman test rejects equal costs in all 72 setups. Bootstrap intervals confirm that Naive is cheaper than SES in 23 of 24 setups of the replication. | [`ext_E…`](results/ext_E_optimized_policy_and_tests/) |

The main tables and figures can be browsed without running anything in [`notebooks/Replication.ipynb`](notebooks/Replication.ipynb) and [`notebooks/Extensions.ipynb`](notebooks/Extensions.ipynb). The folder [`results/`](results/) has its own guide to every file.

## Quick start

```bash
git clone https://github.com/MynulVG/ISE_508_Term_Paper.git
cd ISE_508_Term_Paper
pip install -r requirements.txt
```

1. **Data.** Download `sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv` from the [M5 Forecasting – Accuracy competition on Kaggle](https://www.kaggle.com/c/m5-forecasting-accuracy/data). Put them, or a zip file of them named `m5.zip`, in `data/`. With internet access, notebook 00 can also download a public copy.
2. **Test run.** Run notebooks 00–02, then set `M5_TEST=1` and run notebooks 03–09 in order. They then use 40 test series and finish in minutes.

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/00_data.ipynb   # also 01, 02
export M5_TEST=1
jupyter nbconvert --to notebook --execute --inplace notebooks/03_full_run.ipynb  # then 04, 05, ...
```

3. **Full run.** Unset `M5_TEST` and follow [Full run](#full-run).

## Repository layout

```
├── notebooks/            00–09, Replication.ipynb and Extensions.ipynb (summaries)
│   └── executed/         the final batch runs of notebooks 03–09, with all outputs
├── src/                  Python modules (written by notebooks 01, 02, 04, 07, 07b and 09)
├── results/              final result tables and figures of the full runs (see results/README.md)
├── hpc/                  Slurm job script, submission script and a step-by-step guide
├── tests/                outputs of the authors' R code, used to check the Python port
├── data/                 appendixB.csv (the published results) and, after download, the M5 files
├── DISCREPANCIES.md      differences between the paper and the authors' code, and the choices made
├── requirements.txt      packages for notebooks 00–07b and 09
└── requirements-fm.txt   extra packages for notebook 08
```

## Notebooks

| Notebook | Content | Run as |
|---|---|---|
| 00_data | M5 to product-state series, demand classes, prices, Tables 1–2 of the paper | interactive |
| 01_methods | 12 statistical forecasting methods, checked against the authors' R functions | interactive |
| 02_simulator | order-up-to simulator with lost sales, checked against the authors' R code; 600-series pilot | interactive |
| 03_full_run | all series × 24 setups × statistical methods (resumable) | batch |
| 04_lgbm | LightGBM retrained daily (resumable) | batch |
| 05_results | comparison with the published results, figures of the paper | batch |
| 06_closing_gaps | tests of possible causes of the remaining differences | batch |
| 07_policy_extensions | Extensions A and B | batch |
| 07b_holding_cost_sensitivity | Extension C | batch |
| 08_foundation_models | Extension D (needs `requirements-fm.txt`) | batch |
| 09_optimized_policy | Extension E and the statistical tests | batch |
| Replication | summary of the replication results | interactive |
| Extensions | summary of Extensions A–D | interactive |

## Full run

The full run was done on the KFUPM HPC with Slurm. [`hpc/HPC_GUIDE.md`](hpc/HPC_GUIDE.md) gives every step, and [`hpc/run_notebook.slurm`](hpc/run_notebook.slurm) runs any notebook as a batch job:

```bash
sbatch --cpus-per-task=16 --mem=48G --export=ALL,NB=09_optimized_policy hpc/run_notebook.slurm
```

| Step | Resources | Time |
|---|---|---|
| Replication (03–05) | 64 CPU cores | about 3 h |
| Extensions A–C (07, 07b) | 16 CPU cores | under 1 h |
| Extension D (08), per model | 32 CPU cores | 11–40 h (360–1,270 core-hours) |
| Extension E and tests (09) | 16 CPU cores | 15 min |

Notebooks 03, 04 and 07–09 save their work in chunks, so a job that stops early continues where it left off. The large intermediate files (`processed/`, `outputs/`) are recreated by the notebooks and are not part of the repository.

## Differences between the paper and the authors' code

The authors' published R code differs from the paper in several places, most importantly in the safety stock rule and the scaling of the accuracy measure. Each difference, the choice made here and the evidence for it are listed in [`DISCREPANCIES.md`](DISCREPANCIES.md). The published results were found to follow the text of the paper.

## Citation and license

If you use this code, please cite Theodorou et al. (2025) and refer to this repository. The code is released under the [MIT License](LICENSE). The M5 data belong to their owners and are not included.
