# Results

Final result tables and figures of the full runs (7,906 series). Each folder is the result pack written by one notebook. Costs are in USD per year, summed over the series.

| Folder | Notebook | Content |
|---|---|---|
| [`replication/`](replication/) | 03–05 | Reproduction of Theodorou et al. (2025) |
| [`ext_A_B_target_and_policy/`](ext_A_B_target_and_policy/) | 07 | Extension A (cost-based target service level) and Extension B ((R, s, S) policy with the EOQ) |
| [`ext_C_holding_charge/`](ext_C_holding_charge/) | 07b | Extension C (annual holding charges of 1%, 10% and 25%) |
| [`ext_D_foundation_models/`](ext_D_foundation_models/) | 08 | Extension D (Chronos-2, Chronos-2 with covariates, TimesFM-2.5, TiRex) |
| [`ext_E_optimized_policy_and_tests/`](ext_E_optimized_policy_and_tests/) | 09 | Extension E (tuned (R, s, S) policy) and the statistical tests |

## Main files

**replication/**
* `tables/summary_paper_rule.csv`: SPL, scaled stock on hand, scaled lost sales, service level, fill rate and costs for each method and setup
* `tables/appendixB_comparison.csv`: reproduced against published values (Appendix B of the paper) for all 312 combinations; `appendixB_median_*.csv` summarize the gaps
* `tables/table3.csv`, `table3_spearman.csv`: forecast accuracy (Table 3 of the paper) and rank agreement
* `tables/accuracy_cost_correlation.csv`: Spearman correlation of SPL with total cost and with the equal-weight measure
* `tables/regression_fig8.csv`: effect of a 1% accuracy gain on total cost by demand class
* `tables/fig9_time_vs_spl.csv`: computing time and accuracy of each method
* `tables/*_code_rule.csv`: the same results with the safety stock rule of the authors' code (see `DISCREPANCIES.md`)
* `figures/`: the figures of the paper, redrawn from the reproduced results
* `run_logs/`: run information and progress logs

**ext_A_B_target_and_policy/**
* `summary_ext07.csv`: results by policy (`OUT` = order-up-to, `RsS` = (R, s, S)), target (`CR` = cost-based), method, *R* and *L*
* `overview.csv`: best total cost, rank of Naive and accuracy–cost correlation per policy and target

**ext_C_holding_charge/**
* `summary_ext07b.csv`, `overview_by_holding_cost.csv`: as above, for holding charges of 1%, 10% and 25%

**ext_D_foundation_models/**
* `summary_with_fm.csv`: all 17 methods, order-up-to policy, 24 setups
* `policies_with_fm.csv`: the foundation models under the policies of Extensions A and B
* `fm_holding_sensitivity.csv`: mean cost rank of each method by holding charge
* `time_*.json`: computing time of each model

**ext_E_optimized_policy_and_tests/**
* `summary_ext09.csv`: total cost by policy (`OUT95`, `RsS95`, `E` = product-level tuning, `global` = method-level tuning, `oracle` = best pair in hindsight), holding charge, method, *R* and *L*
* `chosen_pairs.csv`, `global_pairs.csv`: the tuned target and EOQ multiplier
* `spl_cost_link.csv`: accuracy–cost correlation under each policy
* `friedman.csv`: Friedman test, Kendall's *W* and mean ranks for each of the 72 setups
* `bootstrap_pairs.csv`: 95% bootstrap intervals of the cost difference for every pair of methods; `cheapest_vs_second.csv` summarizes the top pair

The notebook `notebooks/Extensions.ipynb` reads these folders and shows the main tables and figures of all extensions.
