# Data Index and Evidence Status

This index distinguishes evidence that can be checked from material retained in
the repository from records kept only for limited reference. No retained file
should be treated as a complete substitute for the manuscript analysis data.

| File | Status | Permitted use | Limitation |
| --- | --- | --- | --- |
| `data/supporting/result1_baseline_metrics_10k_cleaned.csv` | reference-only | Inspect an exported common-split catalogue | Contains 298 data-driven configurations plus one analytical control; generator and split identities are absent; 60 rows occur in 30 exact-metric pairs |
| `data/supporting/raw/result1_baseline_metrics_10k_raw.csv` | reference-only | Trace rounded benchmark values to the retained export | Original training script and input split are not included |
| `data/supporting/result2_depth_accuracy_1m.csv` | reference-only | Inspect an exported per-depth count, MAE, RMSE and R2 table | Has 36 fewer samples than the hourly aggregate; all 3,867 bin R2 values are negative; full residual provenance is absent; pooled RMSE must use squared aggregation |
| `data/supporting/raw/result2_depth_accuracy_1m_sustech_source.csv` | reference-only | Compare the retained depth table with its source export | This is an exported table, not raw observations |
| `data/processed/hourly_aggregated.csv` | reference-only | Cross-check dates, hourly counts and aggregated diagnostics | Processed hourly data cannot reproduce point-level errors or all manuscript results |
| `data/supporting/result2_seasonal_metrics.csv` | reference-only | Inspect the four reported seasonal summaries | Generator, independent split and sample-level residuals are absent |
| `data/supporting/result2_seasonal_mixedb_coefficients.csv` | reference-only | Inspect the four reported coefficient vectors | Generator and fit inputs are absent |
| `data/supporting/result2_seasonal_coefficient_anomaly_heatmap_source.csv` | reference-only | Inspect a transformation of the seasonal coefficient table | Inherits the limitations of the coefficient table |
| `data/supporting/result2_seasonal_observed_binned_anomalies_source.csv` | reference-only | Inspect the exported binned anomaly record | Upstream bin-generation pipeline is absent |

## Withdrawn Result Families

The following result families were removed from the active repository and must
not be cited as repository support:

- 2023-2024 fixed-equation daily stability;
- 2025 corrected daily prediction counts;
- annual and seasonal error-distribution box plots;
- monthly coefficient trajectories and monthly/seasonal/annual MAE comparison;
- the cross-population benchmark frontier;
- compiled supplementary information containing any of the withdrawn values.

The withdrawal does not establish that every associated manuscript statement
is false. It establishes that the repository did not contain a sufficient,
internally consistent provenance chain to support those statements.

See `docs/KNOWN_LIMITATIONS.md` for the fixed numerical discrepancies and the
permitted interpretation of every retained result family.
