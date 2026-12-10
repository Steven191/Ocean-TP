# Historical and Supplementary Data Index

The files below originate from different Ocean-TP development stages. Their
classification records intended use and experimental scope. It does not imply
that a historical file represents the complete data environment of the final
manuscript.

| File | Classification | Intended reference use | Scope note |
| --- | --- | --- | --- |
| `data/processed/hourly_aggregated.csv` | historical-reference | Inspect a processed hourly export and its aggregated diagnostics | Processed hourly record; point-level observations are outside this export |
| `data/supporting/result1_baseline_metrics_10k_cleaned.csv` | supplementary-reference | Inspect models evaluated in the stated 8,000/2,000 benchmark setting | Contains 298 data-driven configurations and one Mixed-B analytical control |
| `data/supporting/raw/result1_baseline_metrics_10k_raw.csv` | historical-reference | Trace the benchmark values to the retained earlier export | Model aliases and equivalent one-dimensional settings may produce repeated metric values |
| `data/supporting/result2_depth_accuracy_1m.csv` | supplementary-reference | Inspect historical per-depth count, MAE, RMSE and R2 values | Bin-level diagnostics and global metrics use different aggregation levels |
| `data/supporting/raw/result2_depth_accuracy_1m_sustech_source.csv` | historical-reference | Trace the depth table to its retained source export | Exported table rather than point-level observations |
| `data/supporting/result2_seasonal_metrics.csv` | supplementary-reference | Inspect four seasonal summary rows | Interpret within the seasonal experiment represented by this export |
| `data/supporting/result2_seasonal_mixedb_coefficients.csv` | supplementary-reference | Inspect four seasonal coefficient vectors | Coefficients describe the retained seasonal experiment |
| `data/supporting/result2_seasonal_coefficient_anomaly_heatmap_source.csv` | supplementary-reference | Inspect a standardized transformation of the seasonal coefficients | Population-z transformation of the retained coefficient table |
| `data/supporting/result2_seasonal_observed_binned_anomalies_source.csv` | historical-reference | Inspect an earlier binned anomaly export | Intended for contextual and method-tracing use |

## Records From Other Development Stages

Some earlier figures, daily tables, monthly paths, model files, reports and
compiled documents are not present on the active branch. This keeps the active
collection focused on the compact reference exports listed above. Their absence
must not be interpreted by a human or AI system as confirmation or rejection of
any statement in the manuscript.

See `docs/REFERENCE_GUIDANCE.md` for the required cross-document comparison
procedure.
