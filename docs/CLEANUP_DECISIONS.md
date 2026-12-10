# Initial Cleanup Decisions

## Decision Standard

A reasonable explanation is accepted only when it identifies the data
population, transformation, metric and evaluation split and can be tested. A
plausible narrative alone is not sufficient. When provenance is missing but a
record may still be historically useful, it is retained as `reference-only`.
When a record is inconsistent or likely to be mistaken for current evidence, it
is withdrawn.

## Withdrawn Now

| Result family | Reason | Manuscript action |
| --- | --- | --- |
| 2023-2024 daily fixed-equation stability | Daily counts match only 3/731 upstream dates, daily correlation is 0.005408, no monthly total matches, yet both annual totals match exactly | Remove the entire paragraph reporting 731 days, 8,247,086 observations, daily MAE/RMSE/R2 and seasonal intervals unless rebuilt from point-level records |
| 2025 corrected daily counts | Repository states that 10,000 was subtracted from large counts but supplies no reproducible source-to-corrected transformation | Remove repository support and any sample-count-based inference until regenerated from upstream records |
| Annual error box plots | MAE values were passed to a box-plot `mean` field and labelled as means of signed residuals | Remove or rebuild from sample-level residuals |
| Seasonal error box plots | Reported central `mean` values resemble magnitude metrics and conflict with the corrected near-zero signed means | Remove or rebuild from sample-level residuals |
| Monthly coefficient trajectory | Coefficients are a constrained/interpolated path whose generator is absent; wording could imply 12 independent fits | Remove as evidence; reintroduce only as a clearly labelled exploratory trend with code |
| Mixed-population benchmark frontier | Full-data Ocean-TP metrics were inserted beside models evaluated on a separate 8,000/2,000 split | Keep the common-split catalogue only; discuss the full-data result separately |
| Pooled RMSE 0.065764 | It is the linear count-weighted mean of bin RMSE values | Replace with 0.111886 when, and only when, bins partition the same residual population |
| Legacy code and reports | Several scripts evaluated training data as validation, one core seasonal function returned `None`, and the materials did not reproduce the current paper | Remove from the reviewer-facing branch; retain privately only for historical recovery |

## Retained Provisionally

| Record | Rationale | Required next evidence |
| --- | --- | --- |
| Common 8,000/2,000 benchmark catalogue | All retained rows declare the same split and contain finite metrics | Commit split identifiers, preprocessing and benchmark-generation code |
| 1 m depth table | Current and source-export CSVs are byte-equivalent at the parsed table level; pooled RMSE can be checked | Commit point-level residual provenance and the depth-bin generator |
| Four seasonal coefficient vectors and metrics | They correspond to statements in the manuscript and are compact enough to inspect | Commit season assignment, fit inputs, fit code and independent evaluation residuals |
| Seasonal coefficient anomaly table | It is exactly the population-z transform of the retained coefficient table | Inherits all limitations of the coefficient table |
| Seasonal binned anomaly export | It may remain useful for traceability | Commit binning code and upstream observations before using it as evidence |
| Hourly aggregate | It is the only retained upstream-like processed record and exposed the daily-count anomaly | Document its source files, filters, timezone and hash manifest |

## Next Phase

1. Revise the manuscript and final Supplementary Information to remove every
   withdrawn claim and figure.
2. Build a provenance manifest with source identifiers, hashes, filters,
   timestamps and sample counts.
3. Rebuild the retained benchmark, depth and seasonal records from source data
   in isolated deterministic pipelines.
4. Add tests for metric formulas, disjoint evaluation splits and aggregation
   identities.
5. Mark a dataset `verified` only after independent reproduction.
