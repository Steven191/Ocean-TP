# Manuscript and Supplementary Information Sync Required

Repository cleanup does not automatically correct manuscript files distributed
outside this repository. The following changes are required before the paper or
Supplementary Information cites the repository again.

## Mandatory Removal

Remove the paragraph beginning:

> The earlier annual prediction sequences showed that the fixed Ocean-TP
> structure remained stable across complete daily cycles...

This paragraph reports 731 daily evaluations, 8,247,086 observations, annual
mean/max MAE, mean R2, seven-day maxima and seasonal intervals for 2023-2024.
The underlying repository record was withdrawn after its daily counts failed to
reconcile with the retained upstream hourly aggregate. None of these quantities
should remain unless regenerated from identified point-level observation and
prediction records.

Remove the associated 2023-2024 daily stability figure, annual/quarterly tables
and any statements that every day met a stability threshold.

## Suspend Pending Reproduction

For the January-May 2025 result, remove or suspend all claims that depend on the
`corrected` sample-count column, including:

- N = 64,908 for January 3-9;
- N = 128,660 for January 3-16;
- mean daily sample count = 9,345;
- correlation between daily MAE and sample count; and
- sample-weighted daily or monthly MAE.

The unweighted daily MAE sequence may be retained only if its prediction and
observation provenance can be independently reproduced. The deleted repository
file is not sufficient support.

## Supplementary Information Corrections

- Remove `Mean marker` where the plotted value is annual MAE. Rebuild the
  boxplot from residuals and label a true signed mean, or label the overlay
  explicitly as MAE.
- Replace the linear count-weighted mean of depth-bin RMSE values (0.065764)
  with the pooled value 0.111886 only if the bins are a complete partition of
  the same residual population.
- Remove the withdrawn seasonal boxplot table until signed means and residual
  quantiles are regenerated from sample-level errors.
- Remove statements that imply 12 independent monthly fits. If the monthly
  coefficients are reinstated, describe them as a constrained exploratory path
  and state that seasonal coefficients are arithmetic means of the associated
  monthly coefficients.

## Text That Can Be Reframed Rather Than Deleted

- The common 8,000/2,000 benchmark can remain as a within-split comparison.
  The separate full-data Ocean-TP metric must be discussed outside its ranking.
- Seasonal coefficient vectors can remain as descriptive reference values, but
  claims of independent validation require the missing fit and residual
  pipeline.
- Depth-bin MAE/RMSE profiles can remain reference-only descriptive records.
  Avoid causal physical interpretations until sample selection and residual
  provenance are documented.

## Reinstatement Rule

No deleted numerical claim should be restored on the basis of a prose
explanation alone. Restoration requires source identifiers, deterministic code,
input hashes, declared evaluation splits and automated count/metric checks.
