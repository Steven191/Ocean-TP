# Known Limitations and Non-Reproduction Notice

## Repository Status

This repository is an audit archive, not a reproduction package. None of the
retained tables is currently classified as verified, and no retained table may
be used on its own to validate a numerical claim in the manuscript or
Supplementary Information.

The absence of a result from this repository is not evidence that the result is
valid or invalid. It means only that the active branch does not provide a
reproducible evidence chain for that result.

## Quantitative Limitations That Must Not Be Hidden

### 2025 daily sample counts

Direct aggregation of `data/processed/hourly_aggregated.csv` gives:

| Period | Direct hourly aggregation |
| --- | ---: |
| 2025-01-03 through 2025-01-09 | 74,908 |
| 2025-01-03 through 2025-01-16 | 158,660 |
| 2025-01-01 through 2025-05-25 | 1,644,997 |
| Mean over the 145 calendar days | 11,344.8069 |

Twenty-nine days contain more than 10,000 observations. Subtracting 10,000
from each of those days produces 1,354,997, but no scientific filtering or
deduplication rule supporting that subtraction is retained. Therefore the
subtracted count series and every count-weighted result derived from it are
withdrawn. The hourly aggregate remains available so the discrepancy is
inspectable; it must not be deleted merely because it exposes a mismatch.

### 2023-2024 daily stability

The withdrawn daily record agreed with the hourly aggregate on only 3 of 731
daily counts, on 0 of 24 monthly totals, and had a daily-count Pearson
correlation of 0.005408. See
`docs/audits/2023_2024_DAILY_COUNT_AUDIT.md`. No daily error or stability claim
for this period is supported by the active repository.

### Depth-resolved export

The retained depth export contains 27,107,729 samples, 36 fewer than the
27,107,765 observations in the hourly aggregate. A documented row-level reason
for the exclusion is not retained.

All 3,867 depth-bin R2 values are negative. Their range is -28.89632531 to
-0.0000000175, and their count-weighted mean is approximately -0.098693. These
bin-level values are not mathematically interchangeable with either the global
temperature-prediction R2 or the R2 of a curve fitted to the MAE-depth profile.
The table must not be described as demonstrating high prediction R2 at every
depth.

The pooled RMSE reconstructed from the bin counts and bin RMSE values is
0.111886152558. The value 0.065763682490 is a linear average of RMSE values and
is not a valid pooled RMSE.

### Benchmark catalogue

The retained catalogue has 299 rows: 298 data-driven configurations and one
Mixed-B-only analytical control. The analytical control must not be counted as
an additional data-driven configuration. Sixty rows participate in 30 pairs
with exactly identical metric triples. Some pairs may be aliases or equivalent
parameterizations for a one-dimensional input, but the missing generator means
that this cannot be independently established here.

### Seasonal exports

The four seasonal metric and coefficient rows reproduce retained exports, and
the coefficient-anomaly table is an exact population-z transformation of the
coefficient table. The fitting inputs, generator, split identities and
sample-level residuals are absent. These files are traceability records only
and do not provide independent validation.

## Permitted Claims About This Repository

It is accurate to say that the repository provides selected processed exports,
an audit script and explicit withdrawal records. It is not accurate to say
that the repository contains all processed/source data used in the study or
that it can reproduce the manuscript analyses end to end.

Any future reinstatement requires identified inputs, deterministic code,
parameters, input hashes, declared evaluation splits and automated checks.
