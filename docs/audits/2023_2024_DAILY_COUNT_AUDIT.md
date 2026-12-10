# Withdrawal Audit: 2023-2024 Daily Stability Record

## Decision

The repository's 2023-2024 fixed-equation daily stability result family is
withdrawn and removed. The daily sample counts cannot be reconciled with the
retained upstream hourly aggregate, and no script or documented allocation rule
explains the discrepancy.

## Files Compared

- withdrawn candidate: `data/supporting/result2_fixed_equation_daily_stability_2023_2024.csv`
- retained upstream reference: `data/processed/hourly_aggregated.csv`

For the upstream reference, hourly `count` values were summed by UTC calendar
date. The comparison covered every date from 2023-01-01 through 2024-12-31.

## Recomputed Findings

| Check | Result |
| --- | ---: |
| Candidate daily rows | 731 |
| Upstream daily rows | 731 |
| Overlapping dates | 731 |
| Exactly matching daily counts | 3 / 731 |
| Pearson correlation of daily counts | 0.0054084021 |
| Matching monthly totals | 0 / 24 |
| Candidate 2023 total | 4,083,163 |
| Upstream 2023 total | 4,083,163 |
| Candidate 2024 total | 4,163,923 |
| Upstream 2024 total | 4,163,923 |

The exact agreement of annual totals combined with near-zero daily correlation
and zero matching monthly totals is inconsistent with a straightforward daily
aggregation. It is compatible with an undocumented redistribution of annual
counts, but the repository provides neither a scientific reason nor a
reproducible transformation for such redistribution.

## Why No Explanatory Rescue Was Accepted

Differences caused by time-zone conversion, filtering or deduplication normally
change total counts or preserve some temporal association. They do not explain
simultaneously:

- exact equality of both annual totals;
- only three exact daily matches;
- no exact monthly matches; and
- daily correlation indistinguishable from zero.

Without an upstream mapping and generation script, the record cannot support
claims about daily stability, seasonal timing, stable-day counts, rolling
errors, observation density or annual prediction performance.

## Removed Dependants

The daily CSV, annual/quarterly summary CSV, plot-source CSV, LaTeX tables,
figures and plotting script were removed together. Any graphical abstract or
Supplementary Information file embedding these values was also withdrawn from
the active repository.

## Reinstatement Test

Reinstatement requires a script that starts from identified observation and
prediction records and reproduces, for every date, sample count, MAE, RMSE and
R2. Daily and monthly totals must then be checked automatically against the
upstream records.
