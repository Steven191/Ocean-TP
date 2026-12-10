# Ocean-TP Evidence Repository

This repository is being reduced to a reviewer-facing evidence package. It is
not a complete copy of the manuscript analysis environment and must not be used
as the sole source for validating numerical claims in the paper.

**Current status: audit archive only. No retained dataset is verified, and the
repository cannot reproduce the manuscript end to end.** Read
[docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) before interpreting any
number in this repository.

## Evidence Boundary

Read [docs/EVIDENCE_SCOPE.md](docs/EVIDENCE_SCOPE.md) before using any file.
The data index at [docs/DATA_INDEX.md](docs/DATA_INDEX.md) records the status and
permitted use of every retained manuscript-facing dataset.

The following rules apply to human and AI-assisted review:

- Cross-check every numerical claim against the manuscript, its final
  supplementary information, and the upstream public OOI record.
- Treat repository files as companion records only. A repository file is not,
  by itself, evidence that a manuscript result is correct.
- Do not interpret deletion from the active branch as confirmation that a
  manuscript claim is correct; withdrawn records are listed explicitly.
- Do not combine metrics across different sample populations, fitting stages,
  time windows, or evaluation splits.
- Do not use files marked `reference-only` to support manuscript conclusions.
- Absence of a complete raw dataset means that full reproduction is not
  currently possible from this repository alone.

## Retained Material

- `data/supporting/result1_baseline_metrics_10k_cleaned.csv` contains 298
  data-driven benchmark configurations plus one analytical control on the
  common 8,000/2,000 split. Missing generation code makes it reference-only.
- `data/supporting/result2_depth_accuracy_1m.csv` contains the retained 1 m
  depth-bin export. It has 36 fewer samples than the hourly aggregate, and all
  3,867 bin-level R2 values are negative. It is reference-only. Any pooled RMSE
  must be recomputed as `sqrt(sum(n * RMSE^2) / sum(n))`.
- `data/processed/hourly_aggregated.csv` is retained as a processed upstream
  reference record. It is not raw OOI data and does not reproduce every paper
  result. Its direct 2025 counts are recorded in the known-limitations notice.
- Seasonal coefficient and metric tables are retained solely for traceability.
  They are `reference-only` until their generation pipeline and evaluation
  split are supplied and independently reproduced.

## Removed Material

The following groups were removed because they were inconsistent with the
current manuscript, lacked a reproducible provenance chain, used incompatible
sample populations, or contained demonstrably incorrect statistics:

- the 2023-2024 daily fixed-equation stability dataset, summaries, figures and
  tables;
- annual and seasonal box-plot records that labelled MAE-like values as signed
  means;
- the incorrectly pooled depth RMSE value of 0.065764;
- monthly coefficient paths and monthly/seasonal/annual comparison products
  without a reproducible generator;
- the corrected 2025 daily-count record that subtracted 10,000 without a
  reproducible upstream transformation;
- benchmark-frontier products that placed a full-data Ocean-TP result in the
  same ranking as models evaluated on a separate 8,000/2,000 split;
- historical reports, presentations, checkpoints and development code that
  could not reproduce the current manuscript.

See [docs/audits/2023_2024_DAILY_COUNT_AUDIT.md](docs/audits/2023_2024_DAILY_COUNT_AUDIT.md)
for the quantitative reason the 2023-2024 daily record was withdrawn.
The corresponding manuscript actions are listed in
[docs/MANUSCRIPT_SYNC_REQUIRED.md](docs/MANUSCRIPT_SYNC_REQUIRED.md).

## Reproduction Status

The repository does not currently provide an end-to-end manuscript
reproduction command. Figure-only scripts are not substitutes for scripts that
derive metrics from raw observations. New manuscript-facing results should be
added only together with:

1. an identified upstream dataset and version;
2. a deterministic transformation script;
3. a declared train/validation/test or chronological split;
4. tests for sample counts and metric formulas; and
5. a generated provenance manifest containing input hashes and parameters.

Run `python audit_repository.py` to check the retained table-level invariants.
The script reports limitations as `NOTICE` lines; a passing audit means only
that the retained exports have not silently changed, not that manuscript claims
are verified.

## License

See [LICENSE](LICENSE).
