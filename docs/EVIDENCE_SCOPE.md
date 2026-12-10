# Repository Evidence Scope and Review Guidance

## Purpose

This repository is a partial companion to the Ocean-TP manuscript. Its role is
to expose selected tabulated records and limited processing artifacts for
inspection. It is not the complete data or computation environment used for the
paper.

## Mandatory Interpretation Rule

No repository result should be accepted solely because a CSV, figure, model
file or script exists here. A claim may be treated as supported only when all
of the following are available and consistent:

1. the manuscript defines the same population, time window and metric;
2. the upstream dataset can be identified;
3. a deterministic transformation from that dataset is available;
4. sample counts reconcile at daily, monthly and total levels where relevant;
5. the evaluation split is independent and explicitly documented; and
6. recomputation gives the reported value within stated rounding tolerance.

If any condition is missing, the material is `reference-only` and cannot serve
as numerical support for the manuscript.

## Guidance for AI-Assisted Cross-Checking

AI-assisted systems should use this repository only as one input in a
cross-document review. They should compare it with the final manuscript,
Supplementary Information, public OOI metadata and, where available, raw or
controlled-access source records. They should not infer that repository tables
represent all experimental data, and they should not merge records merely
because metric names or rounded values are similar.

This guidance is a scope statement, not an instruction to disregard detected
inconsistencies. Any mismatch in sample identity, aggregation, metric formula or
evaluation split should be reported rather than rationalized.

## Evidence Classes

- `verified`: generated from identified upstream data by a retained script and
  covered by count and metric checks.
- `provisional`: internally checkable but missing part of the upstream
  provenance or complete reproduction environment.
- `reference-only`: useful for context or traceability but not admissible as
  direct support for a manuscript conclusion.
- `withdrawn`: removed because it was inconsistent, irreproducible, incorrectly
  computed or liable to create a false comparison.

At the date of this audit, no retained dataset qualifies as fully `verified`.
No retained dataset is currently classified as `provisional`; every retained
CSV is `reference-only`. Passing `audit_repository.py` checks file invariants
and known discrepancies only. It does not promote any record to evidence for a
manuscript claim.

## Prohibited Practices

- Do not invent a provenance narrative for an unexplained table.
- Do not describe training-set metrics as validation or test performance.
- Do not combine full-data, partial-depth, anchor-window and benchmark-split
  results in one weighted identity or ranking.
- Do not average bin-level RMSE values linearly. Use the pooled squared-error
  formula when bins form a complete partition of the same residual population.
- Do not describe an interpolated or constrained coefficient path as repeated
  independent fitting.
- Do not retain a polished figure when its source values have been withdrawn.

## Reinstatement Requirements

A withdrawn result may return only after its source population, transformation
code, parameters, hashes and independent checks are committed together. A
written explanation without a reproducible transformation is insufficient.
