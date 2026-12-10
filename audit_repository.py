"""Audit retained repository records without generating scientific results."""

from __future__ import annotations

import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def audit_benchmark() -> None:
    path = ROOT / "data/supporting/result1_baseline_metrics_10k_cleaned.csv"
    rows = read_csv(path)
    require(len(rows) == 299, f"Unexpected benchmark row count: {len(rows)}")
    require(
        all(row["train_count"] == "8000" and row["test_count"] == "2000" for row in rows),
        "Benchmark rows do not share the declared 8000/2000 split",
    )
    require(
        all(math.isfinite(float(row[key])) for row in rows for key in ("mae", "rmse", "r2")),
        "Benchmark contains non-finite metrics",
    )
    require(
        not any(row["model"].startswith("Ocean-TP optimized") for row in rows),
        "A separate full-data Ocean-TP result was mixed into the benchmark split",
    )
    print("PASS benchmark: 299 finite rows on one 8000/2000 split")


def audit_depth() -> None:
    current = read_csv(ROOT / "data/supporting/result2_depth_accuracy_1m.csv")
    source = read_csv(ROOT / "data/supporting/raw/result2_depth_accuracy_1m_sustech_source.csv")
    require(current == source, "Depth record differs from the retained source export")
    require(len(current) == 3867, f"Unexpected depth row count: {len(current)}")

    counts = [int(row["count"]) for row in current]
    rmses = [float(row["rmse"]) for row in current]
    total = sum(counts)
    pooled_rmse = math.sqrt(sum(n * value * value for n, value in zip(counts, rmses)) / total)
    require(abs(pooled_rmse - 0.11188615255756754) < 1e-12, "Pooled RMSE changed")
    require(abs(pooled_rmse - 0.06576368249012253) > 0.04, "Linear RMSE average was reused")
    print(f"PASS depth: {len(current)} rows, N={total}, pooled RMSE={pooled_rmse:.12f}")


def audit_seasonal_anomalies() -> None:
    coeff_rows = read_csv(ROOT / "data/supporting/result2_seasonal_mixedb_coefficients.csv")
    anomaly_rows = read_csv(ROOT / "data/supporting/result2_seasonal_coefficient_anomaly_heatmap_source.csv")
    seasons = ["S1", "S2", "S3", "S4"]
    terms = [key for key in coeff_rows[0] if key != "season"]
    require(len(coeff_rows) == 4 and len(anomaly_rows) == 8, "Unexpected seasonal table shape")

    for term, anomaly_row in zip(terms, anomaly_rows):
        values = [float(row[term]) for row in coeff_rows]
        mean = sum(values) / len(values)
        std = math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
        for season, value in zip(seasons, values):
            expected = (value - mean) / std
            actual = float(anomaly_row[season])
            require(abs(actual - expected) < 1e-6, f"Anomaly mismatch for {term}/{season}")
    print("PASS seasonal anomaly table: exact population-z transform of coefficient table")


def main() -> None:
    audit_benchmark()
    audit_depth()
    audit_seasonal_anomalies()
    print("PASS retained-record audit")


if __name__ == "__main__":
    main()
