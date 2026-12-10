"""Audit retained repository records without generating scientific results."""

from __future__ import annotations

import collections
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
    controls = [row for row in rows if row["category"] == "Analytical control"]
    require(len(controls) == 1, f"Unexpected analytical-control count: {len(controls)}")
    metric_groups: dict[tuple[str, str, str], list[str]] = collections.defaultdict(list)
    for row in rows:
        metric_groups[(row["mae"], row["rmse"], row["r2"])].append(row["model"])
    exact_pair_rows = sum(len(models) for models in metric_groups.values() if len(models) > 1)
    exact_pair_groups = sum(1 for models in metric_groups.values() if len(models) > 1)
    require(exact_pair_rows == 60 and exact_pair_groups == 30, "Benchmark duplicate pattern changed")
    print("PASS benchmark export: 298 data-driven rows + 1 analytical control")
    print("NOTICE benchmark: 60 rows form 30 exact-metric pairs; generator is absent")


def audit_hourly() -> None:
    rows = read_csv(ROOT / "data/processed/hourly_aggregated.csv")
    require(len(rows) == 12439, f"Unexpected hourly row count: {len(rows)}")
    total = sum(float(row["count"]) for row in rows)
    require(total == 27_107_765, f"Unexpected hourly sample total: {total}")

    daily: dict[str, float] = collections.defaultdict(float)
    for row in rows:
        daily[row["time_hour"][:10]] += float(row["count"])
    window_7 = sum(value for day, value in daily.items() if "2025-01-03" <= day <= "2025-01-09")
    window_14 = sum(value for day, value in daily.items() if "2025-01-03" <= day <= "2025-01-16")
    period = [value for day, value in daily.items() if "2025-01-01" <= day <= "2025-05-25"]
    require(len(period) == 145, f"Unexpected 2025 daily coverage: {len(period)}")
    require(window_7 == 74_908, f"Unexpected 7-day count: {window_7}")
    require(window_14 == 158_660, f"Unexpected 14-day count: {window_14}")
    require(sum(period) == 1_644_997, f"Unexpected 145-day count: {sum(period)}")
    high_days = sum(value > 10_000 for value in period)
    require(high_days == 29, f"Unexpected number of >10,000 days: {high_days}")
    print("PASS hourly export: N=27107765")
    print(
        "NOTICE 2025 direct counts: 7-day=74908, 14-day=158660, "
        "145-day=1644997, mean/day=11344.806897"
    )
    print("NOTICE subtracting 10000 from 29 days yields 1354997 without a retained rule")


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
    require(total == 27_107_729, f"Unexpected depth sample total: {total}")
    r2_values = [float(row["r2"]) for row in current]
    require(all(value < 0 for value in r2_values), "Expected all retained depth-bin R2 values to be negative")
    weighted_r2 = sum(n * value for n, value in zip(counts, r2_values)) / total
    print(f"PASS depth export: {len(current)} rows, N={total}, pooled RMSE={pooled_rmse:.12f}")
    print("NOTICE depth export: N is 36 below hourly N=27107765")
    print(
        f"NOTICE depth-bin R2: {len(r2_values)}/{len(r2_values)} negative, "
        f"range={min(r2_values):.8f} to {max(r2_values):.10f}, weighted={weighted_r2:.9f}"
    )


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
    audit_hourly()
    audit_benchmark()
    audit_depth()
    audit_seasonal_anomalies()
    print("PASS retained-record audit")


if __name__ == "__main__":
    main()
