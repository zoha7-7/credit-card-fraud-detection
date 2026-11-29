
import json
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "reports" / "independent_candidate_audit"

with open(REPORT_DIR / "ulb_audit.json") as f:
    ulb = json.load(f)

with open(REPORT_DIR / "candidate_audit.json") as f:
    candidate = json.load(f)

with open(REPORT_DIR / "comparison_report.json") as f:
    comparison = json.load(f)

# 1. Find the largest correlation differences
corr_diff = comparison["per_feature_correlation_difference"]

pairs = []

for feature_a, values in corr_diff.items():
    for feature_b, difference in values.items():
        if feature_a < feature_b:
            pairs.append((feature_a, feature_b, difference))

pairs.sort(key=lambda x: x[2], reverse=True)

print("\n========== LARGEST CORRELATION DIFFERENCES ==========")

for a, b, difference in pairs[:15]:
    print(f"{a:10} vs {b:10}: {difference:.5f}")


# 2. Compare feature distributions
print("\n========== FEATURE DISTRIBUTION COMPARISON ==========")

ulb_stats = ulb["feature_statistics"]
candidate_stats = candidate["feature_statistics"]

for feature in [f"V{i}" for i in range(1, 29)] + ["amount"]:
    u = ulb_stats[feature]
    c = candidate_stats[feature]

    print(f"\n{feature}")
    print(f"  ULB mean:       {u['mean']:.6f}")
    print(f"  Candidate mean: {c['mean']:.6f}")
    print(f"  ULB std:        {u['std']:.6f}")
    print(f"  Candidate std:  {c['std']:.6f}")
    print(f"  ULB median:     {u['50%']:.6f}")
    print(f"  Candidate med:  {c['50%']:.6f}")


# 3. Inspect time values
print("\n========== TIME FEATURE ==========")

for name, report in [("ULB", ulb), ("Candidate", candidate)]:
    stats = report["feature_statistics"]["time_value"]

    print(f"\n{name}")
    for key in ["min", "max", "mean", "std", "50%"]:
        print(f"  {key}: {stats[key]}")


# 4. Compare feature-target correlations
print("\n========== FEATURE-TARGET CORRELATIONS ==========")

ulb_target_corr = ulb["feature_target_correlations"]
candidate_target_corr = candidate["feature_target_correlations"]

for feature in [f"V{i}" for i in range(1, 29)] + ["amount"]:
    print(
        f"{feature:8} "
        f"ULB={ulb_target_corr.get(feature)} "
        f"Candidate={candidate_target_corr.get(feature)}"
    )


# 5. Check candidate time_value against timestamp
print("\n========== CANDIDATE TIMESTAMP CHECK ==========")

candidate_file = ROOT / "fraud_tests_export_20260501_080333 (1).csv"

df = pd.read_csv(
    candidate_file,
    usecols=["time_value", "timestamp"],
    nrows=1000
)

parsed = pd.to_datetime(df["timestamp"], errors="coerce")

epoch_seconds = parsed.astype("int64") / 1_000_000_000

difference = (
    pd.to_numeric(df["time_value"], errors="coerce")
    - epoch_seconds
)

print("Parsed timestamps:", int(parsed.notna().sum()))
print("Time-value minus timestamp epoch:")
print(difference.describe().to_string())

print("\n========== DEEP CHECK COMPLETE ==========")
