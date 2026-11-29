
import pandas as pd
import numpy as np
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ULB_FILE = ROOT / "creditcard.csv"
CANDIDATE_FILE = ROOT / "fraud_tests_export_20260501_080333 (1).csv"

OUTPUT = ROOT / "reports" / "independent_candidate_audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

FEATURES = [f"V{i}" for i in range(1, 29)] + ["amount"]


def inspect_dataset(path, dataset_name, target_column, amount_column, time_column):

    print(f"\nInspecting {dataset_name}...")

    df = pd.read_csv(path, low_memory=False)

    # Normalize column names
    df.columns = df.columns.str.strip()

    # Normalize PCA feature names: v1-v28 -> V1-V28
    df = df.rename(columns={
        f"v{i}": f"V{i}" for i in range(1, 29)
    })

    # Normalize amount and time names
    rename = {
        amount_column: "amount",
        time_column: "time_value"
    }

    df = df.rename(columns=rename)

    required = FEATURES + ["time_value", target_column]

    missing_columns = [
        c for c in required if c not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_name} missing required columns: {missing_columns}"
        )

    features = df[FEATURES + ["time_value"]].apply(
        pd.to_numeric, errors="coerce"
    )

    target = pd.to_numeric(
        df[target_column], errors="coerce"
    )

    report = {
        "dataset": dataset_name,
        "shape": list(df.shape),
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_column": target_column,
        "target_counts": target.value_counts(dropna=False).to_dict(),
        "invalid_target_values": int(
            (~target.isin([0, 1]) & target.notna()).sum()
        ),
        "feature_statistics": features.describe(
            percentiles=[0.01, 0.25, 0.50, 0.75, 0.99]
        ).to_dict(),
        "feature_correlations": features.corr().round(5).to_dict(),
        "feature_target_correlations": (
            features.corrwith(target).round(5).to_dict()
        )
    }

    return report, features, target


# Inspect original ULB dataset
ulb_report, ulb_features, ulb_target = inspect_dataset(
    ULB_FILE,
    "ULB",
    "Class",
    "Amount",
    "Time"
)


# Inspect candidate dataset
candidate_report, candidate_features, candidate_target = inspect_dataset(
    CANDIDATE_FILE,
    "Independent Candidate",
    "is_fraud",
    "amount",
    "time_value"
)


# Compare PCA features and amount.
# Time is excluded because its units/origin may differ.
comparison_features = [
    f"V{i}" for i in range(1, 29)
] + ["amount"]

ulb_corr = ulb_features[comparison_features].corr()
candidate_corr = candidate_features[comparison_features].corr()

correlation_difference = (
    candidate_corr - ulb_corr
).abs()


comparison = {
    "features_compared": comparison_features,
    "ulb_rows": len(ulb_features),
    "candidate_rows": len(candidate_features),
    "ulb_fraud_count": int((ulb_target == 1).sum()),
    "candidate_fraud_count": int((candidate_target == 1).sum()),
    "ulb_fraud_rate": float((ulb_target == 1).mean()),
    "candidate_fraud_rate": float((candidate_target == 1).mean()),
    "mean_absolute_correlation_difference": float(
        correlation_difference.to_numpy().mean()
    ),
    "maximum_absolute_correlation_difference": float(
        correlation_difference.to_numpy().max()
    ),
    "per_feature_correlation_difference": (
        correlation_difference.round(5).to_dict()
    )
}


# Save reports
with open(OUTPUT / "ulb_audit.json", "w") as f:
    json.dump(ulb_report, f, indent=2, default=str)

with open(OUTPUT / "candidate_audit.json", "w") as f:
    json.dump(candidate_report, f, indent=2, default=str)

with open(OUTPUT / "comparison_report.json", "w") as f:
    json.dump(comparison, f, indent=2, default=str)


# Display summary
print("\n========== AUDIT COMPLETE ==========")

print("ULB rows:", comparison["ulb_rows"])
print("Candidate rows:", comparison["candidate_rows"])

print("ULB fraud cases:", comparison["ulb_fraud_count"])
print("Candidate fraud cases:", comparison["candidate_fraud_count"])

print(
    "Mean correlation difference:",
    comparison["mean_absolute_correlation_difference"]
)

print(
    "Maximum correlation difference:",
    comparison["maximum_absolute_correlation_difference"]
)

print("\nReports saved in:", OUTPUT)
