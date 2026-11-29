
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

BANKSIM = ROOT / "external_data/banksim/bs140513_032310.csv"
SPARKOV = ROOT / "external_data/sparkov/fraudTrain.csv"

OUT = ROOT / "external_data/evaluation/reports"
OUT.mkdir(parents=True, exist_ok=True)

CHUNKSIZE = 100_000

def inspect_dataset(path, amount_col, time_col, category_col,
                    merchant_col, customer_col, target_col):

    print(f"\nInspecting: {path.name}")

    result = {
        "file": path.name,
        "rows": 0,
        "amount": {
            "count": 0,
            "min": None,
            "max": None,
            "mean": 0,
            "median_sample": None
        },
        "time": {},
        "categories": {},
        "fraud_distribution": {},
        "unique_merchants_sample": set(),
        "unique_customers_sample": set(),
        "missing_values": {},
    }

    amount_values = []
    category_counts = {}
    fraud_counts = {}
    time_values = []
    merchant_ids = set()
    customer_ids = set()
    missing = {}

    for chunk in pd.read_csv(path, chunksize=CHUNKSIZE,
                             low_memory=False):

        result["rows"] += len(chunk)

        for col in chunk.columns:
            missing[col] = missing.get(col, 0) + int(
                chunk[col].isna().sum()
            )

        if amount_col in chunk:
            amounts = pd.to_numeric(
                chunk[amount_col], errors="coerce"
            ).dropna()

            if len(amounts):
                amount_values.extend(
                    amounts.sample(
                        min(2000, len(amounts)),
                        random_state=42
                    ).tolist()
                )

        if time_col in chunk:
            time_values.extend(
                chunk[time_col].dropna()
                .astype(str).head(1000).tolist()
            )

        if category_col in chunk:
            counts = chunk[category_col].value_counts(
                dropna=False
            )

            for key, value in counts.items():
                category_counts[str(key)] = (
                    category_counts.get(str(key), 0)
                    + int(value)
                )

        if target_col in chunk:
            counts = chunk[target_col].value_counts(
                dropna=False
            )

            for key, value in counts.items():
                fraud_counts[str(key)] = (
                    fraud_counts.get(str(key), 0)
                    + int(value)
                )

        if merchant_col in chunk:
            merchant_ids.update(
                chunk[merchant_col].dropna()
                .astype(str).unique()[:5000]
            )

        if customer_col in chunk:
            customer_ids.update(
                chunk[customer_col].dropna()
                .astype(str).unique()[:5000]
            )

    if amount_values:
        s = pd.Series(amount_values)
        result["amount"] = {
            "sample_count": len(s),
            "min": float(s.min()),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "median": float(s.median()),
            "std": float(s.std()),
        }

    result["time"]["sample_values"] = time_values[:20]
    result["categories"] = category_counts
    result["fraud_distribution"] = fraud_counts
    result["unique_merchants_sample"] = len(merchant_ids)
    result["unique_customers_sample"] = len(customer_ids)
    result["missing_values"] = missing

    return result


banksim_result = inspect_dataset(
    BANKSIM,
    "amount",
    "step",
    "category",
    "merchant",
    "customer",
    "fraud"
)

sparkov_result = inspect_dataset(
    SPARKOV,
    "amt",
    "unix_time",
    "category",
    "merchant",
    "cc_num",
    "is_fraud"
)

banksim_categories = set(banksim_result["categories"])
sparkov_categories = set(sparkov_result["categories"])

comparison = {
    "banksim": banksim_result,
    "sparkov": sparkov_result,
    "category_comparison": {
        "shared_categories": sorted(
            banksim_categories & sparkov_categories
        ),
        "banksim_only": sorted(
            banksim_categories - sparkov_categories
        ),
        "sparkov_only": sorted(
            sparkov_categories - banksim_categories
        ),
    },
    "important_note": (
        "Amount units, time semantics, and identifier meanings "
        "must be verified independently. Similar distributions "
        "do not prove equivalent features."
    )
}

output = OUT / "banksim_sparkov_feature_comparison.json"

with open(output, "w", encoding="utf-8") as f:
    json.dump(comparison, f, indent=4, default=str)

print("\n========== FEATURE COMPARISON ==========")

print("\nBANKSIM CATEGORIES:")
print(sorted(banksim_categories))

print("\nSPARKOV CATEGORIES:")
print(sorted(sparkov_categories))

print("\nSHARED CATEGORIES:")
print(sorted(banksim_categories & sparkov_categories))

print("\nBANKSIM-ONLY CATEGORIES:")
print(sorted(banksim_categories - sparkov_categories))

print("\nSPARKOV-ONLY CATEGORIES:")
print(sorted(sparkov_categories - banksim_categories))

print("\nBANKSIM AMOUNT SUMMARY:")
print(banksim_result["amount"])

print("\nSPARKOV AMOUNT SUMMARY:")
print(sparkov_result["amount"])

print("\nBANKSIM FRAUD DISTRIBUTION:")
print(banksim_result["fraud_distribution"])

print("\nSPARKOV FRAUD DISTRIBUTION:")
print(sparkov_result["fraud_distribution"])

print("\nREPORT SAVED:")
print(output)
