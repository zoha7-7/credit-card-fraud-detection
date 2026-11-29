
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

BANKSIM_FILE = (
    ROOT / "external_data" / "banksim" / "bs140513_032310.csv"
)

SPARKOV_TRAIN = (
    ROOT / "external_data" / "sparkov" / "fraudTrain.csv"
)

SPARKOV_TEST = (
    ROOT / "external_data" / "sparkov" / "fraudTest.csv"
)

OUTPUT_DIR = ROOT / "external_data" / "evaluation" / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. Load BankSim schema and representative sample
# --------------------------------------------------

if not BANKSIM_FILE.exists():
    raise FileNotFoundError(BANKSIM_FILE)

banksim_sample = pd.read_csv(
    BANKSIM_FILE,
    nrows=10000,
    low_memory=False
)

banksim_columns = list(banksim_sample.columns)

# --------------------------------------------------
# 2. Read Sparkov schema and representative sample
# --------------------------------------------------

sparkov_file = (
    SPARKOV_TRAIN if SPARKOV_TRAIN.exists()
    else SPARKOV_TEST
)

if not sparkov_file.exists():
    raise FileNotFoundError(
        "Neither fraudTrain.csv nor fraudTest.csv was found."
    )

sparkov_sample = pd.read_csv(
    sparkov_file,
    nrows=10000,
    low_memory=False
)

sparkov_columns = list(sparkov_sample.columns)

# --------------------------------------------------
# 3. Exact column overlap
# --------------------------------------------------

exact_overlap = sorted(
    set(banksim_columns) & set(sparkov_columns)
)

banksim_only = sorted(
    set(banksim_columns) - set(sparkov_columns)
)

sparkov_only = sorted(
    set(sparkov_columns) - set(banksim_columns)
)

# --------------------------------------------------
# 4. Tentative semantic mappings
# These are hypotheses, not confirmed equivalences.
# --------------------------------------------------

mapping = {
    "transaction_amount": {
        "sparkov": "amt",
        "banksim": "amount",
        "reason": "Both appear to represent transaction amount."
    },
    "transaction_time": {
        "sparkov": "trans_date_trans_time / unix_time",
        "banksim": "step",
        "reason": "Both represent transaction timing, but units differ."
    },
    "customer_identifier": {
        "sparkov": "cc_num",
        "banksim": "customer",
        "reason": "Both identify customers or accounts; granularity needs verification."
    },
    "merchant_identifier": {
        "sparkov": "merchant",
        "banksim": "merchant",
        "reason": "Both identify merchants; populations and encoding differ."
    },
    "transaction_category": {
        "sparkov": "category",
        "banksim": "category",
        "reason": "Both classify transaction types; taxonomies may differ."
    },
    "fraud_target": {
        "sparkov": "is_fraud",
        "banksim": "fraud",
        "reason": "Both appear to be binary fraud labels."
    },
    "customer_gender": {
        "sparkov": "gender",
        "banksim": "gender",
        "reason": "Both represent customer gender."
    },
    "customer_zipcode": {
        "sparkov": "zip",
        "banksim": "zipcodeOri",
        "reason": "Both represent origin/customer postal codes."
    },
}

# --------------------------------------------------
# 5. Inspect mappings and data types
# --------------------------------------------------

mapping_results = {}

for feature, details in mapping.items():
    sparkov_names = [
        name.strip()
        for name in details["sparkov"].split("/")
    ]

    banksim_names = [
        name.strip()
        for name in details["banksim"].split("/")
    ]

    sparkov_present = [
        name for name in sparkov_names
        if name in sparkov_columns
    ]

    banksim_present = [
        name for name in banksim_names
        if name in banksim_columns
    ]

    mapping_results[feature] = {
        **details,
        "sparkov_present": sparkov_present,
        "banksim_present": banksim_present,
        "both_present": bool(
            sparkov_present and banksim_present
        ),
    }

# --------------------------------------------------
# 6. Data-type comparison
# --------------------------------------------------

type_comparison = {}

for feature in exact_overlap:
    type_comparison[feature] = {
        "sparkov_dtype": str(
            sparkov_sample[feature].dtype
        ),
        "banksim_dtype": str(
            banksim_sample[feature].dtype
        ),
    }

# --------------------------------------------------
# 7. Representative value inspection
# --------------------------------------------------

common_value_columns = [
    "amt", "amount", "category", "merchant",
    "gender", "step", "unix_time",
    "is_fraud", "fraud"
]

value_samples = {}

for column in common_value_columns:
    if column in sparkov_sample.columns:
        value_samples[f"sparkov.{column}"] = (
            sparkov_sample[column]
            .dropna()
            .astype(str)
            .unique()[:10]
            .tolist()
        )

    if column in banksim_sample.columns:
        value_samples[f"banksim.{column}"] = (
            banksim_sample[column]
            .dropna()
            .astype(str)
            .unique()[:10]
            .tolist()
        )

# --------------------------------------------------
# 8. BankSim quality and label summary
# --------------------------------------------------

banksim_summary = {
    "sample_rows": len(banksim_sample),
    "columns": banksim_columns,
    "missing_values": (
        banksim_sample.isna().sum().to_dict()
    ),
    "duplicate_rows_in_sample": int(
        banksim_sample.duplicated().sum()
    ),
}

if "fraud" in banksim_sample.columns:
    banksim_summary["fraud_distribution_sample"] = (
        banksim_sample["fraud"]
        .value_counts(dropna=False)
        .to_dict()
    )

# --------------------------------------------------
# 9. Preliminary compatibility assessment
# --------------------------------------------------

present_mappings = [
    key for key, value in mapping_results.items()
    if value["both_present"]
]

missing_mappings = [
    key for key, value in mapping_results.items()
    if not value["both_present"]
]

# This is only a schema-level preliminary verdict.
# It does NOT establish model compatibility.

if len(present_mappings) >= 5:
    preliminary_verdict = "CONDITIONALLY COMPATIBLE"
else:
    preliminary_verdict = "INSUFFICIENT SCHEMA OVERLAP"

# --------------------------------------------------
# 10. Build report
# --------------------------------------------------

report = {
    "purpose": (
        "Raw schema comparison between Sparkov and BankSim "
        "for future cross-dataset fraud evaluation."
    ),
    "sparkov_file_used": str(sparkov_file),
    "banksim_file_used": str(BANKSIM_FILE),
    "sparkov_columns": sparkov_columns,
    "banksim_columns": banksim_columns,
    "exact_column_overlap": exact_overlap,
    "banksim_only_columns": banksim_only,
    "sparkov_only_columns": sparkov_only,
    "semantic_mapping_hypotheses": mapping_results,
    "data_type_comparison": type_comparison,
    "representative_values": value_samples,
    "banksim_sample_summary": banksim_summary,
    "preliminary_verdict": preliminary_verdict,
    "warning": (
        "Schema overlap does not prove feature equivalence, "
        "preprocessing compatibility, or model generalisation. "
        "Semantic and representation validation is still required."
    ),
}

output_file = (
    OUTPUT_DIR / "banksim_vs_sparkov_schema_audit.json"
)

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4, default=str)

# --------------------------------------------------
# 11. Print readable results
# --------------------------------------------------

print("\n========== BANKSIM vs SPARKOV AUDIT ==========")

print("\nSPARKOV COLUMNS:")
print(sparkov_columns)

print("\nBANKSIM COLUMNS:")
print(banksim_columns)

print("\nEXACT COLUMN OVERLAP:")
print(exact_overlap)

print("\nBANKSIM-ONLY COLUMNS:")
print(banksim_only)

print("\nSPARKOV-ONLY COLUMNS:")
print(sparkov_only)

print("\nSEMANTIC MAPPING HYPOTHESES:")

for feature, result in mapping_results.items():
    status = (
        "PRESENT IN BOTH"
        if result["both_present"]
        else "MISSING IN ONE OR BOTH"
    )

    print(f"\n{feature}: {status}")
    print("  Sparkov:", result["sparkov"])
    print("  BankSim:", result["banksim"])
    print("  Reason:", result["reason"])

print("\nPRELIMINARY VERDICT:")
print(preliminary_verdict)

print("\nREPORT SAVED TO:")
print(output_file)

print("\nNOTE: This is a schema audit, not model validation.")
