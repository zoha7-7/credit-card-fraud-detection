
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

FILES = {
    "BankSim": {
        "path": ROOT / "external_data/banksim/bs140513_032310.csv",
        "category": "category",
        "target": "fraud",
    },
    "Sparkov": {
        "path": ROOT / "external_data/sparkov/fraudTrain.csv",
        "category": "category",
        "target": "is_fraud",
    },
}

for name, config in FILES.items():

    print(f"\n{'=' * 65}")
    print(f"{name.upper()} CATEGORY AUDIT")
    print("=" * 65)

    df = pd.read_csv(
        config["path"],
        usecols=[config["category"], config["target"]],
        low_memory=False
    )

    df[config["category"]] = (
        df[config["category"]]
        .astype("string")
        .str.strip()
        .str.strip("'\"")
    )

    df[config["target"]] = pd.to_numeric(
        df[config["target"]],
        errors="coerce"
    )

    summary = (
        df.groupby(config["category"], dropna=False)
        [config["target"]]
        .agg(
            transactions="count",
            fraud_cases="sum",
            fraud_rate="mean"
        )
        .sort_values("fraud_rate", ascending=False)
    )

    summary["fraud_rate_percent"] = (
        summary["fraud_rate"] * 100
    )

    print(summary.to_string())

    output = (
        ROOT / "external_data/evaluation/reports"
        / f"{name.lower()}_category_fraud_rates.csv"
    )

    summary.to_csv(output)

    print(f"\nSaved: {output}")

