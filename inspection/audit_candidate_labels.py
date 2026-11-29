
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FILE = ROOT / "fraud_tests_export_20260501_080333 (1).csv"

df = pd.read_csv(FILE, low_memory=False)

print("\n========== LABEL DISTRIBUTION ==========")

print(df["is_fraud"].value_counts(dropna=False))

print("\n========== FRAUD LABEL VS RECOMMENDATION ==========")

print(pd.crosstab(
    df["is_fraud"],
    df["recommendation"],
    margins=True
))

print("\n========== FRAUD LABEL VS RISK LEVEL ==========")

print(pd.crosstab(
    df["is_fraud"],
    df["risk_level"],
    margins=True
))

print("\n========== FRAUD PROBABILITY BY LABEL ==========")

print(df.groupby("is_fraud")["fraud_probability"].describe())

print("\n========== FRAUD PROBABILITY BY RECOMMENDATION ==========")

print(df.groupby("recommendation")["fraud_probability"].describe())

print("\n========== AMOUNT BY LABEL ==========")

print(df.groupby("is_fraud")["amount"].describe())

print("\n========== LABELS AROUND THE 0.43 THRESHOLD ==========")

print(
    df.loc[
        df["fraud_probability"].between(0.38, 0.48),
        ["amount", "fraud_probability", "risk_level",
         "recommendation", "is_fraud"]
    ].sort_values("fraud_probability").to_string(index=False)
)

print("\n========== LABEL AUDIT COMPLETE ==========")
