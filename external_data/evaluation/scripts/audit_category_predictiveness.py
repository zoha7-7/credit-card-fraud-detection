
from pathlib import Path
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[3]

DATASETS = {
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

OUTPUT = ROOT / "external_data/evaluation/reports"
OUTPUT.mkdir(parents=True, exist_ok=True)

results = []

for name, config in DATASETS.items():

    print(f"\n========== {name.upper()} ==========")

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

    df = df.dropna()

    X = df[[config["category"]]]
    y = df[config["target"]].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    pipeline = Pipeline([
        (
            "encoder",
            ColumnTransformer([
                (
                    "category",
                    OneHotEncoder(handle_unknown="ignore"),
                    [config["category"]]
                )
            ])
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=500,
                class_weight=None
            )
        )
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "dataset": name,
        "rows": len(df),
        "fraud_rate": float(y.mean()),
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_test, probabilities
        ),
    }

    results.append(metrics)

    print(pd.Series(metrics).to_string())

report = pd.DataFrame(results)

print("\n========== COMPARISON ==========")
print(report.to_string(index=False))

output = OUTPUT / "category_only_predictiveness.csv"
report.to_csv(output, index=False)

print("\nSaved:", output)
