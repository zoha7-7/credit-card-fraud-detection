import numpy as np
import pandas as pd
import joblib
from pathlib import Path

df = pd.read_csv("creditcard.csv")
df = df.dropna(subset=["Class"]).drop_duplicates().reset_index(drop=True)

features = [c for c in df.columns if c != "Class"]
X = df[features].to_numpy(dtype=np.float64)

splits = np.load("artifacts/datasets/split_indices.npz")

inner_idx = splits["inner_train_indices"]
val_idx = splits["validation_indices"]
test_idx = splits["test_indices"]

outer_train_idx = np.concatenate([inner_idx, val_idx])

imputer = joblib.load("artifacts/preprocessing/validation_imputer.joblib")
scaler = joblib.load("artifacts/preprocessing/validation_scaler.joblib")

def compare(name, rows):
    raw = X[rows]

    expected_medians = np.nanmedian(raw, axis=0)
    expected_q25 = np.nanpercentile(raw, 25, axis=0)
    expected_q75 = np.nanpercentile(raw, 75, axis=0)
    expected_iqr = expected_q75 - expected_q25

    median_diff = np.abs(imputer.statistics_ - expected_medians)
    center_diff = np.abs(scaler.center_ - expected_medians)
    scale_diff = np.abs(scaler.scale_ - expected_iqr)

    print(f"\n========== {name} ==========")
    print("Rows:", len(rows))
    print("Imputer median max difference:", median_diff.max())
    print("Scaler center max difference:", center_diff.max())
    print("Scaler IQR max difference:", scale_diff.max())
    print("Imputer medians match:", np.allclose(imputer.statistics_, expected_medians, atol=1e-10))
    print("Scaler centers match:", np.allclose(scaler.center_, expected_medians, atol=1e-10))
    print("Scaler IQRs match:", np.allclose(scaler.scale_, expected_iqr, atol=1e-10))

compare("INNER TRAINING POPULATION", inner_idx)
compare("OUTER TRAINING POPULATION", outer_train_idx)

print("\n========== SPLIT VALIDATION ==========")
print("Total rows:", len(df))
print("Inner train:", len(inner_idx))
print("Validation:", len(val_idx))
print("Test:", len(test_idx))
print("Total split rows:", len(inner_idx) + len(val_idx) + len(test_idx))
print("Unique split indices:", len(np.unique(np.concatenate([inner_idx, val_idx, test_idx]))))
print("No overlap:", (
    len(np.unique(np.concatenate([inner_idx, val_idx, test_idx])))
    == len(inner_idx) + len(val_idx) + len(test_idx)
))
