import json
import joblib
import numpy as np

with open("artifacts/preprocessing/preparation_metadata.json") as f:
    old_meta = json.load(f)

with open("processed_data/preprocessing_artifacts/preprocessing_metadata.json") as f:
    new_meta = json.load(f)

features = old_meta["feature_columns"]

objects = [
    ("IMPUTER", "artifacts/preprocessing/validation_imputer.joblib",
     "processed_data/preprocessing_artifacts/imputer.joblib",
     "statistics_"),
    ("SCALER CENTER", "artifacts/preprocessing/validation_scaler.joblib",
     "processed_data/preprocessing_artifacts/scaler.joblib",
     "center_"),
    ("SCALER SCALE", "artifacts/preprocessing/validation_scaler.joblib",
     "processed_data/preprocessing_artifacts/scaler.joblib",
     "scale_"),
]

for label, old_path, new_path, attr in objects:
    old = joblib.load(old_path)
    new = joblib.load(new_path)

    a = np.asarray(getattr(old, attr), dtype=float)
    b = np.asarray(getattr(new, attr), dtype=float)

    print(f"\n========== {label} ==========")
    print("Old parameters:", old.get_params())
    print("New parameters:", new.get_params())

    for i, (x, y) in enumerate(zip(a, b)):
        if not np.isclose(x, y, rtol=0, atol=1e-12, equal_nan=True):
            print(
                f"{features[i]:8s} | old={x:.12g} | "
                f"new={y:.12g} | difference={abs(x-y):.12g}"
            )

print("\n========== METADATA ==========")
print("Old training rows:", old_meta.get("training_rows"))
print("New metadata keys:", list(new_meta.keys()))
print("Old source partition:", old_meta.get("source_partition"))
print("New random state:", new_meta.get("random_state"))
print("New test size:", new_meta.get("test_size"))
