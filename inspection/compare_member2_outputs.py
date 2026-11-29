import os
import joblib
import numpy as np
import pandas as pd

pairs = [
    ("artifacts/preprocessing/validation_imputer.joblib",
     "processed_data/preprocessing_artifacts/imputer.joblib"),
    ("artifacts/preprocessing/validation_scaler.joblib",
     "processed_data/preprocessing_artifacts/scaler.joblib"),
]

print("\n========== FITTED PREPROCESSOR COMPARISON ==========")

for old_path, new_path in pairs:
    old = joblib.load(old_path)
    new = joblib.load(new_path)

    print(f"\n{old_path} VS {new_path}")
    print("Types:", type(old).__name__, "/", type(new).__name__)
    print("Parameters identical:", old.get_params() == new.get_params())

    for attr in ("statistics_", "center_", "scale_", "n_features_in_"):
        a = getattr(old, attr, None)
        b = getattr(new, attr, None)

        if a is None or b is None:
            continue

        a = np.asarray(a)
        b = np.asarray(b)

        if a.shape != b.shape:
            print(f"{attr}: SHAPE MISMATCH {a.shape} vs {b.shape}")
            continue

        if a.dtype.kind in "iuf" and b.dtype.kind in "iuf":
            diff = np.abs(a.astype(float) - b.astype(float))
            print(
                f"{attr}: exactly_equal={np.array_equal(a, b)}; "
                f"max_abs_diff={np.nanmax(diff):.12g}"
            )
        else:
            print(f"{attr}: exactly_equal={np.array_equal(a, b)}")

csv_pairs = [
    ("member2_train_balanced_part1.csv", "processed_data/balanced_train_part1.csv"),
    ("member2_train_balanced_part2.csv", "processed_data/balanced_train_part2.csv"),
    ("member2_train_balanced_part3.csv", "processed_data/balanced_train_part3.csv"),
    ("member2_test.csv", "processed_data/test_transactions.csv"),
]

print("\n========== FULL CSV COMPARISON ==========")

for old_path, new_path in csv_pairs:
    print(f"\n--- {old_path} VS {new_path} ---")
    print("File sizes:", os.path.getsize(old_path), "/", os.path.getsize(new_path))

    old_iter = pd.read_csv(old_path, chunksize=50000)
    new_iter = pd.read_csv(new_path, chunksize=50000)

    total_rows = 0
    exact_cells = 0
    tolerance_cells = 0
    differing_rows = 0
    label_mismatches = 0
    max_diff = 0.0
    schema_match = True
    row_count_match = True

    while True:
        old_chunk = next(old_iter, None)
        new_chunk = next(new_iter, None)

        if old_chunk is None or new_chunk is None:
            if old_chunk is not None or new_chunk is not None:
                row_count_match = False
            break

        if list(old_chunk.columns) != list(new_chunk.columns):
            schema_match = False
            break

        if old_chunk.shape != new_chunk.shape:
            row_count_match = False
            break

        a = old_chunk.to_numpy(dtype=np.float64)
        b = new_chunk.to_numpy(dtype=np.float64)

        equal = (a == b) | (np.isnan(a) & np.isnan(b))
        diff = np.abs(a - b)
        diff[~np.isfinite(diff)] = 0.0

        exact_cells += int((~equal).sum())
        tolerance_cells += int((diff > 1e-12).sum())
        differing_rows += int((diff > 1e-12).any(axis=1).sum())
        max_diff = max(max_diff, float(diff.max()))

        if "Class" in old_chunk.columns:
            idx = old_chunk.columns.get_loc("Class")
            label_mismatches += int((a[:, idx] != b[:, idx]).sum())

        total_rows += len(old_chunk)

    print("Schema identical:", schema_match)
    print("Row counts/alignment match:", row_count_match)
    print("Rows compared:", total_rows)
    print("Cells differing exactly:", exact_cells)
    print("Cells differing by more than 1e-12:", tolerance_cells)
    print("Rows differing by more than 1e-12:", differing_rows)
    print("Class label mismatches:", label_mismatches)
    print("Maximum absolute difference:", f"{max_diff:.12g}")
