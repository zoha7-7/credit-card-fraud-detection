"""Export the existing ULB outer test partition without preprocessing.

Run from any directory with Python, pandas and NumPy installed. The default
destination is external_data/ulb_testing/. Existing output files are never
overwritten. --output-dir permits a separate destination for reproducibility
checks. Both CSVs retain the source's original numeric text; the complete CSV
is a byte-for-byte copy. No model or preprocessing object is loaded.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "member2_test.csv"
SCHEMA = ROOT / "artifacts/preprocessing/preparation_metadata.json"
SPLITS = ROOT / "artifacts/datasets/split_indices.npz"
NOTEBOOK = ROOT / "member2_preprocessing_corrected.ipynb"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
COUNTS = {0: 56651, 1: 95}
SEED = 42
# Pin the inspected partition, rather than silently accepting a replacement.
SOURCE_SHA256 = "8acaf305042650fb2189b713d111fd024880dfee95e86439383a3f0d748a3c0b"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_rows(payload):
    return list(csv.reader(io.StringIO(payload.decode("utf-8"), newline="")))


def inspect_frame(path, expected_counts):
    frame = pd.read_csv(path, float_precision="round_trip")
    require(list(frame.columns) == FEATURES + ["Class"], f"Schema/order mismatch: {path}")
    counts = {int(k): int(v) for k, v in frame.Class.value_counts().items()}
    require(counts == expected_counts, f"Class count mismatch: {path}: {counts}")
    require(frame.shape == (sum(expected_counts.values()), 31), f"Shape mismatch: {path}")
    require(all(pd.api.types.is_float_dtype(frame[c]) for c in FEATURES),
            f"Expected floating-point features: {path}")
    require(pd.api.types.is_integer_dtype(frame.Class), f"Expected integer labels: {path}")
    missing = {c: int(v) for c, v in frame.isna().sum().items()}
    duplicates = int(frame.duplicated().sum())
    feature_duplicates = int(frame[FEATURES].duplicated().sum())
    require(not any(missing.values()), f"Missing values: {path}")
    require(np.isfinite(frame[FEATURES].to_numpy()).all(), f"Non-finite features: {path}")
    require(duplicates == 0 and feature_duplicates == 0, f"Unexpected duplicates: {path}")
    return frame, {
        "shape": list(frame.shape),
        "class_counts": counts,
        "dtypes": frame.dtypes.astype(str).to_dict(),
        "missing_values_by_column": missing,
        "duplicate_rows": duplicates,
        "duplicate_feature_rows": feature_duplicates,
        "all_features_finite": True,
        "feature_names_and_order_valid": True,
    }


def extract(output_dir):
    balanced_path = output_dir / "balanced_test/ulb_balanced_test.csv"
    complete_path = output_dir / "complete_test/ulb_complete_test.csv"
    metadata_path = output_dir / "extraction_metadata/extraction_metadata.json"
    report_path = output_dir / "extraction_metadata/integrity_report.json"
    outputs = [balanced_path, complete_path, metadata_path, report_path]
    for path in outputs:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")

    # Read only the test CSV, split identifiers and provenance/schema evidence.
    # Training/validation transaction values and fitted artifacts are not used.
    inputs = [SOURCE, SCHEMA, SPLITS, NOTEBOOK, Path(__file__).resolve()]
    input_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in inputs}
    source_stat = SOURCE.stat()
    require(input_hashes["member2_test.csv"] == SOURCE_SHA256,
            "Source differs from the inspected outer test partition; inspect before extracting.")
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    require(schema["feature_count"] == 30 and schema["feature_columns"] == FEATURES,
            "Repository feature schema differs from the expected 30-feature schema.")
    require(schema["test_rows"] == 56746, "Repository test row count mismatch.")
    source, source_summary = inspect_frame(SOURCE, COUNTS)
    with np.load(SPLITS, allow_pickle=False) as splits:
        indices = {k: splits[k].copy() for k in
                   ("inner_train_indices", "validation_indices", "test_indices")}
    expected_sizes = {"inner_train_indices": 181584,
                      "validation_indices": 45396, "test_indices": 56746}
    for key, values in indices.items():
        require(values.ndim == 1 and len(values) == expected_sizes[key], f"Invalid split: {key}")
        require(np.issubdtype(values.dtype, np.integer), f"Noninteger indices: {key}")
        require(len(np.unique(values)) == len(values), f"Duplicate split indices: {key}")
        require(values.min() >= 0 and values.max() < 283726, f"Out-of-bounds indices: {key}")
    intersections = {}
    keys = list(indices)
    for i, left in enumerate(keys):
        for right in keys[i + 1:]:
            count = int(np.intersect1d(indices[left], indices[right]).size)
            require(count == 0, f"Overlapping split indices: {left}, {right}")
            intersections[f"{left}__{right}"] = count

    payload = SOURCE.read_bytes()
    lines = payload.splitlines(keepends=True)
    records = csv_rows(payload)
    require(len(lines) == len(source) + 1 == len(records), "Unexpected multiline CSV records.")
    require(all(line.endswith(b"\n") for line in lines), "Expected terminated source CSV lines.")
    require(records[0] == FEATURES + ["Class"], "CSV header mismatch.")
    require(all(len(row) == 31 for row in records[1:]), "Malformed CSV row.")

    fraud_positions = source.index[source.Class == 1].to_numpy()
    legitimate_positions = source.loc[source.Class == 0].sample(
        n=95, replace=False, random_state=SEED
    ).index.to_numpy()
    # Independent seed-42 draws for selection and the final shuffle.
    positions = np.concatenate([fraud_positions, legitimate_positions])
    positions = positions[np.random.RandomState(SEED).permutation(len(positions))]
    require(len(np.unique(positions)) == 190, "Repeated source row selection.")
    balanced_bytes = lines[0] + b"".join(lines[int(i) + 1] for i in positions)

    for path, data in ((balanced_path, balanced_bytes), (complete_path, payload)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(data)

    # Independently reopen files, parse with both pandas and csv, and compare
    # every value, label and row order. Counts alone are insufficient.
    balanced, balanced_summary = inspect_frame(balanced_path, {0: 95, 1: 95})
    complete, complete_summary = inspect_frame(complete_path, COUNTS)
    pd.testing.assert_frame_equal(complete, source, check_exact=True)
    pd.testing.assert_frame_equal(
        balanced, source.iloc[positions].reset_index(drop=True), check_exact=True
    )
    complete_records = csv_rows(complete_path.read_bytes())[1:]
    balanced_records = csv_rows(balanced_path.read_bytes())[1:]
    require(complete_records == records[1:], "Complete CSV source rows/order changed.")
    require(balanced_records == [records[int(i) + 1] for i in positions],
            "Balanced CSV source values/order changed.")
    complete_counter = Counter(map(tuple, complete_records))
    balanced_counter = Counter(map(tuple, balanced_records))
    require(not (balanced_counter - complete_counter), "Balanced rows absent from complete CSV.")
    require(Counter(tuple(row) for row in balanced_records if row[-1] == "1") ==
            Counter(tuple(row) for row in complete_records if row[-1] == "1"),
            "Balanced CSV does not contain every source fraud transaction.")
    after_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in inputs}
    require(input_hashes == after_hashes, "An extraction input changed during extraction.")
    require(SOURCE.stat().st_mtime_ns == source_stat.st_mtime_ns, "Source mtime changed.")
    export_hashes = {"balanced_test/ulb_balanced_test.csv": sha256(balanced_path),
                     "complete_test/ulb_complete_test.csv": sha256(complete_path)}
    require(export_hashes["complete_test/ulb_complete_test.csv"] == SOURCE_SHA256,
            "Complete CSV is not byte-identical to source.")
    timestamp = datetime.now(timezone.utc).isoformat()
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                         text=True, capture_output=True, check=False)
    metadata = {
        "extraction_timestamp_utc": timestamp,
        "source_dataset_path": "member2_test.csv",
        "source_absolute_path": str(SOURCE),
        "repository_commit": git.stdout.strip() if git.returncode == 0 else None,
        "source_partition": "Existing ULB outer test CSV; not training or validation",
        "source_row_count": len(source), "source_class_counts": COUNTS,
        "source_representation": "Already imputed/scaled by the existing notebook; preserved verbatim",
        "schema_evidence": "artifacts/preprocessing/preparation_metadata.json: feature_columns",
        "provenance_evidence": "member2_preprocessing_corrected.ipynb: held-out test export before any test resampling",
        "feature_names_and_order": FEATURES, "label_column": "Class",
        "source_dtypes": source_summary["dtypes"],
        "random_seed": SEED,
        "sampling_method": "pandas legitimate.sample(n=95, replace=False, random_state=42)",
        "shuffle_method": "fraud positions then sampled legitimate positions; independent NumPy RandomState(42).permutation(190)",
        "selected_row_counts": {"balanced": 190, "complete": 56746},
        "export_class_counts": {"balanced": {0: 95, 1: 95}, "complete": COUNTS},
        "balanced_source_row_positions_zero_based_in_export_order": positions.tolist(),
        "complete_row_order": "Identical to source CSV",
        "input_sha256": input_hashes, "export_sha256": export_hashes,
        "runtime": {"python": platform.python_version(), "pandas": pd.__version__,
                    "numpy": np.__version__},
        "preprocessing_applied": False, "smote_applied": False,
        "model_loaded_or_evaluated": False,
    }
    report = {
        "status": "PASS", "verified_at_utc": timestamp,
        "source": source_summary, "balanced": balanced_summary, "complete": complete_summary,
        "split_index_intersection_counts": intersections,
        "split_provenance_limit": "Saved split IDs are disjoint. CSV provenance follows the existing notebook; raw creditcard.csv is not used to reconstruct or revalidate the historical row-to-ID mapping.",
        "independently_reopened_exports": True,
        "exact_numeric_values_and_dtypes_preserved": True,
        "original_csv_value_text_preserved": True,
        "balanced_multiset_contained_in_complete": True,
        "all_95_source_fraud_rows_in_balanced": True,
        "selected_source_positions_unique": True,
        "complete_source_order_preserved": True,
        "complete_byte_identical_to_source": True,
        "source_unchanged": True, "source_mtime_unchanged": True,
        "source_sha256_before": SOURCE_SHA256,
        "source_sha256_after": after_hashes["member2_test.csv"],
        "all_input_hashes_unchanged": True,
        "export_sha256": export_hashes,
        "existing_outputs_overwritten": False,
        "training_or_validation_transactions_used": False,
        "imputer_or_scaler_loaded_refitted_or_transformed": False,
        "smote_applied": False, "model_evaluation_performed": False,
        "problems": [],
    }
    for path, data in ((metadata_path, metadata), (report_path, report)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
        require(json.loads(path.read_text(encoding="utf-8")) ==
                json.loads(json.dumps(data)), f"JSON reopen verification failed: {path}")
    print(json.dumps({"status": "PASS", "output_directory": str(output_dir),
                      "balanced": {"0": 95, "1": 95}, "complete": COUNTS,
                      "export_sha256": export_hashes}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "external_data/ulb_testing")
    args = parser.parse_args()
    extract(args.output_dir.resolve())


if __name__ == "__main__":
    main()
