import json

path = "member2_preprocessing_corrected.ipynb"

with open(path, encoding="utf-8") as f:
    notebook = json.load(f)

terms = [
    "train_test_split", "random_state", "test_size",
    "drop_duplicates", "dropna", "RobustScaler",
    "SimpleImputer", "fit_transform", "inner_train",
    "validation", "train_indices", "test_indices"
]

for i, cell in enumerate(notebook["cells"]):
    source = "".join(cell.get("source", []))

    if any(term.lower() in source.lower() for term in terms):
        print(f"\n{'='*25} CELL {i} {'='*25}")
        print(source[:10000])
