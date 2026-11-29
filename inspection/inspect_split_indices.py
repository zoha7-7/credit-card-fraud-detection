import numpy as np

paths = [
    "artifacts/datasets/split_indices.npz",
]

for path in paths:
    print(f"\n========== {path} ==========")

    data = np.load(path, allow_pickle=False)

    for key in data.files:
        arr = data[key]
        print(
            f"{key}: shape={arr.shape}, dtype={arr.dtype}, "
            f"min={arr.min()}, max={arr.max()}"
        )
