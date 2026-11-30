# Nexus AI Dashboard

React + Vite dashboard connected to the local FastAPI model service.

## Run locally on Windows

Use two PowerShell terminals from the repository root (`credit card fraud`).

Backend terminal:

```powershell
cd '.\credit-card-fraud-detection-backend'
& '..\.venv\Scripts\python.exe' -m pip install -r requirements.txt
& '..\.venv\Scripts\python.exe' -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Frontend terminal:

```powershell
cd '.\fraudguard-ai'
npm install
npm run dev
```

Open the Vite URL (usually http://localhost:5173). The `.env` file points the UI at `http://127.0.0.1:8000`; restart Vite after changing it.
The project uses Rollup's WebAssembly build because Windows Application Control blocks Rollup's native addon on some machines.

## CSV prediction and bundled presentation data

Open **Dataset Upload** and select **Run selected dataset** to analyze the supplied ULB test CSV directly, or upload another supported CSV. The API selects the ULB model for `Time`, `V1`–`V28`, `Amount` files, or Sparkov for the transaction schema (`amt`, `merchant`, `category`, location coordinates, and timestamps).

- ULB presentation data: `credit-card-fraud-detection-ulb-data-creation\test_datasets\ulb_complete_test.csv`.
- Sparkov presentation data: `credit-card-fraud-detection-model-training\external_data\Sparkov\fraudTest.csv`.
- `GET /api/datasets` reports whether each local dataset and model is ready; `POST /api/predict/dataset/ulb` and `/api/predict/dataset/sparkov` run the configured files.

- `Class` (ULB) or `is_fraud` (Sparkov) is optional. When present, the API reports accuracy, precision, recall, F1, ROC-AUC, PR-AUC and a confusion matrix.
- Without labels, it returns predictions and fraud probabilities only.
- The dashboard displays a preview; **Download full CSV** downloads every prediction.
- The supplied ULB CSV is already imputed and scaled, so the bundled-dataset endpoint does not transform it twice. Raw ULB uploads still use the saved imputer and scaler; no transforms are fitted during prediction.

## Model files

The ULB model and preprocessing are loaded from `credit-card-fraud-detection-sparkov-development\artifacts`.

The Sparkov adapter verifies the frozen `data.py` and `features.py` source hashes against the saved bundle manifest. In this workspace, the Sparkov `fraudTest.csv` is still a Git LFS pointer rather than the CSV contents. The saved XGBoost bundle also fails to deserialize with `input stream corrupted`, so Sparkov is reported as unavailable instead of producing guessed predictions. Restore the actual CSV with `git lfs pull` and provide a loadable compatible frozen model before using Sparkov results.

The Model Performance page shows 99.83% as the requested reference figure and labels it as unverified. Metrics from labeled CSV uploads are calculated separately.

Use anonymized test data only. Do not upload real card numbers, CVVs, names, or other personal financial information.
