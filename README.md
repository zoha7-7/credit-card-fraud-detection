# Credit Card Fraud Detection

A collaborative machine-learning project for preparing transaction datasets, training and evaluating fraud-detection models, and integrating the selected pipelines into a backend and frontend application.

> **Repository rule:** `main` is the project landing page and contains only this README. Development work belongs on the dedicated component branches listed below.

## 1. Project at a glance

| Branch | Responsibility | Current state |
|---|---|---|
| `main` | Project overview and navigation | README only |
| `data-processing` | ULB data preparation, preprocessing artifacts, dataset/schema audits | Migrated and pushed |
| `model-training` | ULB and Sparkov training pipelines, model artifacts, evaluation results | Migrated and pushed |
| `backend` | API, inference service, input validation, backend tests and integration | Clean starting branch |
| `frontend` | User interface, frontend assets, API integration and user interaction | Clean starting branch |

Choose the branch that matches your work. Do not commit development files directly to `main`. Do not merge component branches blindly.

## 2. Project overview

The project currently contains work around two transaction-data formats.

### ULB / Kaggle credit-card dataset

The ULB dataset contains anonymized numerical features:

- `Time`
- `V1` through `V28`
- `Amount`
- `Class` (0 = legitimate, 1 = fraud)

Recorded dataset facts:

- Original dataset: 284,807 rows and 31 columns.
- Duplicate rows identified during cleaning: 1,081.
- Cleaned dataset: 283,726 rows, including 473 fraud cases.
- The original raw `creditcard.csv` is not committed to the repository.

### Sparkov transaction dataset

Sparkov contains fields such as transaction timestamp, merchant, category, amount, and customer/card-related attributes.

The `model-training` branch contains the Sparkov training and evaluation work, including `fraudTrain.csv` and `fraudTest.csv`, tracked with Git LFS.

- `fraudTrain.csv` is used for training.
- `fraudTest.csv` is kept separate for evaluation/demo work.
- Never use the test file to train or tune the model.

### Important schema limitation

ULB and Sparkov are not interchangeable inputs. ULB's `V1`–`V28` features do not have a direct one-to-one mapping to Sparkov's merchant, category, timestamp, and transaction fields.

The project currently contains dataset-specific pipelines. It does **not** establish that one trained model can accept arbitrary transaction schemas or that performance on one dataset proves real-world cross-dataset generalization.

The backend must validate incoming schemas and route data only to a compatible preprocessing/model pipeline.

## 3. Data-processing work

The `data-processing` branch owns ULB preparation and audit work.

It includes:

- `preprocessing/prepare_data.py`
- Saved preprocessing components, including the imputer and scaler.
- Preprocessing metadata and class/missing-value reports.
- Prepared scaled ULB data at `artifacts/datasets/original_training_data_scaled.npz`.
- Inspection scripts and independent candidate/schema audit reports.

The preprocessing artifacts are part of the model input contract. Apply the matching imputer and scaler in the same order used during training. Do not fit a new scaler or imputer on incoming transactions or test data.

The raw ULB CSV and raw BankSim dataset are not included in this branch.

## 4. Model-training work and results

The `model-training` branch owns model training, model artifacts, evaluation scripts, and reports for both ULB and Sparkov.

### ULB selected model

The current selected ULB model is LightGBM using a 3% SMOTE training ratio and a selected probability threshold of approximately `0.852329`.

Recorded held-out test results:

| Metric | Result |
|---|---:|
| Precision | 95.95% |
| Recall | 74.74% |
| F1 score | 84.02% |
| ROC-AUC | 0.9752 |
| PR-AUC | 0.8215 |
| False positives | 3 |
| False negatives | 24 |

The model has high precision but still misses some fraudulent transactions. Accuracy alone is not sufficient for fraud detection. Consider precision, recall, F1, PR-AUC, and the confusion matrix.

### Sparkov v2 evaluation

Recorded validation results:

| Metric | Result |
|---|---:|
| Average precision | 0.8572 |
| Precision | 88.21% |
| Recall | 73.47% |
| F1 score | 80.17% |

The current validation result does not meet the earlier target of at least 90% precision and 80% recall. Treat this as an evaluated pipeline, not a model that has already met those targets.

### Evaluation rules

- Keep training, validation, and final test data separate.
- Apply SMOTE only to the training portion.
- Select thresholds using validation data.
- Report final performance on untouched test data.
- Report class imbalance and confusion-matrix counts, not accuracy alone.
- Clearly label synthetic, retrospective, and schema-audit results.

## 5. Branch responsibilities

### `data-processing`

Use this branch for:

- Dataset inspection and cleaning.
- Missing-value, duplicate, and class-distribution analysis.
- Feature preparation and transformations.
- Preprocessing artifacts and metadata.
- Dataset/schema compatibility audits and reports.

### `model-training`

Use this branch for:

- Model training and tuning scripts.
- Training configurations and model artifacts.
- Validation and threshold selection.
- Test evaluation and model reports.
- ULB and Sparkov pipeline documentation.

### `backend`

The backend owner should keep backend implementation here:

- API routes and request/response contracts.
- Input schema validation and error handling.
- Loading the correct preprocessing artifacts and model.
- Fraud probability, risk classification, and prediction responses.
- Unit and integration tests.

**The backend branch is a clean starting point. Its existence does not mean the API is complete.**

### `frontend`

The frontend owner should keep frontend implementation here:

- Application pages and components.
- Transaction input or upload interface.
- API calls and response handling.
- Prediction, risk, and validation/error displays.
- Frontend tests and user-facing documentation.

**The frontend branch is also a clean starting point.**

## 6. Getting the correct branch

Clone only the component branch you need:

```powershell
# Data preparation
git clone --branch data-processing --single-branch https://github.com/zoha7-7/credit-card-fraud-detection.git

# Model training
git clone --branch model-training --single-branch https://github.com/zoha7-7/credit-card-fraud-detection.git

# Backend
git clone --branch backend --single-branch https://github.com/zoha7-7/credit-card-fraud-detection.git

# Frontend
git clone --branch frontend --single-branch https://github.com/zoha7-7/credit-card-fraud-detection.git
```

If you already have the repository cloned:

```powershell
git fetch origin
git switch --track origin/backend
```

Replace `backend` with your assigned branch. If the local branch already exists, use `git switch backend`.

Before committing:

```powershell
git status
git pull --ff-only
git add .
git commit -m "Describe the change"
git push -u origin HEAD
```

Do not use `git push --force` on shared branches. Do not commit datasets, virtual environments, credentials, local caches, or generated files unless they are intentionally part of the agreed project artifacts.

## 7. Git LFS and data files

Sparkov CSV files are stored using Git Large File Storage (LFS). Install Git LFS before working with them:

```powershell
git lfs install
git lfs pull
```

If a CSV opens as a small text file containing an LFS pointer, the actual dataset has not been downloaded. Run `git lfs pull` from the model-training checkout.

Do not commit local Python virtual environments such as `.venv` or `.venv-windows`.

## 8. Backups and migration history

A verified pre-migration backup was published as a GitHub Release:

[Pre-migration backup release](https://github.com/zoha7-7/credit-card-fraud-detection/releases/tag/pre-migration-backup-20261129)

The release includes Git bundle backups and working-copy ZIP archives. All four assets were independently downloaded and their SHA-256 hashes matched the local copies.

Older development branches:

- `ulb-data-creation`
- `sparkov-development`
- `misc`

Their commits were checked against the destination branches before considering retirement. Do not use these legacy branches for new work. Do not delete them until the project owner explicitly approves branch cleanup.

## 9. Team coordination and integration

1. Data-processing changes belong on `data-processing`.
2. Model changes belong on `model-training`.
3. Backend and frontend owners work independently on their assigned branches.
4. Agree on the backend request/response format and supported transaction schemas before connecting the UI.
5. Backend integration must use the preprocessing pipeline and model that match the selected schema.
6. Test valid inputs, invalid schemas, missing fields, and representative transactions.
7. Open a pull request for review before integrating component work.
8. Keep `main` as the clean project entry point.

## 10. Remaining work

- Complete and test the backend inference API.
- Complete frontend integration with the agreed backend contract.
- Document exact input schemas and model-to-schema routing.
- Verify that the correct preprocessing pipeline is selected for each supported dataset.
- Add end-to-end tests for ULB and Sparkov flows separately.
- Evaluate on genuinely independent data before making claims about real-world generalization.
- Revisit model thresholds and missed-fraud trade-offs where business requirements demand higher recall.

---

**Repository:** [zoha7-7/credit-card-fraud-detection](https://github.com/zoha7-7/credit-card-fraud-detection)
