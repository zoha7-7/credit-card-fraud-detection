# Sparkov transaction fraud detection

This directory is independent of the ULB pipeline. The artifacts apply to the Sparkov synthetic transaction schema. All commands below run from this directory with the repository's external_data/Sparkov directory in place.

## Reproduce

Use 64-bit Python 3.12.14. Create a dedicated environment with python -m venv .venv and activate it. Install with python -m pip install -r requirements.txt. On Windows, activate with .venv\Scripts\activate.bat in Command Prompt. The pinned CPU-only XGBoost wheel was tested on Linux x86-64. Verify availability on the deployment OS before installing. Native boosting libraries require an OpenMP runtime.

For an independent training run, use a fresh checkout with these scripts and requirements and empty artifacts/ and reports/ directories. Create those directories if absent. Keep previous frozen runs and their reports together. Retrieve the two LFS objects at source revision dc7e8b3. Run:

    python check_history.py
    python train.py
    python evaluate_final.py

Training reads fraudTrain.csv once in chunks of 50,000. The audit records data types, missing values, duplicate counts, class and category distributions and timestamp anomalies. Duplicate checks hash rows, transaction content excluding the export index, and transaction IDs across chunks. Large sets are released when the audit returns. Compact columns are sorted stably on trans_date_trans_time; unix_time is excluded because its epoch is ambiguous. Validation begins at 2020-03-06 07:16:43 inclusive, the 80% row boundary. Tied timestamps stay together.

## Features and experiment

Base inputs are amount, hour, weekday, month, customer-to-merchant great-circle distance, city population, merchant and category. Merchant and category use native categorical splits and a training-only vocabulary. Unknown categories route as missing. Names, address, customer demographics, raw coordinates, raw card numbers, row index, transaction IDs and target are excluded from the matrix. Property and identity proxies can limit transfer to other populations. The card key is used solely to look up historical counts, mean amount, elapsed seconds and amount relative to the prior mean. State stores hashed grouping keys; treat it as sensitive. A hash is pseudonymous.

History features replay transactions chronologically. Each card keeps pending amounts at its most recent timestamp. The pending group joins the visible history only when a strictly later transaction for that card arrives. This makes the feature available for scoring independent of any subsequent transaction, including when a batch boundary bisects a tie. Labels never enter this process. The model has no online weight updates. A new card has count zero and missing prior mean and elapsed time. Validation begins with training history; test begins with frozen end-of-validation history if the selected variant uses history.

All six candidates use 100 boosting iterations and two threads and are fitted sequentially. Each model is tested with and without the same four history features. LightGBM uses either ordinary loss or positive weighting by the training legitimate-to-fraud ratio. CPU XGBoost uses histogram splits. This bounded comparison avoids broad tuning and synthetic oversampling. Select by validation average precision (the step-weighted area under the precision-recall curve). Choose the threshold with maximum validation fraud F1, taking the highest threshold in a tie. Results report default 0.5 and selected thresholds. Weighting and threshold selection affect how scores translate into alerts; probabilities are raw model scores without external calibration.

## Artifacts and reports

- reports/development_audit.json records training-file schema, counts, distributions, timestamp issues and partition boundaries.
- reports/comparison.json contains validation metrics, settings and timings for each candidate, including the feature ablation.
- reports/selected.json distinguishes fitted-training performance from validation performance.
- artifacts/pipeline.joblib stores the fitted model, vocabulary, ordered columns, history state and threshold. Load only trusted project artifacts.
- artifacts/freeze.json identifies the frozen code, dependencies, bundle and verification fixture by SHA-256.
- evaluate_final.py verifies hashes and checks a saved validation prediction fixture after reloading in a new process. It then audits and scores fraudTest.csv once. reports/final.json contains final held-out metrics, prevalence and the test audit. Keep this recorded result for presentations. These figures describe a later period in this synthetic dataset.

## Score new transactions

    python inference.py ordered_input.csv predictions.csv

Supply the ten fields listed in data.INPUTS, including cc_num as text, with valid numeric amounts, population and coordinates. Supply rows in ascending transaction time, starting after development. The output rows correspond to input order and contain fraud_probability and prediction. A Predictor instance carries history between batches. A new process starts from the frozen development state. To score successive files as one stream, keep one Predictor instance alive or provide the complete ordered stream to a single invocation.

## Recorded run

XGBoost with history ranked first by validation average precision (0.8329, versus 0.7784 without history). Its validation-selected threshold was 0.2688305079936981. Final fraud prevalence was 0.3860%, down from 0.5931% on validation. Held-out average precision was 0.7866 and F1 was 0.7469. At the selected threshold, 1,505 frauds were detected, 640 were missed, and 380 legitimate transactions were flagged. At 0.5 the corresponding counts were 1,368, 777 and 189. The final period differed in prevalence and date; these observations alone cannot isolate the cause of the performance difference.
