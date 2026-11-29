# Final controlled Sparkov improvement round

## Preflight and preservation

The user independently verified both downloaded recovery archives. Their local copies were also rehashed successfully. The branch was sparkov-development and local HEAD and the remote branch both resolved to bf00926974b770267a2472b2663d9cbd39b6b27d. Existing baseline and v1 freeze hashes matched. All 17 untracked files were present and are included in the preservation-hash snapshot. No baseline, v1, ULB, unrelated file, backup, Git commit or branch was modified.

The repository contains raw Sparkov fraudTrain.csv and fraudTest.csv. Other CSVs are pre-existing ULB/report outputs. ULB artifacts remain unrelated to this run. fraudTest.csv had been evaluated for both baseline and v1 and was never an independent test for v2.

The v1 review, validation and retrospective reports and the training/evaluation/feature-generation scripts were inspected before development. One initial history-check probe had a module-path error; the corrected read-only probe passed. This was not a model or data failure.

## Methodology and leakage safeguards

All development uses fraudTrain.csv. Stable sorting on trans_date_trans_time resolves the known backward-time anomaly. Training rows precede 2020-03-06 07:16:43; validation includes that boundary. All rows sharing the timestamp stay together. Training-only category vocabularies are reused from the preserved baseline and v1. The 12 columns and their order are unchanged. Identifiers are internal grouping keys and are excluded from the matrix. No target-derived features, SMOTE, resampling, new algorithms or new features were added.

History uses strictly earlier per-card timestamps. Pending tied groups remain invisible to other transactions at the same timestamp even across batch boundaries. Validation history incorporates earlier validation transactions without labels. Test inference replays label-free history from the frozen end-of-validation state. The reconstructed state matched both existing saved states exactly.

Random seed is 42. CPU training uses two threads, with one BLAS thread and two OpenMP threads. Candidates run sequentially. CSV audit uses 50,000-row chunks, then retains compact numerical and categorical inputs. It still holds the compact development dataset and duplicate-detection sets in memory; this is not a fully streaming trainer.

## Bounded hypotheses and selection rule

Exactly two new XGBoost candidates were fitted. Both use histogram training, max_bin=128, learning_rate=0.1, max_depth=5, subsample=0.85 and colsample_bytree=0.85. The cap is 250 trees with 25-round early stopping on XGBoost aucpr. Reported AP uses sklearn average_precision_score, whose definition differs from the training metric.

1. sampled_v1 keeps v1 child weight 1 and L2=3, testing whether row/column sampling reduces variance.
2. sampled_regularized uses child weight 3 and L2=5 with the same sampling, testing stronger regularization.

Before fitting, selection gates required AP >= v1 AP + 0.005, F1 and recall no lower than v1, precision >=0.85, AP-gap increase <=0.005, and worst validation-half AP no lower than v1 minus 0.01. Both candidates passed every gate. Eligible candidates were ranked by joint target feasibility, worst-half AP, full AP and F1. Retaining v1 was the fallback if none passed. These numerical tolerances are judgement choices recorded before fitting, not statistical significance tests.

Two time slices within the same chronological validation period measure limited temporal consistency. The threshold is chosen once using full validation. Those slices are not independent holdouts, and no rolling cross-validation was conducted. Early stopping, model comparison and threshold selection reuse validation, so its results remain development estimates.

## Comparable validation results

| Model | AP | ROC-AUC | Precision | Recall | F1 | TP | FP | FN | TN | Threshold | Train AP | AP gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.832898 | 0.994402 | 0.866003 | 0.735371 | 0.795359 | 1131 | 175 | 407 | 257622 | 0.268830507994 | 0.990766 | 0.157867 |
| v1 | 0.850322 | 0.994447 | 0.897498 | 0.723017 | 0.800864 | 1112 | 127 | 426 | 257670 | 0.298481345177 | 0.994358 | 0.144036 |
| sampled_v1 | 0.855838 | 0.995615 | 0.868580 | 0.747724 | 0.803634 | 1150 | 174 | 388 | 257623 | 0.271792560816 | 0.979130 | 0.123291 |
| sampled_regularized | 0.857212 | 0.995848 | 0.882123 | 0.734720 | 0.801703 | 1130 | 151 | 408 | 257646 | 0.282034665346 | 0.975378 | 0.118166 |

| Model | Early validation AP | Late validation AP | Fitted rounds | Used rounds | Training seconds |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.839486 | 0.827836 | historical | 100 | not retrained |
| v1 | 0.858226 | 0.844146 | historical | 191 | not retrained |
| sampled_v1 | 0.861954 | 0.851295 | 250 | 228 | 31.050146485999903 |
| sampled_regularized | 0.860372 | 0.855196 | 223 | 198 | 29.19187747900014 |

The selected sampled_regularized model uses 198 boosting rounds through zero-based iteration 197. sampled_v1 had higher F1 and recall, but sampled_regularized had higher AP, a stronger weaker-time-slice result, higher precision and a smaller AP gap. This trade-off explains the selection. F1 gain over v1 is small and has not been tested for statistical significance.

## Threshold targets

Neither candidate achieved precision >=90% and recall >=80% simultaneously. The selected threshold is 0.28203466534614563.
- sampled_v1, Maximum recall with precision >=90%: precision 0.900908, recall 0.709363, F1 0.793743, threshold 0.365230292082.
- sampled_v1, Maximum precision with recall >=80%: precision 0.779114, recall 0.800390, F1 0.789609, threshold 0.130668297410.
- sampled_regularized, Maximum recall with precision >=90%: precision 0.901063, recall 0.716515, F1 0.798261, threshold 0.331764638424.
- sampled_regularized, Maximum precision with recall >=80%: precision 0.758005, recall 0.800390, F1 0.778621, threshold 0.117448657751.

## Frozen retrospective comparison

The complete pipeline, vocabulary, feature order, history, threshold and scripts were frozen before fraudTest.csv was scored once. A new process verified hashes and reproduced a saved prediction fixture. The selection and threshold were not changed afterward. This result is retrospective on the already evaluated synthetic dataset.

| Model | AP | ROC-AUC | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.786570 | 0.991455 | 0.798408 | 0.701632 | 0.746898 | 1505 | 380 | 640 | 553194 |
| v1 | 0.805214 | 0.992831 | 0.843027 | 0.696037 | 0.762513 | 1493 | 278 | 652 | 553296 |
| v2 | 0.816546 | 0.993618 | 0.832057 | 0.709091 | 0.765668 | 1521 | 307 | 624 | 553267 |

Compared with v1 on the retrospective period, AP changes by +0.011331, F1 by +0.003155, false alerts by +29 and missed frauds by -28. These outcomes did not influence selection.

## Reproduction and inference

From the repository root using the preserved Sparkov environment, run the following only in a new authorized empty version directory when reproducing; these scripts reject overwriting saved run outputs.

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 sparkov/.venv/bin/python -B sparkov/improvement_v2/train.py
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 sparkov/.venv/bin/python -B sparkov/improvement_v2/evaluate.py
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 sparkov/.venv/bin/python -B sparkov/improvement_v2/evaluate.py --retrospective

The inference entry point is evaluate.Predictor().predict(frame), retaining the same Sparkov INPUTS and output columns fraud_probability and prediction. A Predictor instance carries history between ordered batches. Fresh-process checks cover serialized feature-matrix predictions. Additional tiny synthetic interface checks passed batch-boundary ties, label independence, state equivalence and output columns. These are inference checks, not model selection experiments.

## Limitations and next integration stage

The train-validation AP gap is smaller, but remains substantial. Two validation slices do not establish stability across future periods. fraudTest.csv is reused and synthetic; neither independent evaluation nor real-world generalization is claimed. Probabilities remain uncalibrated. Existing retry/idempotency, persistent history checkpoint and concurrency limitations remain. The OS-specific runtime and pinned packages are recorded; no clean Windows reinstall was tested.

The bundle is suitable for a controlled offline integration trial with ordered inputs and one history-state owner. Production readiness is not established. The main application and ULB pipeline were not changed. The round is complete with two candidates; no further tuning is proposed.

## Dataset identity, partitions and artifact hashes

Dataset SHA-256 values (the fraudTest hash is for identity only, never a tuning input):

- external_data/Sparkov/fraudTrain.csv: fd7139200dbfcbed0b6742bbe05a4f1abce532c4fef20918228a651647a3e75d
- external_data/Sparkov/fraudTest.csv: 12d553ab19440c752d2531ee1af44bb64f12cc3d3839f1649f19e81c230545f0

Partition row counts and exact date boundaries:

```json
{
  "training": {
    "rows": 1037340,
    "fraud": 5968,
    "legitimate": 1031372,
    "prevalence": 0.005753176393467908,
    "first": "2019-01-01 00:00:18",
    "last": "2020-03-06 07:15:17"
  },
  "validation": {
    "rows": 259335,
    "fraud": 1538,
    "legitimate": 257797,
    "prevalence": 0.005930553145545337,
    "first": "2020-03-06 07:16:43",
    "last": "2020-06-21 12:13:37"
  },
  "validation_early": {
    "rows": 129667,
    "fraud": 706,
    "legitimate": 128961,
    "prevalence": 0.005444716080421387,
    "first": "2020-03-06 07:16:43",
    "last": "2020-05-02 11:09:06"
  },
  "validation_late": {
    "rows": 129668,
    "fraud": 832,
    "legitimate": 128836,
    "prevalence": 0.006416386463892402,
    "first": "2020-05-02 11:09:29",
    "last": "2020-06-21 12:13:37"
  },
  "split_boundary": "2020-03-06 07:16:43",
  "validation_slice_boundary": "2020-05-02 11:09:29"
}
```

Ordered features: amount, hour, weekday, month, distance_km, city_pop, category, merchant, card_count, card_mean_amount, seconds_since_card, amount_over_prior_mean

Package versions: {"numpy": "2.3.5", "pandas": "2.2.3", "scikit-learn": "1.8.0", "scipy": "1.17.0", "xgboost-cpu": "3.4.1", "joblib": "1.5.3"}; Python 3.12.14.

Frozen selected-pipeline SHA-256: d63e16a85ca643610297d2aad2acfd9ef78057c4ccee1b5e5d40815209aac809

Complete component hashes are in artifacts/freeze.json. SHA256SUMS.txt covers all delivered files, including this review and the freeze manifest.

Candidate fits, clean-process reload and the single retrospective comparison completed without runtime errors. The corrected preflight module-path probe is the only failed diagnostic invocation.
