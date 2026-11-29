# Focused XGBoost improvement review

## Scope and baseline

This run adds only the eight approved files below improvement_v1. The baseline source, model, histories, reports and requirements remain intact. Seed 42 and at most two threads apply to each sequential model. Development uses fraudTrain.csv exclusively with the original timestamp boundary, 2020-03-06 07:16:43 inclusive for validation. The prior fraudTest.csv evaluation is already known. Any new measurement on that period is a retrospective comparison.

The original selected XGBoost uses 100 trees, learning rate 0.1, depth 6, histogram training and max_bin 128 with native categorical features. The selected model's recorded training average precision is 0.9907656 and validation average precision is 0.8328982. This gap is consistent with possible overfitting and temporal distribution change; it does not distinguish their causes.

The existing history code excludes tied timestamps, supports tie groups crossing batch boundaries and uses no labels in history. Card identifiers are grouping keys and never matrix columns. This run preserves the twelve features and training-only categorical vocabulary. Reconstructed label-free history is checked against the baseline's saved end-of-validation state before training.

## Exact changes

Three candidates retain the baseline learning rate, max_bin, native categorical handling and histogram method. They change only depth and regularization, plus an iteration cap of 200 with 20-round early stopping on validation aucpr.

| Candidate | Depth | Minimum child weight | L2 |
|---|---:|---:|---:|
| depth5_l2 | 5 | 1 | 3 |
| depth5_child3 | 5 | 3 | 3 |
| depth4_child5 | 4 | 5 | 5 |

Baseline minimum child weight and L2 use XGBoost defaults of 1. Early stopping's aucpr is the library training metric; reported average precision is calculated by scikit-learn. Their definitions differ.

For each candidate, select highest F1 among measured thresholds satisfying precision >=0.90 and recall >=0.80. If none of the three candidates can meet both, select the highest unconstrained validation F1. Ties use AP, precision, highest threshold and configuration order. Record maximum recall under the precision constraint and maximum precision under the recall constraint, including infeasibility. Model selection uses the same validation period as early stopping and threshold selection, so validation figures are development estimates.

## Implementation weaknesses retained outside scope

The base inference interface has no persistent state checkpoint, retry deduplication or concurrency protection. Numeric range validation is stronger during dataset audit than at the inference entry point. These are operational limitations. This experiment uses sorted, audited batch inference with a single state owner.

This round adds no model families, new features, calibration or explainability experiments. It does not implement those operational changes. Selection and threshold decisions must be frozen before the retrospective test comparison and must not be revised using that result.

## Reproduction

From the repository root with the baseline environment available, run:

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 sparkov/.venv/bin/python -B sparkov/improvement_v1/tune.py
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 sparkov/.venv/bin/python -B sparkov/improvement_v1/evaluate_final.py

Each command refuses to overwrite its existing run outputs. Preserve this run and create an explicitly authorized new run directory for future experiments. Baseline files are imported read-only with bytecode writing disabled. The freeze covers the selected bundle, configuration, scripts, validation report and reused transformation sources. The full baseline file hash snapshot in config.json is verified before and after both commands.

## Measured results

All three training runs and the single retrospective test comparison completed without errors. The baseline validation report was reproduced exactly. No candidate satisfied both requested targets. The predeclared best-F1 fallback selected depth5_l2 at threshold 0.2984813451766968.

| Candidate | Best iteration (zero-based) | Fitted rounds | AP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| depth5_l2 | 190 | 200 | 0.850322 | 0.897498 | 0.723017 | 0.800864 |
| depth5_child3 | 134 | 155 | 0.847688 | 0.845647 | 0.751625 | 0.795869 |
| depth4_child5 | 196 | 200 | 0.846270 | 0.868827 | 0.732120 | 0.794637 |

The selected model predicts using rounds through best_iteration 190 inclusive (191 rounds), although its serialized booster retains 200 fitted rounds. The second candidate stopped after 155 rounds with best iteration 134. The third hit the 200-round cap with best iteration 196. No training beyond the predefined cap was attempted.

For the selected candidate, the best measured recall at >=90% precision was 72.0416% (precision 90.0813%, threshold 0.3083650469779968). The best precision at >=80% recall was 72.9426% (recall 80.1040%, threshold 0.07070780545473099). Across the three candidates the greatest precision at >=80% recall was 74.2909% from depth5_child3. These are validation observations, not test operating-point searches.

| Measurement | Precision | Recall | F1 | AP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Baseline validation | 0.866003 | 0.735371 | 0.795359 | 0.832898 | 175 | 407 |
| Candidate validation | 0.897498 | 0.723017 | 0.800864 | 0.850322 | 127 | 426 |
| Baseline retrospective period | 0.798408 | 0.701632 | 0.746898 | 0.786570 | 380 | 640 |
| Candidate retrospective period | 0.843027 | 0.696037 | 0.762513 | 0.805214 | 278 | 652 |

The candidate raised retrospective precision by 4.4618 percentage points, F1 by 1.5615 points and AP by 1.8645 points. Recall fell by 0.5594 points. It generated 102 fewer false alerts but missed 12 additional frauds (652 versus 640). This is a measured trade-off, not an across-the-board improvement. The target remains unmet. Model and threshold were not revised after the retrospective result.

Candidate training AP remains high at 0.994358 versus validation 0.850322. The gap persists despite the modest regularization changes, so overfitting has not been established as resolved. The validation-to-test AP gap is 4.5108 points. Test results reuse the known baseline period and are not an independent final evaluation.
