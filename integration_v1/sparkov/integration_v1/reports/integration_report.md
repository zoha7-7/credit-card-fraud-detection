# Sparkov v2 controlled offline integration report

## Architecture audit before edits

The current sparkov-development checkout contains ML preprocessing, training and evaluation scripts, notebooks, model artifacts and CLI inference. There was no Flask/FastAPI/Streamlit backend, browser frontend, application router or package.json in the inspected checkout. No application files from another branch were assumed or imported.

The existing sparkov/inference.py loads the original baseline bundle and reads ordered CSV batches. It was preserved because it and other shared source files are covered by artifact freeze hashes. The selected v2 was available via sparkov/improvement_v2/evaluate.py and its pipeline bundle. That predictor verifies its frozen source dependencies and a saved feature-matrix prediction fixture but has no input contract, API transport or request deduplication.

ULB remains a separate numeric inference path. external_evaluation/prepare_external_data.py uses artifacts/datasets/feature_columns.json, the ULB validation imputer/scaler and a numerical matrix. external_evaluation/evaluate_external_data.py loads the ULB LightGBM model with threshold 0.85232879. These modules and all ULB artifacts are unchanged and are not loaded by the new service. They are not repurposed as Sparkov inference.

The existing root README predates Sparkov implementation. It was read but not updated in this isolated integration phase.

## Integration plan and implementation

The audit findings and integration plan were reported before creating files. All additions are isolated under sparkov/integration_v1. Existing project files were not overwritten. The new server is a local offline application adapter; it is not an integration into an existing external main application, because no such application was present in this checkout.

service.py loads the exact v2 pipeline once per SparkovService instance, verifies freeze metadata and every frozen dependency, and checks the saved fixture before serving requests. It does not import training entry points, train models or change weights. The HTTP server owns one such instance for all requests.

The incoming Sparkov schema has 10 raw model inputs:
trans_date_trans_time, cc_num, category, merchant, amt, city_pop, lat, long, merch_lat, merch_long.

Those raw fields are passed through the frozen feature function to produce exactly these 12 columns in the stored order:
amount, hour, weekday, month, distance_km, city_pop, category, merchant, card_count, card_mean_amount, seconds_since_card, amount_over_prior_mean.

The request envelope adds request_id and transaction_id for transport reliability. They never enter the model matrix. cc_num is only a historical grouping key. Labels and additional feature columns are rejected, so clients cannot bypass historical feature construction or mix ULB columns with Sparkov input.

JSON schemas, types, nulls, non-finite numbers, coordinate ranges, amount bounds, integer population, whole-second timestamps, chronology, batch size and duplicate identifiers are validated. Unknown nonempty category/merchant strings use the preserved missing-category policy and produce explicit counts, not a refitted encoder.

The frozen timestamp rule is preserved by reusing make_features. Pending equal-timestamp groups remain invisible within one batch and across requests. History uses no labels. State and retry receipts commit only after all predictions and response validation succeed. A lock serializes requests for the shared stream. The state is copied before feature construction, allowing rollback on model failure.

The response includes raw model fraud probability, a classification at the exact frozen threshold, and a threshold-derived risk label. Elevated risk means flagged by that threshold; below_alert_threshold means the score is below it. These labels are a presentation convention, not a calibrated risk taxonomy. A notice states that the synthetic-data model prediction is not a guarantee. No confidence or explanation score is added.

## Model identity

Pipeline: sparkov/improvement_v2/artifacts/pipeline.joblib
SHA-256: d63e16a85ca643610297d2aad2acfd9ef78057c4ccee1b5e5d40815209aac809

Freeze metadata: sparkov/improvement_v2/artifacts/freeze.json
SHA-256: d6dce78faeae8809808170a3b8e787c66c572247ffcf40f1ad0c182efb802023

Selected configuration: sampled_regularized
Prediction rounds: 198
Frozen threshold: 0.28203466534614563

## Tests and correction history

The initial 27-test run had 26 passes and one error. The new adapter had compared pandas Timestamp.value (nanoseconds) against the frozen history watermark (seconds). The frozen feature routine rejected the old input, so history protection was not bypassed, but the error escaped as ValueError. The adapter was corrected to derive integer seconds explicitly from nanoseconds. No frozen code or artifact was changed.

The original failed results remain in reports/test_results.json. The corrected run is in reports/test_results_attempt2.json. All 27 tests passed, with zero failures or errors.

Covered cases include ordinary legitimate-like inputs; a large early-hour fraud-like purchase; missing fields; incorrect types and geographic bounds; unknown categories; malformed JSON, duplicate JSON keys and non-finite values; timestamp ordering and pre-development timestamps; same-time events across request boundaries; history counts/mean/elapsed time; exact retry equivalence; transaction-ID conflicts; capacity/batch limits; rollback on inference failure; one-time model loading; HTTP prediction/error responses; threshold-to-class/risk mapping; raw-feature regression; exact frozen feature-fixture regression; and ULB isolation.

The synthetic ordinary example was classified legitimate. The fraud-like example produced a higher score but remained below the frozen threshold; it was not asserted to be known fraud. Classification mapping at and below the cutoff was independently unit-tested using a test double. This does not change or imply model performance.

The browser page was served over HTTP and its API wiring verified. Browser rendering and manual interaction were not automated. API behavior was tested through real localhost HTTP requests. Neither fraudTrain.csv nor fraudTest.csv was parsed or used as prediction input. Integrity-only preservation checks streamed file bytes for SHA-256 verification. The concise dataset_usage wording in the saved test summaries refers to model inputs. No model-selection or evaluation round occurred.

## Files and preservation

New files:
- config.json
- service.py
- server.py
- index.html
- test_integration.py
- README.md
- reports/test_results.json
- reports/test_results_attempt2.json
- reports/integration_report.md
- SHA256SUMS.txt
- integration_v1.zip (delivery package)

No pre-existing project files were modified. The adapter and test runner were corrected during this implementation, and the first test result was retained.

config.json records hashes of every pre-existing non-cache project file. Those hashes were checked after testing. Baseline, improvement_v1, improvement_v2, ULB, datasets, existing reports, the 17 original untracked files and recovery backups remain preserved. No staging, commits, pushes or remote changes occurred.

## Running the controlled trial

Use the preserved compatible Python environment and start server.py from the repository root. Open http://127.0.0.1:8765. Detailed Linux and Windows commands, payload structure, request/transaction ID rules and limits are documented in README.md.

The delivery ZIP contains integration files only. It depends on the unchanged project source and frozen v2 artifacts already delivered in the v2 and complete-repository packages.

## Limits and remaining work

This is one shared in-memory stream, not independent streams per user. Concurrent callers must coordinate chronological arrival. Exact-retry protection and transaction deduplication apply only within a running process. There is no persistent history checkpoint or crash-resume protocol. Restarting restores frozen development history; replay requires the complete ordered transaction stream.

The server is localhost-only, without authentication, HTTPS or production process management. It has not been validated as a production service or in a fresh Windows installation. Model scores are uncalibrated and based on synthetic Sparkov data. No real-world generalization or guarantee is claimed.

The existing ULB path is preserved, but this trial adds no unified dashboard or ULB HTTP endpoint. Integration into a separate main application would require that application's source and explicit routing/session decisions.

The offline service and automated API tests are ready for a controlled local trial. Main-application integration, browser acceptance testing, durable ordered-stream recovery and production deployment remain separate work.
