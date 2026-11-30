# Controlled Sparkov v2 offline integration

This version adds an independent Sparkov application path to a repository that previously contained training/evaluation scripts and CLI inference. The existing files are preserved. It requires the complete preserved project, including sparkov/improvement_v2 and its frozen dependencies. No models are bundled or retrained here.

## Run

From the repository root, using the same environment that passed v2 verification:

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 sparkov/.venv/bin/python -B sparkov/integration_v1/server.py

Open http://127.0.0.1:8765 in your browser. Stop with Ctrl+C. Use --port to select another local port.

In Windows PowerShell, use the existing compatible Windows environment:

    $env:PYTHONDONTWRITEBYTECODE="1"
    $env:OPENBLAS_NUM_THREADS="1"
    $env:OMP_NUM_THREADS="2"
    .\.venv\Scripts\python.exe -B sparkov\integration_v1\server.py

The Linux .venv cannot be copied as a working Windows environment. Use your already configured Windows interpreter and the frozen package versions; no dependency installation was performed in this phase.

## API and stream contract

POST /api/sparkov/predict with application/json:

    {
      "request_id": "stream-request-1",
      "transactions": [{
        "transaction_id": "transaction-1",
        "trans_date_trans_time": "2021-01-01 12:00:00",
        "cc_num": "1234567890123456",
        "merchant": "fraud_Rippin, Kub and Mann",
        "category": "gas_transport",
        "amt": 12.0,
        "city_pop": 10000,
        "lat": 35.99,
        "long": -81.0,
        "merch_lat": 36.0,
        "merch_long": -81.01
      }]
    }

The transaction_id is transport metadata for deduplication. cc_num is a string grouping key. Neither becomes a model predictor. Labels, unexpected columns and caller-supplied engineered features are rejected. There is no ULB endpoint or schema conversion.

Transactions must use whole-second, timezone-free timestamps in the original Sparkov clock convention. The first submission must be strictly after frozen development history (2020-06-21 12:13:37). Subsequent batches may share the last timestamp. All batches must be chronologically ordered. Same-timestamp observations never enter one another's prior history. Do not shuffle or sort events after submitting them.

One process owns one shared in-memory stream for all clients. Exact retries with the same request_id and same payload return the cached result without changing history. Reusing a request ID for different input, or reusing a transaction ID under another request, is rejected. Request ordering is serialized by a lock. This is not a multi-user stream service.

The original v2 feature vocabulary and state are loaded once at server startup, with hash and fixture checks. Unknown categories use the frozen missing-category handling and are counted in the response. The response includes fraud_probability, classification, risk_category, the frozen threshold and a model-prediction notice. Scores are uncalibrated model outputs.

Risk category elevated means score >=0.28203466534614563. Below_alert_threshold means score below that threshold. No additional risk cutoff, confidence score or explanation score is inferred.

Maximums are 100 transactions per request, 128 KiB JSON request bytes and 10,000 unique transactions per process session. No automatic eviction occurs. Restarting returns to the frozen development history. There are no durable checkpoints. Keep your ordered replay stream externally. Do not treat a restart as recovery of live session history.

The HTTP interface binds only to 127.0.0.1. There is no authentication or production deployment configuration. Cross-origin browser requests are rejected. Transaction bodies and card keys are not logged.

GET /api/status reports the model, fixed threshold and session watermark/count. GET / serves the local browser interface.

## Tests

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 sparkov/.venv/bin/python -B sparkov/integration_v1/test_integration.py

Tests use tiny synthetic examples and the existing saved feature fixture. No raw training or test dataset is parsed or scored. Preservation checks stream existing files to verify their hashes. Each test run creates a new results JSON if a prior one already exists. Existing result files are preserved.

See reports/integration_report.md for the architecture audit, implementation decisions, correction history and limitations.
