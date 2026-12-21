# Fraud Intelligence Lab — inference API

This is a synthetic PaySim research demonstration, not a production fraud
system. It serves the original frozen XGBoost model using the existing
`src/prediction.py` contract. Scores are **not calibrated fraud probabilities**.
The model uses only transaction type and amount (simulation units). An alert
does not establish fraud; no alert does not establish legitimacy. Primary-test
recall was 17.5%; no TRANSFER fraud was detected in validation.

## Local setup

Use Python 3.13 and a separate virtual environment. From the repository root,
on Windows PowerShell:

```powershell
$Python = "$HOME\AppData\Local\Programs\Python\Python313\python.exe"
& $Python -m venv "$HOME\fraud-intelligence-lab-api-venv"
$ApiPython = "$HOME\fraud-intelligence-lab-api-venv\Scripts\python.exe"
& $ApiPython -m pip install -r api/requirements-dev.txt
& $ApiPython -m pip check
& $ApiPython -m ruff check --isolated api tests/test_api.py
& $ApiPython -m pytest -q tests/test_prediction.py tests/test_api.py
& $ApiPython -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open http://127.0.0.1:8000/docs for Swagger and /redoc for ReDoc.
The dashboard keeps its existing independent inference path.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | /health | Liveness |
| GET | /ready | Verified model loaded |
| GET | /v1/model-info | Frozen threshold, fingerprint, versions and limitations |
| POST | /v1/predict | Score one transaction |
| POST | /v1/predict-batch | Score 1–1,000 transactions, preserving order |
| GET | /metrics | Process-local aggregate counters |

Single request: `{"type":"CASH_OUT","amount":200000}`

Batch request: `{"transactions":[{"type":"CASH_OUT","amount":200000},{"type":"TRANSFER","amount":200000}]}`

Responses include the score (0–1), alert boolean, frozen threshold, model version
and disclaimer. The full threshold is 0.9889674782752991. The alert decision
uses the original model logic, never a rounded display score.

Only strict type and amount fields are accepted. Numeric JSON integers and
floats are accepted; strings, booleans, nulls, negative/nonfinite values,
unsupported types and additional fields are rejected. Invalid requests return
422 (sanitised message), payloads over 128 KiB return 413, internal inference
errors return a generic 500. A batch is validated before inference; invalid
rows reject the whole batch.

## Container

With Docker Desktop running:

```powershell
docker build -t fraud-intelligence-api:local .
docker run --rm --name fraud-intelligence-api -p 127.0.0.1:8000:8000 fraud-intelligence-api:local
```

The container uses a non-root UID 10001, a readiness health check and an
allowlisted build context. The Docker base uses a moving Python 3.13 slim tag;
dependencies are direct pins, not a transitive lock or a fully reproducible
image digest. A container build requires internet access and downloads the
standard pinned XGBoost distribution, including some unused GPU dependencies
on Linux. Only CPU inference is intended.

## Model integrity and CI

The original loader verifies the exact SHA-256, model metadata, approved inputs,
class order and XGBoost version at service startup; any mismatch aborts startup.
The test suite checks API scores and decisions against every published synthetic
regression fixture case. CI checks lint, these API and original prediction
tests, builds the image and verifies exact fixture equivalence inside the
running non-root container. This is CI, not continuous deployment; the
historical experiment and dashboard suites are outside the API-specific CI job.

## Privacy and operational scope

Use artificial examples only; never submit sensitive customer data. The service
does not persist request bodies, input values, individual scores or decisions.
Validation messages are redacted and documented launch commands disable
Uvicorn access logs. Metrics are in-memory aggregate prediction request/error
counts, mean response time, scored rows, alerts and observed alert rate.
They reset on restart and refer to one worker, not a fleet. No score or amount
distribution is stored. Observed alert rate is not fraud prevalence, accuracy
or a drift detector. Proxy/hosting logs, if introduced, must be configured
separately. Swagger runs locally; a public deployment needs authentication,
TLS, rate limiting and access controls for metrics. No authentication or
production hardening is claimed here. Hosted deployment is optional.

No model retraining, threshold selection, PaySim loading or holdout rescoring
is performed by the API or its tests.
