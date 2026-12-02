# Churn Risk Scoring — Mini Production ML System

**BITS Pilani WILP · ML Model Engineering · Graded Assignment 1 (Option A: Customer Churn Prediction)**

An end-to-end, leakage-free churn prediction system: data ingestion and stratified splitting, a calibrated soft-voting ensemble, serialised artifacts, a FastAPI scoring service, a production batch CLI, empirical latency/throughput profiling, and a PSI/KS drift-monitoring blueprint.

> **Repository URL placeholder:** replace `REPLACE-WITH-USERNAME` below with your public GitHub/GitLab account before submission.
> `https://github.com/REPLACE-WITH-USERNAME/mini-production-ml-system`

---

## Results at a glance

| Item | Result |
|---|---|
| Dataset | IBM Telco Customer Churn — 7,043 customers, 26.54% churn |
| Split | Stratified 60/20/20 (train 4,225 · validation 1,409 · test 1,409), seed 42 |
| Final model | Sigmoid-calibrated soft-voting ensemble (Logistic Regression + Random Forest + Histogram Gradient Boosting), weights 3:1:1 |
| Validation PR-AUC | **0.686** |
| Test PR-AUC / ROC-AUC | **0.652** / **0.840** |
| Test recall / precision / F1 | **85.6%** / **48.8%** / **0.621** at threshold 0.200 |
| Test Brier score | **0.138** |
| Top-decile lift | **2.73×** (72.3% churn in the top 10% vs 26.5% overall) |
| Business cost per 1,000 customers | **$39,177** vs $106,175 (no action), $73,456 (contact all), $63,733 (heuristic rule) |
| API latency (200 sequential requests) | **p50 61.7 ms · p95 116.7 ms · p99 128.3 ms** |
| API throughput | **15.0 req/s** sequential; 10.4 req/s with 8 concurrent clients on a 4-core host |
| Batch throughput | **2,515 rows/s** internal; 635 rows/s end-to-end including process start-up (5,000 rows) |
| Drift check | Held-out test batch max PSI **0.011** (stable); simulated shift max PSI **3.83** (alert) |
| Tests | **32 passed** |
| Artifact | 2.54 MB joblib (`artifacts/model.joblib`) |

All numbers are reproduced by the scripts in this repository and stored under `reports/`.

---

## Architecture

```mermaid
flowchart LR
    A[Raw CSV / API payload] --> B[Schema validation]
    B --> C[FeatureEngineer<br/>row-local features]
    C --> D[Shared preprocessing<br/>median/mode impute + one-hot + scale]
    D --> E[Soft-voting ensemble<br/>LR + RF + HGB]
    E --> F[Sigmoid calibrator]
    F --> G[Threshold 0.200<br/>risk bands]
    G --> H[Online JSON response]
    G --> I[Batch CSV with record IDs]

    J[(artifacts/model.joblib)] --> E
    J --> F
    K[(artifacts/metadata.json)] --> G
    L[(reference_profile.json)] --> M[PSI / KS monitor]
    A --> M
    M --> N{PSI thresholds}
    N -->|>= 0.25| O[Alert + retrain]
    N -->|0.10–0.25| P[Investigate]
    N -->|< 0.10| Q[Stable]
```

The same `FeatureEngineer` and fitted `ColumnTransformer` are serialised inside the model pipeline. Training, the REST API and the batch CLI therefore share one preprocessing implementation — there is no train/serve skew.

---

## Repository layout

```text
mini-production-ml-system/
├── README.md
├── requirements.txt              # pinned, tested versions
├── Dockerfile / .dockerignore
├── pytest.ini
├── data/
│   ├── raw/                      # committed IBM CSV (offline reproducibility)
│   └── processed/                # generated train/validation/test splits
├── artifacts/
│   ├── model.joblib              # compressed fitted pipeline + calibrator
│   ├── metadata.json             # threshold, metrics, versions, hashes
│   └── reference_profile.json    # frozen training distribution for drift
├── src/
│   ├── config.py                 # paths, costs, seed
│   ├── schema.py                 # single source of truth for features
│   ├── features.py               # leak-safe FeatureEngineer
│   ├── data_pipeline.py          # download, clean, stratified split
│   ├── metrics.py                # PR-AUC, cost, threshold utilities
│   ├── monitoring.py             # PSI, KS, chi-square drift monitor
│   ├── plots.py                  # report figures
│   ├── runtime.py                # single-thread inference helper
│   ├── train.py                  # selection, calibration, export
│   └── evaluate.py               # independent artifact audit
├── serving/
│   ├── app.py                    # FastAPI service
│   ├── schemas.py                # Pydantic request/response contracts
│   ├── model_service.py          # artifact loading, scoring, fallback
│   ├── predict_batch.py          # chunked production batch CLI
│   └── benchmark.py              # real HTTP + batch benchmark
├── tests/                        # schema, inference, API, leakage, drift
├── scripts/
│   ├── build_drift_figure.py
│   └── personalize.py            # fill student metadata and rebuild the PDF
├── reports/                      # generated metrics, figures, benchmarks
└── report/                       # LaTeX source + final PDF
```

---

## Quickstart

Tested on **Windows 10, Python 3.14.6, 4 logical cores**. The pinned requirements support Python 3.11+.

### 1. Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Data and training

```bash
python -m src.data_pipeline          # download (if needed), clean, stratified split
python -m src.train                  # tune, calibrate, evaluate, export artifacts
```

`src.train` writes the model, metadata, reference profile, metrics and figures. It touches the test partition exactly once. Use `--force-data` to rebuild the splits and `--no-tune` for a fast smoke run.

### 3. Tests

```bash
python -m pytest -q
```

Expected: `32 passed`.

### 4. Online scoring service

```bash
uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

Health:

```bash
curl http://127.0.0.1:8000/health
```

Single prediction:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "senior_citizen": 0,
    "partner": "Yes",
    "dependents": "No",
    "tenure": 1,
    "phone_service": "No",
    "multiple_lines": "No phone service",
    "internet_service": "DSL",
    "online_security": "No",
    "online_backup": "No",
    "device_protection": "No",
    "tech_support": "No",
    "streaming_tv": "No",
    "streaming_movies": "No",
    "contract": "Month-to-month",
    "paperless_billing": "Yes",
    "payment_method": "Electronic check",
    "monthly_charges": 29.85,
    "total_charges": 29.85
  }'
```

Interactive docs: `http://127.0.0.1:8000/docs`.

Malformed payloads return a structured `422`; an unavailable artifact returns `503`; the endpoint uses `X-Request-ID` for correlation.

### 5. Batch scoring

```bash
python serving/predict_batch.py \
  --input data/processed/test.csv \
  --output reports/batch_predictions.csv \
  --summary reports/batch_summary.json \
  --batch-size 512
```

The output contains `record_id`, `churn_probability`, `churn_prediction`, `risk_band`, `decision_threshold`, `model_version`, and `degraded`. Missing numerics are imputed; unknown categories and out-of-range numerics are quarantined and counted in the summary. Exit codes: `0` success, `1` runtime failure, `2` schema failure.

### 6. Benchmark

```bash
python serving/benchmark.py --api-requests 200 --concurrency 8 --batch-rows 5000
```

This launches a real uvicorn process, waits for `/health`, sends 10 warm-ups + 200 sequential + 400 concurrent requests, then runs the batch CLI on 5,000 rows. Results land in `reports/benchmark_*.json` and `reports/figures/latency.png`.

### 7. Drift monitoring

```bash
python -m src.monitoring --input data/processed/test.csv --output reports/drift_stable.json
python -m src.monitoring --input data/processed/test.csv --output reports/drift_demo.json --demo
python scripts/build_drift_figure.py
```

The first command compares the held-out batch with the training reference (stable, max PSI 0.011). The `--demo` run deliberately shifts tenure, monthly charges and contract mix (alert, max PSI 3.83).

### 8. Docker (optional)

```bash
docker build -t churn-risk-api .
docker run --rm -p 8000:8000 churn-risk-api
```

---

## Design decisions

### Leakage-free splitting

The IBM Telco dataset is a cross-sectional billing snapshot: it has no timestamp, so a temporal cutoff would be artificial. The scientifically appropriate strategy is **stratified 60/20/20** partitioning on the churn label, which preserves the 26.54% prevalence in every partition. The split is created *before* any preprocessing is fitted.

Leakage controls:

- `customerID` and `Churn` are excluded from the model matrix.
- Imputers, the scaler and the one-hot encoder are fitted **only** on the training partition and serialised with the model.
- No target encoding, no full-data statistics, and no resampling before the split.
- The decision threshold and ensemble weights are selected on validation; the test partition is scored once.
- `tests/test_leakage.py` asserts disjoint customer IDs, stable prevalence, row-local features, and train-only imputer statistics.

With a timestamped subscription dataset, the same pipeline would use a **time-cutoff** split (e.g., train on months 1–18, validate on 19–21, test on 22–24) and only past-window aggregates as features. The code isolates the split in `src/data_pipeline.py`, so this is a localized change.

### Class imbalance

Churn is 26.5% of the data. The system uses **class-weighted loss** (`class_weight="balanced"` / `"balanced_subsample"`) rather than naive oversampling, plus **business-cost threshold tuning**. This preserves the full customer population and avoids synthetic duplicates. The final decision threshold is 0.200, chosen to minimise `400 × FN + 100 × FP` on validation. The cost ratio is a documented business assumption; `reports/cost_sensitivity.csv` shows how the threshold moves from 0.37 (2:1) to 0.085 (10:1).

### Metrics

- **PR-AUC** is the primary discrimination metric because accuracy is misleading at 26.5% prevalence. The prior-only baseline scores 0.265 PR-AUC by construction.
- **Recall at a precision target**, **F1**, and **confusion counts** describe the operating point.
- **Brier score** and a calibration curve verify that probabilities are usable for expected-cost decisions.
- **Cost per 1,000 customers** translates the confusion matrix into retention economics.

### Serving and reliability

- The API loads the artifact once at startup; scoring is decoupled from training.
- Pydantic rejects unknown fields, invalid categories, negative tenure and absurd charges with a structured `422`.
- If model scoring raises, the service returns the training prior with `degraded: true` and a reason, while logging the stack trace. This is an explicit graceful-degradation mode, not a silent success.
- If the artifact is missing, `/health` returns `503` and `/predict` returns `MODEL_UNAVAILABLE`.
- Inference is single-threaded and in-process. This was an empirical fix: `VotingClassifier(n_jobs=-1)` spawned joblib workers on every request and pushed p50 latency to ~338 ms. With shared preprocessing, 200 trees, and `n_jobs=1`, p50 fell to **61.7 ms** and the artifact from 25.6 MB to 2.54 MB.

### Monitoring

`src/monitoring.py` builds a frozen reference profile from the training partition and computes:

- **PSI** for numeric (quantile bins) and categorical features.
- **Kolmogorov–Smirnov** tests for numeric shift.
- **Chi-square** goodness-of-fit for categorical shift.
- Missing-rate deltas and current top categories.

Thresholds: PSI `< 0.10` stable, `0.10–0.25` investigate, `>= 0.25` alert/retrain. Concept drift is monitored separately with delayed labels (PR-AUC, recall, Brier, alert rate vs actual churn rate). The operational blueprint is in the report (Section 6).

---

## Reproducibility

- Seed: `42` (`src/config.py`).
- Dataset SHA-256: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`.
- Model SHA-256: `5a9970780e37fb282598e33ea2bb5d5b8e9e7a59dd4321587099a44f9b258797`.
- Tested library versions: Python 3.14.6, scikit-learn 1.9.0, pandas 3.0.3, NumPy 2.5.1, SciPy 1.18.0, FastAPI 0.128.0, Pydantic 2.13.4.
- `artifacts/metadata.json` records the split, threshold, metrics, feature list, library versions and git commit.

To rebuild everything from scratch:

```bash
python -m src.train --force-data
python -m pytest -q
python serving/benchmark.py
python -m src.monitoring --input data/processed/test.csv --output reports/drift_stable.json
python -m src.monitoring --input data/processed/test.csv --output reports/drift_demo.json --demo
python scripts/build_drift_figure.py
```

---

## Data source

IBM Telco Customer Churn sample, distributed publicly by IBM:
`https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`

The raw CSV is committed under `data/raw/` for offline reproducibility. It contains no real personally identifiable information; `customerID` is a synthetic identifier.

---

## Report

The consolidated PDF report is generated from LaTeX in `report/`. After replacing the student metadata, rebuild it with:

```bash
python scripts/personalize.py --name "Your Full Name" --id "2023HT01001" --repo "https://github.com/you/repo"
```

This updates `report/metadata.json`, regenerates the title page, compiles `report/main.tex`, and copies the correctly named PDF to the repository root.

---

## Limitations

- The dataset is a single cross-sectional snapshot; temporal validation and seasonality cannot be evaluated without timestamped data.
- The drift demonstration is a controlled simulation, not a production incident.
- The cost matrix is an assumption and should be re-estimated with finance/retention stakeholders.
- The benchmark runs on one 4-core Windows host and one uvicorn worker; production capacity planning should use multiple replicas and a load balancer.
- Fairness across gender, age and contract groups is not yet a release gate; it is listed as future work in the report.
