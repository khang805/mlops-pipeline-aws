# MLOps Course Project — Complete Task Breakdown & Solution Steps

> **Project Goal**: Build an end-to-end MLOps pipeline with real-time monitoring, alerting, auto-retraining, and CI/CD.

> [!NOTE]
> This project has **7 major parts** (100 marks + 10 bonus). They should be completed **in order** since later parts depend on earlier ones. Estimated total time: **8–9 hours**.

---

## Project Structure (Final)

```
mlops-project/
├── .github/workflows/mlops-ci.yml
├── ingestion/
│   ├── ingestion.py
│   └── drift_detector.py
├── model/
│   ├── train.py
│   ├── retrain_trigger.py
│   └── model_v1.pkl
├── serving/
│   ├── app.py
│   └── Dockerfile
├── exporter/
│   └── metrics.py
├── prometheus/
│   ├── prometheus.yml
│   └── alert_rules.yml
├── alertmanager/
│   └── alertmanager.yml
├── grafana/
│   └── dashboards/mlops_dashboard.json
├── deploy/
│   └── deploy.sh
├── tests/
│   ├── test_schema.py
│   ├── test_drift.py
│   └── test_predict.py
├── screenshots/
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## STEP 1 — Data Ingestion & Schema Monitoring (15 marks)

### What This Step Does
- Fetch data from a live HTTP API endpoint that returns evolving batches of records.
- Detect schema changes (new features added / old features removed).
- Detect distribution drift in the data.
- Handle HTTP 503 errors (data source downtime).

### Files to Create
| File | Purpose |
|------|---------|
| `ingestion/ingestion.py` | Main data fetching & schema monitoring script |
| `ingestion/drift_detector.py` | Distribution drift detection logic |

### Solution Approach

**`ingestion/ingestion.py`**:
1. **Poll the `/records` endpoint** at regular intervals (every 30–60 seconds) using the `requests` library.
2. **Parse the JSON response** — each batch is a list of records (dicts).
3. **Store data locally** by appending to a CSV file (or Parquet).
4. **Schema change detection**:
   - After each batch, extract the set of column names (features).
   - Compare against the *previous* batch's schema (stored in memory or a file).
   - If `new_columns = current - previous` is non-empty → log it, increment `feature_added` Prometheus counter.
   - If `removed_columns = previous - current` is non-empty → log it, increment `feature_removed` Prometheus counter.
5. **Handle 503 errors**:
   - Wrap the HTTP call in a try/except.
   - If status code is 503 → log it, increment `datalake_unavailable` counter, skip processing.
6. **Trigger retraining** if enough new data has accumulated or schema/drift changes are detected.

**`ingestion/drift_detector.py`**:
1. **Maintain a baseline** — compute mean and std for each numeric feature from the first N batches.
2. **For each new batch**, compute mean and std per feature.
3. **Compare** using a simple threshold (e.g., if the absolute difference in means exceeds `threshold * baseline_std`).
4. If drift is detected → set `distribution_drift_detected` gauge to `1`, otherwise `0`.

---

## STEP 2 — ML Model Training & Auto-Retraining (25 marks: 15 training + 10 auto-retrain)

### What This Step Does
- Train a binary/multi-class classifier on ingested data.
- Ensure validation accuracy ≥ 0.80.
- Serialize and version the model.
- Auto-retrain when accuracy drops, drift is detected, or schema changes.

### Files to Create
| File | Purpose |
|------|---------|
| `model/train.py` | Training script with accuracy threshold logic |
| `model/retrain_trigger.py` | Auto-retraining orchestration |
| `model/model_v1.pkl` | Serialized model artifact (generated) |

### Solution Approach

**`model/train.py`**:
1. **Load data** from the CSV/Parquet accumulated by the ingestion step.
2. **Preprocess**: handle missing values, encode categoricals, split into train/validation.
3. **Train a classifier** (e.g., `RandomForestClassifier` or `GradientBoostingClassifier` from scikit-learn).
4. **Accuracy check loop**: train iteratively (hyperparameter tuning / different configs) until `val_accuracy >= 0.80`. If max iterations exceeded, log a warning and save the best model.
5. **Serialize the model** using `joblib.dump()` with a versioned filename (e.g., `model_v1.pkl`, `model_v2.pkl`).
6. **Expose accuracy** to the Prometheus gauge `model_accuracy`.

**`model/retrain_trigger.py`**:
1. **Monitor conditions** for retraining:
   - `model_accuracy < 0.80` → retrain.
   - `distribution_drift_detected == 1` → retrain.
   - Schema change detected (feature added/removed) → retrain.
2. **On retrain trigger**:
   - Call `train.py` logic to retrain on fresh data.
   - Increment `retrain_count_total` Prometheus counter.
   - Log the reason for retraining.
   - After success, redeploy the model (reload in the FastAPI app or trigger deploy script).
   - Send a Slack notification with the reason and new accuracy.

---

## STEP 3 — AWS Deployment (15 marks)

### What This Step Does
- Containerize the ML inference service with Docker.
- Deploy to an AWS EC2 instance.
- Expose `/predict`, `/metrics`, and `/health` endpoints publicly.

### Files to Create
| File | Purpose |
|------|---------|
| `serving/app.py` | FastAPI inference API with 3 endpoints |
| `serving/Dockerfile` | Docker container for the ML service |
| `deploy/deploy.sh` | Automated build, push, and deploy script |

### Solution Approach

**`serving/app.py`** (FastAPI):
1. **`POST /predict`**: Accept JSON input with feature values → load model → return `{"prediction": ..., "confidence": ...}`. Measure latency with the `response_delay_seconds` histogram.
2. **`GET /metrics`**: Return Prometheus-format metrics (use `generate_latest()` from `prometheus_client`).
3. **`GET /health`**: Return `{"status": "ok"}`.

**`serving/Dockerfile`**:
```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

**`deploy/deploy.sh`**:
1. Build the Docker image: `docker build -t <dockerhub-user>/mlops-service:latest .`
2. Push to Docker Hub: `docker push <dockerhub-user>/mlops-service:latest`
3. SSH into EC2: `ssh -i key.pem ubuntu@<EC2_IP>`
4. On EC2: Pull image → Stop old container → Start new container on port 8000.
5. Verify: `curl http://<EC2_IP>:8000/health`

**AWS EC2 Setup** (manual, one-time):
1. Launch a `t2.micro` (free tier) Ubuntu 22.04 instance.
2. Configure Security Group: allow inbound on ports 22, 80, 8000, 9090, 3000, 9093.
3. Install Docker on the instance.
4. Note the public IP for Prometheus scraping config.

---

## STEP 4 — Prometheus Metrics Exporter (10 marks)

### What This Step Does
- Define all 8 required Prometheus metrics in code.
- Expose them via the `/metrics` endpoint.

### Files to Create
| File | Purpose |
|------|---------|
| `exporter/metrics.py` | All Prometheus metric definitions |

### Solution Approach

**`exporter/metrics.py`**:
Define these 8 metrics using `prometheus_client`:

```python
from prometheus_client import Gauge, Counter, Histogram

model_accuracy          = Gauge('model_accuracy', 'Current validation accuracy of the deployed model')
records_processed_total = Counter('records_processed_total', 'Total records ingested from the API')
retrain_count_total     = Counter('retrain_count_total', 'Total retraining events')
distribution_drift_detected = Gauge('distribution_drift_detected', 'Set to 1 when drift is detected')
feature_added           = Counter('feature_added', 'Number of features added to the schema')
feature_removed         = Counter('feature_removed', 'Number of features removed from the schema')
datalake_unavailable    = Counter('datalake_unavailable', 'Number of 503 errors from the data source')
response_delay_seconds  = Histogram('response_delay_seconds', 'Latency of /predict API calls in seconds')
```

- Import these metrics in `ingestion.py`, `retrain_trigger.py`, and `app.py` to update them as events occur.
- In `app.py`, add a `/metrics` endpoint that returns `generate_latest()`.

---

## STEP 5 — Prometheus + Grafana + Alertmanager Stack (15 marks)

### What This Step Does
- Deploy the full observability stack locally using Docker Compose.
- Prometheus scrapes metrics from your EC2 ML service.
- Grafana visualizes the metrics.
- Alertmanager routes alerts to Slack.

### Files to Create
| File | Purpose |
|------|---------|
| `docker-compose.yml` | Defines Prometheus, Grafana, Alertmanager services |
| `prometheus/prometheus.yml` | Prometheus scrape configuration |
| `prometheus/alert_rules.yml` | Alerting rules (created in Step 6) |
| `alertmanager/alertmanager.yml` | Alertmanager Slack routing |
| `grafana/dashboards/mlops_dashboard.json` | Exported Grafana dashboard |

### Solution Approach

**`docker-compose.yml`**:
- 3 services: `prometheus`, `grafana`, `alertmanager`.
- Mount config files as volumes.
- Expose ports: 9090 (Prometheus), 3000 (Grafana), 9093 (Alertmanager).

**`prometheus/prometheus.yml`**:
- Global scrape interval: `15s`.
- Scrape job: target `<EC2_PUBLIC_IP>:8000` for the `/metrics` endpoint.
- Reference `alert_rules.yml` for alerting rules.

**Grafana Dashboard** — create panels for:
- `model_accuracy` → line chart over time.
- `rate(records_processed_total[5m])` → counter-rate graph.
- `retrain_count_total` → stat panel.
- `distribution_drift_detected` → status/indicator panel.
- `datalake_unavailable` → stat panel.
- `histogram_quantile(0.95, response_delay_seconds_bucket)` → histogram quantile.

Export the dashboard as JSON and save to `grafana/dashboards/`.

---

## STEP 6 — Alerting via Slack (10 marks)

### What This Step Does
- Define 7 alert rules in Prometheus.
- Route all alerts to a Slack channel via Alertmanager.

### Files to Create/Update
| File | Purpose |
|------|---------|
| `prometheus/alert_rules.yml` | All 7 alert rules |
| `alertmanager/alertmanager.yml` | Slack webhook routing config |

### Solution Approach

**`prometheus/alert_rules.yml`** — Define these 7 alerts:

| # | Alert Name | Trigger Condition | Slack Message |
|---|-----------|-------------------|---------------|
| 1 | DataLakeUnavailable | `increase(datalake_unavailable[1m]) > 0` | "Data source returned 503. Check API availability." |
| 2 | FeatureAdded | `increase(feature_added[1m]) > 0` | "New feature detected in schema. Retraining may be required." |
| 3 | FeatureRemoved | `increase(feature_removed[1m]) > 0` | "Feature dropped from schema. Verify pipeline compatibility." |
| 4 | DistributionDrift | `distribution_drift_detected == 1` | "Data distribution drift detected. Model may be stale." |
| 5 | FeatureDriftDetected | `distribution_drift_detected > 0` | "Feature-level drift flagged. Investigate upstream data." |
| 6 | HighResponseLatency | `histogram_quantile(0.95, response_delay_seconds_bucket) > 1.0` | "P95 response latency exceeded 1 second." |
| 7 | LowModelAccuracy | `model_accuracy < 0.8` | "Model accuracy dropped below threshold. Auto-retraining triggered." |

**`alertmanager/alertmanager.yml`**:
- Route all alerts to a `slack-notifications` receiver.
- Use `${SLACK_WEBHOOK_URL}` environment variable (never hardcode).
- Channel: `#mlops-alerts`.
- Include title and description in Slack messages.

---

## STEP 7 — GitHub Actions CI/CD Pipeline (5 marks)

### What This Step Does
- Automate lint, test, build, and deploy on every push to `main`.
- Write 3 required unit tests.

### Files to Create
| File | Purpose |
|------|---------|
| `.github/workflows/mlops-ci.yml` | GitHub Actions workflow |
| `tests/test_schema.py` | Unit test: schema change detection |
| `tests/test_drift.py` | Unit test: drift detection |
| `tests/test_predict.py` | Unit test: `/predict` endpoint |

### Solution Approach

**`.github/workflows/mlops-ci.yml`** — 3 jobs:

**Job 1: Lint & Test**
1. Checkout repo.
2. Setup Python 3.10.
3. `pip install -r requirements.txt`.
4. Run `flake8` for linting.
5. Run `pytest tests/`.

**Job 2: Build & Push Docker Image**
1. Build Docker image from `serving/Dockerfile`.
2. Login to Docker Hub using `DOCKER_USERNAME` and `DOCKER_PASSWORD` secrets.
3. Tag image as `:latest` and `:<git-sha>`.
4. Push both tags.

**Job 3: Deploy to AWS EC2**
1. SSH into EC2 using `EC2_SSH_KEY` secret.
2. Pull latest Docker image.
3. Stop old container, start new one.
4. Verify: `curl http://<EC2_HOST>:8000/health` returns HTTP 200.

**Unit Tests**:

- **`test_schema.py`**: Create two mock batches with different column sets. Run schema comparison logic. Assert `feature_added` and `feature_removed` flags are correct.
- **`test_drift.py`**: Create a reference distribution (e.g., normal mean=0) and a shifted distribution (mean=5). Run drift detection. Assert drift is flagged.
- **`test_predict.py`**: Mock the model. Send a test request to `/predict`. Assert response contains `prediction` key with expected JSON structure.

### Repository Secrets to Configure
| Secret | Value |
|--------|-------|
| `DOCKER_USERNAME` | Docker Hub username |
| `DOCKER_PASSWORD` | Docker Hub access token |
| `EC2_SSH_KEY` | PEM private key for EC2 |
| `EC2_HOST` | EC2 public IP/DNS |
| `EC2_USER` | SSH user (e.g., `ubuntu`) |
| `SLACK_WEBHOOK_URL` | Slack incoming webhook URL |

---

## STEP 8 — Documentation & Final Submission (5 marks)

### What This Step Does
- Write a comprehensive `README.md`.
- Collect all screenshots.
- Record a video demo.

### Files to Create/Update
| File | Purpose |
|------|---------|
| `README.md` | Full project documentation |
| `.env.example` | Example environment variables (no real secrets) |
| `requirements.txt` | All Python dependencies |
| `screenshots/` | All required screenshots |

### README Must Include
- Team member names and roll numbers.
- Short project description.
- Step-by-step setup and run instructions (local + AWS).
- EC2 public IP and instructions for testing `/predict` and `/metrics`.
- How to configure the Slack webhook URL.
- Description of each alert and how to trigger it.

### Required Screenshots
1. EC2 instance running — `/health` returning 200.
2. Raw `/metrics` output.
3. Grafana dashboard with live data.
4. All 7 Slack alert messages (one screenshot per alert).
5. GitHub Actions workflow with all jobs green.

### Video Demo (3–5 minutes)
Record a demo showing: data ingestion → a firing alert → Grafana dashboard → passing CI/CD run.
Upload to Google Drive or YouTube (unlisted) and link in README.

---

## Summary — Execution Order

| Order | Task | Marks | Est. Time |
|-------|------|-------|-----------|
| 1 | Data Ingestion + Schema + Drift Detection | 15 | 1.5 hr |
| 2 | Model Training + Auto-Retraining Logic | 25 | 1.5 hr |
| 3 | AWS EC2 Deployment + Dockerfile | 15 | 1.5 hr |
| 4 | Prometheus Metrics Exporter | 10 | 0.5 hr |
| 5 | Docker Compose Stack (Prom + Grafana + AM) | 15 | 1.0 hr |
| 6 | Slack Alerts Configuration | 10 | 0.5 hr |
| 7 | GitHub Actions CI/CD + Unit Tests | 5 | 1.0 hr |
| 8 | Documentation, README, Screenshots | 5 | 0.5 hr |
| **Total** | | **100** | **8.0 hr** |

> [!IMPORTANT]
> **Bonus marks (up to +10)**: Grafana Dashboard Excellence (+3), Infrastructure as Code with Terraform (+4), Extended CI/CD with accuracy gate (+3).

> [!CAUTION]
> Never hardcode credentials in code or `docker-compose.yml`. All secrets must be environment variables or GitHub Secrets. Exposed credentials = lost marks.

---

**When you're ready, tell me which step to start with and we'll begin coding it!**
