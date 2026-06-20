# End-to-End MLOps Pipeline with Live Observability & CI/CD

[![MLOps CI/CD Pipeline](https://github.com/NUCES-ISB/course-project-khang805/actions/workflows/mlops-ci.yml/badge.svg)](https://github.com/NUCES-ISB/course-project-khang805/actions/workflows/mlops-ci.yml)

This repository contains the complete implementation of an end-to-end MLOps pipeline designed to deploy, monitor, and automate an ML system. The service is deployed on an AWS EC2 instance, with automated linting, testing, containerization, and hot-reloading orchestrated by GitHub Actions. A local observability stack (Prometheus, Grafana, and Alertmanager) tracks the service in real-time, sending instant alerts to Slack when anomalies arise.

---

## Team Information
* **Name**: M Abdurrahman Khan
* **Roll Number**: 22i-1148

---

## System Architecture

```mermaid
graph TD
    subgraph Data Source
        API["Live Data Source (/records)"]
    end

    subgraph local ["Local Control Center (Docker Compose)"]
        Prom["Prometheus (Port 9090)"]
        Graf["Grafana Dashboard (Port 3000)"]
        AM["Alertmanager (Port 9093)"]
        Slack["Slack (#mlops-alerts)"]
    end

    subgraph AWS ["AWS EC2 Cloud Instance"]
        Ingest["Ingestion & Schema Monitor (Cron)"]
        Retrain["Retraining Trigger"]
        FastAPI["FastAPI Inference Service (Port 8000)"]
        Model["Trained Model (pkl)"]
    end

    API -->|Polls| Ingest
    Ingest -->|Detects Shift/Drift| Retrain
    Retrain -->|Saves new model v*| Model
    Model -->|Hot-reloads| FastAPI
    FastAPI -->|Exposes /metrics| Prom
    Prom -->|Visualizes| Graf
    Prom -->|Triggers Alert Rules| AM
    AM -->|Routes Notification| Slack
```

---

## Core Pipeline Features

1. **Continuous Data Ingestion & Schema Monitoring**:
   * Automatically polls the data source API at scheduled intervals.
   * Compares the schema of incoming batches to previous runs to catch schema drift (new features added or old features dropped).
   * Gracefully handles server downtime (HTTP 503) using robust error handling.

2. **Statistical Distribution Drift Detection**:
   * Computes a running baseline of mean and standard deviation for numerical features.
   * Compares incoming batches using a z-score threshold to detect statistical distribution shifts.

3. **Automated Retraining Orchestration**:
   * Retraining is triggered automatically if validation accuracy drops below `80%`, if data drift is detected, or if a schema change occurs.
   * Retrained models are evaluated, versioned (e.g. `model_v2.pkl`), and redeployed.

4. **Public REST API & Live Metrics Exporter**:
   * A FastAPI service serving `/health`, `/predict`, `/metrics`, and `/reload-model`.
   * Integrates a Prometheus exporter tracking 8 custom MLOps metrics (model accuracy, record count, training counts, latency, drift, etc.).

5. **Automated CI/CD Pipeline (GitHub Actions)**:
   * **Test Job**: Runs Python linter (`flake8`) and unit tests (`pytest`) covering schema shifts, drift, and API endpoints.
   * **Build Job**: Containerizes the code and pushes version-tagged images to Docker Hub.
   * **Deploy Job**: Connects to the AWS EC2 instance over SSH, pulls the latest image, hot-reloads the container, and verifies health.

---

## Getting Started

### Local Observability Stack Setup
To start Prometheus, Grafana, and Alertmanager locally using Docker Compose:

1. Clone this repository:
   ```bash
   git clone https://github.com/NUCES-ISB/course-project-khang805.git
   cd course-project-khang805
   ```
2. Copy the `.env.example` file to `.env` and fill in your values (specifically your Slack webhook URL):
   ```bash
   cp .env.example .env
   ```
3. Start the stack:
   ```bash
   docker-compose up -d
   ```
4. Access the web dashboards:
   * **Prometheus**: [http://localhost:9090](http://localhost:9090)
   * **Grafana**: [http://localhost:3000](http://localhost:3000) (User/Password: `admin` / `admin`)
   * **Alertmanager**: [http://localhost:9093](http://localhost:9093)

---

## Active Service Endpoints (AWS EC2)

* **Base URL**: `http://3.81.221.170:8000`
* **Health Check**: `curl http://3.81.221.170:8000/health`
* **Prometheus Metrics**: `curl http://3.81.221.170:8000/metrics`
* **Predict Endpoint**:
  ```bash
  curl -X POST http://3.81.221.170:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"features": [0.5, -1.2]}'
  ```

---

## Alert Rules & How to Test/Trigger Them

The system defines **7 custom alerting rules** inside [alert_rules.yml](file:///wsl.localhost/Ubuntu/home/abdurrahman/course-project-khang805/prometheus/alert_rules.yml). All active rules route to the `#mlops-alerts` Slack channel via Alertmanager.

| # | Alert Name | Condition | How to Manually Trigger / Test |
|---|------------|-----------|---------------------------------|
| 1 | **DataLakeUnavailable** | Ingestion source returns HTTP 503 | Stop/block the ingestion endpoint. |
| 2 | **FeatureAdded** | A new column is found in the API schema | Introduce a new feature key to the mock response. |
| 3 | **FeatureRemoved** | A column is missing from the API schema | Drop one of the features from the mock ingestion response. |
| 4 | **DistributionDrift** | Any feature z-score mean shift > threshold | Inject values shifted significantly from baseline (e.g. mean + 5). |
| 5 | **FeatureDriftDetected** | Feature-level drift flagged | (Bound to distribution drift). |
| 6 | **HighResponseLatency** | P95 API response delay > 1.0s | Overload the predict API or inject a sleep duration to `/predict`. |
| 7 | **LowModelAccuracy** | Model validation accuracy drops below 80% | Train/inject a bad model artifact with validation score < 0.8. |

### Sending a Manual Test Alert
To confirm the alerting connection to Slack is working instantly, you can send a mock alert directly to Alertmanager's v2 API:
```bash
curl -H "Content-Type: application/json" -d '[
  {
    "labels": {
      "alertname": "LowModelAccuracy",
      "severity": "critical"
    },
    "annotations": {
      "summary": "Manual Test: Low Model Accuracy",
      "description": "Testing Alertmanager integration. Model accuracy dropped below threshold."
    }
  }
]' http://localhost:9093/api/v2/alerts
```

---

## Detailed Step-by-Step Implementation (The 7 Steps)

### Step 1: Data Ingestion & Schema Monitoring

**Description**: Polling service that fetches data from the `/records` API, appends it to local CSV logs, and monitors feature set variations. It implements set differences to catch schema mutations and raises metrics immediately.

**Logic/Formulas**:
```
Added Columns   = Current Batch Schema \ Previous Schema
Removed Columns = Previous Schema \ Current Batch Schema
```

**Local Run Commands**:
```bash
# Activate virtual environment
source venv/bin/activate

# Run ingestion loop
PYTHONPATH=. python3 ingestion/ingestion.py
```

---

### Step 2: Statistical Distribution Drift Detection

**Description**: Monitors numerical feature ranges to verify that new input data conforms to the statistical distributions of the baseline. Baseline metrics (mean and standard deviation) are established during the first N batches.

**Logic/Formulas**:
```
Mean:               μ = (1/M) * Σ xᵢ   for i = 1 to M

Standard Deviation: σ = sqrt( (1/(M-1)) * Σ (xᵢ - μ)² )   for i = 1 to M

Drift condition for any feature:
    |μ_batch - μ_baseline| > threshold × σ_baseline
```

**Local Run Commands**:
```bash
# Execute standalone drift detection logic test
PYTHONPATH=. python3 -c "import pandas as pd; from ingestion.drift_detector import DriftDetector; detector=DriftDetector(); print('Drift Detector Loaded Successfully')"
```

---

### Step 3: ML Model Training & Auto-Retraining

**Description**: Fits a scikit-learn model with feature scaling using validation accuracy constraint checks (accuracy ≥ 80%). The retraining script continuously monitors data metrics and automatically refits, saves versioned model files, and issues hot-reloads to the serving API.

**Local Run Commands**:
```bash
# Train initial model
PYTHONPATH=. python3 model/train.py

# Launch retraining manager
PYTHONPATH=. python3 model/retrain_trigger.py
```

---

### Step 4: AWS EC2 Setup & Model Deployment

**Description**: Containerizes the model serving layer and configures a public FastAPI instance running inside Docker on AWS EC2.

**AWS EC2 Commands**:
```bash
# 1. Connect to EC2
ssh -i ~/.ssh/mlops-key.pem ubuntu@3.81.221.170

# 2. Update packages & install Docker
sudo apt-get update && sudo apt-get install -y docker.io
sudo usermod -aG docker ubuntu

# 3. Pull and run model container
docker pull YOUR_DOCKER_USERNAME/mlops-service:latest
docker run -d --name mlops-service --restart unless-stopped -p 8000:8000 YOUR_DOCKER_USERNAME/mlops-service:latest
```

**Public Endpoint Verification Commands**:
```bash
# Verify health endpoint
curl http://3.81.221.170:8000/health

# Post prediction payload
curl -X POST http://3.81.221.170:8000/predict -H "Content-Type: application/json" -d '{"features": [0.5, -1.2]}'
```

---

### Step 5: Prometheus Observability Setup

**Description**: Local scraper daemon configured via Docker Compose that fetches metrics from the remote EC2 FastAPI instance.

**Configuration**: Defined in `prometheus/prometheus.yml`:
```yaml
global:
  scrape_interval: 15s
scrape_configs:
  - job_name: 'mlops-ml-service'
    metrics_path: '/metrics'
    static_configs:
      - targets: ['3.81.221.170:8000']
```

**Verification Commands**:
```bash
# Check raw scraped metrics directly from target
curl http://3.81.221.170:8000/metrics
```

---

### Step 6: Alertmanager & Slack Integration

**Description**: Defines alerting rules evaluated by Prometheus and maps notifications directly to your Slack channel via webhooks.

**How to configure the Slack webhook URL**:
1. Go to your Slack workspace and create an Incoming Webhook app.
2. Select the channel (e.g., `#mlops-alerts`) and copy the generated Webhook URL.
3. Open `alertmanager/alertmanager.yml` and replace the `api_url` field under `slack_configs` with your URL:

```yaml
receivers:
- name: 'slack-notifications'
  slack_configs:
  - api_url: "https://hooks.slack.com/services/YOUR/WEBHOOK/URL"
    channel: '#mlops-alerts'
```

**Alert Descriptions & Triggers**:

* **LowModelAccuracy**: Triggers if the `model_accuracy` metric drops below `0.80`.
  * *Trigger*: Pass noisy/incorrect labels during model retraining or stop retraining on drifted data.
* **FeatureAdded**: Triggers when a new column appears in the incoming batch that wasn't in the baseline schema.
  * *Trigger*: Modify `ingestion/ingestion.py` to insert a dummy column `df['new_feature'] = 1` into the ingested batch.
* **FeatureRemoved**: Triggers when a required column from the baseline schema is missing.
  * *Trigger*: Modify `ingestion/ingestion.py` to drop an existing column `df.drop(columns=['feature_1'])` before saving the batch.
* **DistributionDrift**: Triggers when the mean of a feature significantly shifts away from the baseline statistics.
  * *Trigger*: Add a constant multiplier to a feature in the incoming data stream, e.g., `df['feature_2'] = df['feature_2'] * 100`.
* **FeatureDriftDetected**: Triggers based on categorical/structural drift checks (if applicable).
* **HighResponseTime / HighResponseLatency**: Triggers if API latency spikes.
  * *Trigger*: Send a massive payload to `/predict` or add a `time.sleep(5)` within the FastAPI predict route.
* **DataLakeUnavailable**: Triggers if the EC2 metrics endpoint is unreachable.
  * *Trigger*: Stop the docker container on the EC2 instance: `docker stop mlops-service`.

**Alert Rules Verification Command**:
```bash
# Fire manual test alert payload directly into Alertmanager (v2 API)
curl -H "Content-Type: application/json" -d '[{"labels":{"alertname":"LowModelAccuracy","severity":"critical"},"annotations":{"summary":"Manual Test","description":"Testing Alertmanager integration."}}]' http://localhost:9093/api/v2/alerts
```

---

### Step 7: GitHub Actions CI/CD Pipeline & Unit Tests

**Description**: Pipeline validating lints/tests, packaging the Docker containers, uploading them to Docker Hub, SSH-reloading on EC2, and creating GitHub releases on push events.

**Local Testing Commands**:
```bash
# Run unit tests locally before pushing
PYTHONPATH=. pytest tests/
```

**Git Deploy Commands**:
```bash
# Commit and push updates to trigger the CI/CD pipeline
git add .
git commit -m "feat: setup full automated deployment workflow"
git push origin main

# Tag and publish GitHub Releases
git tag v1.0.0
git push origin v1.0.0
```

---

## Detailed Troubleshooting

### 1. Error: `ssh.ParsePrivateKey: ssh: no key found`
**Cause**: Copying the PEM key from terminal windows corrupted the multiline key formatting.

**Solution**:
1. Export your key to a text file on your Windows desktop:
   ```bash
   cp ~/.ssh/mlops-key.pem /mnt/c/Users/HP/Desktop/mlops-key-text.txt
   ```
2. Open the file using Notepad, copy all lines, and update your `EC2_SSH_KEY` secret on GitHub.

### 2. Error: `dial tcp ***:22: i/o timeout`
**Cause**: AWS Inbound rules restricted access to Port 22 to specific IP ranges.

**Solution**: Go to your security group in the AWS console and set SSH (Port 22) source to `0.0.0.0/0` (Anywhere-IPv4).

### 3. Error: GitHub release failed with status: 403
**Cause**: The runner `GITHUB_TOKEN` did not have the `contents: write` permission.

**Solution**: Define `permissions: contents: write` directly inside the release job configuration in the workflow file.


## Video Recording Link

[Watch the demo](https://www.loom.com/share/78501a8c369c448791978c0dbcb14f26)


