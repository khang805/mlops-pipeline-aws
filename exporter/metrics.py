"""
Prometheus Metrics Exporter
----------------------------
Centralized definition of all Prometheus metrics used across the MLOps pipeline.
All other modules import metrics from here to avoid duplication.
"""

from prometheus_client import Gauge, Counter, Histogram

# ── Model Performance ────────────────────────────────────────────────
# Current validation accuracy of the deployed model (0.0 – 1.0).
model_accuracy = Gauge(
    'model_accuracy',
    'Current validation accuracy of the deployed model'
)

# ── Data Ingestion ───────────────────────────────────────────────────
# Total number of records ingested from the API since startup.
records_processed_total = Counter(
    'records_processed_total',
    'Total number of records ingested from the API'
)

# ── Retraining ───────────────────────────────────────────────────────
# Total number of times the model has been retrained.
retrain_count_total = Counter(
    'retrain_count_total',
    'Total number of times the model has been retrained'
)

# ── Drift Detection ─────────────────────────────────────────────────
# Set to 1 when distribution drift is detected in the current batch, 0 otherwise.
distribution_drift_detected = Gauge(
    'distribution_drift_detected',
    'Set to 1 when drift is detected in the current batch, 0 otherwise'
)

# ── Schema Monitoring ────────────────────────────────────────────────
# Number of features added to the schema since startup.
feature_added = Counter(
    'feature_added',
    'Number of features added to the schema since startup'
)

# Number of features removed from the schema since startup.
feature_removed = Counter(
    'feature_removed',
    'Number of features removed from the schema since startup'
)

# ── Data Lake Availability ───────────────────────────────────────────
# Number of times the /records endpoint returned HTTP 503.
datalake_unavailable = Counter(
    'datalake_unavailable',
    'Number of times the /records endpoint returned 503'
)

# ── Inference Latency ────────────────────────────────────────────────
# Latency of each /predict API call in seconds.
response_delay_seconds = Histogram(
    'response_delay_seconds',
    'Latency of each /predict API call in seconds',
    buckets=(0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 10.0)
)
