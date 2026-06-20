"""
Data Ingestion & Schema Monitoring
-------------------------------------
Periodically polls the /records API endpoint, stores data locally,
detects schema changes (feature added/removed), detects distribution
drift, and handles 503 errors gracefully.

Run directly:
    python -m ingestion.ingestion

Environment variables (optional):
    API_URL          — data source URL  (default: http://149.40.228.124:6500/records)
    POLL_INTERVAL    — seconds between polls (default: 30)
    DRIFT_THRESHOLD  — z-score threshold for drift detection (default: 2.0)
    DATA_DIR         — directory to store ingested data (default: ./data)
    BASELINE_BATCHES — number of initial batches to build baseline (default: 3)
"""

import os
import sys
import time
import json
import logging
import requests
import pandas as pd

# ── Add project root to path so we can import exporter ──────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exporter.metrics import (
    records_processed_total,
    feature_added,
    feature_removed,
    datalake_unavailable,
    distribution_drift_detected,
)
from ingestion.drift_detector import DriftDetector

# ── Configuration ────────────────────────────────────────────────────
API_URL = os.getenv("API_URL", "http://149.40.228.124:6500/records")
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", "30"))
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "2.0"))
DATA_DIR = os.getenv("DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
BASELINE_BATCHES = int(os.getenv("BASELINE_BATCHES", "3"))

# ── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ingestion")


class DataIngestor:
    """
    Main ingestion class that:
      1. Polls the /records endpoint.
      2. Stores data to a CSV file.
      3. Detects schema changes.
      4. Detects distribution drift.
      5. Handles 503 errors.
    """

    def __init__(self):
        # Ensure data directory exists
        os.makedirs(DATA_DIR, exist_ok=True)
        self.data_file = os.path.join(DATA_DIR, "ingested_data.csv")

        # Track the previous schema (set of column names)
        self.previous_schema: set = set()
        self.schema_initialized = False

        # Drift detector
        self.drift_detector = DriftDetector(threshold=DRIFT_THRESHOLD)
        self.baseline_data: list = []  # accumulate initial batches for baseline
        self.batches_collected = 0

        # Track total records for logging
        self.total_records = 0

        # Flags that other parts of the pipeline can read
        self.schema_changed = False
        self.drift_detected = False

    # ─────────────────────────────────────────────────────────────────
    # Core: fetch one batch from the API
    # ─────────────────────────────────────────────────────────────────
    def fetch_batch(self) -> list | None:
        """
        Call the /records endpoint and return the parsed JSON list,
        or None on failure.
        """
        try:
            response = requests.get(API_URL, timeout=15)

            # ── Handle 503 — data source unavailable ────────────────
            if response.status_code == 503:
                logger.warning("API returned 503 — data source unavailable.")
                datalake_unavailable.inc()
                return None

            response.raise_for_status()
            data = response.json()
            logger.info(
                "Fetched batch: %d records (HTTP %d)", len(data), response.status_code
            )
            return data

        except requests.exceptions.ConnectionError as exc:
            logger.error("Connection error reaching %s: %s", API_URL, exc)
            datalake_unavailable.inc()
            return None
        except requests.exceptions.Timeout:
            logger.error("Request to %s timed out.", API_URL)
            datalake_unavailable.inc()
            return None
        except Exception as exc:
            logger.error("Unexpected error during fetch: %s", exc)
            return None

    # ─────────────────────────────────────────────────────────────────
    # Convert raw JSON records into a DataFrame
    # ─────────────────────────────────────────────────────────────────
    @staticmethod
    def records_to_dataframe(records: list) -> pd.DataFrame:
        """
        The API returns records like:
            [{"features": [0.1, 0.2], "label": 0}, ...]

        We expand the features list into individual columns
        (feature_0, feature_1, ...) and keep the label.
        """
        rows = []
        for record in records:
            row = {}
            features = record.get("features", [])
            for i, val in enumerate(features):
                row[f"feature_{i}"] = val
            row["label"] = record.get("label")
            rows.append(row)
        return pd.DataFrame(rows)

    # ─────────────────────────────────────────────────────────────────
    # Schema change detection
    # ─────────────────────────────────────────────────────────────────
    def detect_schema_changes(self, current_schema: set) -> None:
        """
        Compare the current batch's column set against the previous one.
        Increments Prometheus counters for added/removed features.
        """
        self.schema_changed = False

        if not self.schema_initialized:
            # First batch — just record the schema, no comparison
            self.previous_schema = current_schema
            self.schema_initialized = True
            logger.info("Initial schema recorded: %s", sorted(current_schema))
            return

        added = current_schema - self.previous_schema
        removed = self.previous_schema - current_schema

        if added:
            logger.warning("Schema change — features ADDED: %s", sorted(added))
            feature_added.inc(len(added))
            self.schema_changed = True

        if removed:
            logger.warning("Schema change — features REMOVED: %s", sorted(removed))
            feature_removed.inc(len(removed))
            self.schema_changed = True

        if not added and not removed:
            logger.info("Schema unchanged.")

        # Update stored schema for next comparison
        self.previous_schema = current_schema

    # ─────────────────────────────────────────────────────────────────
    # Drift detection
    # ─────────────────────────────────────────────────────────────────
    def detect_drift(self, df: pd.DataFrame) -> None:
        """
        For the first BASELINE_BATCHES, accumulate data to build a
        statistical baseline. After that, check every new batch for
        distribution drift.
        """
        self.drift_detected = False

        if self.batches_collected < BASELINE_BATCHES:
            # Still building the baseline
            self.baseline_data.append(df)
            self.batches_collected += 1
            logger.info(
                "Building baseline: batch %d / %d collected.",
                self.batches_collected,
                BASELINE_BATCHES,
            )

            if self.batches_collected == BASELINE_BATCHES:
                # Concatenate all baseline batches and compute stats
                baseline_df = pd.concat(self.baseline_data, ignore_index=True)
                self.drift_detector.update_baseline(baseline_df)
                logger.info("Baseline established with %d records.", len(baseline_df))
            return

        # Check current batch for drift
        is_drifted = self.drift_detector.check_drift(df)

        if is_drifted:
            distribution_drift_detected.set(1)
            self.drift_detected = True
            logger.warning("DRIFT DETECTED in current batch!")
        else:
            distribution_drift_detected.set(0)

    # ─────────────────────────────────────────────────────────────────
    # Store data locally
    # ─────────────────────────────────────────────────────────────────
    def store_data(self, df: pd.DataFrame) -> None:
        """Append the batch to a CSV file."""
        write_header = not os.path.exists(self.data_file)
        df.to_csv(self.data_file, mode="a", header=write_header, index=False)
        logger.info(
            "Stored %d records to %s (total on disk: %s)",
            len(df),
            self.data_file,
            "new file" if write_header else "appended",
        )

    # ─────────────────────────────────────────────────────────────────
    # Process one batch end-to-end
    # ─────────────────────────────────────────────────────────────────
    def process_batch(self) -> dict:
        """
        Fetch → parse → detect schema changes → detect drift → store.

        Returns a status dict summarizing what happened, useful for
        the retraining trigger in Step 2.
        """
        status = {
            "success": False,
            "records": 0,
            "schema_changed": False,
            "drift_detected": False,
            "unavailable": False,
        }

        # 1) Fetch data
        raw_data = self.fetch_batch()
        if raw_data is None:
            status["unavailable"] = True
            return status

        if not raw_data:
            logger.info("Empty batch received — nothing to process.")
            return status

        # 2) Convert to DataFrame
        df = self.records_to_dataframe(raw_data)

        # 3) Schema change detection
        current_schema = set(df.columns.tolist())
        self.detect_schema_changes(current_schema)

        # 4) Distribution drift detection (only on numeric feature columns)
        feature_cols = [c for c in df.columns if c.startswith("feature_")]
        if feature_cols:
            self.detect_drift(df[feature_cols])

        # 5) Store data locally
        self.store_data(df)

        # 6) Update Prometheus counter
        records_processed_total.inc(len(df))
        self.total_records += len(df)

        # Build status for downstream consumers
        status["success"] = True
        status["records"] = len(df)
        status["schema_changed"] = self.schema_changed
        status["drift_detected"] = self.drift_detected

        logger.info(
            "Batch processed: %d records | schema_changed=%s | drift=%s | total=%d",
            len(df),
            self.schema_changed,
            self.drift_detected,
            self.total_records,
        )
        return status


# ═════════════════════════════════════════════════════════════════════
# Main loop — run as a standalone polling service
# ═════════════════════════════════════════════════════════════════════
def main():
    """
    Continuously poll the API at POLL_INTERVAL seconds.
    Press Ctrl+C to stop gracefully.
    """
    logger.info("=" * 60)
    logger.info("MLOps Data Ingestion Service Starting")
    logger.info("  API URL        : %s", API_URL)
    logger.info("  Poll interval  : %d seconds", POLL_INTERVAL)
    logger.info("  Drift threshold: %.2f", DRIFT_THRESHOLD)
    logger.info("  Data directory : %s", DATA_DIR)
    logger.info("  Baseline batches: %d", BASELINE_BATCHES)
    logger.info("=" * 60)

    ingestor = DataIngestor()
    batch_number = 0

    try:
        while True:
            batch_number += 1
            logger.info("── Batch #%d ──", batch_number)
            status = ingestor.process_batch()

            # In Step 2, the retrain_trigger module will hook into
            # status["schema_changed"] and status["drift_detected"]
            # to decide whether to retrain the model.

            logger.info("Sleeping %d seconds before next poll...\n", POLL_INTERVAL)
            time.sleep(POLL_INTERVAL)

    except KeyboardInterrupt:
        logger.info("Ingestion stopped by user (Ctrl+C).")
    except Exception as exc:
        logger.error("Fatal error in ingestion loop: %s", exc, exc_info=True)
        raise


if __name__ == "__main__":
    main()
