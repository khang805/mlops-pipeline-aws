"""
Auto-Retraining Trigger
-------------------------
Monitors conditions that require model retraining and orchestrates
the full retrain → redeploy cycle.

Retraining is triggered when:
  1. Model accuracy drops below 0.80
  2. Distribution drift is detected
  3. Schema change is detected (feature added/removed)

On retrain:
  - Increments retrain_count_total Prometheus counter
  - Logs the reason
  - Retrains the model using model/train.py
  - Sends a Slack notification (webhook)

Usage:
    from model.retrain_trigger import RetrainTrigger
    trigger = RetrainTrigger()
    trigger.evaluate_and_retrain(status_dict)
"""

import os
import sys
import logging
import requests

# ── Add project root to path ────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exporter.metrics import retrain_count_total, model_accuracy
from model.train import ModelTrainer

# ── Configuration ────────────────────────────────────────────────────
ACCURACY_THRESHOLD = float(os.getenv("TARGET_ACCURACY", "0.80"))
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "")
MIN_RECORDS_FOR_RETRAIN = int(os.getenv("MIN_RECORDS_FOR_RETRAIN", "30"))

# ── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("model.retrain_trigger")


class RetrainTrigger:
    """
    Evaluates whether retraining is needed and orchestrates it.
    Designed to be called after each ingestion batch.
    """

    def __init__(self):
        self.trainer = ModelTrainer()
        self.current_accuracy = 1.0  # assume good until proven otherwise
        self.retrain_count = 0
        self.last_model_path = None

    # ─────────────────────────────────────────────────────────────────
    # Send Slack notification
    # ─────────────────────────────────────────────────────────────────
    @staticmethod
    def _send_slack_notification(message: str) -> None:
        """
        Send a message to Slack via the configured webhook URL.
        Fails silently if no webhook is configured.
        """
        if not SLACK_WEBHOOK_URL:
            logger.info("Slack webhook not configured — skipping notification.")
            return

        try:
            payload = {"text": message}
            resp = requests.post(SLACK_WEBHOOK_URL, json=payload, timeout=10)
            if resp.status_code == 200:
                logger.info("Slack notification sent successfully.")
            else:
                logger.warning(
                    "Slack notification failed: HTTP %d — %s",
                    resp.status_code, resp.text,
                )
        except Exception as exc:
            logger.error("Failed to send Slack notification: %s", exc)

    # ─────────────────────────────────────────────────────────────────
    # Check if data file has enough records for training
    # ─────────────────────────────────────────────────────────────────
    def _has_enough_data(self) -> bool:
        """Check if the ingested CSV has enough records to train."""
        data_file = self.trainer.data_file
        if not os.path.exists(data_file):
            return False
        try:
            import pandas as pd
            df = pd.read_csv(data_file)
            has_enough = len(df) >= MIN_RECORDS_FOR_RETRAIN
            if not has_enough:
                logger.info(
                    "Only %d records available (need %d) — skipping retrain.",
                    len(df), MIN_RECORDS_FOR_RETRAIN,
                )
            return has_enough
        except Exception:
            return False

    # ─────────────────────────────────────────────────────────────────
    # Perform the retraining
    # ─────────────────────────────────────────────────────────────────
    def _do_retrain(self, reason: str) -> bool:
        """
        Execute the retraining pipeline.

        Args:
            reason: Human-readable reason for retraining.

        Returns:
            True if retraining succeeded, False otherwise.
        """
        logger.info("=" * 60)
        logger.info("RETRAINING TRIGGERED — Reason: %s", reason)
        logger.info("=" * 60)

        try:
            # Train a new model
            new_accuracy, model_path = self.trainer.train()

            # Update internal state
            self.current_accuracy = new_accuracy
            self.retrain_count += 1
            self.last_model_path = model_path

            # Increment Prometheus counter
            retrain_count_total.inc()

            # Update accuracy gauge
            model_accuracy.set(new_accuracy)

            # Build notification message
            message = (
                f"🔄 *Model Retrained*\n"
                f"• *Reason:* {reason}\n"
                f"• *New Accuracy:* {new_accuracy:.4f}\n"
                f"• *Model Path:* {os.path.basename(model_path)}\n"
                f"• *Retrain Count:* {self.retrain_count}"
            )

            # Log and notify
            logger.info(message.replace("*", ""))
            self._send_slack_notification(message)

            return True

        except FileNotFoundError as exc:
            logger.error("Cannot retrain — no data available: %s", exc)
            return False
        except Exception as exc:
            logger.error("Retraining failed: %s", exc, exc_info=True)
            # Send failure notification
            self._send_slack_notification(
                f"❌ *Model Retraining Failed*\n"
                f"• *Reason:* {reason}\n"
                f"• *Error:* {str(exc)}"
            )
            return False

    # ─────────────────────────────────────────────────────────────────
    # Main evaluation: should we retrain?
    # ─────────────────────────────────────────────────────────────────
    def evaluate_and_retrain(self, ingestion_status: dict) -> bool:
        """
        Evaluate the ingestion status and decide whether to retrain.

        This is called after each ingestion batch with the status dict
        returned by DataIngestor.process_batch().

        Args:
            ingestion_status: dict with keys:
                - success (bool)
                - records (int)
                - schema_changed (bool)
                - drift_detected (bool)
                - unavailable (bool)

        Returns:
            True if retraining was triggered, False otherwise.
        """
        if not ingestion_status.get("success", False):
            return False

        # Collect all reasons for retraining
        reasons = []

        # ── Condition 1: Schema change ──────────────────────────────
        if ingestion_status.get("schema_changed", False):
            reasons.append("Schema change detected (feature added/removed)")

        # ── Condition 2: Distribution drift ─────────────────────────
        if ingestion_status.get("drift_detected", False):
            reasons.append("Distribution drift detected in incoming data")

        # ── Condition 3: Accuracy drop ──────────────────────────────
        if self.current_accuracy < ACCURACY_THRESHOLD:
            reasons.append(
                f"Model accuracy ({self.current_accuracy:.4f}) "
                f"below threshold ({ACCURACY_THRESHOLD})"
            )

        # ── No reasons to retrain ───────────────────────────────────
        if not reasons:
            logger.info("No retraining conditions met — model is healthy.")
            return False

        # ── Check if we have enough data ────────────────────────────
        if not self._has_enough_data():
            return False

        # ── Trigger retraining ──────────────────────────────────────
        combined_reason = " | ".join(reasons)
        return self._do_retrain(combined_reason)

    # ─────────────────────────────────────────────────────────────────
    # Force retrain (for manual or scheduled use)
    # ─────────────────────────────────────────────────────────────────
    def force_retrain(self, reason: str = "Manual trigger") -> bool:
        """Force a retraining regardless of conditions."""
        if not self._has_enough_data():
            return False
        return self._do_retrain(reason)


# ═════════════════════════════════════════════════════════════════════
# Run directly to force a retrain
# ═════════════════════════════════════════════════════════════════════
def main():
    logger.info("Force-triggering model retraining...")
    trigger = RetrainTrigger()
    success = trigger.force_retrain("Manual CLI trigger")
    if success:
        logger.info("Retraining completed successfully.")
    else:
        logger.error("Retraining failed or insufficient data.")


if __name__ == "__main__":
    main()
