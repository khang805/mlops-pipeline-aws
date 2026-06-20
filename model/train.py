"""
ML Model Training Script
--------------------------
Trains a binary classifier on the ingested data with the following guarantees:
  - Validation accuracy >= 0.80 (or best achieved after max iterations).
  - Model is serialized with a versioned filename (model_v1.pkl, model_v2.pkl, ...).
  - Accuracy and version are exposed via Prometheus metrics.

Usage:
    from model.train import ModelTrainer
    trainer = ModelTrainer()
    accuracy, model_path = trainer.train()

    # Or run directly:
    python -m model.train
"""

import os
import sys
import glob
import logging
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib

# ── Add project root to path ────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exporter.metrics import model_accuracy

# ── Configuration ────────────────────────────────────────────────────
DATA_DIR = os.getenv("DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
MODEL_DIR = os.getenv("MODEL_DIR", os.path.dirname(__file__))
TARGET_ACCURACY = float(os.getenv("TARGET_ACCURACY", "0.80"))
MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "5"))

# ── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("model.train")


class ModelTrainer:
    """
    Handles the full training lifecycle:
      1. Load ingested data from CSV.
      2. Preprocess (handle missing values, scale features).
      3. Train iteratively until accuracy >= TARGET_ACCURACY.
      4. Serialize the best model with a versioned filename.
    """

    def __init__(self, data_dir: str = DATA_DIR, model_dir: str = MODEL_DIR):
        self.data_dir = data_dir
        self.model_dir = model_dir
        self.data_file = os.path.join(data_dir, "ingested_data.csv")
        self.scaler = StandardScaler()

    # ─────────────────────────────────────────────────────────────────
    # Determine the next model version number
    # ─────────────────────────────────────────────────────────────────
    def _get_next_version(self) -> int:
        """
        Scan the model directory for existing model_v*.pkl files
        and return the next version number.
        """
        existing = glob.glob(os.path.join(self.model_dir, "model_v*.pkl"))
        if not existing:
            return 1
        # Extract version numbers from filenames like model_v3.pkl
        versions = []
        for path in existing:
            basename = os.path.basename(path)
            try:
                v = int(basename.replace("model_v", "").replace(".pkl", ""))
                versions.append(v)
            except ValueError:
                continue
        return max(versions) + 1 if versions else 1

    # ─────────────────────────────────────────────────────────────────
    # Load and preprocess data
    # ─────────────────────────────────────────────────────────────────
    def load_data(self) -> tuple:
        """
        Load the ingested CSV, separate features from label,
        handle missing values, and split into train/validation.

        Returns:
            (X_train, X_val, y_train, y_val)
        """
        if not os.path.exists(self.data_file):
            raise FileNotFoundError(
                f"No ingested data found at {self.data_file}. "
                "Run the ingestion script first."
            )

        df = pd.read_csv(self.data_file)
        logger.info("Loaded %d records from %s", len(df), self.data_file)

        # Drop rows with missing labels
        df = df.dropna(subset=["label"])

        # Separate features and label
        feature_cols = [c for c in df.columns if c.startswith("feature_")]
        X = df[feature_cols].values
        y = df["label"].astype(int).values

        # Handle any NaN in features by filling with column mean
        if np.isnan(X).any():
            col_means = np.nanmean(X, axis=0)
            for i in range(X.shape[1]):
                mask = np.isnan(X[:, i])
                X[mask, i] = col_means[i]
            logger.warning("Filled NaN values in features with column means.")

        # Train/validation split (80/20)
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Scale features
        X_train = self.scaler.fit_transform(X_train)
        X_val = self.scaler.transform(X_val)

        logger.info(
            "Data split: %d train, %d validation | %d features",
            len(X_train), len(X_val), X_train.shape[1],
        )
        return X_train, X_val, y_train, y_val

    # ─────────────────────────────────────────────────────────────────
    # Train the model iteratively
    # ─────────────────────────────────────────────────────────────────
    def train(self) -> tuple:
        """
        Train iteratively with different configs until accuracy >= TARGET_ACCURACY
        or MAX_ITERATIONS is reached. Saves the best model.

        Returns:
            (best_accuracy, model_path)
        """
        X_train, X_val, y_train, y_val = self.load_data()

        # Different model configs to try in each iteration
        configs = [
            {
                "name": "RandomForest-100",
                "model": RandomForestClassifier(
                    n_estimators=100, random_state=42, n_jobs=-1
                ),
            },
            {
                "name": "RandomForest-200",
                "model": RandomForestClassifier(
                    n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
                ),
            },
            {
                "name": "GradientBoosting-100",
                "model": GradientBoostingClassifier(
                    n_estimators=100, learning_rate=0.1, random_state=42
                ),
            },
            {
                "name": "GradientBoosting-200",
                "model": GradientBoostingClassifier(
                    n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42
                ),
            },
            {
                "name": "RandomForest-300-deep",
                "model": RandomForestClassifier(
                    n_estimators=300, max_depth=20, min_samples_split=3,
                    random_state=42, n_jobs=-1
                ),
            },
        ]

        best_accuracy = 0.0
        best_model = None
        best_config_name = ""

        iterations = min(MAX_ITERATIONS, len(configs))

        for i in range(iterations):
            config = configs[i]
            logger.info(
                "Iteration %d/%d — Training %s...", i + 1, iterations, config["name"]
            )

            clf = config["model"]
            clf.fit(X_train, y_train)

            # Evaluate on validation set
            y_pred = clf.predict(X_val)
            acc = accuracy_score(y_val, y_pred)
            logger.info(
                "  %s → validation accuracy: %.4f", config["name"], acc
            )

            if acc > best_accuracy:
                best_accuracy = acc
                best_model = clf
                best_config_name = config["name"]

            # Stop early if we hit the target
            if acc >= TARGET_ACCURACY:
                logger.info(
                    "✓ Target accuracy %.2f reached with %s (%.4f)",
                    TARGET_ACCURACY, config["name"], acc,
                )
                break
        else:
            # Exhausted all iterations without hitting target
            if best_accuracy < TARGET_ACCURACY:
                logger.warning(
                    "⚠ Target accuracy %.2f NOT reached after %d iterations. "
                    "Best achieved: %.4f with %s",
                    TARGET_ACCURACY, iterations, best_accuracy, best_config_name,
                )

        # ── Serialize the best model ────────────────────────────────
        version = self._get_next_version()
        model_filename = f"model_v{version}.pkl"
        model_path = os.path.join(self.model_dir, model_filename)

        # Save model, scaler, and metadata together
        artifact = {
            "model": best_model,
            "scaler": self.scaler,
            "version": version,
            "accuracy": best_accuracy,
            "config_name": best_config_name,
            "feature_count": X_train.shape[1],
        }
        joblib.dump(artifact, model_path)

        # Update Prometheus gauge
        model_accuracy.set(best_accuracy)

        logger.info("=" * 50)
        logger.info("Model saved: %s", model_path)
        logger.info("  Version    : v%d", version)
        logger.info("  Algorithm  : %s", best_config_name)
        logger.info("  Accuracy   : %.4f", best_accuracy)
        logger.info("  Features   : %d", X_train.shape[1])
        logger.info("=" * 50)

        return best_accuracy, model_path


# ═════════════════════════════════════════════════════════════════════
# Run directly to train a model
# ═════════════════════════════════════════════════════════════════════
def main():
    logger.info("Starting model training...")
    trainer = ModelTrainer()
    accuracy, path = trainer.train()
    logger.info("Training complete. Accuracy=%.4f, Path=%s", accuracy, path)


if __name__ == "__main__":
    main()
