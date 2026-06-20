"""
Distribution Drift Detector
-----------------------------
Detects distribution drift by comparing incoming batch statistics
(mean, std) against a stored baseline. Uses a simple z-score–style
threshold: if any feature's mean shifts by more than
`threshold × baseline_std`, drift is flagged.

Usage:
    detector = DriftDetector(threshold=2.0)
    detector.update_baseline(baseline_df)     # set reference stats
    is_drifted = detector.check_drift(new_df) # compare new batch
"""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DriftDetector:
    """Detects distribution drift between a baseline and incoming data."""

    def __init__(self, threshold: float = 2.0):
        """
        Args:
            threshold: Number of baseline standard deviations a feature
                       mean can shift before drift is flagged.
        """
        self.threshold = threshold
        # Baseline statistics: {feature_name: {"mean": float, "std": float}}
        self.baseline_stats: dict = {}
        self.has_baseline = False

    def update_baseline(self, df: pd.DataFrame) -> None:
        """
        Compute and store baseline statistics (mean, std) for every
        numeric column in the given DataFrame.

        Args:
            df: DataFrame containing baseline data (numeric columns only).
        """
        self.baseline_stats = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        for col in numeric_cols:
            col_mean = df[col].mean()
            col_std = df[col].std()
            # Guard against zero std (constant feature) — use a small epsilon
            if col_std == 0 or np.isnan(col_std):
                col_std = 1e-6
            self.baseline_stats[col] = {"mean": col_mean, "std": col_std}

        self.has_baseline = True
        logger.info(
            "Baseline updated with %d features: %s",
            len(self.baseline_stats),
            list(self.baseline_stats.keys()),
        )

    def check_drift(self, df: pd.DataFrame) -> bool:
        """
        Compare the incoming batch against the baseline.

        Returns True if ANY numeric feature's mean has shifted by more
        than `threshold * baseline_std`.

        Args:
            df: New batch of data as a DataFrame.

        Returns:
            True if drift is detected, False otherwise.
        """
        if not self.has_baseline:
            logger.warning("No baseline set — skipping drift check.")
            return False

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        drifted_features = []

        for col in numeric_cols:
            if col not in self.baseline_stats:
                # New feature not in baseline — skip (schema change handled elsewhere)
                continue

            baseline = self.baseline_stats[col]
            new_mean = df[col].mean()
            shift = abs(new_mean - baseline["mean"])
            allowed = self.threshold * baseline["std"]

            if shift > allowed:
                drifted_features.append(
                    {
                        "feature": col,
                        "baseline_mean": round(baseline["mean"], 4),
                        "new_mean": round(new_mean, 4),
                        "shift": round(shift, 4),
                        "allowed": round(allowed, 4),
                    }
                )

        if drifted_features:
            logger.warning(
                "Distribution drift detected in %d feature(s): %s",
                len(drifted_features),
                drifted_features,
            )
            return True

        logger.info("No distribution drift detected.")
        return False
