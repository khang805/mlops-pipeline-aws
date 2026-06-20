import pytest
import pandas as pd
import numpy as np
from ingestion.drift_detector import DriftDetector

def test_drift_detection():
    # Initialize detector with a threshold of 2.0 standard deviations
    detector = DriftDetector(threshold=2.0)
    
    # 1. Create a baseline dataset (normally distributed around 0)
    np.random.seed(42)
    baseline_data = {
        "feature_0": np.random.normal(loc=0.0, scale=1.0, size=100),
        "feature_1": np.random.normal(loc=0.0, scale=1.0, size=100)
    }
    baseline_df = pd.DataFrame(baseline_data)
    
    # Update baseline
    detector.update_baseline(baseline_df)
    assert detector.has_baseline is True
    assert "feature_0" in detector.baseline_stats
    assert "feature_1" in detector.baseline_stats
    
    # 2. Test new batch WITHOUT drift (similar distribution)
    normal_data = {
        "feature_0": np.random.normal(loc=0.1, scale=1.0, size=50),
        "feature_1": np.random.normal(loc=-0.1, scale=1.0, size=50)
    }
    normal_df = pd.DataFrame(normal_data)
    assert detector.check_drift(normal_df) is False
    
    # 3. Test new batch WITH drift (significant mean shift in feature_0)
    drifted_data = {
        "feature_0": np.random.normal(loc=5.0, scale=1.0, size=50),
        "feature_1": np.random.normal(loc=-0.1, scale=1.0, size=50)
    }
    drifted_df = pd.DataFrame(drifted_data)
    assert detector.check_drift(drifted_df) is True
