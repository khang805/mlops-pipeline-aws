import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

# Import app from serving.app
from serving.app import app

client = TestClient(app)

def test_health_endpoint():
    """Verify that the health check endpoint returns 200 and 'ok'."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predict_endpoint():
    """Verify prediction endpoint with mock model and scaler."""
    # 1. Setup mock scaler and model
    mock_scaler = MagicMock()
    mock_scaler.transform.return_value = np.array([[0.5, -0.5]])
    
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([1])
    mock_model.predict_proba.return_value = np.array([[0.1, 0.9]])
    
    mock_artifact = {
        "model": mock_model,
        "scaler": mock_scaler,
        "version": 1,
        "feature_count": 2,
        "accuracy": 0.85
    }
    
    # 2. Patch get_model to return our custom mock artifact
    with patch("serving.app.get_model", return_value=mock_artifact):
        response = client.post("/predict", json={"features": [1.0, -2.0]})
        
        assert response.status_code == 200
        data = response.json()
        assert data["prediction"] == 1
        assert data["confidence"] == 0.9
        assert data["model_version"] == 1
        
        # Verify transform and predict calls were made
        mock_scaler.transform.assert_called_once()
        mock_model.predict.assert_called_once()
        mock_model.predict_proba.assert_called_once()

def test_predict_invalid_feature_count():
    """Verify that mismatching feature counts return HTTP 400 error."""
    mock_artifact = {
        "model": MagicMock(),
        "scaler": MagicMock(),
        "version": 1,
        "feature_count": 2,
        "accuracy": 0.85
    }
    
    with patch("serving.app.get_model", return_value=mock_artifact):
        # Expected 2 features, but we send 3
        response = client.post("/predict", json={"features": [1.0, 2.0, 3.0]})
        assert response.status_code == 400
        assert "Expected 2 features" in response.json()["detail"]
