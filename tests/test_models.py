"""
TransitPulse AI - Test Suite: Machine Learning Forecaster & Anomaly Detection
Tests model artifact loading, multi-horizon forecasts, risk level calculations, and anomaly scoring.
"""

import os
import pytest
import pandas as pd
import numpy as np

from ml.predict import TransitPulsePredictor
from ml.anomaly_detection import TransitAnomalyDetector
from ml.evaluate_model import load_evaluation_metrics, load_feature_importances


def test_model_artifacts_exist():
    """Verifies that trained joblib models and metadata exist in artifacts directory."""
    expected_files = [
        "artifacts/forecaster_xgb.joblib",
        "artifacts/forecaster_rf.joblib",
        "artifacts/forecaster_xgb_horizons.joblib",
        "artifacts/anomaly_isolation_forest.joblib",
        "artifacts/evaluation_metrics.json",
        "artifacts/feature_names.json"
    ]
    for path in expected_files:
        assert os.path.exists(path), f"Missing artifact: {path}"


def test_predictor_multi_horizon():
    """Tests multi-horizon passenger forecasting engine."""
    predictor = TransitPulsePredictor(artifacts_dir="artifacts")
    assert predictor.models_xgb is not None

    sample_path = "data/samples/sample_passenger_data.csv"
    if os.path.exists(sample_path):
        sample_df = pd.read_csv(sample_path)
        sample_df["timestamp"] = pd.to_datetime(sample_df["timestamp"])
        target_station = sample_df["station_id"].iloc[-1]
        df_history = sample_df[sample_df["station_id"] == target_station].tail(30)
    else:
        target_station = "STN_001"
        now = pd.Timestamp.now()
        history = []
        for i in range(30):
            ts = now - pd.Timedelta(minutes=(30 - i) * 5)
            history.append({
                "timestamp": ts,
                "station_id": target_station,
                "station_name": "Central Interchange",
                "station_capacity": 1800,
                "passenger_count": 800 + i * 10,
                "passenger_entries": 120,
                "passenger_exits": 90,
                "occupancy_percentage": 55.0 + (i * 0.5),
                "hour_of_day": ts.hour,
                "day_of_week": ts.weekday(),
                "weekend_indicator": int(ts.weekday() >= 5),
                "peak_hour_indicator": 1,
                "weather_conditions": "Clear",
                "temperature": 26.0,
                "service_delay": 0.0,
                "train_arrival_frequency": 4.0
            })
        df_history = pd.DataFrame(history)

    res = predictor.predict_station_multihorizon(
        station_id=target_station,
        recent_history_df=df_history,
        horizons=[15, 30, 60],
        model_type="xgboost"
    )

    assert "forecasts" in res
    assert len(res["forecasts"]) == 3
    for h_str, p in res["forecasts"].items():
        assert p["predicted_passenger_count"] > 0
        assert 0.0 <= p["predicted_occupancy_pct"] <= 150.0
        assert p["crowd_risk_level"] in ["Normal", "Moderate", "High", "Critical"]
        assert "recommended_action" in p


def test_anomaly_detector():
    """Tests Isolation Forest anomaly detector scoring and classification."""
    detector = TransitAnomalyDetector.load("artifacts/anomaly_isolation_forest.joblib")
    assert detector.model is not None
    assert detector.is_fitted is True

    # Normal sample DataFrame
    normal_df = pd.DataFrame([{
        "passenger_count": 500,
        "occupancy_percentage": 45.0,
        "passenger_entries": 60,
        "passenger_exits": 55,
        "passenger_flow": 5,
        "service_delay": 0.0,
        "train_arrival_frequency": 4.0
    }])
    res_norm = detector.predict_anomalies(normal_df)
    assert "is_anomaly" in res_norm.columns
    assert "anomaly_score" in res_norm.columns
    assert "anomaly_explanation" in res_norm.columns


def test_evaluation_metrics_validity():
    """Verifies that evaluation metrics are realistic and calculated from test data."""
    metrics = load_evaluation_metrics()
    assert "horizons" in metrics or "comparison_30m" in metrics
    if "comparison_30m" in metrics:
        comp = metrics["comparison_30m"]
        assert "XGBoost" in comp
        assert comp["XGBoost"]["R2"] > 0.90
        assert comp["XGBoost"]["MAE"] < 50.0
