"""
TransitPulse AI - Test Suite: TreeSHAP Explainability & Split-Conformal Uncertainty
Verifies genuine shap.TreeExplainer additive attributions for XGBoost & Random Forest,
and split-conformal empirical quantile intervals in TransitPulsePredictor.
"""

import os
import pandas as pd
import pytest

from ml.explainability import TransitExplainabilityEngine
from ml.predict import TransitPulsePredictor


@pytest.fixture
def sample_station_history():
    path = "data/processed/historical_passenger_data_cleaned.csv"
    if not os.path.exists(path):
        path = "data/samples/sample_passenger_data.csv"
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df[df["station_id"] == "STN_001"].tail(35).copy()


def test_treeshap_xgboost_multihorizon(sample_station_history):
    """Verifies TreeSHAP additive identity and driver structure for XGBoost across horizons."""
    engine = TransitExplainabilityEngine()
    for horizon in (15, 30, 60):
        res = engine.explain_prediction(
            recent_history_df=sample_station_history,
            station_id="STN_001",
            horizon_minutes=horizon,
            model_type="xgboost",
            top_k=8,
        )
        assert "error" not in res
        assert res["explainer_type"] == "shap.TreeExplainer"
        assert len(res["top_drivers"]) == 8
        # TreeSHAP additive property: base_value + sum(shap) ≈ prediction
        assert abs(res["shap_sum_check"] - res["predicted_value"]) < 2.0
        assert res["narrative"]


def test_treeshap_random_forest(sample_station_history):
    """Verifies TreeSHAP explanations work on the Random Forest 30m model."""
    engine = TransitExplainabilityEngine()
    res = engine.explain_prediction(
        recent_history_df=sample_station_history,
        station_id="STN_001",
        horizon_minutes=30,
        model_type="random_forest",
    )
    assert "error" not in res
    assert res["model_key"] == "random_forest"
    assert abs(res["shap_sum_check"] - res["predicted_value"]) < 2.0


def test_conformal_prediction_intervals(sample_station_history):
    """Verifies predictor emits calibrated split-conformal 80% & 95% intervals."""
    predictor = TransitPulsePredictor()
    res = predictor.predict_station_multihorizon(
        station_id="STN_001",
        recent_history_df=sample_station_history,
        horizons=[15, 30, 60, 90],
        model_type="xgboost",
    )
    assert "forecasts" in res
    for h_key in ("15m", "30m", "60m", "90m"):
        fc = res["forecasts"][h_key]
        assert fc["uncertainty_method"] == "Split-Conformal Empirical Quantiles"
        ci95 = fc["confidence_interval_95"]
        ci80 = fc["confidence_interval_80"]
        assert ci95["lower"] <= ci80["lower"] <= fc["predicted_passenger_count"] <= ci80["upper"] <= ci95["upper"]
        assert fc["empirical_coverage_95_pct"] >= 90.0
