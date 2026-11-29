"""
TransitPulse AI - Machine Learning Model Registry & Metrics Routes
Provides metadata, benchmark comparisons, feature rankings, and model versions.
"""

import os
import json
from fastapi import APIRouter

router = APIRouter(prefix="/models", tags=["Machine Learning Registry"])


@router.get("")
def get_model_info():
    """Returns active model version, configuration, and horizon capabilities."""
    meta_path = "artifacts/model_metadata.json"
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            return json.load(f)
    return {
        "model_version": "v2.0-Default",
        "primary_model": "XGBoost Regressor",
        "supported_horizons_min": [15, 30, 45, 60, 90],
        "status": "Ready"
    }


@router.get("/metrics")
def get_evaluation_metrics():
    """Returns comprehensive test-set benchmark evaluation metrics."""
    from ml.evaluate_model import load_evaluation_metrics
    return load_evaluation_metrics()


@router.get("/features")
def get_feature_importances():
    """Returns feature importance ranking from trained XGBoost model."""
    from ml.evaluate_model import load_feature_importances
    return load_feature_importances()
