"""
TransitPulse AI - Model Evaluation & Benchmarking Utilities
Provides metric aggregation, feature importance analysis, residual evaluation,
and baseline comparative reporting for reporting and UI display.
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, List


def load_evaluation_metrics(artifacts_dir: str = "artifacts") -> Dict[str, Any]:
    """Loads stored evaluation metrics dictionary."""
    path = os.path.join(artifacts_dir, "evaluation_metrics.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def load_feature_importances(artifacts_dir: str = "artifacts") -> List[Dict[str, Any]]:
    """Loads sorted feature importance ranking."""
    path = os.path.join(artifacts_dir, "feature_importance.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            data = json.load(f)
            return data.get("XGBoost", [])
    return []


def get_model_comparison_dataframe(artifacts_dir: str = "artifacts") -> pd.DataFrame:
    """Returns comparative performance table as a Pandas DataFrame."""
    metrics = load_evaluation_metrics(artifacts_dir)
    comp = metrics.get("comparison_30m", {})
    if not comp:
        return pd.DataFrame()

    rows = []
    for model_name, m in comp.items():
        rows.append({
            "Model": model_name.replace("_", " "),
            "MAE (Passengers)": m["MAE"],
            "RMSE (Passengers)": m["RMSE"],
            "R² Score": m["R2"],
            "MAPE (%)": f"{m['MAPE']:.2f}%",
            "Training Time (s)": m["train_time_sec"],
            "Inference Latency (ms/sample)": m["latency_ms_per_sample"],
        })
    return pd.DataFrame(rows)


def get_horizon_comparison_dataframe(artifacts_dir: str = "artifacts") -> pd.DataFrame:
    """Returns multi-horizon forecasting error degradation table."""
    metrics = load_evaluation_metrics(artifacts_dir)
    horizons = metrics.get("horizons", {})
    if not horizons:
        return pd.DataFrame()

    rows = []
    for h, m in horizons.items():
        rows.append({
            "Horizon": h,
            "MAE": m["MAE"],
            "RMSE": m["RMSE"],
            "R² Score": m["R2"],
            "MAPE (%)": f"{m['MAPE']:.2f}%"
        })
    return pd.DataFrame(rows)
