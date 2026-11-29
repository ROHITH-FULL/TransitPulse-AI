"""
TransitPulse AI - Explainable AI (TreeSHAP) Engine
Computes genuine Shapley additive explanations for XGBoost multi-horizon models
and Random Forest regressors using shap.TreeExplainer.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
# shap is lazy-imported on demand to save ~185 MB memory on Render free tier
from typing import Dict, Any, List, Optional

from ml.feature_engineering import create_time_series_features, FEATURE_COLUMNS


HUMAN_FEATURE_LABELS = {
    "lag_5m": "Occupancy 5m Ago",
    "lag_10m": "Occupancy 10m Ago",
    "lag_15m": "Occupancy 15m Ago",
    "lag_30m": "Occupancy 30m Ago",
    "lag_60m": "Occupancy 60m Ago",
    "rolling_mean_15m": "15m Rolling Mean",
    "rolling_std_15m": "15m Rolling Volatility",
    "rolling_mean_30m": "30m Rolling Mean",
    "rolling_std_30m": "30m Rolling Volatility",
    "rolling_mean_60m": "60m Rolling Mean",
    "rolling_std_60m": "60m Rolling Volatility",
    "flow_trend_short": "Short-Term Flow Momentum",
    "occupancy_ratio": "Current Capacity Ratio",
    "passenger_flow": "Net Turnstile Flow (In-Out)",
    "station_capacity": "Station Rated Capacity",
    "hour_of_day": "Hour of Day",
    "day_of_week": "Day of Week",
    "weekend_indicator": "Weekend Flag",
    "peak_hour_indicator": "Peak Commute Window",
    "holiday_indicator": "Public Holiday Flag",
    "special_event_indicator": "Special Event Flag",
    "sin_hour": "Diurnal Cycle (sin)",
    "cos_hour": "Diurnal Cycle (cos)",
    "sin_dow": "Weekly Cycle (sin)",
    "cos_dow": "Weekly Cycle (cos)",
    "temperature": "Ambient Temperature (°C)",
    "rainfall": "Rainfall Intensity (mm/h)",
    "weather_code": "Weather Condition Index",
    "train_arrival_frequency": "Train Headway Frequency",
    "service_delay": "Service Delay (min)",
}


class TransitExplainabilityEngine:
    """Computes local and global TreeSHAP explanations for trained transit models with lazy loading."""

    def __init__(self, artifacts_dir: str = "artifacts"):
        self.artifacts_dir = artifacts_dir
        self.feature_names: List[str] = list(FEATURE_COLUMNS)
        self._explainers: Dict[str, Any] = {}
        self._load_metadata()

    def _load_metadata(self):
        feat_path = os.path.join(self.artifacts_dir, "feature_names.json")
        if os.path.exists(feat_path):
            with open(feat_path, "r") as f:
                self.feature_names = json.load(f)

    @property
    def models_xgb(self) -> Dict[str, Any]:
        """Accesses shared model cache to prevent duplicate in-memory copies."""
        from ml.predict import _SHARED_MODEL_CACHE
        if "xgb_horizons" not in _SHARED_MODEL_CACHE:
            xgb_path = os.path.join(self.artifacts_dir, "forecaster_xgb_horizons.joblib")
            if os.path.exists(xgb_path):
                _SHARED_MODEL_CACHE["xgb_horizons"] = joblib.load(xgb_path)
            else:
                _SHARED_MODEL_CACHE["xgb_horizons"] = {}
        return _SHARED_MODEL_CACHE["xgb_horizons"]

    @property
    def model_rf(self) -> Any:
        """Accesses shared model cache for Random Forest."""
        from ml.predict import _SHARED_MODEL_CACHE
        if "rf_model" not in _SHARED_MODEL_CACHE:
            rf_path = os.path.join(self.artifacts_dir, "forecaster_rf.joblib")
            if os.path.exists(rf_path):
                _SHARED_MODEL_CACHE["rf_model"] = joblib.load(rf_path)
            else:
                _SHARED_MODEL_CACHE["rf_model"] = None
        return _SHARED_MODEL_CACHE["rf_model"]

    def _get_explainer(self, model_key: str):
        if model_key in self._explainers:
            return self._explainers[model_key]

        model = None
        if model_key == "random_forest" and self.model_rf is not None:
            model = self.model_rf
        elif model_key in self.models_xgb:
            model = self.models_xgb[model_key]

        if model is None:
            return None

        import shap  # Lazy import on first explanation demand
        explainer = shap.TreeExplainer(model)
        self._explainers[model_key] = explainer
        return explainer

    def explain_prediction(
        self,
        recent_history_df: pd.DataFrame,
        station_id: str,
        horizon_minutes: int = 30,
        model_type: str = "xgboost",
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Computes genuine TreeSHAP local explanation for a station forecast at a specific horizon.
        """
        stn_df = recent_history_df[recent_history_df["station_id"] == station_id].copy()
        if stn_df.empty or len(stn_df) < 12:
            return {"error": f"Need at least 12 chronological readings for SHAP explanation of {station_id}."}

        stn_df = stn_df.sort_values("timestamp").reset_index(drop=True)
        feat_df = create_time_series_features(stn_df, target_horizons=[])
        if feat_df.empty:
            return {"error": f"Insufficient feature window after lag creation for {station_id}."}

        X_row = feat_df[self.feature_names].iloc[-1:].fillna(0)
        model_key = "random_forest" if (model_type.lower() in ("rf", "random_forest") and horizon_minutes == 30) else f"xgb_{horizon_minutes}m"
        if model_key not in self.models_xgb and model_key != "random_forest":
            model_key = "xgb_30m"

        explainer = self._get_explainer(model_key)
        if explainer is None:
            return {"error": f"Trained model '{model_key}' not available for SHAP explanation."}

        model = self.model_rf if model_key == "random_forest" else self.models_xgb[model_key]
        pred_val = float(model.predict(X_row)[0])

        shap_vals = explainer.shap_values(X_row)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        shap_vec = np.asarray(shap_vals, dtype=float).reshape(-1)

        ev = explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            base_val = float(np.asarray(ev).reshape(-1)[0])
        else:
            base_val = float(ev)

        contributions = []
        for idx, fname in enumerate(self.feature_names):
            val = float(X_row.iloc[0, idx])
            sval = float(shap_vec[idx])
            contributions.append({
                "feature": fname,
                "label": HUMAN_FEATURE_LABELS.get(fname, fname),
                "feature_value": round(val, 4),
                "shap_value": round(sval, 2),
                "abs_shap": round(abs(sval), 2),
                "direction": "up" if sval >= 0 else "down",
            })

        contributions.sort(key=lambda d: d["abs_shap"], reverse=True)
        top_drivers = contributions[:top_k]

        pos_drivers = [c for c in contributions if c["shap_value"] > 0][:3]
        neg_drivers = [c for c in contributions if c["shap_value"] < 0][:3]

        narrative_parts = []
        if pos_drivers:
            pos_str = ", ".join(f"{c['label']} (+{c['shap_value']:.1f} pax)" for c in pos_drivers)
            narrative_parts.append(f"Upward pressure driven by {pos_str}")
        if neg_drivers:
            neg_str = ", ".join(f"{c['label']} ({c['shap_value']:.1f} pax)" for c in neg_drivers)
            narrative_parts.append(f"offset by {neg_str}")

        return {
            "station_id": station_id,
            "horizon_minutes": horizon_minutes,
            "model_key": model_key,
            "explainer_type": "shap.TreeExplainer",
            "base_value": round(base_val, 2),
            "predicted_value": round(pred_val, 2),
            "shap_sum_check": round(base_val + float(np.sum(shap_vec)), 2),
            "top_drivers": top_drivers,
            "all_contributions": contributions,
            "narrative": ". ".join(narrative_parts) + "." if narrative_parts else "Prediction aligns with seasonal baseline.",
        }

    def compute_global_shap_summary(
        self,
        sample_df: pd.DataFrame,
        horizon_minutes: int = 30,
        max_samples: int = 120,
    ) -> List[Dict[str, Any]]:
        """Computes mean |SHAP| importance across a sample batch for governance comparison."""
        model_key = f"xgb_{horizon_minutes}m"
        explainer = self._get_explainer(model_key)
        if explainer is None or sample_df.empty:
            return []

        feat_df = create_time_series_features(sample_df, target_horizons=[])
        if feat_df.empty:
            return []

        if len(feat_df) > max_samples:
            feat_df = feat_df.sample(n=max_samples, random_state=42)

        X_sample = feat_df[self.feature_names].fillna(0)
        shap_vals = explainer.shap_values(X_sample)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        mean_abs = np.mean(np.abs(np.asarray(shap_vals, dtype=float)), axis=0)

        rows = []
        for idx, fname in enumerate(self.feature_names):
            rows.append({
                "feature": fname,
                "label": HUMAN_FEATURE_LABELS.get(fname, fname),
                "mean_abs_shap": round(float(mean_abs[idx]), 3),
            })
        rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
        return rows
