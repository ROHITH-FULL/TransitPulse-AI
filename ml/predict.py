from __future__ import annotations
"""
TransitPulse AI - Prediction & Inference Engine
Generates multi-horizon passenger forecasts, predicted occupancy, early-warning
threshold crossing estimates, uncertainty intervals, and operational advisories.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional

from ml.feature_engineering import create_time_series_features, FEATURE_COLUMNS


# Global shared model cache to prevent duplicate model loads across processes/routes
# Conserves memory on free-tier cloud instances (Render 512 MB limit)
_SHARED_MODEL_CACHE: Dict[str, Any] = {}


class TransitPulsePredictor:
    """Production inference engine for real-time station crowd forecasting with lazy model loading."""

    DEFAULT_THRESHOLDS = {
        "normal": 60.0,
        "moderate": 75.0,
        "high": 85.0,
    }

    def __init__(self, artifacts_dir: str = "artifacts"):
        self.artifacts_dir = artifacts_dir
        self.feature_names = FEATURE_COLUMNS
        self.metrics = {}
        self.conformal_residuals = {}
        self.load_artifacts()

    @property
    def models_xgb(self) -> Dict[str, Any]:
        """Lazy-loads XGBoost horizon models on demand into shared cache."""
        if "xgb_horizons" not in _SHARED_MODEL_CACHE:
            xgb_path = os.path.join(self.artifacts_dir, "forecaster_xgb_horizons.joblib")
            if os.path.exists(xgb_path):
                try:
                    _SHARED_MODEL_CACHE["xgb_horizons"] = joblib.load(xgb_path)
                except Exception as e:
                    print(f"Warning: Failed loading XGBoost horizon models: {e}")
                    _SHARED_MODEL_CACHE["xgb_horizons"] = {}
            else:
                _SHARED_MODEL_CACHE["xgb_horizons"] = {}
        return _SHARED_MODEL_CACHE["xgb_horizons"]

    @models_xgb.setter
    def models_xgb(self, val):
        _SHARED_MODEL_CACHE["xgb_horizons"] = val

    @property
    def model_rf(self) -> Any:
        """Lazy-loads Random Forest model on demand into shared cache."""
        if "rf_model" not in _SHARED_MODEL_CACHE:
            rf_path = os.path.join(self.artifacts_dir, "forecaster_rf.joblib")
            if os.path.exists(rf_path):
                try:
                    _SHARED_MODEL_CACHE["rf_model"] = joblib.load(rf_path)
                except Exception as e:
                    print(f"Warning: Failed loading Random Forest model: {e}")
                    _SHARED_MODEL_CACHE["rf_model"] = None
            else:
                _SHARED_MODEL_CACHE["rf_model"] = None
        return _SHARED_MODEL_CACHE["rf_model"]

    @model_rf.setter
    def model_rf(self, val):
        _SHARED_MODEL_CACHE["rf_model"] = val

    @property
    def anomaly_detector(self) -> Optional[TransitAnomalyDetector]:
        """Lazy-loads Isolation Forest detector on demand into shared cache."""
        if "anomaly_detector" not in _SHARED_MODEL_CACHE:
            anom_path = os.path.join(self.artifacts_dir, "anomaly_isolation_forest.joblib")
            if os.path.exists(anom_path):
                try:
                    from ml.anomaly_detection import TransitAnomalyDetector
                    _SHARED_MODEL_CACHE["anomaly_detector"] = TransitAnomalyDetector.load(anom_path)
                except Exception as e:
                    print(f"Warning: Failed loading Anomaly Detector: {e}")
                    _SHARED_MODEL_CACHE["anomaly_detector"] = None
            else:
                _SHARED_MODEL_CACHE["anomaly_detector"] = None
        return _SHARED_MODEL_CACHE["anomaly_detector"]

    @anomaly_detector.setter
    def anomaly_detector(self, val):
        _SHARED_MODEL_CACHE["anomaly_detector"] = val

    def load_artifacts(self):
        """Loads lightweight JSON metadata on startup; heavy model binaries are deferred to lazy properties."""
        feat_path = os.path.join(self.artifacts_dir, "feature_names.json")
        met_path = os.path.join(self.artifacts_dir, "evaluation_metrics.json")
        conf_path = os.path.join(self.artifacts_dir, "conformal_residuals.json")

        if os.path.exists(feat_path):
            with open(feat_path, "r") as f:
                self.feature_names = json.load(f)

        if os.path.exists(met_path):
            with open(met_path, "r") as f:
                self.metrics = json.load(f)

        if os.path.exists(conf_path):
            try:
                with open(conf_path, "r") as f:
                    self.conformal_residuals = json.load(f)
            except Exception as e:
                print(f"Warning: Failed loading conformal residuals: {e}")

    def predict_station_horizon(
        self,
        station_id: str,
        recent_history_df: pd.DataFrame,
        horizon_minutes: int = 30,
        model_type: str = "xgboost",
        alert_threshold: float = 85.0
    ) -> Dict[str, Any]:
        """
        Calculates forecast for a specific horizon and station.
        """
        multi = self.predict_station_multihorizon(
            station_id=station_id,
            recent_history_df=recent_history_df,
            horizons=[horizon_minutes],
            model_type=model_type,
            alert_threshold=alert_threshold
        )
        return multi["forecasts"].get(f"{horizon_minutes}m", {})

    def predict_station_multihorizon(
        self,
        station_id: str,
        recent_history_df: pd.DataFrame,
        horizons: List[int] = [15, 30, 45, 60, 90],
        model_type: str = "xgboost",
        alert_threshold: float = 85.0
    ) -> Dict[str, Any]:
        """
        Generates forecasts across all specified horizons for a station.
        """
        # Filter for the target station
        stn_df = recent_history_df[recent_history_df["station_id"] == station_id].copy()
        if stn_df.empty:
            # Fallback if no matching records
            return {"error": f"No data found for station {station_id}"}

        stn_df = stn_df.sort_values(by="timestamp").reset_index(drop=True)
        station_name = str(stn_df["station_name"].iloc[-1])
        capacity = int(stn_df["station_capacity"].iloc[-1])
        current_count = int(stn_df["passenger_count"].iloc[-1])
        current_occupancy = round((current_count / capacity) * 100.0, 1)

        # Anomaly scoring on latest reading
        latest_row = stn_df.tail(1)
        anomaly_flag = 0
        anomaly_score = 0.1
        anomaly_msg = "Normal flow"
        if self.anomaly_detector and self.anomaly_detector.is_fitted:
            try:
                anom_res = self.anomaly_detector.predict_anomalies(latest_row)
                anomaly_flag = int(anom_res["is_anomaly"].iloc[0])
                anomaly_score = float(anom_res["anomaly_score"].iloc[0])
                anomaly_msg = str(anom_res["anomaly_explanation"].iloc[0])
            except Exception:
                pass

        # Feature extraction
        # We need at least 13 steps of 5-min readings (65 minutes) for full lags
        features_ready = False
        feature_row = None
        if len(stn_df) >= 12:
            try:
                feat_df = create_time_series_features(stn_df, target_horizons=[])
                if not feat_df.empty:
                    feature_row = feat_df[self.feature_names].iloc[-1:].fillna(0)
                    features_ready = True
            except Exception as e:
                print(f"Feature engineering fallback: {e}")

        forecasts = {}
        threshold_breach_horizon = None

        for h in horizons:
            pred_count = current_count
            rmse_val = 35.0  # default uncertainty estimate

            # Use ML model if features and weights available
            is_rf = model_type.lower() in ("rf", "random_forest")
            if features_ready and feature_row is not None:
                model_key = f"xgb_{h}m"
                if model_type.lower() == "xgboost" and model_key in self.models_xgb:
                    pred_count = float(self.models_xgb[model_key].predict(feature_row)[0])
                elif is_rf and self.model_rf is not None and h == 30:
                    pred_count = float(self.model_rf.predict(feature_row)[0])
                elif model_key in self.models_xgb:
                    pred_count = float(self.models_xgb[model_key].predict(feature_row)[0])
                else:
                    # Time-decay trend heuristic
                    delta = (stn_df["passenger_count"].iloc[-1] - stn_df["passenger_count"].iloc[-3]) / 2.0
                    pred_count = current_count + delta * (h / 5.0)

                # Fetch horizon RMSE from metrics if present
                if "horizons" in self.metrics and f"{h}m" in self.metrics["horizons"]:
                    rmse_val = self.metrics["horizons"][f"{h}m"].get("RMSE", 35.0)
            else:
                # Heuristic fallback if insufficient history
                pred_count = current_count * (1.0 + 0.005 * (h / 15.0))

            pred_count = max(5, int(round(pred_count)))
            pred_occ = round((pred_count / capacity) * 100.0, 1)

            # Split-Conformal Empirical Residual Quantiles (fallback to 1.96 * RMSE)
            conf_horizons = self.conformal_residuals.get("horizons", {})
            h_conf = conf_horizons.get(f"{h}m", {})
            if is_rf and h == 30 and "random_forest_30m" in self.conformal_residuals:
                h_conf = self.conformal_residuals["random_forest_30m"]

            if h_conf and "q95" in h_conf:
                margin_95 = float(h_conf["q95"])
                margin_80 = float(h_conf.get("q80", margin_95 * 0.55))
                uncertainty_method = "Split-Conformal Empirical Quantiles"
                emp_cov_95 = float(h_conf.get("empirical_coverage_95_pct", 95.0))
            else:
                margin_95 = 1.96 * rmse_val
                margin_80 = 1.28 * rmse_val
                uncertainty_method = "Gaussian RMSE Proxy"
                emp_cov_95 = 95.0

            lower_bound = max(0, int(round(pred_count - margin_95)))
            upper_bound = min(int(capacity * 1.3), int(round(pred_count + margin_95)))
            lower_80 = max(0, int(round(pred_count - margin_80)))
            upper_80 = min(int(capacity * 1.3), int(round(pred_count + margin_80)))

            # Risk Classification
            if pred_occ < self.DEFAULT_THRESHOLDS["normal"]:
                risk = "Normal"
            elif pred_occ < self.DEFAULT_THRESHOLDS["moderate"]:
                risk = "Moderate"
            elif pred_occ < alert_threshold:
                risk = "High"
            else:
                risk = "Critical"

            if pred_occ >= alert_threshold and threshold_breach_horizon is None:
                threshold_breach_horizon = h

            action = self._recommend_action(pred_occ, alert_threshold, pred_count - current_count)

            forecasts[f"{h}m"] = {
                "horizon_minutes": h,
                "predicted_passenger_count": pred_count,
                "predicted_occupancy_pct": pred_occ,
                "confidence_interval_95": {
                    "lower": lower_bound,
                    "upper": upper_bound
                },
                "confidence_interval_80": {
                    "lower": lower_80,
                    "upper": upper_80
                },
                "uncertainty_method": uncertainty_method,
                "empirical_coverage_95_pct": emp_cov_95,
                "crowd_risk_level": risk,
                "recommended_action": action,
                "delta_from_current": pred_count - current_count
            }

        return {
            "station_id": station_id,
            "station_name": station_name,
            "station_capacity": capacity,
            "current_passenger_count": current_count,
            "current_occupancy_pct": current_occupancy,
            "alert_threshold_pct": alert_threshold,
            "threshold_breach_expected_in_min": threshold_breach_horizon,
            "anomaly_evaluation": {
                "is_anomaly": anomaly_flag,
                "anomaly_score": anomaly_score,
                "explanation": anomaly_msg
            },
            "model_used": model_type,
            "forecasts": forecasts
        }

    def _recommend_action(self, pred_occ: float, threshold: float, delta: int) -> str:
        """Determines domain advisory based on predicted crowd state."""
        if pred_occ >= threshold:
            return "CRITICAL ADVISORY: Deploy crowd control marshals, meter turnstiles, and alert central dispatch."
        elif pred_occ >= 75.0:
            if delta > 30:
                return "HIGH DENSITY SURGE: Prepare platform holding areas and increase train arrival frequency."
            return "HIGH MONITORING: Station approaching peak capacity. Advise standby queue marshals."
        elif pred_occ >= 60.0:
            return "MODERATE CROWD: Routine headway monitoring; verify platform passenger distribution."
        else:
            return "NORMAL STATUS: Maintain standard operating schedule and automated turnstile flow."
