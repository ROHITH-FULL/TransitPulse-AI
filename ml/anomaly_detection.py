"""
TransitPulse AI - Anomaly Detection Engine
Uses Isolation Forest to detect abnormal passenger surges, unexpected entry/exit
flow imbalances, sensor faults, and overcrowding anomalies across stations.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple


class TransitAnomalyDetector:
    """Isolation Forest anomaly detection for metro & bus station crowd dynamics."""

    ANOMALY_FEATURES = [
        "passenger_count",
        "occupancy_percentage",
        "passenger_entries",
        "passenger_exits",
        "passenger_flow",
        "service_delay",
        "train_arrival_frequency",
    ]

    def __init__(self, contamination: float = 0.025, random_state: int = 42):
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import RobustScaler

        self.contamination = contamination
        self.random_state = random_state
        self.scaler = RobustScaler()
        self.model = IsolationForest(
            n_estimators=120,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1
        )
        self.is_fitted = False

    def fit(self, df: pd.DataFrame) -> "TransitAnomalyDetector":
        """Fits scaler and Isolation Forest on normal operational baseline."""
        data = df.copy()
        if "passenger_flow" not in data.columns:
            data["passenger_flow"] = data.get("passenger_entries", 0) - data.get("passenger_exits", 0)

        X = data[self.ANOMALY_FEATURES].fillna(0)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.is_fitted = True
        return self

    def predict_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Scores input records, returning anomaly flags, continuous severity scores,
        and rule-based explanation strings.
        """
        data = df.copy()
        if "passenger_flow" not in data.columns:
            data["passenger_flow"] = data.get("passenger_entries", 0) - data.get("passenger_exits", 0)

        X = data[self.ANOMALY_FEATURES].fillna(0)
        X_scaled = self.scaler.transform(X)

        raw_preds = self.model.predict(X_scaled)  # -1 for outlier, 1 for inlier
        scores = self.model.decision_function(X_scaled)  # lower = more abnormal

        # Normalize score to 0 (normal) to 1 (highly anomalous)
        # decision_function typically ranges from -0.3 to +0.25
        norm_scores = np.clip(1.0 - (scores - (-0.25)) / (0.25 - (-0.25)), 0.0, 1.0).round(3)

        data["is_anomaly"] = (raw_preds == -1).astype(int)
        data["anomaly_score"] = norm_scores
        data["anomaly_explanation"] = [
            self._explain_anomaly(row, is_anom)
            for (_, row), is_anom in zip(data.iterrows(), data["is_anomaly"])
        ]
        return data

    def _explain_anomaly(self, row: pd.Series, is_anom: int) -> str:
        """Generates domain-grounded explanation for detected anomaly."""
        if is_anom == 0:
            return "Normal operating pattern"

        occ = row.get("occupancy_percentage", 0)
        delay = row.get("service_delay", 0)
        flow = row.get("passenger_flow", 0)
        entries = row.get("passenger_entries", 0)
        exits = row.get("passenger_exits", 0)
        count = row.get("passenger_count", 0)

        reasons = []
        if occ >= 85.0:
            reasons.append(f"Critical overcrowding ({occ:.1f}% capacity)")
        elif occ >= 75.0:
            reasons.append(f"Elevated crowd concentration ({occ:.1f}% capacity)")

        if delay >= 12.0:
            reasons.append(f"Major service delay ({delay:.0f} min hold)")
        elif delay >= 5.0:
            reasons.append(f"Train headway disruption ({delay:.0f} min delay)")

        if flow > 120:
            reasons.append(f"Unprecedented inbound passenger surge (+{int(flow)} net flow/min)")
        elif flow < -120:
            reasons.append(f"Mass evacuation / rapid exit discharge ({int(flow)} net flow/min)")

        if count < 15 and row.get("hour_of_day", 12) in range(8, 20):
            reasons.append("Abnormally low daytime throughput (possible turnstile or sensor failure)")

        if not reasons:
            reasons.append("Multivariate deviation from historical circadian baseline")

        return "; ".join(reasons)

    def save(self, model_path: str = "artifacts/anomaly_isolation_forest.joblib", meta_path: str = "artifacts/anomaly_metadata.json"):
        """Saves fitted models and metadata."""
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump({"scaler": self.scaler, "model": self.model}, model_path)
        metadata = {
            "model_type": "IsolationForest",
            "contamination": self.contamination,
            "features": self.ANOMALY_FEATURES,
            "created_at": pd.Timestamp.now().isoformat(),
        }
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"Anomaly detector saved to {model_path} and {meta_path}")

    @classmethod
    def load(cls, model_path: str = "artifacts/anomaly_isolation_forest.joblib") -> "TransitAnomalyDetector":
        """Loads serialized anomaly detection pipeline."""
        detector = cls()
        bundle = joblib.load(model_path)
        detector.scaler = bundle["scaler"]
        detector.model = bundle["model"]
        detector.is_fitted = True
        return detector
