"""
TransitPulse AI - Machine Learning Model Training Engine
Trains, tunes, and rigorously evaluates Baseline, Random Forest, and XGBoost models
across multiple forecast horizons (15m, 30m, 45m, 60m, 90m) using chronological splits.
"""

import os
import time
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
import xgboost as xgb

from ml.feature_engineering import create_time_series_features, FEATURE_COLUMNS
from ml.anomaly_detection import TransitAnomalyDetector


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculates Mean Absolute Percentage Error with safe floor."""
    y_t = np.maximum(y_true, 1.0)
    return float(np.mean(np.abs((y_true - y_pred) / y_t)) * 100.0)


class HistoricalAverageBaseline:
    """Historical mean baseline grouped by station, hour_of_day, and is_weekend."""

    def __init__(self):
        self.lookup: Dict[Tuple[str, int, int], float] = {}
        self.global_mean: float = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series):
        df = X.copy()
        df["target"] = y.values
        grouped = df.groupby(["station_id", "hour_of_day", "weekend_indicator"])["target"].mean()
        self.lookup = grouped.to_dict()
        self.global_mean = float(y.mean())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = []
        for _, row in X.iterrows():
            key = (row["station_id"], int(row["hour_of_day"]), int(row["weekend_indicator"]))
            preds.append(self.lookup.get(key, self.global_mean))
        return np.array(preds)


class PersistenceBaseline:
    """Persistence baseline: projects current lag count forward."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["lag_5m"].values


def train_and_evaluate_all(
    data_path: str = "data/processed/historical_passenger_data_cleaned.parquet",
    horizons: list = [15, 30, 45, 60, 90],
    artifacts_dir: str = "artifacts"
) -> Dict[str, Any]:
    """
    Complete pipeline to train, benchmark, and persist ML models and evaluation metrics.
    """
    os.makedirs(artifacts_dir, exist_ok=True)
    print(f"Loading preprocessed dataset from {data_path}...")
    if data_path.endswith(".parquet"):
        df_clean = pd.read_parquet(data_path)
    else:
        df_clean = pd.read_csv(data_path)

    print("Generating time-series lag and rolling features...")
    df_feat = create_time_series_features(df_clean)

    # Chronological Split: 70% Train, 15% Validation, 15% Test
    timestamps = df_feat["timestamp"].sort_values().drop_duplicates().values
    n_ts = len(timestamps)
    train_end = timestamps[int(n_ts * 0.70)]
    val_end = timestamps[int(n_ts * 0.85)]

    train_mask = df_feat["timestamp"] <= train_end
    val_mask = (df_feat["timestamp"] > train_end) & (df_feat["timestamp"] <= val_end)
    test_mask = df_feat["timestamp"] > val_end

    df_train = df_feat[train_mask].copy()
    df_val = df_feat[val_mask].copy()
    df_test = df_feat[test_mask].copy()

    print(f"Dataset Split (Chronological):")
    print(f"  Train:      {len(df_train):,} rows ({df_train['timestamp'].min()} to {df_train['timestamp'].max()})")
    print(f"  Validation: {len(df_val):,} rows ({df_val['timestamp'].min()} to {df_val['timestamp'].max()})")
    print(f"  Test:       {len(df_test):,} rows ({df_test['timestamp'].min()} to {df_test['timestamp'].max()})")

    # Fit Anomaly Detector on Train split
    print("\nTraining Anomaly Detection Isolation Forest...")
    anomaly_detector = TransitAnomalyDetector(contamination=0.02)
    anomaly_detector.fit(df_train)
    anomaly_detector.save(
        model_path=os.path.join(artifacts_dir, "anomaly_isolation_forest.joblib"),
        meta_path=os.path.join(artifacts_dir, "anomaly_metadata.json")
    )

    # Model evaluation storage
    metrics_summary = {
        "dataset_info": {
            "total_rows": len(df_feat),
            "train_rows": len(df_train),
            "val_rows": len(df_val),
            "test_rows": len(df_test),
            "stations_evaluated": sorted(list(df_feat["station_name"].unique())),
            "evaluation_type": "Synthetic reproducible benchmark dataset",
            "evaluated_at": pd.Timestamp.now().isoformat()
        },
        "horizons": {},
        "comparison_30m": {}
    }

    trained_models = {}
    feature_importances = {}

    X_train = df_train[FEATURE_COLUMNS]
    X_val = df_val[FEATURE_COLUMNS]
    X_test = df_test[FEATURE_COLUMNS]

    # Save feature names
    with open(os.path.join(artifacts_dir, "feature_names.json"), "w") as f:
        json.dump(FEATURE_COLUMNS, f, indent=2)

    # 1. Comprehensive multi-model benchmark on Primary Horizon: 30 minutes
    target_col_30 = "target_30m"
    y_train_30 = df_train[target_col_30]
    y_val_30 = df_val[target_col_30]
    y_test_30 = df_test[target_col_30]

    # Filter any trailing NaNs from future targets
    valid_train = ~y_train_30.isna()
    valid_val = ~y_val_30.isna()
    valid_test = ~y_test_30.isna()

    X_tr_30 = X_train[valid_train]
    y_tr_30 = y_train_30[valid_train]
    X_va_30 = X_val[valid_val]
    y_va_30 = y_val_30[valid_val]
    X_te_30 = X_test[valid_test]
    y_te_30 = y_test_30[valid_test]

    print("\n--- Evaluating Models on Primary 30-Minute Horizon ---")

    # (A) Persistence Baseline
    p_base = PersistenceBaseline()
    t0 = time.time()
    preds_p_test = p_base.predict(X_te_30)
    p_latency = (time.time() - t0) * 1000.0 / len(X_te_30)
    metrics_summary["comparison_30m"]["Persistence"] = {
        "MAE": round(float(mean_absolute_error(y_te_30, preds_p_test)), 2),
        "RMSE": round(float(root_mean_squared_error(y_te_30, preds_p_test)), 2),
        "R2": round(float(r2_score(y_te_30, preds_p_test)), 4),
        "MAPE": round(calculate_mape(y_te_30.values, preds_p_test), 2),
        "train_time_sec": 0.0,
        "latency_ms_per_sample": round(p_latency, 4)
    }

    # (B) Historical Average Baseline
    h_base = HistoricalAverageBaseline()
    t0 = time.time()
    h_base.fit(df_train[valid_train], y_tr_30)
    h_train_time = time.time() - t0
    t0 = time.time()
    preds_h_test = h_base.predict(df_test[valid_test])
    h_latency = (time.time() - t0) * 1000.0 / len(X_te_30)
    metrics_summary["comparison_30m"]["Historical_Average"] = {
        "MAE": round(float(mean_absolute_error(y_te_30, preds_h_test)), 2),
        "RMSE": round(float(root_mean_squared_error(y_te_30, preds_h_test)), 2),
        "R2": round(float(r2_score(y_te_30, preds_h_test)), 4),
        "MAPE": round(calculate_mape(y_te_30.values, preds_h_test), 2),
        "train_time_sec": round(h_train_time, 2),
        "latency_ms_per_sample": round(h_latency, 4)
    }

    # (C) Random Forest Regressor
    print("Training Random Forest Regressor...")
    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=14,
        min_samples_split=6,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    )
    t0 = time.time()
    rf_model.fit(X_tr_30, y_tr_30)
    rf_train_time = time.time() - t0

    t0 = time.time()
    preds_rf_test = rf_model.predict(X_te_30)
    rf_latency = (time.time() - t0) * 1000.0 / len(X_te_30)

    metrics_summary["comparison_30m"]["Random_Forest"] = {
        "MAE": round(float(mean_absolute_error(y_te_30, preds_rf_test)), 2),
        "RMSE": round(float(root_mean_squared_error(y_te_30, preds_rf_test)), 2),
        "R2": round(float(r2_score(y_te_30, preds_rf_test)), 4),
        "MAPE": round(calculate_mape(y_te_30.values, preds_rf_test), 2),
        "train_time_sec": round(rf_train_time, 2),
        "latency_ms_per_sample": round(rf_latency, 4)
    }
    trained_models["rf_30m"] = rf_model

    # (D) XGBoost Regressor
    print("Training XGBoost Regressor...")
    xgb_model = xgb.XGBRegressor(
        n_estimators=160,
        max_depth=6,
        learning_rate=0.07,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=-1
    )
    t0 = time.time()
    xgb_model.fit(X_tr_30, y_tr_30)
    xgb_train_time = time.time() - t0

    t0 = time.time()
    preds_xgb_test = xgb_model.predict(X_te_30)
    xgb_latency = (time.time() - t0) * 1000.0 / len(X_te_30)

    metrics_summary["comparison_30m"]["XGBoost"] = {
        "MAE": round(float(mean_absolute_error(y_te_30, preds_xgb_test)), 2),
        "RMSE": round(float(root_mean_squared_error(y_te_30, preds_xgb_test)), 2),
        "R2": round(float(r2_score(y_te_30, preds_xgb_test)), 4),
        "MAPE": round(calculate_mape(y_te_30.values, preds_xgb_test), 2),
        "train_time_sec": round(xgb_train_time, 2),
        "latency_ms_per_sample": round(xgb_latency, 4)
    }
    trained_models["xgb_30m"] = xgb_model

    # Feature Importance
    importances = xgb_model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    feature_importances["XGBoost"] = [
        {"feature": FEATURE_COLUMNS[i], "importance": round(float(importances[i]), 4)}
        for i in sorted_idx
    ]

    print("\nBenchmark Results on 30m Horizon:")
    for model_name, m in metrics_summary["comparison_30m"].items():
        print(f"  {model_name:<20} | MAE: {m['MAE']:>6.2f} | RMSE: {m['RMSE']:>6.2f} | R2: {m['R2']:>6.4f} | MAPE: {m['MAPE']:>5.2f}% | Latency: {m['latency_ms_per_sample']:.3f} ms")

    # 2. Multi-Horizon Training with Best Model Architecture (XGBoost)
    print("\n--- Training Multi-Horizon Models (15m, 30m, 45m, 60m, 90m) ---")
    horizon_models = {}
    for h in horizons:
        target_col = f"target_{h}m"
        y_tr_h = df_train[target_col].dropna()
        X_tr_h = X_train.loc[y_tr_h.index]
        y_te_h = df_test[target_col].dropna()
        X_te_h = X_test.loc[y_te_h.index]

        h_model = xgb.XGBRegressor(
            n_estimators=140,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            random_state=42,
            n_jobs=-1
        )
        h_model.fit(X_tr_h, y_tr_h)
        preds_h = h_model.predict(X_te_h)

        h_mae = float(mean_absolute_error(y_te_h, preds_h))
        h_rmse = float(root_mean_squared_error(y_te_h, preds_h))
        h_r2 = float(r2_score(y_te_h, preds_h))
        h_mape = calculate_mape(y_te_h.values, preds_h)

        metrics_summary["horizons"][f"{h}m"] = {
            "MAE": round(h_mae, 2),
            "RMSE": round(h_rmse, 2),
            "R2": round(h_r2, 4),
            "MAPE": round(h_mape, 2)
        }
        horizon_models[f"xgb_{h}m"] = h_model
        print(f"  Horizon {h:>2}m | MAE: {h_mae:>6.2f} | RMSE: {h_rmse:>6.2f} | R2: {h_r2:>6.4f} | MAPE: {h_mape:>5.2f}%")

    # Save artifacts
    print(f"\nPersisting trained models to {artifacts_dir}...")
    joblib.dump(horizon_models, os.path.join(artifacts_dir, "forecaster_xgb_horizons.joblib"))
    joblib.dump(xgb_model, os.path.join(artifacts_dir, "forecaster_xgb.joblib"))
    joblib.dump(rf_model, os.path.join(artifacts_dir, "forecaster_rf.joblib"))

    with open(os.path.join(artifacts_dir, "evaluation_metrics.json"), "w") as f:
        json.dump(metrics_summary, f, indent=2)

    with open(os.path.join(artifacts_dir, "feature_importance.json"), "w") as f:
        json.dump(feature_importances, f, indent=2)

    metadata = {
        "model_version": "v2.4-Production",
        "primary_model": "XGBoost Regressor",
        "supported_horizons_min": horizons,
        "feature_count": len(FEATURE_COLUMNS),
        "trained_date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "best_test_r2_30m": metrics_summary["comparison_30m"]["XGBoost"]["R2"],
        "best_test_mae_30m": metrics_summary["comparison_30m"]["XGBoost"]["MAE"],
    }
    with open(os.path.join(artifacts_dir, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("All models, metadata, and evaluation metrics saved successfully.")
    return metrics_summary


if __name__ == "__main__":
    train_and_evaluate_all()
