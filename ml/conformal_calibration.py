"""
TransitPulse AI - Split-Conformal Prediction Calibration
Computes empirical nonconformity residual quantiles (80%, 90%, 95%) on the chronological
validation split for each forecast horizon and verifies empirical coverage on the test split.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any

from ml.feature_engineering import create_time_series_features, FEATURE_COLUMNS


def compute_conformal_residuals(
    data_path: str = "data/processed/historical_passenger_data_cleaned.parquet",
    artifacts_dir: str = "artifacts",
    horizons: list = [15, 30, 45, 60, 90],
) -> Dict[str, Any]:
    """
    Calibrates split-conformal prediction intervals using the chronological validation split
    and measures out-of-sample empirical coverage on the chronological test split.
    """
    if not os.path.exists(data_path):
        csv_fallback = data_path.replace(".parquet", ".csv")
        if os.path.exists(csv_fallback):
            data_path = csv_fallback
        else:
            raise FileNotFoundError(f"Dataset not found at {data_path}")

    df_clean = pd.read_parquet(data_path) if data_path.endswith(".parquet") else pd.read_csv(data_path)
    df_feat = create_time_series_features(df_clean)

    timestamps = df_feat["timestamp"].sort_values().drop_duplicates().values
    n_ts = len(timestamps)
    train_end = timestamps[int(n_ts * 0.70)]
    val_end = timestamps[int(n_ts * 0.85)]

    df_val = df_feat[(df_feat["timestamp"] > train_end) & (df_feat["timestamp"] <= val_end)].copy()
    df_test = df_feat[df_feat["timestamp"] > val_end].copy()

    xgb_path = os.path.join(artifacts_dir, "forecaster_xgb_horizons.joblib")
    rf_path = os.path.join(artifacts_dir, "forecaster_rf.joblib")
    models_xgb = joblib.load(xgb_path) if os.path.exists(xgb_path) else {}
    model_rf = joblib.load(rf_path) if os.path.exists(rf_path) else None

    feat_path = os.path.join(artifacts_dir, "feature_names.json")
    feature_cols = FEATURE_COLUMNS
    if os.path.exists(feat_path):
        with open(feat_path, "r") as f:
            feature_cols = json.load(f)

    result: Dict[str, Any] = {
        "method": "Split-Conformal Absolute Residual Quantiles (Chronological Validation Holdout)",
        "calibration_samples": int(len(df_val)),
        "test_samples": int(len(df_test)),
        "calibrated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "horizons": {},
    }

    for h in horizons:
        target_col = f"target_{h}m"
        model_key = f"xgb_{h}m"
        if model_key not in models_xgb or target_col not in df_val.columns:
            continue

        val_sub = df_val.dropna(subset=[target_col])
        test_sub = df_test.dropna(subset=[target_col])
        if val_sub.empty or test_sub.empty:
            continue

        model = models_xgb[model_key]
        X_val = val_sub[feature_cols].fillna(0)
        y_val = val_sub[target_col].values
        preds_val = model.predict(X_val)
        residuals = np.abs(y_val - preds_val)

        n_cal = len(residuals)
        # Finite-sample split-conformal quantile: ceil((n+1)*(1-alpha))/n
        def conformal_q(alpha: float) -> float:
            level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
            return float(np.quantile(residuals, level, method="higher"))

        q80 = conformal_q(0.20)
        q90 = conformal_q(0.10)
        q95 = conformal_q(0.05)

        # Out-of-sample test coverage verification
        X_test = test_sub[feature_cols].fillna(0)
        y_test = test_sub[target_col].values
        preds_test = model.predict(X_test)
        test_res = np.abs(y_test - preds_test)

        cov_80 = float(np.mean(test_res <= q80) * 100.0)
        cov_90 = float(np.mean(test_res <= q90) * 100.0)
        cov_95 = float(np.mean(test_res <= q95) * 100.0)

        # Quantile distribution summary for diagnostics
        result["horizons"][f"{h}m"] = {
            "horizon_minutes": h,
            "q80": round(q80, 2),
            "q90": round(q90, 2),
            "q95": round(q95, 2),
            "median_abs_error": round(float(np.median(residuals)), 2),
            "empirical_coverage_80_pct": round(cov_80, 2),
            "empirical_coverage_90_pct": round(cov_90, 2),
            "empirical_coverage_95_pct": round(cov_95, 2),
            "residual_p99": round(float(np.quantile(residuals, 0.99)), 2),
        }

    # Also calibrate Random Forest 30m if available
    if model_rf is not None and "target_30m" in df_val.columns:
        val_sub = df_val.dropna(subset=["target_30m"])
        test_sub = df_test.dropna(subset=["target_30m"])
        if not val_sub.empty and not test_sub.empty:
            res_rf = np.abs(val_sub["target_30m"].values - model_rf.predict(val_sub[feature_cols].fillna(0)))
            n_rf = len(res_rf)
            q95_rf = float(np.quantile(res_rf, min(1.0, np.ceil((n_rf + 1) * 0.95) / n_rf), method="higher"))
            q80_rf = float(np.quantile(res_rf, min(1.0, np.ceil((n_rf + 1) * 0.80) / n_rf), method="higher"))
            test_res_rf = np.abs(test_sub["target_30m"].values - model_rf.predict(test_sub[feature_cols].fillna(0)))
            result["random_forest_30m"] = {
                "q80": round(q80_rf, 2),
                "q95": round(q95_rf, 2),
                "empirical_coverage_95_pct": round(float(np.mean(test_res_rf <= q95_rf) * 100.0), 2),
            }

    out_path = os.path.join(artifacts_dir, "conformal_residuals.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    summary = compute_conformal_residuals()
    print(json.dumps(summary, indent=2))
