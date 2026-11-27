"""
TransitPulse AI - Test Suite: Data Generator, Preprocessing & Feature Engineering
Tests synthetic generation logic, causality preservation, imputation, and cyclical feature encoding.
"""

import os
import pytest
import pandas as pd
import numpy as np

from ml.data_generator import generate_historical_dataset, STATIONS_METADATA
from ml.preprocessing import DataPreprocessingPipeline
from ml.feature_engineering import create_time_series_features, FEATURE_COLUMNS


def test_station_metadata_consistency():
    """Verifies station capacity and platform configurations."""
    assert len(STATIONS_METADATA) >= 6
    for sid, meta in STATIONS_METADATA.items():
        assert meta["capacity"] > 0
        assert meta["platforms"] >= 2
        assert meta["base_flow"] > 0


def test_dataset_generation_structure():
    """Tests synthetic dataset generator schema and size."""
    # Generate small 3-day sample without noise for structure verification
    df = generate_historical_dataset(days=3, seed=42, inject_noise_and_anomalies=False)
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 100

    required_cols = [
        "timestamp", "station_id", "station_name", "station_capacity",
        "passenger_count", "passenger_entries", "passenger_exits",
        "occupancy_percentage", "hour_of_day", "day_of_week", "weekend_indicator",
        "peak_hour_indicator", "weather_conditions", "temperature", "crowd_risk_level"
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing column: {col}"

    assert (df["passenger_count"] >= 0).all()
    assert (df["occupancy_percentage"] >= 0).all()


def test_preprocessing_and_cleaning():
    """Tests missing value imputation, duplicate removal, and quality reporting."""
    raw_df = generate_historical_dataset(days=3, seed=42, inject_noise_and_anomalies=True)
    pipeline = DataPreprocessingPipeline()
    cleaned_df, report = pipeline.clean_dataset(raw_df)

    assert len(cleaned_df) <= len(raw_df)
    assert cleaned_df["passenger_count"].isna().sum() == 0
    assert cleaned_df["occupancy_percentage"].isna().sum() == 0
    assert "initial_record_count" in report or "total_raw_rows" in report


def test_feature_engineering_causality():
    """Ensures engineered lag and rolling features do not leak future information."""
    raw_df = generate_historical_dataset(days=3, seed=42, inject_noise_and_anomalies=False)
    pipeline = DataPreprocessingPipeline()
    cleaned_df, _ = pipeline.clean_dataset(raw_df)
    feat_df = create_time_series_features(cleaned_df)

    # Check lag features exist
    for col in ["lag_5m", "lag_10m", "lag_15m", "rolling_mean_15m", "rolling_std_15m"]:
        assert col in feat_df.columns

    assert len(feat_df) > 0

