"""
TransitPulse AI - Time-Series Feature Engineering
Creates causal, non-leaking lag features, rolling statistics, cyclical temporal
encodings, and flow momentum indicators for multi-station crowd prediction.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encodes continuous periodic temporal signals using sine and cosine."""
    df_feat = df.copy()
    hour = df_feat["hour_of_day"] + df_feat["timestamp"].dt.minute / 60.0
    dow = df_feat["day_of_week"]

    df_feat["sin_hour"] = np.sin(2 * np.pi * hour / 24.0)
    df_feat["cos_hour"] = np.cos(2 * np.pi * hour / 24.0)
    df_feat["sin_dow"] = np.sin(2 * np.pi * dow / 7.0)
    df_feat["cos_dow"] = np.cos(2 * np.pi * dow / 7.0)
    return df_feat


def create_time_series_features(
    df: pd.DataFrame,
    lags: List[int] = [1, 2, 3, 6, 12],  # 5m, 10m, 15m, 30m, 60m
    rolling_windows: List[int] = [3, 6, 12],
    target_horizons: List[int] = [3, 6, 9, 12, 18],  # 15m, 30m, 45m, 60m, 90m
) -> pd.DataFrame:
    """
    Constructs station-grouped lag and rolling metrics without future lookahead.
    
    Parameters:
        df: Cleaned dataframe with timestamp, station_id, passenger_count, etc.
        lags: Steps back for lag features (1 step = 5 min)
        rolling_windows: Window sizes for rolling mean and std
        target_horizons: Steps forward for multi-horizon forecast targets
    """
    df_feat = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df_feat["timestamp"]):
        df_feat["timestamp"] = pd.to_datetime(df_feat["timestamp"])

    df_feat = df_feat.sort_values(by=["station_id", "timestamp"]).reset_index(drop=True)

    # 1. Cyclical time encoding
    df_feat = add_cyclical_features(df_feat)

    # 2. Net passenger flow momentum
    if "passenger_entries" in df_feat.columns and "passenger_exits" in df_feat.columns:
        df_feat["passenger_flow"] = df_feat["passenger_entries"] - df_feat["passenger_exits"]
    else:
        df_feat["passenger_flow"] = 0

    # 3. Categorical encoding for weather
    weather_map = {"Clear": 0, "Overcast": 1, "Fog": 2, "Rain": 3, "Heavy Rain": 4}
    df_feat["weather_code"] = df_feat["weather_conditions"].map(lambda x: weather_map.get(x, 0))

    # 4. Lag features per station
    for lag in lags:
        df_feat[f"lag_{lag * 5}m"] = df_feat.groupby("station_id")["passenger_count"].shift(lag)

    # 5. Rolling statistics per station (using lag_1 to strictly prevent current leakage)
    for w in rolling_windows:
        rolling_grp = df_feat.groupby("station_id")["passenger_count"].shift(1)
        df_feat[f"rolling_mean_{w * 5}m"] = (
            df_feat.groupby("station_id")["passenger_count"]
            .shift(1)
            .groupby(df_feat["station_id"])
            .rolling(w, min_periods=1)
            .mean()
            .reset_index(drop=True)
        )
        df_feat[f"rolling_std_{w * 5}m"] = (
            df_feat.groupby("station_id")["passenger_count"]
            .shift(1)
            .groupby(df_feat["station_id"])
            .rolling(w, min_periods=1)
            .std()
            .reset_index(drop=True)
            .fillna(0.0)
        )

    # 6. Trend acceleration: difference between short and long rolling mean
    df_feat["flow_trend_short"] = df_feat["lag_5m"] - df_feat["lag_15m"]
    df_feat["occupancy_ratio"] = df_feat["lag_5m"] / df_feat["station_capacity"].replace(0, 1)

    # 7. Create Target horizons (shift backward in future for training)
    for h in target_horizons:
        df_feat[f"target_{h * 5}m"] = df_feat.groupby("station_id")["passenger_count"].shift(-h)

    # Drop early warm-up rows containing NaNs from lagging
    max_lag = max(lags)
    df_feat = df_feat.dropna(subset=[f"lag_{max_lag * 5}m"]).reset_index(drop=True)
    return df_feat


FEATURE_COLUMNS = [
    "station_capacity",
    "hour_of_day",
    "day_of_week",
    "weekend_indicator",
    "peak_hour_indicator",
    "holiday_indicator",
    "special_event_indicator",
    "temperature",
    "rainfall",
    "train_arrival_frequency",
    "service_delay",
    "passenger_flow",
    "weather_code",
    "sin_hour",
    "cos_hour",
    "sin_dow",
    "cos_dow",
    "lag_5m",
    "lag_10m",
    "lag_15m",
    "lag_30m",
    "lag_60m",
    "rolling_mean_15m",
    "rolling_std_15m",
    "rolling_mean_30m",
    "rolling_std_30m",
    "rolling_mean_60m",
    "rolling_std_60m",
    "flow_trend_short",
    "occupancy_ratio",
]
