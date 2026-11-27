"""
TransitPulse AI - Historical Passenger Dataset Generator
Synthesizes reproducible, realistic 90-day time-series passenger flow data
at 5-minute intervals across multi-station transit network.

Features realistic circadian peaks, weekday/weekend splits, weather disruptions,
special event surges, sensor edge cases, and synthetic labeling.
"""

import os
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

STATIONS_METADATA = {
    "STN_001": {
        "name": "Central Interchange",
        "capacity": 1800,
        "base_flow": 1180,
        "zone": "CBD",
        "platforms": 6,
        "peak_multiplier": 1.45,
        "weekend_multiplier": 0.65,
    },
    "STN_002": {
        "name": "Tech Park",
        "capacity": 1200,
        "base_flow": 790,
        "zone": "East",
        "platforms": 4,
        "peak_multiplier": 1.60,
        "weekend_multiplier": 0.35,
    },
    "STN_003": {
        "name": "City Market",
        "capacity": 950,
        "base_flow": 720,
        "zone": "South",
        "platforms": 3,
        "peak_multiplier": 1.15,
        "weekend_multiplier": 1.35,
    },
    "STN_004": {
        "name": "University Road",
        "capacity": 850,
        "base_flow": 410,
        "zone": "North",
        "platforms": 3,
        "peak_multiplier": 1.25,
        "weekend_multiplier": 0.50,
    },
    "STN_005": {
        "name": "Airport Terminal",
        "capacity": 1500,
        "base_flow": 620,
        "zone": "Airport",
        "platforms": 5,
        "peak_multiplier": 1.10,
        "weekend_multiplier": 1.20,
    },
    "STN_006": {
        "name": "Riverfront",
        "capacity": 700,
        "base_flow": 260,
        "zone": "West",
        "platforms": 2,
        "peak_multiplier": 0.95,
        "weekend_multiplier": 1.55,
    },
}

HOLIDAYS_DAYS_OFFSET = [12, 26, 45, 68, 82]  # National/Regional holidays in simulated window
EVENT_DAYS_STATIONS = [
    (14, "STN_001", "Tech Summit Expo"),
    (28, "STN_003", "Cultural Street Festival"),
    (42, "STN_002", "Developer Hackathon"),
    (56, "STN_006", "Riverfront Marathon"),
    (70, "STN_001", "Championship Football Match"),
    (84, "STN_005", "Airshow Global Transit"),
]


def calculate_circadian_factor(hour: float, is_weekend: bool, peak_mult: float, w_mult: float) -> float:
    """Calculates diurnal traffic intensity curve."""
    if is_weekend:
        # Smoother afternoon bulge on weekends
        base = 0.35 + 0.55 * np.exp(-((hour - 15.0) ** 2) / 28.0) + 0.30 * np.exp(-((hour - 19.5) ** 2) / 18.0)
        return float(base * w_mult)

    # Weekday twin peaks: morning rush (8:00 - 10:00) and evening rush (17:30 - 20:00)
    morning_rush = np.exp(-((hour - 8.75) ** 2) / 2.8) * (peak_mult - 0.7)
    evening_rush = np.exp(-((hour - 18.5) ** 2) / 3.4) * (peak_mult - 0.6)
    midday = 0.45 * np.exp(-((hour - 13.5) ** 2) / 12.0)
    night_trough = 0.12 if (hour < 5.0 or hour >= 23.5) else 0.28
    
    factor = night_trough + morning_rush + evening_rush + midday
    return float(max(0.08, factor))


def generate_historical_dataset(
    days: int = 90,
    interval_minutes: int = 5,
    seed: int = 42,
    inject_noise_and_anomalies: bool = True
) -> pd.DataFrame:
    """
    Generates high-fidelity time-series dataset.
    
    Parameters:
        days: Total history span in days (default 90)
        interval_minutes: Sensor observation cadence (default 5 min)
        seed: Random seed for exact reproducibility
        inject_noise_and_anomalies: Inject small sensor gaps and duplicates for data cleaning verification
    """
    rng = np.random.default_rng(seed)
    end_time = datetime.now().replace(minute=0, second=0, microsecond=0)
    start_time = end_time - timedelta(days=days)
    
    # Generate timestamp grid
    timestamps = pd.date_range(start=start_time, end=end_time, freq=f"{interval_minutes}min")
    total_steps = len(timestamps)

    rows = []

    # Pre-generate weather scenario per day
    daily_weather = {}
    for d in range(days + 2):
        w_prob = rng.random()
        if w_prob < 0.60:
            condition = "Clear"
            rain = 0.0
            temp = float(rng.uniform(22.0, 34.0))
        elif w_prob < 0.82:
            condition = "Overcast"
            rain = float(rng.uniform(0.1, 4.5))
            temp = float(rng.uniform(20.0, 28.0))
        elif w_prob < 0.94:
            condition = "Rain"
            rain = float(rng.uniform(5.0, 22.0))
            temp = float(rng.uniform(19.0, 25.0))
        else:
            condition = "Heavy Rain"
            rain = float(rng.uniform(25.0, 65.0))
            temp = float(rng.uniform(18.0, 23.0))
        daily_weather[d] = {"condition": condition, "rainfall": rain, "temperature": temp}

    for stn_id, meta in STATIONS_METADATA.items():
        cap = meta["capacity"]
        base_f = meta["base_flow"]
        p_mult = meta["peak_multiplier"]
        w_mult = meta["weekend_multiplier"]

        for ts in timestamps:
            day_offset = (ts - start_time).days
            hour_float = ts.hour + ts.minute / 60.0
            dow = ts.dayofweek
            is_weekend = int(dow >= 5)
            is_holiday = int(day_offset in HOLIDAYS_DAYS_OFFSET)
            is_peak = int((7.5 <= hour_float <= 10.5) or (17.0 <= hour_float <= 20.5)) if not is_weekend else 0

            # Weather
            weather = daily_weather.get(day_offset, {"condition": "Clear", "rainfall": 0.0, "temperature": 27.0})
            cond = weather["condition"]
            rainfall = weather["rainfall"]
            temperature = round(weather["temperature"] + rng.normal(0, 0.6), 1)

            # Special events
            is_event = 0
            for ev_day, ev_stn, ev_name in EVENT_DAYS_STATIONS:
                if day_offset == ev_day and stn_id == ev_stn and (16.0 <= hour_float <= 22.0):
                    is_event = 1
                    break

            # Diurnal factor
            diurnal = calculate_circadian_factor(
                hour_float,
                bool(is_weekend or is_holiday),
                p_mult,
                w_mult
            )

            # Weather impact: rain causes platform dwell and wait times to swell
            weather_mult = 1.0
            if cond == "Rain":
                weather_mult = 1.12
            elif cond == "Heavy Rain":
                weather_mult = 1.28

            event_mult = 1.35 if is_event else 1.0

            # Frequency & delay
            base_train_freq = 4.0 if is_peak else 8.0
            service_delay = 0.0
            if cond == "Heavy Rain":
                service_delay = float(np.clip(rng.exponential(6.0), 0.0, 30.0))
                train_freq = base_train_freq + service_delay * 0.4
            elif rng.random() < 0.04:  # Occasional technical signal glitch
                service_delay = float(rng.uniform(3.0, 15.0))
                train_freq = base_train_freq + service_delay * 0.3
            else:
                train_freq = base_train_freq + rng.uniform(-0.5, 0.5)

            # Passenger Count calculation
            mean_count = base_f * diurnal * weather_mult * event_mult
            # Add dynamic delay crowding: longer wait times = more people waiting on platform
            if service_delay > 0:
                mean_count += (service_delay * 28.0)

            # Stochastic variation
            noise = rng.normal(1.0, 0.04)
            passenger_count = int(np.clip(mean_count * noise, 12, cap * 1.18))

            # Entry / Exit flow
            # In morning rush, CBD/Tech Park have high entries or exits depending on direction
            if 7.0 <= hour_float <= 10.0:
                entry_rate = 0.09 if stn_id not in ["STN_001", "STN_002"] else 0.04
                exit_rate = 0.04 if stn_id not in ["STN_001", "STN_002"] else 0.10
            elif 17.0 <= hour_float <= 20.0:
                entry_rate = 0.05 if stn_id not in ["STN_001", "STN_002"] else 0.11
                exit_rate = 0.09 if stn_id not in ["STN_001", "STN_002"] else 0.04
            else:
                entry_rate = 0.065
                exit_rate = 0.062

            entries = int(max(0, rng.normal(passenger_count * entry_rate, 8)))
            exits = int(max(0, rng.normal(passenger_count * exit_rate, 7)))
            occupancy = round((passenger_count / cap) * 100.0, 2)

            # Crowd risk level classification
            if occupancy < 60.0:
                risk = "Normal"
            elif occupancy < 75.0:
                risk = "Moderate"
            elif occupancy < 85.0:
                risk = "High"
            else:
                risk = "Critical"

            rows.append({
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "station_id": stn_id,
                "station_name": meta["name"],
                "station_capacity": cap,
                "passenger_count": passenger_count,
                "passenger_entries": entries,
                "passenger_exits": exits,
                "occupancy_percentage": occupancy,
                "hour_of_day": ts.hour,
                "day_of_week": dow,
                "weekend_indicator": is_weekend,
                "peak_hour_indicator": is_peak,
                "holiday_indicator": is_holiday,
                "weather_conditions": cond,
                "temperature": temperature,
                "rainfall": round(rainfall, 1),
                "special_event_indicator": is_event,
                "train_arrival_frequency": round(train_freq, 1),
                "service_delay": round(service_delay, 1),
                "crowd_risk_level": risk,
                "data_source": "Simulated_Sensor_IoT_V2",
                "is_synthetic": True
            })

    df = pd.DataFrame(rows)

    if inject_noise_and_anomalies:
        # 1. Inject slight missing values (< 0.25%) to exercise data cleaning pipeline
        mask_nan_count = rng.random(len(df)) < 0.0015
        df.loc[mask_nan_count, "passenger_count"] = np.nan

        mask_nan_temp = rng.random(len(df)) < 0.0010
        df.loc[mask_nan_temp, "temperature"] = np.nan

        # 2. Inject duplicate rows (0.05%)
        num_dups = int(len(df) * 0.0005)
        if num_dups > 0:
            dup_indices = rng.choice(len(df), size=num_dups, replace=False)
            dup_rows = df.iloc[dup_indices].copy()
            df = pd.concat([df, dup_rows], ignore_index=True)

        # 3. Inject occasional sensor glitch (negative count or outlier) to verify detection
        glitch_idx = rng.choice(len(df), size=8, replace=False)
        df.loc[glitch_idx[:4], "passenger_count"] = -15  # Impossible negative
        df.loc[glitch_idx[4:], "passenger_count"] = df.loc[glitch_idx[4:], "station_capacity"] * 3.5  # Extreme sensor spike

    # Sort deterministically
    df["dt"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(by=["dt", "station_id"]).drop(columns=["dt"]).reset_index(drop=True)
    return df


def save_dataset(df: pd.DataFrame, filepath: str):
    """Saves dataset to CSV and Parquet."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    parquet_path = filepath.replace(".csv", ".parquet")
    df.to_parquet(parquet_path, index=False)
    print(f"Dataset saved successfully:")
    print(f"  CSV:     {filepath} ({os.path.getsize(filepath) / (1024*1024):.2f} MB)")
    print(f"  Parquet: {parquet_path} ({os.path.getsize(parquet_path) / (1024*1024):.2f} MB)")
    print(f"  Records: {len(df):,} rows, {len(df.columns)} columns")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic historical passenger dataset.")
    parser.add_argument("--days", type=int, default=90, help="Days of history to synthesize (default 90)")
    parser.add_argument("--interval", type=int, default=5, help="Interval in minutes (default 5)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42)")
    parser.add_argument("--out", type=str, default="data/raw/historical_passenger_data_raw.csv", help="Output file path")
    args = parser.parse_args()

    print(f"Generating {args.days} days of 5-min transit passenger data across {len(STATIONS_METADATA)} stations...")
    dataset = generate_historical_dataset(days=args.days, interval_minutes=args.interval, seed=args.seed)
    save_dataset(dataset, args.out)
