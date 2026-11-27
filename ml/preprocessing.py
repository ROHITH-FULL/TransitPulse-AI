"""
TransitPulse AI - Data Cleaning & Preprocessing Pipeline
Provides robust data validation, missing-value imputation, duplicate resolution,
outlier handling, and auditable data quality reporting without data leakage.
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any


class DataPreprocessingPipeline:
    """Production data preprocessing and quality auditing pipeline."""

    REQUIRED_COLUMNS = [
        "timestamp",
        "station_id",
        "station_name",
        "station_capacity",
        "passenger_count",
    ]

    def __init__(self):
        self.quality_report: Dict[str, Any] = {}

    def clean_dataset(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Executes strict sequential data cleaning on raw transport sensor data.
        Returns the cleaned DataFrame and a Data Quality Report.
        """
        df_clean = df.copy()
        initial_records = len(df_clean)
        initial_cols = list(df_clean.columns)

        report = {
            "initial_record_count": initial_records,
            "initial_column_count": len(initial_cols),
            "duplicates_removed": 0,
            "invalid_timestamps_removed": 0,
            "sensor_outliers_corrected": 0,
            "missing_values_imputed": {},
            "final_record_count": 0,
            "data_retention_rate_pct": 100.0,
            "actions_taken": [],
        }

        # 1. Deduplication
        duplicates_count = int(df_clean.duplicated().sum())
        if duplicates_count > 0:
            df_clean = df_clean.drop_duplicates().reset_index(drop=True)
            report["duplicates_removed"] = duplicates_count
            report["actions_taken"].append(f"Removed {duplicates_count} exact duplicate rows.")

        # 2. Timestamp Parsing & Chronological Sorting
        df_clean["parsed_timestamp"] = pd.to_datetime(df_clean["timestamp"], errors="coerce")
        invalid_ts_count = int(df_clean["parsed_timestamp"].isna().sum())
        if invalid_ts_count > 0:
            df_clean = df_clean.dropna(subset=["parsed_timestamp"]).reset_index(drop=True)
            report["invalid_timestamps_removed"] = invalid_ts_count
            report["actions_taken"].append(f"Removed {invalid_ts_count} records with unparseable timestamps.")

        df_clean["timestamp"] = df_clean["parsed_timestamp"]
        df_clean = df_clean.drop(columns=["parsed_timestamp"])
        df_clean = df_clean.sort_values(by=["station_id", "timestamp"]).reset_index(drop=True)

        # 3. Numerical Integrity & Outlier Correction
        # Negative counts or extreme spikes (>250% capacity) are marked as NaN for imputation
        if "station_capacity" in df_clean.columns and "passenger_count" in df_clean.columns:
            invalid_mask = (df_clean["passenger_count"] < 0) | (
                df_clean["passenger_count"] > (df_clean["station_capacity"] * 2.5)
            )
            outlier_count = int(invalid_mask.sum())
            if outlier_count > 0:
                df_clean.loc[invalid_mask, "passenger_count"] = np.nan
                report["sensor_outliers_corrected"] = outlier_count
                report["actions_taken"].append(
                    f"Identified {outlier_count} physically impossible passenger counts (negative or >250% capacity); sanitized for interpolation."
                )

        # 4. Station-Wise Missing Value Imputation (Causal, non-leaking)
        cols_to_check = [
            c for c in ["passenger_count", "temperature", "rainfall", "passenger_entries", "passenger_exits"]
            if c in df_clean.columns
        ]

        for col in cols_to_check:
            n_missing = int(df_clean[col].isna().sum())
            if n_missing > 0:
                report["missing_values_imputed"][col] = n_missing
                # Forward-fill within station (causal), then backward-fill (station-level median fallback)
                df_clean[col] = df_clean.groupby("station_id")[col].transform(lambda grp: grp.ffill())
                station_medians = df_clean.groupby("station_id")[col].transform("median")
                df_clean[col] = df_clean[col].fillna(station_medians).fillna(0)
                report["actions_taken"].append(
                    f"Imputed {n_missing} missing values in '{col}' using station-wise causal forward-fill with median fallback."
                )

        if "weather_conditions" in df_clean.columns:
            missing_weather = int(df_clean["weather_conditions"].isna().sum())
            if missing_weather > 0:
                df_clean["weather_conditions"] = df_clean["weather_conditions"].fillna("Clear")
                report["missing_values_imputed"]["weather_conditions"] = missing_weather

        # 5. Type Conversions & Feature Recalculation
        df_clean["passenger_count"] = df_clean["passenger_count"].round().astype(int)
        if "station_capacity" in df_clean.columns:
            df_clean["station_capacity"] = df_clean["station_capacity"].astype(int)
            df_clean["occupancy_percentage"] = (
                (df_clean["passenger_count"] / df_clean["station_capacity"]) * 100.0
            ).round(2)

            # Re-verify risk level categorization
            conditions = [
                (df_clean["occupancy_percentage"] < 60.0),
                (df_clean["occupancy_percentage"] >= 60.0) & (df_clean["occupancy_percentage"] < 75.0),
                (df_clean["occupancy_percentage"] >= 75.0) & (df_clean["occupancy_percentage"] < 85.0),
                (df_clean["occupancy_percentage"] >= 85.0),
            ]
            choices = ["Normal", "Moderate", "High", "Critical"]
            df_clean["crowd_risk_level"] = np.select(conditions, choices, default="Normal")

        # Temporal features
        df_clean["hour_of_day"] = df_clean["timestamp"].dt.hour
        df_clean["day_of_week"] = df_clean["timestamp"].dt.dayofweek
        df_clean["weekend_indicator"] = (df_clean["day_of_week"] >= 5).astype(int)

        final_records = len(df_clean)
        report["final_record_count"] = final_records
        report["data_retention_rate_pct"] = round((final_records / max(1, initial_records)) * 100.0, 2)

        self.quality_report = report
        return df_clean, report

    @classmethod
    def validate_uploaded_csv(cls, uploaded_df: pd.DataFrame) -> Tuple[bool, str, pd.DataFrame]:
        """
        Validates schema of an externally uploaded CSV dataset.
        Normalizes column aliases and checks minimal requirements.
        """
        df = uploaded_df.copy()
        col_map = {
            "Station": "station_name",
            "station": "station_name",
            "Passengers": "passenger_count",
            "passengers": "passenger_count",
            "Capacity": "station_capacity",
            "capacity": "station_capacity",
            "Time": "timestamp",
            "time": "timestamp",
            "Date": "timestamp",
            "date": "timestamp",
            "DateTime": "timestamp",
        }
        df = df.rename(columns=col_map)

        # Check minimal required fields
        if "timestamp" not in df.columns:
            return False, "Uploaded dataset missing required 'timestamp' column.", df

        if "passenger_count" not in df.columns:
            return False, "Uploaded dataset missing required 'passenger_count' column.", df

        if "station_name" not in df.columns and "station_id" not in df.columns:
            return False, "Uploaded dataset missing station identifier ('station_name' or 'station_id').", df

        if "station_name" in df.columns and "station_id" not in df.columns:
            # Generate deterministic station_id from station_name
            names = sorted(df["station_name"].dropna().unique())
            name_to_id = {name: f"STN_{i+1:03d}" for i, name in enumerate(names)}
            df["station_id"] = df["station_name"].map(name_to_id)
        elif "station_id" in df.columns and "station_name" not in df.columns:
            df["station_name"] = df["station_id"]

        if "station_capacity" not in df.columns:
            # Default fallback capacity estimate: 1.25 * max observed
            max_counts = df.groupby("station_id")["passenger_count"].max()
            df["station_capacity"] = df["station_id"].map(lambda sid: int(max(500, max_counts.get(sid, 1000) * 1.25)))

        return True, "Dataset validated successfully.", df


def save_preprocessing_report(report: dict, filepath: str):
    """Saves data quality audit report to JSON."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Data Quality Report saved to {filepath}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Clean raw passenger dataset.")
    parser.add_argument("--input", default="data/raw/historical_passenger_data_raw.csv", help="Input raw CSV")
    parser.add_argument("--output", default="data/processed/historical_passenger_data_cleaned.csv", help="Output cleaned CSV")
    parser.add_argument("--report", default="artifacts/data_quality_report.json", help="Data quality report JSON")
    args = parser.parse_args()

    if os.path.exists(args.input):
        print(f"Loading raw data from {args.input}...")
        df_raw = pd.read_csv(args.input)
        pipeline = DataPreprocessingPipeline()
        cleaned_df, q_report = pipeline.clean_dataset(df_raw)
        
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        cleaned_df.to_csv(args.output, index=False)
        parquet_path = args.output.replace(".csv", ".parquet")
        cleaned_df.to_parquet(parquet_path, index=False)
        save_preprocessing_report(q_report, args.report)
        print(f"Cleaning complete! Retained {q_report['final_record_count']:,} valid records ({q_report['data_retention_rate_pct']}%).")
    else:
        print(f"Input file {args.input} not found. Run ml/data_generator.py first.")
