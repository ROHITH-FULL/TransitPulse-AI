"""
TransitPulse AI - Historical Ridership Analytics Engine
Analyzes genuine historical ridership time series (CTA Daily Station Entries & BMRCL Monthly Footfalls).
Evaluates daily/weekly demand trends, weekday vs weekend volume ratios, seasonal peaks,
and honest metric distinctions (turnstile entries vs platform occupancy).
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Any


CTA_CSV_PATH = os.path.join("data", "real_world", "ridership", "cta_daily_station_entries.csv")
BMRCL_CSV_PATH = os.path.join("data", "real_world", "ridership", "bmrcl_monthly_station_ridership.csv")


class RealWorldRidershipEngine:
    """
    Analytics engine for real-world historical passenger demand datasets.
    """

    def __init__(self, cta_path: str = CTA_CSV_PATH, bmrcl_path: str = BMRCL_CSV_PATH):
        self.cta_path = cta_path
        self.bmrcl_path = bmrcl_path
        self._cta_df: Optional[pd.DataFrame] = None
        self._bmrcl_df: Optional[pd.DataFrame] = None

    def load_cta_data(self) -> pd.DataFrame:
        """Loads and normalizes the CTA daily station entries dataset."""
        if self._cta_df is not None:
            return self._cta_df

        if not os.path.exists(self.cta_path):
            return pd.DataFrame()

        df = pd.read_csv(self.cta_path)
        df["date"] = pd.to_datetime(df["date"])
        df["rides"] = pd.to_numeric(df["rides"], errors="coerce").fillna(0).astype(int)
        df["day_name"] = df["date"].dt.day_name()
        df["is_weekend"] = df["daytype"].isin(["A", "U"])
        df["month"] = df["date"].dt.month
        df["month_name"] = df["date"].dt.strftime("%b")
        self._cta_df = df
        return self._cta_df

    def load_bmrcl_monthly_data(self) -> pd.DataFrame:
        """Loads and normalizes BMRCL monthly footfall data."""
        if self._bmrcl_df is not None:
            return self._bmrcl_df

        if not os.path.exists(self.bmrcl_path):
            return pd.DataFrame()

        df = pd.read_csv(self.bmrcl_path)
        df["avg_daily_boardings"] = pd.to_numeric(df["avg_daily_boardings"], errors="coerce").fillna(0).astype(int)
        df["total_monthly_boardings"] = pd.to_numeric(df["total_monthly_boardings"], errors="coerce").fillna(0).astype(int)
        self._bmrcl_df = df
        return self._bmrcl_df

    def get_summary_metrics(self) -> Dict[str, Any]:
        """Returns overall KPI summary across real-world historical datasets."""
        cta = self.load_cta_data()
        bmrcl = self.load_bmrcl_monthly_data()

        total_cta_observations = len(cta)
        total_cta_rides = int(cta["rides"].sum()) if not cta.empty else 0
        mean_daily_station_rides = int(cta["rides"].mean()) if not cta.empty else 0

        # Weekday vs Weekend Ratio
        weekday_avg = int(cta[cta["daytype"] == "W"]["rides"].mean()) if not cta.empty else 0
        weekend_avg = int(cta[cta["is_weekend"]]["rides"].mean()) if not cta.empty else 0
        ww_ratio = round(weekday_avg / max(weekend_avg, 1), 2)

        # BMRCL Metrics
        bmrcl_total = int(bmrcl["total_monthly_boardings"].sum()) if not bmrcl.empty else 0
        majestic_monthly = int(bmrcl[bmrcl["station_id"] == "BMRCL_INT01"]["avg_daily_boardings"].mean()) if not bmrcl.empty else 0

        return {
            "cta_observations": total_cta_observations,
            "cta_total_recorded_rides": total_cta_rides,
            "cta_mean_daily_station_rides": mean_daily_station_rides,
            "cta_weekday_avg": weekday_avg,
            "cta_weekend_avg": weekend_avg,
            "cta_weekday_to_weekend_ratio": ww_ratio,
            "bmrcl_total_recorded_boardings": bmrcl_total,
            "bmrcl_majestic_avg_daily_footfall": majestic_monthly,
            "temporal_granularity": "Daily Aggregates (CTA) & Monthly Average Daily (BMRCL)",
            "metric_type_warning": (
                "Data represents turnstile entries and station boardings. "
                "It does NOT represent 15-minute concourse/platform crowd density."
            ),
        }

    def get_station_rankings(self, top_n: int = 10) -> List[Dict[str, Any]]:
        """Returns top stations ranked by average daily passenger volume."""
        cta = self.load_cta_data()
        if cta.empty:
            return []

        grouped = cta.groupby(["station_id", "stationname"]).agg(
            mean_rides=("rides", "mean"),
            max_rides=("rides", "max"),
            min_rides=("rides", "min"),
            total_rides=("rides", "sum"),
        ).reset_index()

        grouped["mean_rides"] = grouped["mean_rides"].round(0).astype(int)
        grouped = grouped.sort_values(by="mean_rides", ascending=False).head(top_n)

        results = []
        for _, row in grouped.iterrows():
            results.append({
                "station_id": str(row["station_id"]),
                "station_name": row["stationname"],
                "mean_daily_rides": int(row["mean_rides"]),
                "max_single_day": int(row["max_rides"]),
                "min_single_day": int(row["min_rides"]),
                "total_year_rides": int(row["total_rides"]),
                "city": "Chicago",
                "agency": "Chicago Transit Authority (CTA)",
            })
        return results

    def get_day_of_week_distribution(self, station_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns ridership distribution broken down by day of the week."""
        cta = self.load_cta_data()
        if cta.empty:
            return []

        df = cta if not station_name or station_name == "All Stations" else cta[cta["stationname"] == station_name]

        dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        grouped = df.groupby("day_name")["rides"].agg(["mean", "std", "count"]).reindex(dow_order).reset_index()

        results = []
        for _, row in grouped.iterrows():
            results.append({
                "day_of_week": row["day_name"],
                "mean_rides": int(row["mean"]) if pd.notnull(row["mean"]) else 0,
                "std_rides": int(row["std"]) if pd.notnull(row["std"]) else 0,
                "observation_count": int(row["count"]) if pd.notnull(row["count"]) else 0,
                "is_weekend": row["day_name"] in ["Saturday", "Sunday"],
            })
        return results

    def get_monthly_seasonality(self) -> List[Dict[str, Any]]:
        """Returns monthly seasonality curve across the network."""
        cta = self.load_cta_data()
        if cta.empty:
            return []

        month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        grouped = cta.groupby("month_name")["rides"].agg(["mean", "sum"]).reindex(month_order).reset_index()

        results = []
        for _, row in grouped.iterrows():
            results.append({
                "month": row["month_name"],
                "mean_daily_rides": int(row["mean"]) if pd.notnull(row["mean"]) else 0,
                "total_monthly_rides": int(row["sum"]) if pd.notnull(row["sum"]) else 0,
            })
        return results

    def detect_historical_anomalies(self, threshold_z: float = 2.5) -> List[Dict[str, Any]]:
        """
        Identifies outlier days (such as blizzard drops or special event surges)
        using standardized z-scores relative to station-specific day-type baselines.
        """
        cta = self.load_cta_data()
        if cta.empty:
            return []

        anomalies = []
        for sid, group in cta.groupby("station_id"):
            # Normalize by daytype (weekday vs weekend)
            for dt, sub in group.groupby("daytype"):
                mean_val = sub["rides"].mean()
                std_val = sub["rides"].std()
                if std_val < 1:
                    continue

                z_scores = (sub["rides"] - mean_val) / std_val
                outliers = sub[z_scores.abs() > threshold_z]

                for _, row in outliers.iterrows():
                    z = (row["rides"] - mean_val) / std_val
                    anomalies.append({
                        "station_id": str(row["station_id"]),
                        "station_name": row["stationname"],
                        "date": row["date"].strftime("%Y-%m-%d"),
                        "day_type": row["daytype"],
                        "recorded_rides": int(row["rides"]),
                        "expected_baseline": int(mean_val),
                        "z_score": round(float(z), 2),
                        "anomaly_type": "Surge (+)" if z > 0 else "Drop (-)",
                        "deviation_pct": round(float((row["rides"] - mean_val) / mean_val * 100), 1),
                    })
        return sorted(anomalies, key=lambda x: abs(x["z_score"]), reverse=True)
