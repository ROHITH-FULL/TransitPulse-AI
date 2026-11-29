"""
TransitPulse AI - Machine Learning Forecasting Routes
Calculates future crowd counts, projected occupancy, threshold alerts, and advisory responses.
"""

from typing import List, Optional
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.models import Station, PassengerReading, HistoricalForecast
from backend.schemas.schemas import ForecastRequest, MultiHorizonForecastRequest, ForecastResponse
# Deferred imports to prevent eager ML/SHAP framework loading during startup
router = APIRouter(prefix="/forecast", tags=["Machine Learning Forecasting"])

_predictor = None
_explainer = None


def get_predictor():
    global _predictor
    if _predictor is None:
        from ml.predict import TransitPulsePredictor
        _predictor = TransitPulsePredictor()
    return _predictor


def get_explainer():
    global _explainer
    if _explainer is None:
        from ml.explainability import TransitExplainabilityEngine
        _explainer = TransitExplainabilityEngine()
    return _explainer


@router.post("", response_model=ForecastResponse)
def generate_forecast(req: MultiHorizonForecastRequest, db: Session = Depends(get_db)):
    """Generates multi-horizon crowd forecast for the designated station."""
    station = db.query(Station).filter(Station.station_id == req.station_id).first()
    if not station:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Station '{req.station_id}' not found."
        )

    # Fetch recent readings for station from database
    recent_readings = (
        db.query(PassengerReading)
        .filter(PassengerReading.station_id == req.station_id)
        .order_by(PassengerReading.timestamp.desc())
        .limit(30)
        .all()
    )

    if not recent_readings:
        # Load from sample dataset if database empty
        import os
        sample_path = "data/samples/sample_passenger_data.csv"
        if os.path.exists(sample_path):
            sample_df = pd.read_csv(sample_path)
            recent_df = sample_df[sample_df["station_id"] == req.station_id].tail(30)
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Insufficient history data available for station {req.station_id}."
            )
    else:
        recent_readings = list(reversed(recent_readings))
        recent_df = pd.DataFrame([{
            "timestamp": r.timestamp,
            "station_id": r.station_id,
            "station_name": station.name,
            "station_capacity": station.capacity,
            "passenger_count": r.passenger_count,
            "passenger_entries": r.passenger_entries,
            "passenger_exits": r.passenger_exits,
            "occupancy_percentage": r.occupancy_percentage,
            "weather_conditions": r.weather_conditions,
            "temperature": r.temperature,
            "rainfall": r.rainfall,
            "service_delay": r.service_delay,
            "hour_of_day": r.timestamp.hour,
            "day_of_week": r.timestamp.weekday(),
            "weekend_indicator": int(r.timestamp.weekday() >= 5),
            "peak_hour_indicator": 1 if (7 <= r.timestamp.hour <= 10 or 17 <= r.timestamp.hour <= 20) else 0,
            "holiday_indicator": 0,
            "special_event_indicator": 0,
            "train_arrival_frequency": 5.0,
        } for r in recent_readings])

    # Run predictor
    result = get_predictor().predict_station_multihorizon(
        station_id=req.station_id,
        recent_history_df=recent_df,
        horizons=req.horizons or [15, 30, 45, 60, 90],
        model_type=req.model_name or "xgboost",
        alert_threshold=req.alert_threshold or 85.0
    )

    if "error" in result:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result["error"]
        )

    # Save 30-min primary forecast to database audit trail
    if "30m" in result["forecasts"]:
        f30 = result["forecasts"]["30m"]
        hist_entry = HistoricalForecast(
            station_id=req.station_id,
            horizon_minutes=30,
            model_name=req.model_name or "xgboost",
            predicted_count=f30["predicted_passenger_count"],
            predicted_occupancy_pct=f30["predicted_occupancy_pct"],
            lower_bound=f30["confidence_interval_95"]["lower"],
            upper_bound=f30["confidence_interval_95"]["upper"],
            crowd_risk_level=f30["crowd_risk_level"]
        )
        db.add(hist_entry)
        db.commit()

    return result


@router.get("/history")
def get_forecast_history(
    station_id: Optional[str] = None,
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db)
):
    """Retrieves audit log of generated forecasts."""
    query = db.query(HistoricalForecast)
    if station_id:
        query = query.filter(HistoricalForecast.station_id == station_id)
    return query.order_by(HistoricalForecast.created_at.desc()).limit(limit).all()


@router.get("/explain/{station_id}")
def explain_station_forecast(
    station_id: str,
    horizon_minutes: int = Query(30, description="15, 30, 45, 60, or 90"),
    model_name: str = Query("xgboost", description="xgboost or random_forest"),
    db: Session = Depends(get_db)
):
    """Returns genuine TreeSHAP local feature contributions for a station forecast."""
    import os
    station = db.query(Station).filter(Station.station_id == station_id).first()
    if not station:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Station '{station_id}' not found.")

    recent_df = pd.DataFrame()
    cleaned_path = "data/processed/historical_passenger_data_cleaned.csv"
    sample_path = "data/samples/sample_passenger_data.csv"
    if os.path.exists(cleaned_path):
        df_all = pd.read_csv(cleaned_path)
        recent_df = df_all[df_all["station_id"] == station_id].tail(30)
    elif os.path.exists(sample_path):
        df_all = pd.read_csv(sample_path)
        recent_df = df_all[df_all["station_id"] == station_id].tail(30)

    if recent_df.empty:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Insufficient telemetry history for SHAP explanation.")

    return get_explainer().explain_prediction(
        recent_history_df=recent_df,
        station_id=station_id,
        horizon_minutes=horizon_minutes,
        model_type=model_name,
    )
