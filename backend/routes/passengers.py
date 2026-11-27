"""
TransitPulse AI - Passenger Telemetry & Dashboard Summary Routes
Provides network command summary, real-time station snapshots, and historical sensor readings.
"""

from datetime import datetime, timedelta, timezone
from typing import List, Optional
import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from sqlalchemy import func

from backend.database import get_db
from backend.models.models import Station, PassengerReading, CrowdAlert, Incident
from backend.schemas.schemas import NetworkSummary, PassengerSnapshot, PassengerReadingResponse

router = APIRouter(tags=["Passengers & Dashboard"])


@router.get("/dashboard/summary", response_model=NetworkSummary)
def get_dashboard_summary(db: Session = Depends(get_db)):
    """Computes real-time network command health indicators with consistent snapshot capacity."""
    stations = db.query(Station).filter(Station.is_active == True).all()
    active_count = len(stations)
    total_capacity = sum(s.capacity for s in stations)

    # Get latest reading per station (only counting reporting stations for occupancy consistency)
    reporting_stations = []
    latest_readings = []
    for s in stations:
        r = (
            db.query(PassengerReading)
            .filter(PassengerReading.station_id == s.station_id)
            .order_by(PassengerReading.timestamp.desc())
            .first()
        )
        if r:
            reporting_stations.append(s)
            latest_readings.append(r)

    total_passengers = sum(r.passenger_count for r in latest_readings) if latest_readings else 0
    reporting_capacity = sum(s.capacity for s in reporting_stations) if reporting_stations else 0
    net_occ = round((total_passengers / max(1, reporting_capacity)) * 100.0, 1) if reporting_capacity > 0 else 0.0

    critical_count = sum(1 for r in latest_readings if r.occupancy_percentage >= 85.0)
    high_count = sum(1 for r in latest_readings if 75.0 <= r.occupancy_percentage < 85.0)
    net_flow = sum((r.passenger_entries - r.passenger_exits) for r in latest_readings) if latest_readings else 0

    if critical_count > 0 or net_occ >= 85.0:
        status_str = "CRITICAL"
    elif high_count > 0 or net_occ >= 70.0:
        status_str = "ELEVATED"
    else:
        status_str = "NORMAL"

    active_alerts = db.query(CrowdAlert).filter(CrowdAlert.is_acknowledged == False).count()
    open_incidents = db.query(Incident).filter(Incident.status.in_(["OPEN", "INVESTIGATING"])).count()

    latest_ts = max((r.timestamp for r in latest_readings), default=datetime.now(timezone.utc))

    return {
        "total_passengers": total_passengers,
        "total_capacity": total_capacity,
        "network_occupancy_pct": net_occ,
        "active_stations_count": active_count,
        "critical_stations_count": critical_count,
        "high_density_stations_count": high_count,
        "net_network_flow_per_min": net_flow,
        "operating_status": status_str,
        "last_updated": latest_ts,
        "active_alerts_count": active_alerts,
        "open_incidents_count": open_incidents,
        "reporting_stations_count": len(reporting_stations),
        "offline_stations_count": active_count - len(reporting_stations)
    }


@router.get("/passengers/current", response_model=List[PassengerSnapshot])
def get_current_passengers(db: Session = Depends(get_db)):
    """Returns current passenger counts and flow across all monitored stations."""
    stations = db.query(Station).filter(Station.is_active == True).all()
    results = []

    for s in stations:
        r = (
            db.query(PassengerReading)
            .filter(PassengerReading.station_id == s.station_id)
            .order_by(PassengerReading.timestamp.desc())
            .first()
        )
        if r:
            results.append({
                "station_id": s.station_id,
                "station_name": s.name,
                "zone": s.zone,
                "passenger_count": r.passenger_count,
                "capacity": s.capacity,
                "occupancy_percentage": r.occupancy_percentage,
                "entries_per_min": r.passenger_entries,
                "exits_per_min": r.passenger_exits,
                "net_flow": r.passenger_entries - r.passenger_exits,
                "risk_level": r.crowd_risk_level,
                "weather": r.weather_conditions,
                "service_delay_min": r.service_delay,
                "timestamp": r.timestamp
            })
        else:
            # Fallback if no readings yet
            results.append({
                "station_id": s.station_id,
                "station_name": s.name,
                "zone": s.zone,
                "passenger_count": int(s.base_flow or 500),
                "capacity": s.capacity,
                "occupancy_percentage": round(((s.base_flow or 500) / s.capacity) * 100.0, 1),
                "entries_per_min": 35,
                "exits_per_min": 32,
                "net_flow": 3,
                "risk_level": "Normal",
                "weather": "Clear",
                "service_delay_min": 0.0,
                "timestamp": datetime.now(timezone.utc)
            })

    return sorted(results, key=lambda x: x["occupancy_percentage"], reverse=True)


@router.get("/passengers/history", response_model=List[PassengerReadingResponse])
def get_passenger_history(
    station_id: Optional[str] = None,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db)
):
    """Retrieves chronological passenger readings with pagination."""
    query = db.query(PassengerReading)
    if station_id:
        query = query.filter(PassengerReading.station_id == station_id)
    return query.order_by(PassengerReading.timestamp.desc()).offset(offset).limit(limit).all()
