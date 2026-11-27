"""
TransitPulse AI - Station Management Routes
Endpoints to list, inspect, create, and update transit stations and platforms.
"""

from typing import List, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.models import Station, Platform, User, PassengerReading
from backend.schemas.schemas import StationResponse, StationCreate, StationUpdate
from backend.security.security import require_role, get_current_user_optional

router = APIRouter(prefix="/stations", tags=["Stations"])


def _enrich_station(station: Station, db: Session) -> Dict[str, Any]:
    """Attaches real-time telemetry from latest sensor reading to station response."""
    latest = (
        db.query(PassengerReading)
        .filter(PassengerReading.station_id == station.station_id)
        .order_by(PassengerReading.timestamp.desc())
        .first()
    )
    if latest:
        pax = latest.passenger_count
        occ = latest.occupancy_percentage
        entries = latest.passenger_entries
        exits = latest.passenger_exits
        risk = latest.crowd_risk_level
        status = "ONLINE"
    else:
        # Telemetry is unavailable: represent accurately rather than fabricating values
        pax = None
        occ = None
        entries = None
        exits = None
        risk = "Unavailable"
        status = "UNAVAILABLE"

    return {
        "id": station.id,
        "station_id": station.station_id,
        "name": station.name,
        "capacity": station.capacity,
        "base_flow": station.base_flow,
        "zone": station.zone,
        "platform_count": station.platform_count,
        "is_active": station.is_active,
        "created_at": station.created_at,
        "platforms": station.platforms,
        "current_passengers": pax,
        "current_occupancy_pct": occ,
        "current_risk_level": risk,
        "entries_per_min": entries,
        "exits_per_min": exits,
        "telemetry_status": status
    }


@router.get("", response_model=List[StationResponse])
def list_stations(db: Session = Depends(get_db)):
    """Retrieves all transit stations with their platform definitions and current occupancy."""
    stations = db.query(Station).filter(Station.is_active == True).all()
    return [_enrich_station(s, db) for s in stations]


@router.get("/{station_id}", response_model=StationResponse)
def get_station(station_id: str, db: Session = Depends(get_db)):
    """Retrieves single station details by station_id with current occupancy."""
    station = db.query(Station).filter(
        (Station.station_id == station_id) | (Station.id == int(station_id) if station_id.isdigit() else False)
    ).first()
    if not station:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Station '{station_id}' not found."
        )
    return _enrich_station(station, db)


@router.post("", response_model=StationResponse, status_code=status.HTTP_201_CREATED)
def create_station(
    station_in: StationCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["admin"]))
):
    """Admin endpoint to create a new transit station."""
    existing = db.query(Station).filter(Station.station_id == station_in.station_id).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Station with ID '{station_in.station_id}' already exists."
        )

    stn = Station(
        station_id=station_in.station_id,
        name=station_in.name,
        capacity=station_in.capacity,
        base_flow=station_in.base_flow or 500,
        zone=station_in.zone or "Central",
        platform_count=station_in.platform_count or 2,
        is_active=True
    )
    db.add(stn)
    db.flush()

    for p in range(1, stn.platform_count + 1):
        plat = Platform(
            station_id=stn.station_id,
            platform_number=p,
            name=f"Platform {p}",
            length_meters=140.0,
            current_occupancy_pct=0.0
        )
        db.add(plat)

    db.commit()
    db.refresh(stn)
    return stn


@router.put("/{station_id}", response_model=StationResponse)
def update_station(
    station_id: str,
    station_update: StationUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["admin"]))
):
    """Admin endpoint to update station capacity and configuration."""
    stn = db.query(Station).filter(Station.station_id == station_id).first()
    if not stn:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Station '{station_id}' not found."
        )

    for field, val in station_update.dict(exclude_unset=True).items():
        setattr(stn, field, val)

    db.commit()
    db.refresh(stn)
    return stn
