"""
TransitPulse AI - Incident Management Routes
Full operational workflow: logging, operator triage, status tracking, and resolution.
"""

from datetime import datetime, timezone
from typing import List, Optional
import uuid
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.models import Incident, Station, User
from backend.schemas.schemas import IncidentResponse, IncidentCreate, IncidentStatusUpdate
from backend.security.security import require_role, get_current_user_optional

router = APIRouter(prefix="/incidents", tags=["Incidents"])


@router.get("", response_model=List[IncidentResponse])
def list_incidents(
    station_id: Optional[str] = None,
    status_filter: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Retrieves operational incidents with optional filtering."""
    query = db.query(Incident)
    if station_id:
        query = query.filter(Incident.station_id == station_id)
    if status_filter:
        query = query.filter(Incident.status == status_filter.upper())
    return query.order_by(Incident.reported_at.desc()).all()


@router.post("", response_model=IncidentResponse, status_code=status.HTTP_201_CREATED)
def create_incident(
    incident_in: IncidentCreate,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional)
):
    """Logs a new crowd incident or operational safety hazard."""
    stn = db.query(Station).filter(Station.station_id == incident_in.station_id).first()
    if not stn:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Station '{incident_in.station_id}' not found."
        )

    now_utc = datetime.now(timezone.utc)
    inc_id = f"INC-{now_utc.year}-{uuid.uuid4().hex[:6].upper()}"
    operator = incident_in.assigned_operator or (current_user.username if current_user else "operator")

    incident = Incident(
        incident_id=inc_id,
        station_id=incident_in.station_id,
        severity=incident_in.severity.upper(),
        title=incident_in.title,
        description=incident_in.description,
        status="OPEN",
        recommended_action=incident_in.recommended_action or "Dispatch local crowd marshal and monitor entry.",
        assigned_operator=operator,
        reported_at=now_utc
    )
    db.add(incident)
    db.commit()
    db.refresh(incident)
    return incident


@router.patch("/{incident_id}/status", response_model=IncidentResponse)
def update_incident_status(
    incident_id: str,
    status_in: IncidentStatusUpdate,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional)
):
    """Updates operational state of an incident (OPEN -> INVESTIGATING -> RESOLVED -> CLOSED)."""
    if current_user and current_user.role == "viewer":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: Viewer role is strictly read-only and cannot mutate incident status."
        )

    incident = db.query(Incident).filter(
        (Incident.incident_id == incident_id) | (Incident.id == int(incident_id) if incident_id.isdigit() else False)
    ).first()
    if not incident:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Incident '{incident_id}' not found."
        )

    new_status = status_in.status.upper()
    valid_states = ["OPEN", "INVESTIGATING", "RESOLVED", "CLOSED"]
    if new_status not in valid_states:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid status '{new_status}'. Must be one of {valid_states}"
        )

    incident.status = new_status
    if new_status in ["RESOLVED", "CLOSED"]:
        incident.resolved_at = datetime.now(timezone.utc)
    else:
        incident.resolved_at = None

    db.commit()
    db.refresh(incident)
    return incident
