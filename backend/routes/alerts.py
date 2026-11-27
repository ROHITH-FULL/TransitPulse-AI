"""
TransitPulse AI - Crowd Alerts & Anomaly Routes
Lists operational warnings, acknowledges notifications, and surfaces anomaly records.
"""

from datetime import datetime, timezone
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.models import CrowdAlert, AnomalyRecord, User
from backend.schemas.schemas import AlertResponse, AnomalyResponse
from backend.security.security import get_current_user_optional, require_role

router = APIRouter(tags=["Alerts & Anomalies"])


@router.get("/alerts", response_model=List[AlertResponse])
def list_alerts(
    station_id: Optional[str] = None,
    unacknowledged_only: bool = False,
    db: Session = Depends(get_db)
):
    """Retrieves operational crowd alerts."""
    query = db.query(CrowdAlert)
    if station_id:
        query = query.filter(CrowdAlert.station_id == station_id)
    if unacknowledged_only:
        query = query.filter(CrowdAlert.is_acknowledged == False)
    return query.order_by(CrowdAlert.timestamp.desc()).all()


@router.patch("/alerts/{alert_id}/ack", response_model=AlertResponse)
def acknowledge_alert(
    alert_id: str,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional)
):
    """Marks an alert as acknowledged by transport operator."""
    alert = db.query(CrowdAlert).filter(
        (CrowdAlert.alert_id == alert_id) | (CrowdAlert.id == int(alert_id) if alert_id.isdigit() else False)
    ).first()
    if not alert:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Alert '{alert_id}' not found."
        )

    operator_name = current_user.username if current_user else "control_operator"
    alert.is_acknowledged = True
    alert.acknowledged_by = operator_name
    alert.acknowledged_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(alert)
    return alert


@router.get("/anomalies", response_model=List[AnomalyResponse])
def list_anomalies(
    station_id: Optional[str] = None,
    limit: int = 50,
    db: Session = Depends(get_db)
):
    """Retrieves machine-learning detected pattern anomalies."""
    query = db.query(AnomalyRecord)
    if station_id:
        query = query.filter(AnomalyRecord.station_id == station_id)
    return query.order_by(AnomalyRecord.timestamp.desc()).limit(limit).all()
