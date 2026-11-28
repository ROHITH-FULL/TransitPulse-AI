"""
TransitPulse AI - Tactical Advisories REST API Routes
Exposes the Intelligent Decision Engine recommendations, human review status,
and tactical mitigation action controls.
"""

from typing import List, Optional, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.orm import Session
from pydantic import BaseModel

from backend.database import get_db
from backend.models.models import Station, User
from backend.services.decision_engine import decision_engine
from backend.routes.stations import _enrich_station
from backend.security.security import require_role, get_current_user_optional

router = APIRouter(prefix="/advisories", tags=["Intelligent Decision Engine"])


class AdvisoryApprovalRequest(BaseModel):
    action: str = "approve"  # approve or reject
    reason: Optional[str] = ""


@router.get("", response_model=List[Dict[str, Any]])
def list_advisories(station_id: Optional[str] = Query(None, description="Optional station ID filter")):
    """Returns all current tactical operational advisories."""
    return decision_engine.get_advisories(station_id=station_id)


@router.post("/generate/{station_id}", response_model=List[Dict[str, Any]])
def generate_advisories_for_station(
    station_id: str,
    db: Session = Depends(get_db)
):
    """Generates fresh real-time advisories for a monitored transit station."""
    stn = db.query(Station).filter(Station.station_id == station_id).first()
    if not stn:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Station '{station_id}' not found."
        )

    enriched = _enrich_station(stn, db)
    return decision_engine.generate_advisories(station_data=enriched)


@router.post("/{advisory_id}/action", response_model=Dict[str, Any])
def action_advisory(
    advisory_id: str,
    req: AdvisoryApprovalRequest,
    current_user: Optional[User] = Depends(get_current_user_optional)
):
    """Human-in-the-Loop review: Approve or reject an advisory."""
    if current_user and current_user.role == "viewer":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: Viewer role is strictly read-only and cannot approve or reject operational advisories."
        )

    operator = current_user.username if current_user else "operator"
    if req.action.lower() == "approve":
        result = decision_engine.approve_advisory(advisory_id, operator_username=operator)
    elif req.action.lower() == "reject":
        result = decision_engine.reject_advisory(advisory_id, operator_username=operator)
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown action '{req.action}'. Expected 'approve' or 'reject'."
        )

    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Advisory '{advisory_id}' not found."
        )
    return result
