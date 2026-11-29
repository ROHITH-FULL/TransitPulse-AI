"""
TransitPulse AI - Operations Copilot REST API Routes
Provides grounded natural-language analytical querying with deterministic tool execution
and role-aware safety enforcement.
"""

from typing import Optional, Dict, Any
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.models import User
from backend.security.security import get_current_user_optional
from backend.lazy import LazyProxy

# Deferred proxy to prevent eager loading during backend startup
copilot_engine = LazyProxy(
    lambda: __import__("backend.services.copilot_engine", fromlist=["copilot_engine"]).copilot_engine
)

router = APIRouter(prefix="/copilot", tags=["Operations Copilot"])


def _get_copilot_engine():
    return copilot_engine


class CopilotQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    context: Optional[Dict[str, Any]] = None
    role_override: Optional[str] = None


@router.post("/query", response_model=Dict[str, Any])
def query_operations_copilot(
    req: CopilotQueryRequest,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Executes a grounded analytical query against live telemetry, ML, SHAP, and simulations."""
    if current_user:
        effective_role = current_user.role
    else:
        # Non-authenticated callers cannot claim admin privileges
        requested = (req.role_override or "operator").lower()
        effective_role = "operator" if requested in ["operator", "viewer", "commuter"] else "viewer"

    return _get_copilot_engine().execute_query(
        query=req.query,
        db_session=db,
        user_role=effective_role,
        context=req.context,
    )


@router.get("/capabilities", response_model=Dict[str, Any])
def get_copilot_capabilities():
    """Returns supported grounded analytical intents."""
    return _get_copilot_engine().execute_query("help")
