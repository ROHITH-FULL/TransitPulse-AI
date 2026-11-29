"""
TransitPulse AI - Predictive Crowd Safety & Early Warning API Routes
Exposes network-wide risk monitoring, multi-horizon zone safety forecasts,
early-warning predictive alerts with lifecycle transitions, and counterfactual intervention simulations.
"""

from typing import Dict, Any, List, Optional
from fastapi import APIRouter, Depends, HTTPException, status, Query
from pydantic import BaseModel, Field

from backend.lazy import LazyProxy
from backend.simulation.spatial_zone_model import get_station_spatial_config, STATION_SPATIAL_REGISTRY
from backend.security.security import get_current_user_optional
from backend.models.models import User

# Deferred proxy singletons to prevent eager loading during backend startup
predictive_safety_engine = LazyProxy(
    lambda: __import__("backend.services.predictive_safety_engine", fromlist=["predictive_safety_engine"]).predictive_safety_engine
)
counterfactual_simulator = LazyProxy(
    lambda: __import__("backend.simulation.intervention_engine", fromlist=["counterfactual_simulator"]).counterfactual_simulator
)

router = APIRouter(prefix="/predictive-safety", tags=["Predictive Crowd Safety"])


class AlertActionRequest(BaseModel):
    notes: Optional[str] = Field("", description="Optional operator notes or intervention rationale")


class AlertDismissRequest(BaseModel):
    reason: Optional[str] = Field("Dismissed by operator", description="Reason for alert dismissal")


class CounterfactualSimulationRequest(BaseModel):
    station_id: str = Field("STN_001", description="Target station ID (STN_001 to STN_006)")
    scenario: str = Field("festival_surge", description="Disruption profile: normal, festival_surge, morning_peak, heavy_rain, train_delay, escalator_outage")
    duration_steps: int = Field(40, ge=10, le=120, description="Simulation steps (~15s per step)")
    seed: int = Field(301, description="Deterministic pseudo-random seed")
    initial_occupancy_pct: float = Field(65.0, ge=10.0, le=100.0, description="Initial station capacity occupancy %")


@router.get("/network-risk")
def get_network_risk_overview():
    """Returns real-time network-wide crowd risk index, highest-risk station, and predictive alerts."""
    return predictive_safety_engine.get_network_risk_overview()


@router.get("/station/{station_id}")
def get_station_risk_forecast(
    station_id: str,
    population: Optional[int] = Query(None, description="Optional current population override"),
    queue_p1: Optional[int] = Query(None, description="Platform 1 queue"),
    queue_p2: Optional[int] = Query(None, description="Platform 2 queue"),
    disruption: Optional[str] = Query(None, description="Disruption profile: heavy_rain, train_delay, festival_surge, escalator_outage"),
    horizons: Optional[str] = Query("5,15,30,60", description="Comma-separated forecast horizons in minutes")
):
    """
    Computes multi-horizon spatial crowd safety predictions (5m, 15m, 30m, 60m),
    zone densities, LoS classifications, and early warning lead times.
    """
    if station_id not in STATION_SPATIAL_REGISTRY:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Station '{station_id}' not found in spatial registry."
        )

    parsed_horizons = []
    if isinstance(horizons, (list, tuple)):
        for h in horizons:
            try:
                h_int = int(h)
                if h_int > 0:
                    parsed_horizons.append(h_int)
            except (ValueError, TypeError):
                pass
    elif isinstance(horizons, str):
        for h in horizons.split(","):
            try:
                h_int = int(h.strip())
                if h_int > 0:
                    parsed_horizons.append(h_int)
            except (ValueError, TypeError):
                pass

    if not parsed_horizons:
        parsed_horizons = [5, 15, 30, 60]

    cfg = get_station_spatial_config(station_id)
    cur_pop = population if isinstance(population, (int, float)) else int(cfg["total_nominal_capacity"] * 0.55)
    q1 = queue_p1 if isinstance(queue_p1, (int, float)) else int(cur_pop * 0.38)
    q2 = queue_p2 if isinstance(queue_p2, (int, float)) else int(cur_pop * 0.30)
    disrupt_val = disruption if isinstance(disruption, str) else None

    return predictive_safety_engine.calculate_station_risk_forecast(
        station_id=station_id,
        current_passenger_count=cur_pop,
        platform_1_queue=q1,
        platform_2_queue=q2,
        disruption_type=disrupt_val,
        horizons=parsed_horizons
    )


@router.get("/alerts")
def get_predictive_alerts(
    station_id: Optional[str] = Query(None, description="Filter alerts by station ID"),
    status_filter: Optional[str] = Query(None, description="Filter by status: ACTIVE, ACKNOWLEDGED, RESOLVED, DISMISSED")
):
    """Retrieves active and historical predictive early-warning alerts."""
    all_alerts = list(predictive_safety_engine.active_alerts.values())

    if station_id:
        all_alerts = [a for a in all_alerts if a["station_id"] == station_id]
    if status_filter:
        all_alerts = [a for a in all_alerts if a["status"].upper() == status_filter.upper()]

    # Sort newest first
    all_alerts.sort(key=lambda x: x.get("telemetry_timestamp", ""), reverse=True)
    return {
        "count": len(all_alerts),
        "alerts": all_alerts
    }


@router.post("/alerts/{alert_id}/acknowledge")
def acknowledge_predictive_alert(
    alert_id: str,
    current_user: Optional[User] = Depends(get_current_user_optional)
):
    """Acknowledges an active predictive alert (RBAC: operator or admin)."""
    operator_name = current_user.username if current_user else "operator"
    if current_user and current_user.role == "viewer":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Viewers cannot acknowledge operational safety alerts."
        )

    updated = predictive_safety_engine.acknowledge_alert(alert_id, operator=operator_name)
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Predictive alert '{alert_id}' not found."
        )
    return {"status": "success", "alert": updated}


@router.post("/alerts/{alert_id}/resolve")
def resolve_predictive_alert(
    alert_id: str,
    req: AlertActionRequest,
    current_user: Optional[User] = Depends(get_current_user_optional)
):
    """Resolves an alert with intervention notes (RBAC: operator or admin)."""
    operator_name = current_user.username if current_user else "operator"
    if current_user and current_user.role == "viewer":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Viewers cannot resolve operational safety alerts."
        )

    updated = predictive_safety_engine.resolve_alert(alert_id, operator=operator_name, notes=req.notes)
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Predictive alert '{alert_id}' not found."
        )
    return {"status": "success", "alert": updated}


@router.post("/alerts/{alert_id}/dismiss")
def dismiss_predictive_alert(
    alert_id: str,
    req: AlertDismissRequest,
    current_user: Optional[User] = Depends(get_current_user_optional)
):
    """Dismisses an alert as false alarm or duplicate (RBAC: operator or admin)."""
    operator_name = current_user.username if current_user else "operator"
    if current_user and current_user.role == "viewer":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Viewers cannot dismiss operational safety alerts."
        )

    updated = predictive_safety_engine.dismiss_alert(alert_id, operator=operator_name, reason=req.reason)
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Predictive alert '{alert_id}' not found."
        )
    return {"status": "success", "alert": updated}


@router.post("/counterfactual")
def run_counterfactual_intervention_simulation(
    req: CounterfactualSimulationRequest,
    current_user: Optional[User] = Depends(get_current_user_optional)
):
    """
    Executes a controlled before-versus-after simulation across 4 intervention strategies:
    Baseline (No Intervention), Rule-Based Controller, RL-Assisted (PPO V2), and Combined Strategy.
    """
    return counterfactual_simulator.run_counterfactual_comparison(
        station_id=req.station_id,
        scenario=req.scenario,
        duration_steps=req.duration_steps,
        seed=req.seed,
        initial_occupancy_pct=req.initial_occupancy_pct
    )


@router.get("/spatial-zones/{station_id}")
def get_station_spatial_zones(station_id: str):
    """Returns authoritative spatial geometry, usable areas, capacities, and bounding coordinates."""
    if station_id not in STATION_SPATIAL_REGISTRY:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Station '{station_id}' not found in spatial registry."
        )
    return get_station_spatial_config(station_id)


@router.get("/historical-records")
def get_historical_safety_records():
    """Returns historical alert audit logs and resolution trail."""
    return {
        "audit_log_count": len(predictive_safety_engine.alert_audit_log),
        "audit_logs": predictive_safety_engine.alert_audit_log[-50:]
    }
