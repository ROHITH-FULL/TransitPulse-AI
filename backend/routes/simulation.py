"""
TransitPulse AI - Simulation & What-If Stress Testing API Routes
Exposes scenario stress-testing, digital twin station topologies, and simulation step endpoints.
"""

from typing import List, Optional, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from backend.routes.stations import list_stations
from backend.database import get_db
from backend.lazy import LazyProxy
from sqlalchemy.orm import Session

# Deferred proxy to prevent eager simulation/ML loading during startup
scenario_simulator = LazyProxy(
    lambda: __import__("ml.simulation.scenario_engine", fromlist=["scenario_simulator"]).scenario_simulator
)

router = APIRouter(prefix="/simulation", tags=["Simulation & Digital Twin"])


def _get_scenario_simulator():
    return scenario_simulator


class ScenarioRunRequest(BaseModel):
    station_id: str
    scenario_key: str = "heavy_rainfall"
    secondary_scenario_key: Optional[str] = None
    intensity: float = Field(1.0, ge=0.2, le=3.0)
    duration_min: int = Field(60, ge=15, le=180)


class DigitalTwinStepRequest(BaseModel):
    station_id: str = "STN_001"
    spawn_multiplier: float = 1.0
    evacuate: bool = False


# In-memory digital twin instances per station
_digital_twin_instances: Dict[str, Any] = {}


def _get_twin(station_id: str):
    if station_id not in _digital_twin_instances:
        from ml.simulation.digital_twin_engine import StationDigitalTwinSimulation
        _digital_twin_instances[station_id] = StationDigitalTwinSimulation(station_id=station_id)
    return _digital_twin_instances[station_id]


@router.get("/scenarios", response_model=Dict[str, Any])
def list_available_scenarios():
    """Lists all configured simulation scenario types with default parameters."""
    from ml.simulation.scenario_engine import SCENARIO_PROFILES
    return SCENARIO_PROFILES


@router.post("/scenario/run", response_model=Dict[str, Any])
def run_what_if_scenario(
    req: ScenarioRunRequest,
    db: Session = Depends(get_db)
):
    """Executes an AI scenario simulation and returns timeline, wait times, and impact propagation."""
    all_stations = list_stations(db=db)
    result = _get_scenario_simulator().simulate_scenario(
        station_id=req.station_id,
        scenario_key=req.scenario_key,
        intensity=req.intensity,
        duration_min=req.duration_min,
        all_stations=all_stations,
        secondary_scenario_key=req.secondary_scenario_key,
    )
    return result


@router.get("/digital-twin/layout", response_model=Dict[str, Any])
def get_station_digital_twin_layout():
    """Returns architectural zone geometry and emergency egress coordinates."""
    from ml.simulation.digital_twin_engine import ZONES_METADATA, EMERGENCY_EXITS
    return {
        "dimensions": {"width_m": 140.0, "height_m": 80.0},
        "zones": ZONES_METADATA,
        "emergency_exits": EMERGENCY_EXITS
    }


@router.post("/digital-twin/step", response_model=Dict[str, Any])
def step_digital_twin(req: DigitalTwinStepRequest):
    """Advances microscopic passenger kinematics simulation by 1 step."""
    twin = _get_twin(req.station_id)
    if req.evacuate and not twin.evacuation_mode:
        twin.trigger_evacuation()
    metrics = twin.step(spawn_multiplier=req.spawn_multiplier)
    positions_df = twin.get_agent_positions()
    return {
        "metrics": metrics,
        "agents": positions_df.to_dict(orient="records")
    }
