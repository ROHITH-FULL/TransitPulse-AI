"""
TransitPulse AI - Test Suite: Backend Routes & API Client Normalization
Tests that station routes and api_client provide consistent current_occupancy_pct,
telemetry fields, and error handling for all dashboard consumers.
"""

import pytest
from backend.database import SessionLocal
from backend.routes.stations import list_stations, get_station
from backend.routes.passengers import get_dashboard_summary, get_current_passengers
from backend.routes.alerts import list_alerts
from backend.routes.incidents import list_incidents
from backend.routes.advisories import list_advisories, generate_advisories_for_station
from backend.routes.simulation import (
    list_available_scenarios, run_what_if_scenario,
    get_station_digital_twin_layout, step_digital_twin,
    ScenarioRunRequest, DigitalTwinStepRequest
)
from frontend.services.api_client import TransitPulseAPIClient


@pytest.fixture(scope="module")
def db_session():
    """Provides a database session for route testing."""
    session = SessionLocal()
    yield session
    session.close()


def test_station_route_enrichment(db_session):
    """Verifies that /api/stations includes current_occupancy_pct and live telemetry."""
    stations = list_stations(db=db_session)
    assert len(stations) > 0

    for s in stations:
        # Check required fields
        assert "station_id" in s
        assert "name" in s
        assert "capacity" in s and s["capacity"] > 0
        assert "current_occupancy_pct" in s
        assert isinstance(s["current_occupancy_pct"], (int, float))
        assert "current_passengers" in s
        assert isinstance(s["current_passengers"], int)
        assert "current_risk_level" in s
        assert s["current_risk_level"] in ["Normal", "Moderate", "High", "Critical"]
        assert "entries_per_min" in s
        assert "exits_per_min" in s


def test_single_station_route(db_session):
    """Verifies single station inspection endpoint."""
    stations = list_stations(db=db_session)
    target_id = stations[0]["station_id"]

    stn = get_station(station_id=target_id, db=db_session)
    assert stn["station_id"] == target_id
    assert "current_occupancy_pct" in stn
    assert "current_passengers" in stn


def test_api_client_stations_contract():
    """Verifies that api_client.get_stations() provides non-empty list with current_occupancy_pct."""
    client = TransitPulseAPIClient()
    stations = client.get_stations()
    assert isinstance(stations, list)
    assert len(stations) > 0

    for s in stations:
        assert "station_id" in s
        assert "name" in s
        assert "current_occupancy_pct" in s
        assert "current_passengers" in s
        assert "current_risk_level" in s
        assert isinstance(s["current_occupancy_pct"], float)
        assert s["current_occupancy_pct"] >= 0.0


def test_dashboard_summary_route(db_session):
    """Verifies network summary calculations."""
    summary = get_dashboard_summary(db=db_session)
    assert "total_passengers" in summary
    assert "network_occupancy_pct" in summary
    assert "operating_status" in summary
    assert summary["operating_status"] in ["NORMAL", "ELEVATED", "CRITICAL"]
    assert summary["active_stations_count"] >= 6


def test_advisories_route(db_session):
    """Verifies tactical decision engine routes and advisory generation."""
    advisories = generate_advisories_for_station(station_id="STN_001", db=db_session)
    assert isinstance(advisories, list)
    assert len(advisories) > 0
    first_adv = advisories[0]
    assert "advisory_id" in first_adv
    assert "category" in first_adv
    assert "rationale" in first_adv
    assert "status" in first_adv

    # List all advisories
    all_adv = list_advisories(station_id=None)
    assert len(all_adv) >= len(advisories)


def test_simulation_scenario_route(db_session):
    """Verifies what-if scenario run endpoint."""
    req = ScenarioRunRequest(
        station_id="STN_001",
        scenario_key="heavy_rainfall",
        intensity=1.2,
        duration_min=45
    )
    result = run_what_if_scenario(req=req, db=db_session)
    assert result["station_id"] == "STN_001"
    assert "timeline" in result
    assert len(result["timeline"]) == 6
    assert "baseline_peak_pax" in result
    assert "scenario_peak_pax" in result


def test_digital_twin_endpoints():
    """Verifies digital twin architectural layout and step simulation endpoints."""
    layout = get_station_digital_twin_layout()
    assert "zones" in layout
    assert "emergency_exits" in layout
    assert layout["dimensions"]["width_m"] == 140.0

    step_req = DigitalTwinStepRequest(station_id="STN_001", spawn_multiplier=1.0)
    step_res = step_digital_twin(step_req)
    assert "metrics" in step_res
    assert "agents" in step_res
    assert step_res["metrics"]["step"] >= 1
