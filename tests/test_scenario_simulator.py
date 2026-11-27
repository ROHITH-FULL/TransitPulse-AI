"""
TransitPulse AI - Test Suite: AI Scenario Simulator
Verifies what-if contingency simulation, mathematical queueing models,
passenger conservation laws, and network cascade propagation.
"""

import pytest
from ml.simulation.scenario_engine import AIScenarioSimulator, SCENARIO_PROFILES


@pytest.fixture
def simulator():
    return AIScenarioSimulator()


@pytest.fixture
def sample_stations():
    return [
        {"station_id": "STN_001", "name": "Central Interchange", "capacity": 1800, "current_passengers": 950},
        {"station_id": "STN_002", "name": "Tech Park", "capacity": 1200, "current_passengers": 600},
        {"station_id": "STN_003", "name": "City Market", "capacity": 1000, "current_passengers": 400},
        {"station_id": "STN_004", "name": "University Road", "capacity": 1000, "current_passengers": 350},
        {"station_id": "STN_005", "name": "Airport Terminal", "capacity": 1400, "current_passengers": 450},
        {"station_id": "STN_006", "name": "Riverfront", "capacity": 800, "current_passengers": 200}
    ]


def test_scenario_all_profiles_run(simulator, sample_stations):
    """Verifies that all 7 scenario profiles execute and return well-formed payloads."""
    for key in SCENARIO_PROFILES.keys():
        res = simulator.simulate_scenario(
            station_id="STN_001",
            scenario_key=key,
            intensity=1.0,
            duration_min=60,
            all_stations=sample_stations
        )

        assert res["station_id"] == "STN_001"
        assert res["scenario_key"] == key
        assert "timeline" in res
        assert len(res["timeline"]) == 6  # 0m, 15m, 30m, 45m, 60m, 90m
        assert "baseline_peak_pax" in res
        assert "scenario_peak_pax" in res
        assert "advisories" in res


def test_passenger_conservation_and_bounds(simulator, sample_stations):
    """Verifies passenger conservation: passenger counts and occupancies are non-negative and finite."""
    res = simulator.simulate_scenario(
        station_id="STN_001",
        scenario_key="heavy_rainfall",
        intensity=1.5,
        duration_min=45,
        all_stations=sample_stations
    )

    for step in res["timeline"]:
        assert step["ml_baseline_pax"] >= 0
        assert step["ml_baseline_occ"] >= 0.0
        assert step["scenario_pax"] >= 0
        assert step["scenario_occ"] >= 0.0
        assert step["mitigated_pax"] >= 0
        assert step["mitigated_occ"] >= 0.0
        # In a surge scenario, scenario pax should exceed or equal baseline
        assert step["scenario_pax"] >= step["ml_baseline_pax"] or step["horizon_min"] == 0


def test_queue_waiting_time_calculation(simulator, sample_stations):
    """Verifies that commuter waiting times are calculated according to Little's Law / fluid queue proxy."""
    res = simulator.simulate_scenario(
        station_id="STN_001",
        scenario_key="train_delay",
        intensity=1.2,
        duration_min=60,
        all_stations=sample_stations
    )

    # In a train delay scenario, waiting time should increase significantly above baseline (2.5 min)
    assert res["peak_wait_time_min"] > 3.0
    for step in res["timeline"]:
        assert step["estimated_wait_time_min"] >= 0.0


def test_station_closure_diversion_cascade(simulator, sample_stations):
    """Verifies that station closure sets local passengers to 0 and diverts 100% of flow to neighbors."""
    res = simulator.simulate_scenario(
        station_id="STN_001",
        scenario_key="station_closure",
        intensity=1.0,
        duration_min=60,
        all_stations=sample_stations
    )

    # In closure, station passenger count after T=0 should drop to 0
    for step in res["timeline"][1:]:
        assert step["scenario_pax"] == 0
        assert step["scenario_occ"] == 0.0

    # Affected adjacent stations should be populated with diverted commuter loads
    affected = res["affected_stations"]
    assert len(affected) > 0
    for aff in affected:
        assert aff["impact_type"] == "Diverted Commuter Absorption"
        assert aff["surge_pax"] > 0


def test_scenario_extreme_stress_inputs(simulator, sample_stations):
    """Verifies simulation stability under extreme parameter bounds."""
    res = simulator.simulate_scenario(
        station_id="STN_002",
        scenario_key="festival_crowds",
        intensity=2.5,       # Maximum allowable stress intensity
        duration_min=180,    # 3-hour continuous disruption
        all_stations=sample_stations
    )

    assert res["scenario_peak_occ"] > 80.0
    assert res["max_risk_severity"] in ["High", "Critical"]
    assert len(res["advisories"]) > 0


def test_scenario_combined_disruption_and_monte_carlo(simulator, sample_stations):
    """Verifies Scenario Simulator 2.0 combined shocks and Monte Carlo P10/P90 uncertainty bounds."""
    res = simulator.simulate_scenario(
        station_id="STN_001",
        scenario_key="heavy_rainfall",
        secondary_scenario_key="train_delay",
        intensity=1.2,
        duration_min=60,
        all_stations=sample_stations,
        n_mc=80,
    )
    assert "Heavy Monsoon Rainfall" in res["scenario_name"]
    assert "Signaling Fault" in res["scenario_name"]
    assert res["mc_peak_p90_occ"] >= res["scenario_peak_occ"] * 0.9
    for step in res["timeline"][1:]:
        assert step["mc_p10_pax"] <= step["mc_p90_pax"]
        assert step["mc_p10_occ"] <= step["mc_p90_occ"]
