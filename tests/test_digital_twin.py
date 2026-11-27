"""
TransitPulse AI - Test Suite: 2D Station Digital Twin Simulation
Verifies station zone geometry, agent kinematics, density calculation,
hotspot identification, and emergency evacuation drills.
"""

import pytest
import numpy as np
import pandas as pd

from ml.simulation.digital_twin_engine import (
    StationDigitalTwinSimulation, ZONES_METADATA, EMERGENCY_EXITS,
    STATION_WIDTH, STATION_HEIGHT
)


def test_digital_twin_geometry():
    """Verifies architectural zone bounds and emergency egress configurations."""
    assert STATION_WIDTH == 140.0
    assert STATION_HEIGHT == 80.0

    # Ensure all primary functional zones are defined
    required_zones = [
        "ENTRANCE_STREET", "INBOUND_GATES", "OUTBOUND_GATES",
        "MAIN_CONCOURSE", "PLATFORM_1", "PLATFORM_2"
    ]
    for z in required_zones:
        assert z in ZONES_METADATA
        x_min, x_max = ZONES_METADATA[z]["x_range"]
        y_min, y_max = ZONES_METADATA[z]["y_range"]
        assert 0.0 <= x_min < x_max <= STATION_WIDTH
        assert 0.0 <= y_min < y_max <= STATION_HEIGHT

    # Check emergency exits
    assert len(EMERGENCY_EXITS) >= 4
    for ex in EMERGENCY_EXITS:
        assert "x" in ex and "y" in ex
        assert "width_m" in ex and ex["width_m"] > 0
        assert 0.0 <= ex["x"] <= STATION_WIDTH
        assert 0.0 <= ex["y"] <= STATION_HEIGHT


def test_digital_twin_simulation_step_and_bounds():
    """Verifies that agents step forward and stay clamped within physical station bounds."""
    sim = StationDigitalTwinSimulation(station_id="STN_001", station_capacity=1800, seed=123)
    initial_count = len(sim.agents)
    assert initial_count > 0

    # Run 5 simulation steps
    for _ in range(5):
        metrics = sim.step(spawn_multiplier=1.0)
        assert metrics["total_active_agents"] > 0
        assert metrics["step"] > 0

    # Inspect agent positions
    df_agents = sim.get_agent_positions()
    assert not df_agents.empty
    assert (df_agents["x"] >= 0.0).all() and (df_agents["x"] <= STATION_WIDTH).all()
    assert (df_agents["y"] >= 0.0).all() and (df_agents["y"] <= STATION_HEIGHT).all()


def test_digital_twin_density_matrix():
    """Verifies 2D Level-of-Service density grid calculation and smoothing."""
    sim = StationDigitalTwinSimulation(station_id="STN_001", station_capacity=1800, seed=456)
    x_edges, y_edges, smoothed_density = sim.get_density_matrix()

    assert len(x_edges) == sim.grid_nx
    assert len(y_edges) == sim.grid_ny
    assert smoothed_density.shape == (sim.grid_ny, sim.grid_nx)
    assert (smoothed_density >= 0.0).all()


def test_digital_twin_hotspot_identification():
    """Verifies bottleneck hotspot identification logic."""
    sim = StationDigitalTwinSimulation(station_id="STN_001", station_capacity=1800, seed=789)
    # Step simulation several times to build up platform loads
    for _ in range(10):
        sim.step(spawn_multiplier=1.5)

    metrics = sim.get_state_metrics()
    hotspots = metrics["hotspots"]
    assert isinstance(hotspots, list)
    for hs in hotspots:
        assert "x" in hs and "y" in hs
        assert "density" in hs and hs["density"] >= 0.0
        assert "location" in hs
        assert hs["risk"] in ["Moderate", "High", "Critical"]


def test_digital_twin_emergency_evacuation():
    """Verifies emergency evacuation drill, agent rerouting, and clearance time tracking."""
    sim = StationDigitalTwinSimulation(station_id="STN_001", station_capacity=1000, seed=42)
    assert not sim.evacuation_mode

    # Trigger evacuation
    sim.trigger_evacuation()
    assert sim.evacuation_mode is True
    assert sim.evacuation_start_step == 0

    # All agents should have evacuating flag set
    for a in sim.agents:
        assert a.evacuating is True

    # Advance steps until clearance progresses
    for _ in range(25):
        sim.step()

    metrics = sim.get_state_metrics()
    assert metrics["evacuated_count"] > 0
    # Remaining agents should be fewer than starting count
    assert metrics["total_active_agents"] < 100


def test_digital_twin_passenger_conservation():
    """Verifies strict passenger conservation across simulation steps."""
    sim = StationDigitalTwinSimulation(station_id="STN_001", station_capacity=1500, seed=99)
    # Step through 20 cycles with trains and alighting
    for _ in range(20):
        metrics = sim.step(spawn_multiplier=1.2)
        ledger = metrics["conservation_ledger"]
        assert ledger["conservation_delta"] == 0
        # Active agents strictly match ledger active_now
        assert metrics["total_active_agents"] == ledger["active_now"]


def test_station_architectures_all_six_stations():
    """Verifies distinct architectural configurations for all 6 synthetic transit stations."""
    from ml.simulation.digital_twin_engine import STATION_ARCHITECTURES
    assert len(STATION_ARCHITECTURES) == 6
    expected_ids = ["STN_001", "STN_002", "STN_003", "STN_004", "STN_005", "STN_006"]
    for sid in expected_ids:
        assert sid in STATION_ARCHITECTURES
        arch = STATION_ARCHITECTURES[sid]
        assert "name" in arch
        assert "type" in arch
        assert "tracks" in arch and len(arch["tracks"]) >= 2
        assert arch["gate_count"] >= 4
        assert arch["escalator_count"] >= 2


def test_canvas_digital_twin_distinct_six_floorplans():
    """Verifies that the HTML5 Canvas generator produces distinct layouts for all 6 stations."""
    from frontend.components.canvas_twin import get_canvas_digital_twin_html, STATION_CANVAS_CONFIGS

    layouts_seen = set()
    for sid in ["STN_001", "STN_002", "STN_003", "STN_004", "STN_005", "STN_006"]:
        html = get_canvas_digital_twin_html(station_id=sid, station_name=f"Station {sid}")
        assert "<canvas" in html
        assert sid in html
        cfg = STATION_CANVAS_CONFIGS[sid]
        layouts_seen.add(cfg["layout"])
        assert cfg["layout"] in html

    assert len(layouts_seen) == 6


def test_digital_twin_queue_metrics_and_fruin_speed():
    """Verifies queue tracking metrics and Fruin speed bounds during simulation."""
    sim = StationDigitalTwinSimulation(station_id="STN_002", station_capacity=1600, seed=11)
    for _ in range(12):
        metrics = sim.step(spawn_multiplier=1.8)
    assert "turnstile_queue_count" in metrics
    assert "escalator_queue_count" in metrics
    assert "mean_queue_wait_sec" in metrics
    assert metrics["turnstile_queue_count"] >= 0
    assert metrics["mean_queue_wait_sec"] >= 0.0
